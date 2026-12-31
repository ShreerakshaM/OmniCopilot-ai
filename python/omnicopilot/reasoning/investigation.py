"""Investigation agent — LLM-powered analysis of complex, multi-signal situations.

HARD CONSTRAINTS (from the plan):
- Lives ONLY in the non-real-time reasoning layer, never in the 10 Hz perception / fusion /
  communication loop. ``AnomalyTrigger`` is the guard: it fires rarely, only when several
  independent agents report unusual signals close together, and then rate-limits itself.
- The output is EVIDENCE with a confidence, never a command. It is turned into a
  confidence-weighted world event by ``omnicopilot.reasoning.feedback``.
- It never raises into the caller: a down LLM or malformed replies yield an explicit
  ``inconclusive`` result.

Protocol with the model: each turn it must reply with ONE JSON object, either
``{"action": "tool", "tool": <name>, "args": {...}}`` or ``{"action": "final", "result": {...}}``.
Tools: ``search_knowledge`` (RAG), ``query_world_model`` (read-only), ``request_observation``
(RECORDS a recommended acquisition target; the fast Phase-6 machinery executes it, the LLM
never runs inside that hot path).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from omnicopilot.reasoning.llm import LLMClient, LLMError, Message, extract_json
from omnicopilot.reasoning.rag.store import KnowledgeStore

WorldQuery = Callable[[float, float, float], list[dict[str, Any]]]

TOOL_NAMES = ("search_knowledge", "query_world_model", "request_observation")


# ── data types ──────────────────────────────────────────────────────────────
@dataclass
class Anomaly:
    """One unusual signal surfaced by the (real-time) world model."""

    kind: str  # e.g. "sudden_deceleration", "wheel_slip", "unexpected_stop"
    agent_id: str
    x: float
    y: float
    time_s: float
    severity: float = 0.5
    description: str = ""


@dataclass
class HazardHypothesis:
    kind: str  # e.g. "black_ice", "debris", "stalled_vehicle"
    x: float
    y: float
    radius_m: float = 15.0


@dataclass
class AcquisitionTarget:
    """A place the investigation recommends looking at (executed by Phase-6 machinery)."""

    x: float
    y: float
    agent_id: str | None = None
    reason: str = ""


@dataclass
class InvestigationResult:
    """Result of an LLM investigation of a complex situation."""

    hypothesis: str
    confidence: float
    evidence: list[str]
    recommended_actions: list[str]
    explanation: str
    sources_consulted: list[str] = field(default_factory=list)
    hazard: HazardHypothesis | None = None
    acquisition_targets: list[AcquisitionTarget] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    n_llm_calls: int = 0
    inconclusive: bool = False


# ── trigger guard ───────────────────────────────────────────────────────────
class AnomalyTrigger:
    """Decide WHEN an investigation is warranted (so the LLM is never in a hot loop).

    Fires when at least ``min_signals`` anomalies from at least ``min_agents`` distinct
    agents fall within ``radius_m`` of each other inside the last ``window_s`` seconds, and
    not within ``cooldown_s`` of the previous firing.
    """

    def __init__(self, min_signals: int = 3, min_agents: int = 2, radius_m: float = 30.0,
                 window_s: float = 5.0, cooldown_s: float = 30.0) -> None:
        if min_signals < 1 or min_agents < 1 or radius_m <= 0 or window_s <= 0 or cooldown_s < 0:
            msg = "need min_signals/min_agents >= 1, radius_m/window_s > 0, cooldown_s >= 0"
            raise ValueError(msg)
        self.min_signals, self.min_agents = min_signals, min_agents
        self.radius_m, self.window_s, self.cooldown_s = radius_m, window_s, cooldown_s
        self._buffer: list[Anomaly] = []
        self._last_fire = -math.inf

    def update(self, anomalies: Sequence[Anomaly], now_s: float) -> list[Anomaly] | None:
        """Add new anomalies; return the cluster to investigate, or None."""
        self._buffer = [a for a in (*self._buffer, *anomalies) if now_s - a.time_s <= self.window_s]
        if now_s - self._last_fire < self.cooldown_s:
            return None
        best: list[Anomaly] | None = None
        for c in self._buffer:
            cluster = [a for a in self._buffer
                       if math.hypot(a.x - c.x, a.y - c.y) <= self.radius_m]
            if (len(cluster) >= self.min_signals
                    and len({a.agent_id for a in cluster}) >= self.min_agents
                    and (best is None or len(cluster) > len(best))):
                best = cluster
        if best is not None:
            self._last_fire = now_s
            self._buffer = [a for a in self._buffer if a not in best]
        return best


def describe_anomalies(anomalies: Sequence[Anomaly]) -> str:
    """Plain-text situation description for the prompt."""
    lines = [f"{len(anomalies)} unusual signals from {len({a.agent_id for a in anomalies})} agents:"]
    for a in sorted(anomalies, key=lambda a: a.time_s):
        extra = f" - {a.description}" if a.description else ""
        lines.append(f"- t={a.time_s:.1f}s agent {a.agent_id}: {a.kind} at "
                     f"({a.x:.1f}, {a.y:.1f}), severity {a.severity:.2f}{extra}")
    return "\n".join(lines)


# ── tools ───────────────────────────────────────────────────────────────────
class ToolBox:
    """The tools an investigation may call. Records sources and acquisition targets."""

    def __init__(self, store: KnowledgeStore | None, world_query: WorldQuery | None) -> None:
        self._store, self._world = store, world_query
        self.sources: list[str] = []
        self.targets: list[AcquisitionTarget] = []

    @staticmethod
    def _num(args: dict[str, Any], key: str, default: float | None = None) -> float:
        v = args.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            msg = f"argument '{key}' must be a finite number"
            raise ValueError(msg)
        return float(v)

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool; returns text for the model. Errors come back as text, not exceptions."""
        try:
            if name == "search_knowledge":
                return self._search(args)
            if name == "query_world_model":
                return self._query(args)
            if name == "request_observation":
                return self._request(args)
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(TOOL_NAMES)}"
        except (ValueError, KeyError, TypeError) as e:
            return f"ERROR: {e}"

    def _search(self, args: dict[str, Any]) -> str:
        q = str(args.get("query", "")).strip()
        if not q:
            raise ValueError("search_knowledge needs a non-empty 'query'")
        if self._store is None:
            return "Knowledge base unavailable."
        hits = self._store.search(q, top_k=3)
        if not hits:
            return "No relevant documents found."
        for h in hits:
            if h.source not in self.sources:
                self.sources.append(h.source)
        return "\n".join(f"[{h.source}] {h.content[:400]}" for h in hits)

    def _query(self, args: dict[str, Any]) -> str:
        x, y = self._num(args, "x"), self._num(args, "y")
        r = min(max(self._num(args, "radius_m", 30.0), 1.0), 200.0)
        if self._world is None:
            return "World model unavailable."
        rows = self._world(x, y, r)[:20]
        return json.dumps(rows) if rows else "No entities in that region."

    def _request(self, args: dict[str, Any]) -> str:
        t = AcquisitionTarget(self._num(args, "x"), self._num(args, "y"),
                              args.get("agent_id") if isinstance(args.get("agent_id"), str) else None,
                              str(args.get("reason", ""))[:200])
        self.targets.append(t)
        return ("Recorded. The acquisition layer will decide whether and how to look at "
                f"({t.x:.1f}, {t.y:.1f}); you will not receive the answer in this investigation.")


# ── result parsing ──────────────────────────────────────────────────────────
def _str_list(v: Any) -> list[str]:
    return [str(i) for i in v] if isinstance(v, list) else []


def parse_result(obj: dict[str, Any]) -> InvestigationResult | None:
    """Validate the model's ``result`` object. None if it is unusable."""
    hyp = obj.get("hypothesis")
    conf = obj.get("confidence")
    if not isinstance(hyp, str) or not hyp.strip():
        return None
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
        return None
    hazard = None
    h = obj.get("hazard")
    if isinstance(h, dict) and isinstance(h.get("kind"), str):
        try:
            hazard = HazardHypothesis(h["kind"], ToolBox._num(h, "x"), ToolBox._num(h, "y"),
                                      max(1.0, ToolBox._num(h, "radius_m", 15.0)))
        except ValueError:
            hazard = None
    targets = []
    for t in obj.get("acquisition_targets", []) if isinstance(obj.get("acquisition_targets"), list) else []:
        if isinstance(t, dict):
            try:
                targets.append(AcquisitionTarget(
                    ToolBox._num(t, "x"), ToolBox._num(t, "y"),
                    t.get("agent_id") if isinstance(t.get("agent_id"), str) else None,
                    str(t.get("reason", ""))[:200]))
            except ValueError:
                continue
    return InvestigationResult(
        hypothesis=hyp.strip(), confidence=min(max(float(conf), 0.0), 1.0),
        evidence=_str_list(obj.get("evidence")),
        recommended_actions=_str_list(obj.get("recommended_actions")),
        explanation=str(obj.get("explanation", "")), hazard=hazard, acquisition_targets=targets)


def _inconclusive(reason: str, trace: list[dict[str, Any]], calls: int,
                  tools: ToolBox | None = None) -> InvestigationResult:
    return InvestigationResult(
        hypothesis="inconclusive", confidence=0.0, evidence=[], recommended_actions=[],
        explanation=reason, sources_consulted=list(tools.sources) if tools else [],
        acquisition_targets=list(tools.targets) if tools else [], trace=trace,
        n_llm_calls=calls, inconclusive=True)


# ── single-agent investigation ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are an investigation analyst for a cooperative driving system. \
Several vehicles reported unusual signals. Work out the most likely cause.

Reply with exactly ONE JSON object per turn, no other text:
  {"action": "tool", "tool": "<name>", "args": {...}}
  {"action": "final", "result": {"hypothesis": str, "confidence": 0..1, "evidence": [str],
     "recommended_actions": [str], "explanation": str,
     "hazard": {"kind": str, "x": number, "y": number, "radius_m": number} | null,
     "acquisition_targets": [{"x": number, "y": number, "agent_id": str|null, "reason": str}]}}

Tools:
  search_knowledge {"query": str}                 - search reference documents
  query_world_model {"x":, "y":, "radius_m":}     - read-only: entities near a point
  request_observation {"x":, "y":, "agent_id":?, "reason":?}
                                                  - RECOMMEND that someone look there

Rules: your answer is EVIDENCE with a calibrated confidence, not a command. Use low confidence
when signals are few, conflicting, or unexplained. Do not invent measurements; cite what the
signals and tools actually showed. Use "hazard": null if no hazard is supported."""


class InvestigationAgent:
    """Single LLM agent running a bounded tool loop."""

    def __init__(self, llm: LLMClient, store: KnowledgeStore | None = None,
                 world_query: WorldQuery | None = None, max_steps: int = 6,
                 max_format_retries: int = 2, max_tokens: int = 800) -> None:
        if max_steps < 1 or max_format_retries < 0:
            msg = "need max_steps >= 1 and max_format_retries >= 0"
            raise ValueError(msg)
        self._llm, self._store, self._world = llm, store, world_query
        self._max_steps, self._max_retries, self._max_tokens = max_steps, max_format_retries, max_tokens

    def investigate(self, situation_description: str, world_model_context: dict[str, Any],
                    available_tools: list[str] | None = None) -> InvestigationResult:
        """Investigate; never raises (failures become an ``inconclusive`` result)."""
        allowed = set(available_tools) if available_tools is not None else set(TOOL_NAMES)
        tools = ToolBox(self._store, self._world)
        trace: list[dict[str, Any]] = []
        msgs: list[Message] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"SITUATION:\n{situation_description}\n\nCONTEXT:\n"
                f"{json.dumps(world_model_context, default=str)[:3000]}\n\n"
                f"Allowed tools: {sorted(allowed)}")},
        ]
        calls = retries = steps = 0
        forced = False
        while True:
            try:
                reply = self._llm.complete(msgs, max_tokens=self._max_tokens, temperature=0.0)
            except LLMError as e:
                return _inconclusive(f"LLM unavailable: {e}", trace, calls, tools)
            calls += 1
            msgs.append({"role": "assistant", "content": reply})
            obj = extract_json(reply)
            action = obj.get("action") if obj else None

            if action == "final":
                res = parse_result(obj.get("result", {}) if isinstance(obj.get("result"), dict) else {})
                if res is not None:
                    res.sources_consulted = list(tools.sources)
                    res.acquisition_targets = [*res.acquisition_targets, *tools.targets]
                    res.trace, res.n_llm_calls = trace, calls
                    return res
            elif action == "tool" and isinstance(obj.get("tool"), str) and not forced:
                name = obj["tool"]
                args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
                steps += 1
                out = (f"ERROR: tool '{name}' is not allowed here." if name not in allowed
                       else tools.call(name, args))
                trace.append({"tool": name, "args": args, "output": out[:500]})
                msgs.append({"role": "user", "content": f"TOOL RESULT ({name}):\n{out}"})
                if steps >= self._max_steps:
                    forced = True
                    msgs.append({"role": "user", "content": (
                        "Tool budget used up. Reply NOW with the final JSON object.")})
                continue

            # Unusable reply (not JSON, wrong shape, bad final, or tool after budget).
            retries += 1
            if retries > self._max_retries:
                return _inconclusive("The model did not produce a valid answer.", trace, calls, tools)
            msgs.append({"role": "user", "content": (
                "Your reply was not a valid action. Reply with ONE JSON object: a tool call or "
                "a final result with a non-empty 'hypothesis' and a numeric 'confidence'.")})


# ── multi-agent team (stretch, Task 9.4) ────────────────────────────────────
class InvestigationTeam:
    """Specialist roles in sequence, same input and output as ``InvestigationAgent``.

    Evidence and history are gathered by deterministic tool calls (no LLM tokens spent); the
    LLM plays Hypothesis, Verification, Risk and Decision. Costs exactly 4 LLM calls.
    """

    ROLES = ("hypothesis", "verification", "risk", "decision")

    def __init__(self, llm: LLMClient, store: KnowledgeStore | None = None,
                 world_query: WorldQuery | None = None, max_tokens: int = 700) -> None:
        self._llm, self._store, self._world, self._max_tokens = llm, store, world_query, max_tokens

    def _ask(self, role: str, task: str, transcript: str, calls: list[int]) -> str:
        msgs: list[Message] = [
            {"role": "system", "content": (
                f"You are the {role.upper()} specialist on a road-hazard investigation team. "
                "Be concise and ground every claim in the material provided. Your output is "
                "evidence, not a command.")},
            {"role": "user", "content": f"{transcript}\n\nYOUR TASK: {task}"}]
        calls[0] += 1
        return self._llm.complete(msgs, max_tokens=self._max_tokens, temperature=0.0)

    def investigate(self, situation_description: str, world_model_context: dict[str, Any],
                    available_tools: list[str] | None = None) -> InvestigationResult:
        tools = ToolBox(self._store, self._world)
        trace: list[dict[str, Any]] = []
        calls = [0]
        try:
            cx = float(world_model_context.get("center_x", 0.0))
            cy = float(world_model_context.get("center_y", 0.0))
            ev = tools.call("query_world_model", {"x": cx, "y": cy, "radius_m": 40.0})
            hist = tools.call("search_knowledge", {"query": situation_description})
            trace += [{"tool": "query_world_model", "output": ev[:500]},
                      {"tool": "search_knowledge", "output": hist[:500]}]
            base = (f"SITUATION:\n{situation_description}\n\nEVIDENCE (world model):\n{ev}\n\n"
                    f"HISTORY (knowledge base):\n{hist}")
            hyp = self._ask("hypothesis", "State the most likely explanation and where.", base, calls)
            ver = self._ask("verification", "Check the hypothesis against ALL evidence; list any "
                            "contradictions or unexplained signals.", f"{base}\n\nHYPOTHESIS:\n{hyp}", calls)
            risk = self._ask("risk", "Assess severity and which vehicles are affected.",
                             f"{base}\n\nHYPOTHESIS:\n{hyp}\n\nVERIFICATION:\n{ver}", calls)
            final = self._ask("decision", "Output the final answer as ONE JSON object with keys "
                              "hypothesis, confidence (0..1, lowered if verification found "
                              "problems), evidence, recommended_actions, explanation, hazard "
                              "({kind,x,y,radius_m} or null), acquisition_targets.",
                              f"{base}\n\nHYPOTHESIS:\n{hyp}\n\nVERIFICATION:\n{ver}\n\nRISK:\n{risk}",
                              calls)
        except LLMError as e:
            return _inconclusive(f"LLM unavailable: {e}", trace, calls[0], tools)
        trace += [{"role": "hypothesis", "output": hyp[:300]}, {"role": "verification", "output": ver[:300]},
                  {"role": "risk", "output": risk[:300]}]
        obj = extract_json(final)
        res = parse_result(obj.get("result", obj) if obj and isinstance(obj.get("result"), dict) else (obj or {}))
        if res is None:
            return _inconclusive("The decision agent did not produce a valid answer.", trace,
                                 calls[0], tools)
        res.sources_consulted = list(tools.sources)
        res.acquisition_targets = [*res.acquisition_targets, *tools.targets]
        res.trace, res.n_llm_calls = trace, calls[0]
        return res
