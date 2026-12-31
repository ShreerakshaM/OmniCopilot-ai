"""Close the loop: turn an investigation result into evidence the fast system can use.

GOVERNING PRINCIPLE: the LLM's conclusion is EVIDENCE WITH A CONFIDENCE, never a command. It
re-enters the same probabilistic machinery as sensor observations, so a confident,
corroborated conclusion has influence while a shaky guess is down-weighted, and the system
degrades gracefully when the LLM is wrong.

Three levels, in increasing coupling:
  (i)   ``explanation_record`` / ``format_narrative``: advisory text and structured log line.
        No effect on fusion or driving.
  (ii)  ``to_world_event`` + ``inject_event``: a hazard becomes a ``WorldEvent`` and a
        low-trust, confidence-capped observation from the pseudo-agent ``llm_investigation``.
        Fusion, trust and the prioritizer treat it like any other unreliable source.
        ``submit_acquisition_requests`` hands the recommended look-here targets to the Phase-6
        ``RequestManager`` (the LLM recommends; the fast machinery executes).
  (iii) ``SpatialPriors`` (stretch): remember where hazards were concluded, lowering the alert
        threshold there. Trust nudges are NOT implemented (no trust-update binding).
Out of scope by design: using the LLM as an RL reward or critic.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from omnicopilot.reasoning.investigation import AcquisitionTarget, InvestigationResult

REPORTING_AGENT = "llm_investigation"


@dataclass(frozen=True)
class FeedbackConfig:
    min_confidence: float = 0.4  # Below this, no event is created.
    max_event_confidence: float = 0.7  # Cap: never more certain than a corroborated observation.
    llm_trust: float = 0.4  # Prior trust given to the pseudo-agent in fusion.
    max_requests: int = 3  # Acquisition requests per investigation.
    request_gain: float = 0.5  # Expected gain attached to each request.


@dataclass(frozen=True)
class WorldEvent:
    """Python mirror of the proto ``WorldEvent`` (type HAZARD_DETECTED)."""

    event_id: str
    event_type: str
    hazard_kind: str
    x: float
    y: float
    radius_m: float
    confidence: float
    reporting_agent: str
    timestamp_s: float


# ── (i) advisory output ─────────────────────────────────────────────────────
def explanation_record(result: InvestigationResult) -> dict[str, Any]:
    """Structured, JSON-serializable record for logs and the demo UI."""
    d = asdict(result)
    d["trace"] = [{k: (v[:200] if isinstance(v, str) else v) for k, v in step.items()}
                  for step in result.trace]
    return d


def format_narrative(result: InvestigationResult) -> str:
    """Human-readable reasoning narrative (advisory only)."""
    if result.inconclusive:
        return f"Investigation inconclusive: {result.explanation}"
    lines = [f"Hypothesis ({result.confidence:.0%} confidence): {result.hypothesis}"]
    if result.hazard:
        h = result.hazard
        lines.append(f"Suspected hazard: {h.kind} near ({h.x:.1f}, {h.y:.1f}), radius {h.radius_m:.0f} m")
    lines += [f"- evidence: {e}" for e in result.evidence]
    lines += [f"- suggested: {a}" for a in result.recommended_actions]
    if result.explanation:
        lines.append(f"Why: {result.explanation}")
    if result.sources_consulted:
        lines.append("Sources: " + ", ".join(result.sources_consulted))
    return "\n".join(lines)


def log_line(result: InvestigationResult) -> str:
    return json.dumps(explanation_record(result), default=str)


# ── (ii) evidence for the world model ───────────────────────────────────────
def to_world_event(result: InvestigationResult, now_s: float,
                   cfg: FeedbackConfig = FeedbackConfig()) -> WorldEvent | None:
    """A hazard event, or None if the result is inconclusive, hazard-free or too unsure."""
    if result.inconclusive or result.hazard is None or result.confidence < cfg.min_confidence:
        return None
    h = result.hazard
    if not all(math.isfinite(v) for v in (h.x, h.y, h.radius_m, now_s)):
        return None
    return WorldEvent(
        event_id=f"llm_{h.kind}_{int(now_s * 1000)}", event_type="HAZARD_DETECTED",
        hazard_kind=h.kind, x=h.x, y=h.y, radius_m=h.radius_m,
        confidence=min(result.confidence, cfg.max_event_confidence),
        reporting_agent=REPORTING_AGENT, timestamp_s=now_s)


def inject_event(oc: Any, world_model: Any, event: WorldEvent,
                 cfg: FeedbackConfig = FeedbackConfig()) -> Any:
    """Feed the event into the world model as one low-trust, capped-confidence observation."""
    obs = oc.Observation()
    obs.observation_id = event.event_id
    obs.agent_id = event.reporting_agent
    obs.object_class = oc.ObjectClass.STATIC_OBSTACLE
    obs.position.x, obs.position.y, obs.position.z = event.x, event.y, 0.0
    obs.confidence = event.confidence
    obs.timestamp_s = event.timestamp_s
    world_model.ingest_observations([obs], cfg.llm_trust)
    return obs


def submit_acquisition_requests(
    oc: Any, request_manager: Any, targets: list[AcquisitionTarget],
    agent_positions: dict[str, tuple[float, float]], now_s: float,
    cfg: FeedbackConfig = FeedbackConfig(),
) -> list[str]:
    """Hand recommended targets to the Phase-6 RequestManager; returns accepted request ids.

    A target names an agent only if that agent exists; otherwise the nearest known agent is
    asked. Requests the manager rejects (limits, duplicates) are skipped, not retried.
    """
    ids: list[str] = []
    for t in targets[: cfg.max_requests]:
        if not agent_positions:
            break
        agent = t.agent_id if t.agent_id in agent_positions else min(
            agent_positions, key=lambda a: math.hypot(agent_positions[a][0] - t.x,
                                                     agent_positions[a][1] - t.y))
        loc = oc.Position3D()
        loc.x, loc.y, loc.z = t.x, t.y, 0.0
        rid = request_manager.submit_request(agent, "", loc, now_s, cfg.request_gain)
        if rid:
            ids.append(rid)
    return ids


# ── (iii) spatial priors (stretch) ──────────────────────────────────────────
class SpatialPriors:
    """Where hazards were concluded, decaying over time; lowers alert thresholds there."""

    def __init__(self, cell_m: float = 50.0, half_life_s: float = 3600.0,
                 min_factor: float = 0.6) -> None:
        if cell_m <= 0 or half_life_s <= 0 or not 0.0 < min_factor <= 1.0:
            msg = "need cell_m > 0, half_life_s > 0, 0 < min_factor <= 1"
            raise ValueError(msg)
        self._cell, self._hl, self._min = cell_m, half_life_s, min_factor
        self._w: dict[tuple[int, int], tuple[float, float]] = {}  # cell -> (weight, time)

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self._cell), math.floor(y / self._cell))

    def _decayed(self, key: tuple[int, int], now_s: float) -> float:
        w, t = self._w.get(key, (0.0, now_s))
        return w * 0.5 ** (max(0.0, now_s - t) / self._hl)

    def record(self, event: WorldEvent) -> None:
        """Strengthen the prior at the event's cell by its confidence."""
        k = self._key(event.x, event.y)
        self._w[k] = (self._decayed(k, event.timestamp_s) + event.confidence, event.timestamp_s)

    def strength(self, x: float, y: float, now_s: float) -> float:
        """Prior strength in [0, 1) at a location (saturating in the accumulated weight)."""
        return 1.0 - math.exp(-self._decayed(self._key(x, y), now_s))

    def alert_threshold(self, x: float, y: float, now_s: float, base: float) -> float:
        """Base alert threshold, lowered (down to ``min_factor * base``) in hazard-prone cells."""
        return base * (1.0 - (1.0 - self._min) * self.strength(x, y, now_s))
