"""Evaluate investigators (single agent vs. team) on synthetic multi-signal anomalies.

Each scenario has several agents reporting unusual signals around a hidden cause. The cause
is one of a few hazards, each with a characteristic signal mix, OR nothing (a BENIGN scenario
of scattered unrelated signals, where the right answer is "no hazard"). Scored per scenario:
  - correct: hazard kind matches (or both say none);
  - location error (m) when both name a hazard;
  - false alarm: a hazard asserted for a benign scenario;
  - Brier score of the stated confidence against correctness (calibration);
  - LLM calls spent.

HONEST CAVEATS
- The scenarios are SYNTHETIC and their generator encodes the signal-to-cause mapping, so
  this tests whether a model can read and combine evidence, not real-world hazard detection.
- ``heuristic_llm_reply`` is NOT an LLM: a deterministic rule that reads the prompt and answers.
  It exists to exercise the whole pipeline offline (and as a floor any real LLM should beat).
  Real conclusions need a real model behind ``LLMClient``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from omnicopilot.reasoning.investigation import (
    Anomaly,
    InvestigationResult,
    describe_anomalies,
)
from omnicopilot.reasoning.llm import Message

# Hazard -> characteristic signals (the generator's ground truth mapping).
SIGNATURES: dict[str, tuple[str, ...]] = {
    "black_ice": ("wheel_slip", "sudden_deceleration"),
    "debris": ("swerve", "sudden_deceleration"),
    "stalled_vehicle": ("unexpected_stop", "lane_change"),
}
BENIGN_KINDS = ("sudden_deceleration", "lane_change", "swerve")
CONFIDENCE_FLOOR_FOR_ALARM = 0.4


@dataclass
class Scenario:
    anomalies: list[Anomaly]
    truth_kind: str | None  # None = benign
    truth_xy: tuple[float, float] | None
    entities: list[dict[str, Any]] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        return (float(np.mean([a.x for a in self.anomalies])),
                float(np.mean([a.y for a in self.anomalies])))

    def world_query(self, x: float, y: float, r: float) -> list[dict[str, Any]]:
        return [e for e in self.entities if math.hypot(e["x"] - x, e["y"] - y) <= r]


def make_scenarios(n: int, seed: int = 0, benign_fraction: float = 0.25) -> list[Scenario]:
    """Generate `n` scenarios (hazard kinds round-robin, a fraction benign)."""
    if n <= 0 or not 0.0 <= benign_fraction < 1.0:
        msg = "need n > 0 and 0 <= benign_fraction < 1"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    kinds = list(SIGNATURES)
    out: list[Scenario] = []
    for i in range(n):
        n_agents = int(rng.integers(3, 6))
        agents = [f"v{j}" for j in range(n_agents)]
        if rng.random() < benign_fraction:
            # Unrelated signals scattered over a wide area and time window.
            anomalies = [Anomaly(str(rng.choice(BENIGN_KINDS)), a, float(rng.uniform(-300, 300)),
                                 float(rng.uniform(-300, 300)), float(rng.uniform(0, 60)),
                                 float(rng.uniform(0.1, 0.4))) for a in agents]
            out.append(Scenario(anomalies, None, None))
            continue
        kind = kinds[i % len(kinds)]
        cx, cy = float(rng.uniform(-200, 200)), float(rng.uniform(-200, 200))
        sig = SIGNATURES[kind]
        anomalies = [Anomaly(sig[j % len(sig)], a, cx + float(rng.normal(0, 8)),
                             cy + float(rng.normal(0, 8)), float(rng.uniform(0, 4)),
                             float(rng.uniform(0.5, 0.9))) for j, a in enumerate(agents)]
        entities = ([] if kind == "black_ice" else
                    [{"id": "obj1", "x": cx + float(rng.normal(0, 2)), "y": cy + float(rng.normal(0, 2)),
                      "class": "static_obstacle", "speed": 0.0}])
        out.append(Scenario(anomalies, kind, (cx, cy), entities))
    return out


# ── a deterministic stand-in for an LLM (NOT an LLM) ────────────────────────
_LINE = re.compile(r"- t=([\d.]+)s agent (\S+): (\w+) at \(([-\d.]+), ([-\d.]+)\), severity")


def heuristic_llm_reply(messages: Sequence[Message]) -> str:
    """Rule-based answer from the SITUATION text: majority signal mix -> cause, else none."""
    text = "\n".join(m["content"] for m in messages)
    if "YOUR TASK:" in text and "final answer" not in text:
        return "Analysis based on the listed signals."  # Team intermediate roles.
    rows = _LINE.findall(text)
    if not rows:
        return json.dumps({"action": "final", "result": {
            "hypothesis": "no usable signals", "confidence": 0.0, "evidence": [],
            "recommended_actions": [], "explanation": "nothing to analyse", "hazard": None}})
    xs = [float(r[3]) for r in rows]
    ys = [float(r[4]) for r in rows]
    spread = max(max(xs) - min(xs), max(ys) - min(ys))
    kinds = [r[2] for r in rows]
    best, score = None, 0
    for hazard, sig in SIGNATURES.items():
        s = sum(k in sig for k in kinds) - 0.5 * sum(k not in sig for k in kinds)
        if s > score:
            best, score = hazard, s
    if best is None or spread > 80:
        result = {"hypothesis": "unrelated signals", "confidence": 0.7, "evidence": kinds,
                  "recommended_actions": [], "explanation": "signals are spread out or do not match a known pattern",
                  "hazard": None}
    else:
        conf = min(0.9, 0.4 + 0.1 * len(rows))
        result = {"hypothesis": best.replace("_", " "), "confidence": conf, "evidence": kinds,
                  "recommended_actions": ["slow down near the location"],
                  "explanation": f"{len(rows)} signals match the {best} pattern",
                  "hazard": {"kind": best, "x": sum(xs) / len(xs), "y": sum(ys) / len(ys),
                             "radius_m": 20.0}}
    return json.dumps({"action": "final", "result": result})


# ── scoring ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Outcome:
    correct: bool
    loc_error_m: float | None
    false_alarm: bool
    confidence: float
    n_llm_calls: int
    inconclusive: bool


def score(result: InvestigationResult, scenario: Scenario) -> Outcome:
    asserted = (result.hazard is not None and not result.inconclusive
                and result.confidence >= CONFIDENCE_FLOOR_FOR_ALARM)
    kind = result.hazard.kind if asserted else None
    correct = kind == scenario.truth_kind
    loc = None
    if asserted and scenario.truth_xy is not None:
        loc = math.hypot(result.hazard.x - scenario.truth_xy[0], result.hazard.y - scenario.truth_xy[1])
    return Outcome(correct=correct, loc_error_m=loc,
                   false_alarm=asserted and scenario.truth_kind is None,
                   confidence=result.confidence, n_llm_calls=result.n_llm_calls,
                   inconclusive=result.inconclusive)


Investigator = Callable[[str, dict[str, Any], Callable[[float, float, float], list[dict[str, Any]]]],
                        InvestigationResult]


def evaluate(make_investigator: Callable[[Scenario], Any],
             scenarios: Sequence[Scenario]) -> list[Outcome]:
    """Run an investigator (built per scenario, so its world query matches) on each scenario."""
    out = []
    for sc in scenarios:
        inv = make_investigator(sc)
        cx, cy = sc.center
        res = inv.investigate(describe_anomalies(sc.anomalies),
                              {"center_x": cx, "center_y": cy, "n_anomalies": len(sc.anomalies)})
        out.append(score(res, sc))
    return out


def summarize(outcomes: Sequence[Outcome], scenarios: Sequence[Scenario]) -> dict[str, float]:
    """Aggregate metrics. Brier = mean (confidence_in_asserted_answer - correctness)^2."""
    if not outcomes:
        return {}
    benign = [o for o, s in zip(outcomes, scenarios) if s.truth_kind is None]
    hazards = [o for o, s in zip(outcomes, scenarios) if s.truth_kind is not None]
    locs = [o.loc_error_m for o in hazards if o.loc_error_m is not None and o.correct]
    return {
        "n": float(len(outcomes)),
        "accuracy": float(np.mean([o.correct for o in outcomes])),
        "hazard_recall": float(np.mean([o.correct for o in hazards])) if hazards else float("nan"),
        "false_alarm_rate": float(np.mean([o.false_alarm for o in benign])) if benign else float("nan"),
        "mean_loc_error_m": float(np.mean(locs)) if locs else float("nan"),
        "brier": float(np.mean([(o.confidence - float(o.correct)) ** 2 for o in outcomes])),
        "mean_llm_calls": float(np.mean([o.n_llm_calls for o in outcomes])),
        "inconclusive_rate": float(np.mean([o.inconclusive for o in outcomes])),
    }
