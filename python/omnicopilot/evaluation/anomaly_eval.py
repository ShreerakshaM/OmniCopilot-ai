"""Evaluate the anomaly detector's consensus check as an adversary detector (Task 7.3).

Per frame, every observation is checked against what OTHER agents reported nearby. An agent
is "flagged" in a frame if any of its observations draws a report of at least
``min_severity``. Aggregated over frames this gives a per-agent flag rate: an effective
detector has a high rate for the adversary and a low rate for honest agents.

The detector is injected (any object with ``check_consensus(obs, others) -> reports`` whose
reports have ``.severity``), so this runs against the C++ ``AnomalyDetector`` or a fake.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FlagRates:
    """Per-agent flag rates and the separation between adversary and honest agents."""

    per_agent: dict[str, float]  # agent -> fraction of its (frame, observation) checks flagged
    adversary: float
    honest_mean: float
    honest_max: float
    checked: dict[str, int]  # agent -> observations that had enough peers to be checked

    @property
    def separation(self) -> float:
        """Adversary flag rate minus the worst honest agent's rate (> 0 = separable)."""
        return self.adversary - self.honest_max


def flag_rates(
    detector: Any,
    frames: list[dict[str, list[Any]]],
    adversary_id: str,
    peer_radius_m: float = 8.0,
    min_severity: float = 0.1,
) -> FlagRates:
    """Run the consensus check over every observation of every frame.

    Args:
        detector: has ``check_consensus(obs, others)``.
        frames: per frame, agent id -> observations (with ``.agent_id`` and ``.position``).
        adversary_id: the agent that is attacking.
        peer_radius_m: only observations from OTHER agents within this horizontal distance
            count as peers (they are presumed to report the same object).
        min_severity: reports below this severity are ignored.
    """
    if peer_radius_m <= 0.0:
        msg = "peer_radius_m must be positive"
        raise ValueError(msg)
    flagged: dict[str, int] = {}
    checked: dict[str, int] = {}
    for frame in frames:
        for aid, observations in frame.items():
            checked.setdefault(aid, 0)
            flagged.setdefault(aid, 0)
            for obs in observations:
                peers = [
                    p for other, ps in frame.items() if other != aid for p in ps
                    if math.hypot(p.position.x - obs.position.x,
                                  p.position.y - obs.position.y) <= peer_radius_m
                ]
                if not peers:
                    continue
                checked[aid] += 1
                reports = detector.check_consensus(obs, peers)
                if any(r.severity >= min_severity for r in reports):
                    flagged[aid] += 1

    rates = {a: (flagged[a] / checked[a]) if checked[a] else 0.0 for a in checked}
    honest = [r for a, r in rates.items() if a != adversary_id]
    return FlagRates(
        per_agent=rates,
        adversary=rates.get(adversary_id, 0.0),
        honest_mean=sum(honest) / len(honest) if honest else 0.0,
        honest_max=max(honest) if honest else 0.0,
        checked=checked,
    )
