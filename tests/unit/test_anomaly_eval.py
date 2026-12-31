"""Tests for the anomaly-detector evaluation helper (fake detector)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from omnicopilot.evaluation.anomaly_eval import flag_rates


def _o(agent: str, x: float, y: float = 0.0):
    return SimpleNamespace(agent_id=agent, position=SimpleNamespace(x=x, y=y))


class _MedianDetector:
    """Python stand-in for the consensus check: flag if > 3 m from the peer median."""

    def check_consensus(self, obs, others):
        if len(others) < 2:
            return []
        mx = float(np.median([p.position.x for p in others]))
        my = float(np.median([p.position.y for p in others]))
        d = float(np.hypot(obs.position.x - mx, obs.position.y - my))
        return [SimpleNamespace(severity=min(1.0, d / 6.0))] if d > 3.0 else []


def _frame(adv_offset: float):
    objs = [10.0, 40.0]
    return {
        "a": [_o("a", x + 0.2) for x in objs],
        "b": [_o("b", x - 0.3) for x in objs],
        "c": [_o("c", x + 0.1) for x in objs],
        "evil": [_o("evil", x + adv_offset) for x in objs],
    }


def test_spoofer_is_flagged_and_honest_agents_are_not() -> None:
    r = flag_rates(_MedianDetector(), [_frame(5.0) for _ in range(10)], "evil")
    assert r.adversary == pytest.approx(1.0)
    assert r.honest_max == pytest.approx(0.0)
    assert r.separation == pytest.approx(1.0)


def test_no_attack_means_nobody_is_flagged() -> None:
    r = flag_rates(_MedianDetector(), [_frame(0.0) for _ in range(5)], "evil")
    assert r.adversary == 0.0 and r.separation == 0.0


def test_small_offsets_are_below_the_detection_threshold() -> None:
    assert flag_rates(_MedianDetector(), [_frame(1.5)], "evil").adversary == 0.0


def test_severity_threshold_filters_weak_reports() -> None:
    frames = [_frame(3.5)]  # d ~ 3.5 -> severity ~0.58
    assert flag_rates(_MedianDetector(), frames, "evil", min_severity=0.5).adversary == 1.0
    assert flag_rates(_MedianDetector(), frames, "evil", min_severity=0.9).adversary == 0.0


def test_observations_without_peers_are_not_counted() -> None:
    frames = [{"a": [_o("a", 0.0)], "b": [_o("b", 500.0)]}]  # Far apart: no shared peers.
    r = flag_rates(_MedianDetector(), frames, "a")
    assert r.checked == {"a": 0, "b": 0}
    assert r.per_agent == {"a": 0.0, "b": 0.0}


def test_invalid_radius_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        flag_rates(_MedianDetector(), [], "x", peer_radius_m=0.0)


def test_empty_input() -> None:
    r = flag_rates(_MedianDetector(), [], "evil")
    assert r.adversary == 0.0 and r.honest_mean == 0.0 and r.honest_max == 0.0
