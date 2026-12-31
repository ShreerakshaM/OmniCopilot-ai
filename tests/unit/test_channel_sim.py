"""Tests for the RL delivery models (using a fake link model, no compiled extension)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from omnicopilot.rl.channel_sim import IdealDelivery, V2XDelivery


class FakeLink:
    """Deterministic stand-in: frame loss grows with distance, collisions with contenders."""

    def __init__(self, fer_per_100m: float = 0.1, coll_per_station: float = 0.02,
                 latency_ms: float = 10.0) -> None:
        self.fer_per_100m = fer_per_100m
        self.coll_per_station = coll_per_station
        self.latency_ms = latency_ms

    def frame_error_rate(self, d: float) -> float:
        return min(1.0, self.fer_per_100m * d / 100.0)

    def collision_probability(self, n: int, duty: float) -> float:
        return min(1.0, self.coll_per_station * max(n - 1, 0) * duty)

    def channel_busy_ratio(self, load: float) -> float:
        return min(1.0, load / 6e6)

    def evaluate(self, d, n, load, nbytes):
        fer = self.frame_error_rate(d)
        coll = self.collision_probability(n, self.channel_busy_ratio(load))
        frags = -(-nbytes // 1200)
        loss = 1 - ((1 - fer) * (1 - coll)) ** frags
        return SimpleNamespace(loss_rate=loss, latency_ms=self.latency_ms, fragments=frags,
                               frame_error_rate=fer, collision_prob=coll)


def test_ideal_delivers_everything() -> None:
    r = IdealDelivery().deliver(7, 500.0, 5, 1000, 1000, np.random.default_rng(0))
    assert r.delivered == [True] * 7
    assert not r.stale


def test_ideal_observation_is_constant() -> None:
    a = IdealDelivery().observe(10.0, 2, 0)
    b = IdealDelivery().observe(900.0, 9, 10**6)
    assert a == b
    assert (a.link_quality, a.collision_prob, a.busy_ratio) == (1.0, 0.0, 0.0)


def test_empty_message_is_trivial() -> None:
    r = V2XDelivery(FakeLink()).deliver(0, 100.0, 3, 0, 0, np.random.default_rng(0))
    assert r.delivered == []
    assert r.n_fragments == 0


def test_close_link_delivers_far_link_does_not() -> None:
    d = V2XDelivery(FakeLink(fer_per_100m=0.3))
    rng = np.random.default_rng(0)
    near = sum(sum(d.deliver(8, 1.0, 2, 2048, 0, rng).delivered) for _ in range(200))
    far = sum(sum(d.deliver(8, 400.0, 2, 2048, 0, rng).delivered) for _ in range(200))
    assert near > 0.95 * 8 * 200
    assert far == 0


def test_fragments_fail_independently_but_detections_share_fate() -> None:
    d = V2XDelivery(FakeLink(fer_per_100m=0.5), obs_bytes=300, mtu_bytes=1200)  # 4 per frame
    rng = np.random.default_rng(1)
    saw_partial = False
    for _ in range(300):
        r = d.deliver(8, 100.0, 2, 2400, 0, rng)  # 2 fragments
        assert r.n_fragments == 2
        assert r.delivered[0:4] == [r.delivered[0]] * 4  # Same fragment -> same fate.
        assert r.delivered[4:8] == [r.delivered[4]] * 4
        saw_partial |= r.delivered[0] != r.delivered[4]
    assert saw_partial


def test_late_messages_are_stale_and_lost() -> None:
    d = V2XDelivery(FakeLink(latency_ms=900.0), step_duration_s=0.5)  # deadline 500 ms
    r = d.deliver(5, 1.0, 2, 1280, 0, np.random.default_rng(0))
    assert r.stale
    assert r.delivered == [False] * 5


def test_density_lowers_link_quality_observation() -> None:
    sparse = V2XDelivery(FakeLink(), background_vehicles=0).observe(50.0, 3, 5000)
    dense = V2XDelivery(FakeLink(), background_vehicles=60).observe(50.0, 3, 5000)
    assert dense.collision_prob > sparse.collision_prob
    assert dense.busy_ratio > sparse.busy_ratio
    assert dense.link_quality == sparse.link_quality  # Distance-only quantity.


def test_distance_lowers_link_quality() -> None:
    d = V2XDelivery(FakeLink())
    assert d.observe(300.0, 3, 0).link_quality < d.observe(30.0, 3, 0).link_quality


def test_ego_own_load_raises_collisions_during_delivery() -> None:
    lm = FakeLink(fer_per_100m=0.0, coll_per_station=0.2)
    d = V2XDelivery(lm, background_vehicles=10, background_load_bps=0.0)
    rng = np.random.default_rng(0)

    def rate(own: int) -> float:
        n = tot = 0
        for _ in range(400):
            r = d.deliver(4, 10.0, 3, own, 0, rng)
            n += sum(r.delivered)
            tot += 4
        return n / tot

    assert rate(10) > rate(1_000_000)


@pytest.mark.parametrize("kwargs", [{"obs_bytes": 0}, {"mtu_bytes": 0},
                                    {"step_duration_s": 0.0}, {"background_vehicles": -1}])
def test_invalid_parameters_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="must be"):
        V2XDelivery(FakeLink(), **kwargs)
