"""Tests for the active-vs-passive harness (fake C++ backend; logic only)."""

from __future__ import annotations

import types
from types import SimpleNamespace

import numpy as np
import pytest

from omnicopilot.evaluation.active_acquisition import (
    AcquisitionConfig,
    FrameData,
    compare,
    link_gt_tracks,
    simulate_scenario,
)


# ── fake backend ────────────────────────────────────────────────────────────
class _P:
    x = y = z = 0.0

    def __init__(self) -> None:
        self.x = self.y = self.z = 0.0


class _Obs:
    def __init__(self) -> None:
        self.position = _P()
        self.confidence = 0.0
        self.agent_id = self.observation_id = ""
        self.object_class = None
        self.timestamp_s = 0.0


class _Entity:
    def __init__(self, x, y, conf) -> None:
        self.position = SimpleNamespace(x=x, y=y, z=0.0)
        self.confidence = conf
        self.position_uncertainty_m = 1.0


class _WM:
    def __init__(self, cfg) -> None:
        self.r = cfg.fusion.association_max_distance_m
        self.ents: list[_Entity] = []

    def ingest_observations(self, obs, trust) -> None:
        for o in obs:
            for e in self.ents:
                if np.hypot(e.position.x - o.position.x, e.position.y - o.position.y) <= self.r:
                    e.confidence = max(e.confidence, o.confidence)
                    break
            else:
                self.ents.append(_Entity(o.position.x, o.position.y, o.confidence))

    def tick(self, t) -> None:
        pass

    def get_entities(self):
        return list(self.ents)


class _Estimator:
    def estimate(self, target, agents, positions, trusts):
        return [SimpleNamespace(agent_id=a, net_value=1.0 - 0.01 * i) for i, a in enumerate(agents)]


class _Selector:
    def __init__(self, cfg) -> None:
        pass

    def select(self, estimates, outstanding=None):
        outstanding = outstanding or {}
        for e in estimates:
            if outstanding.get(e.agent_id, 0) < 2:
                return [e.agent_id]
        return []


class _RM:
    def __init__(self, cfg) -> None:
        self.n = 0
        self.this_tick = 0
        self.pending: dict[str, SimpleNamespace] = {}
        self.responses = 0

    def submit_request(self, agent, entity, loc, now, gain):
        if self.this_tick >= 3:
            return None
        self.this_tick += 1
        self.n += 1
        rid = f"req_{self.n}"
        self.pending[rid] = SimpleNamespace(target_agent_id=agent, request_id=rid)
        return rid

    def record_response(self, rid, obs, now) -> None:
        if self.pending.pop(rid, None) is not None:
            self.responses += 1

    def tick(self, now) -> None:
        self.this_tick = 0

    def get_pending_requests(self):
        return list(self.pending.values())


def _oc() -> types.ModuleType:
    m = types.ModuleType("fake_oc")
    m.Observation = _Obs
    m.Position3D = _P
    m.TrackedEntity = lambda: SimpleNamespace(position=_P(), confidence=0.0, position_uncertainty_m=0.0)
    m.ObjectClass = SimpleNamespace(VEHICLE=1)
    m.WorldModelConfig = lambda: SimpleNamespace(max_entities=0, fusion=SimpleNamespace(
        association_max_distance_m=0.0))
    m.WorldModel = _WM
    m.InfoValueEstimator = _Estimator
    m.SourceSelectionConfig = lambda: None
    m.SourceSelector = _Selector
    m.RequestManagerConfig = lambda: None
    m.RequestManager = _RM
    return m


def _det(x, y, conf=0.9):
    return SimpleNamespace(position=np.array([x, y, 0.0]), confidence=conf)


def _frames(n: int, hidden_at=(30.0, 5.0), ego_obj=(-20.0, 0.0), n_agents=("ego", "b")):
    """Static scene: ego sees one car; a second car is seen only by agent b."""
    out = []
    for _ in range(n):
        gt = np.array([[ego_obj[0], ego_obj[1], 0.0], [hidden_at[0], hidden_at[1], 0.0]])
        out.append(FrameData(
            dets={"ego": [_det(*ego_obj)], "b": [_det(*hidden_at), _det(*ego_obj)]},
            gt=gt, agent_xyz={"ego": np.zeros(3), "b": np.array([25.0, 0.0, 0.0])}))
    return out


# ── tests ───────────────────────────────────────────────────────────────────
def test_link_gt_tracks_keeps_ids_for_moving_objects() -> None:
    f0 = np.array([[0.0, 0, 0], [50, 0, 0]])
    f1 = np.array([[1.0, 0, 0], [51, 0, 0]])  # both moved 1 m
    f2 = np.array([[2.0, 0, 0], [52, 0, 0], [90, 0, 0]])  # a new object appears
    ids = link_gt_tracks([f0, f1, f2])
    assert ids[0].tolist() == ids[1].tolist() == ids[2][:2].tolist()
    assert ids[2][2] not in ids[0]


def test_link_gt_tracks_does_not_link_far_apart_objects() -> None:
    ids = link_gt_tracks([np.array([[0.0, 0, 0]]), np.array([[40.0, 0, 0]])])
    assert ids[0][0] != ids[1][0]


def test_passive_without_pushes_never_finds_hidden_object() -> None:
    cfg = AcquisitionConfig(active=False, passive_k=0)
    res = simulate_scenario(_oc(), _frames(10), "ego", cfg)
    hidden = res.hidden()
    assert len(hidden) == 1
    assert hidden[0].detected_at is None and hidden[0].censored
    assert hidden[0].ttd == 9  # Censored at scenario end (last frame - first visible).
    assert res.bytes_total == 0


def test_passive_push_finds_hidden_object_after_the_delay() -> None:
    cfg = AcquisitionConfig(active=False, passive_k=3, delay_steps=2)
    res = simulate_scenario(_oc(), _frames(10), "ego", cfg)
    h = res.hidden()[0]
    assert h.detected_at == 2 and h.ttd == 2 and not h.censored
    assert res.bytes_push > 0 and res.bytes_request == 0


def test_active_probe_finds_hidden_object_when_passive_pushes_nothing() -> None:
    cfg = AcquisitionConfig(active=True, passive_k=0, delay_steps=1)
    res = simulate_scenario(_oc(), _frames(12), "ego", cfg)
    h = res.hidden()[0]
    assert h.detected_at is not None and not h.censored
    assert h.ttd <= 2 * cfg.delay_steps + 8  # A few probe rounds across sectors at most.
    assert res.n_requests > 0
    assert res.bytes_request == res.n_requests * cfg.request_bytes
    assert res.bytes_response > 0


def test_responses_exclude_what_the_ego_already_holds() -> None:
    # Agent b also sees the object the ego sees; the novelty filter must not resend it.
    cfg = AcquisitionConfig(active=True, passive_k=0, delay_steps=1, response_max=10)
    res = simulate_scenario(_oc(), _frames(12), "ego", cfg)
    # Only the hidden object is ever worth sending (1 obs per response, not 2).
    assert res.bytes_response <= res.n_requests * cfg.obs_bytes


def test_active_beats_passive_when_pushes_are_too_small() -> None:
    passive = simulate_scenario(_oc(), _frames(12), "ego", AcquisitionConfig(active=False, passive_k=0))
    active = simulate_scenario(_oc(), _frames(12), "ego", AcquisitionConfig(active=True, passive_k=0))
    c = compare(passive, active)
    assert c["active_mean_ttd"] < c["passive_mean_ttd"]
    assert c["ttd_speedup_pct"] > 0
    assert c["active_found_within_3"] >= c["passive_found_within_3"]
    assert c["active_bytes"] > c["passive_bytes"]  # Honest accounting of what it cost.


def test_objects_the_ego_sees_itself_are_not_hidden() -> None:
    res = simulate_scenario(_oc(), _frames(5), "ego", AcquisitionConfig(passive_k=0))
    seen = [o for o in res.outcomes if o.ego_saw_at_first]
    assert len(seen) == 1 and seen[0].ttd == 0


def test_empty_input_is_handled() -> None:
    res = simulate_scenario(_oc(), [], "ego", AcquisitionConfig())
    assert res.outcomes == [] and res.n_frames == 0
    assert np.isnan(res.mean_ttd())


def test_speedup_is_nan_when_nothing_is_hidden() -> None:
    f = [FrameData(dets={"ego": [_det(0, 0)], "b": []}, gt=np.array([[0.0, 0, 0]]),
                   agent_xyz={"ego": np.zeros(3), "b": np.zeros(3)}) for _ in range(3)]
    r = simulate_scenario(_oc(), f, "ego", AcquisitionConfig())
    assert np.isnan(compare(r, r)["ttd_speedup_pct"])
