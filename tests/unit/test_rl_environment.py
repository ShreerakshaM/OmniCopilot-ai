"""Tests for CommunicationEnv against FAKE backends (no OPV2V data, no compiled extension).

The fakes replace the dataset and the C++ world model with tiny deterministic stand-ins, so
these tests exercise the environment's own logic: feature layout, budget coupling, channel
delivery, DCC throttling, paired evaluation. They do not test fusion quality.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from omnicopilot.rl.channel_sim import IdealDelivery, V2XDelivery  # noqa: E402
from omnicopilot.rl.environment import CommunicationEnv  # noqa: E402


# ── fakes ───────────────────────────────────────────────────────────────────
class _Pos:
    x = y = z = 0.0


class _Obs:
    def __init__(self) -> None:
        self.position = _Pos()
        self.confidence = 0.0
        self.observation_id = self.agent_id = ""
        self.object_class = None
        self.timestamp_s = 0.0


class _WorldModel:
    """Greedy distance clustering; an entity per cluster."""

    def __init__(self, cfg) -> None:
        self.radius = cfg.fusion.association_max_distance_m
        self.items: list[_Obs] = []

    def ingest_observations(self, obs, trust) -> None:
        self.items.extend(obs)

    def tick(self, t) -> None:
        pass

    def get_entities(self):
        ents: list = []
        for o in self.items:
            for e in ents:
                if np.hypot(e.position.x - o.position.x, e.position.y - o.position.y) <= self.radius:
                    e.confidence = max(e.confidence, o.confidence)
                    break
            else:
                e = SimpleNamespace(position=SimpleNamespace(x=o.position.x, y=o.position.y,
                                                             z=o.position.z), confidence=o.confidence)
                ents.append(e)
        return ents


class _Dcc:
    def __init__(self, alpha: float) -> None:
        self.cbr = 0.0

    def update(self, cbr: float) -> float:
        self.cbr = cbr
        return 1.0 if cbr < 0.3 else 0.25


def _fake_oc() -> types.ModuleType:
    m = types.ModuleType("_omnicopilot_cpp")
    m.Observation = _Obs
    m.ObjectClass = SimpleNamespace(VEHICLE=1)
    m.WorldModelConfig = lambda: SimpleNamespace(max_entities=0,
                                                 fusion=SimpleNamespace(association_max_distance_m=0.0))
    m.WorldModel = _WorldModel
    m.DccController = _Dcc
    return m


class _Frame:
    def __init__(self, centers: np.ndarray, sensor: np.ndarray) -> None:
        self._c = centers
        self.gt_objects = [SimpleNamespace(dimensions=np.array([4.5, 2.0, 1.5]), yaw_rad=0.0)
                           for _ in centers]
        pose = np.eye(4)
        pose[:3, 3] = sensor
        self.pose = pose

    def gt_locations_world(self) -> np.ndarray:
        return self._c


class _Dataset:
    N_FRAMES = 8

    def __init__(self, root) -> None:
        pass

    def load(self) -> None:
        pass

    def scenario_ids(self) -> list[str]:
        return ["s0", "s1"]

    def get_scenario(self, sid):
        return SimpleNamespace(agent_ids=["a", "b", "c"], frame_indices=list(range(self.N_FRAMES)))

    def get_all_agent_frames(self, sid, fi, load_lidar=False):
        rng = np.random.default_rng(hash((sid, fi)) % (2**32))
        cars = np.column_stack([rng.uniform(-60, 60, 12), rng.uniform(-20, 20, 12), np.zeros(12)])
        sensors = {"a": np.array([0.0, 0, 0]), "b": np.array([30.0, 0, 0]), "c": np.array([-30.0, 0, 0])}
        return {k: _Frame(cars, v) for k, v in sensors.items()}


@contextmanager
def fakes():
    import omnicopilot.data.opv2v as opv

    saved_oc = sys.modules.get("_omnicopilot_cpp")
    saved_ds = opv.OPV2VDataset
    sys.modules["_omnicopilot_cpp"] = _fake_oc()
    opv.OPV2VDataset = _Dataset
    try:
        yield
    finally:
        opv.OPV2VDataset = saved_ds
        if saved_oc is None:
            sys.modules.pop("_omnicopilot_cpp", None)
        else:
            sys.modules["_omnicopilot_cpp"] = saved_oc


def _make(**kw) -> CommunicationEnv:
    return CommunicationEnv(data_root="unused", frame_stride=1, seed=0, **kw)


def _run_episode(env, action_fn):
    obs, _ = env.reset()
    infos, rewards, done = [], [], False
    while not done:
        obs, r, term, trunc, info = env.step(action_fn(obs))
        infos.append(info)
        rewards.append(r)
        done = term or trunc
    return infos, rewards


class _AlwaysLose:
    """Delivery model that drops everything."""

    def observe(self, d, n, ob):
        return IdealDelivery().observe(d, n, ob)

    def deliver(self, n, d, na, own, other, rng):
        from omnicopilot.rl.channel_sim import DeliveryResult
        return DeliveryResult([False] * n, 1, 1.0, 0.0, False)


# ── tests ───────────────────────────────────────────────────────────────────
def test_observation_layout_and_shape() -> None:
    with fakes():
        env = _make()
        obs, _ = env.reset()
        assert obs.shape == (env._num_obs_max * CommunicationEnv.FEATS + CommunicationEnv.GLOBAL,)
        assert np.isfinite(obs).all()
        glob = obs[-CommunicationEnv.GLOBAL:]
        assert glob[0] == pytest.approx(1.0)  # Full budget at the start.
        assert list(glob[1:]) == [1.0, 0.0, 0.0]  # Ideal channel features.


def test_episode_runs_and_budget_never_increases() -> None:
    with fakes():
        env = _make()
        infos, rewards = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        budgets = [i["budget_left"] for i in infos]
        assert len(infos) == _Dataset.N_FRAMES
        assert all(b1 >= b2 for b1, b2 in zip(budgets, budgets[1:]))
        assert all(np.isfinite(rewards))


def test_never_send_spends_nothing_and_earns_zero_delta() -> None:
    with fakes():
        env = _make()
        infos, _ = _run_episode(env, lambda o: np.full(env.action_space.shape[0], -5.0, np.float32))
        assert all(i["n_transmitted"] == 0 and i["bytes_sent"] == 0 for i in infos)
        assert all(i["delta_map"] == pytest.approx(0.0) for i in infos)


def test_per_step_cap_and_budget_are_respected() -> None:
    with fakes():
        env = _make(per_step_cap=3, episode_budget_bytes=256 * 10)
        infos, _ = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        assert max(i["n_transmitted"] for i in infos) <= 3
        assert sum(i["bytes_sent"] for i in infos) <= 256 * 10


def test_ideal_channel_delivers_everything_sent() -> None:
    with fakes():
        env = _make()
        infos, _ = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        assert all(i["n_delivered"] == i["n_transmitted"] for i in infos)


def test_lossy_channel_costs_bandwidth_but_delivers_nothing() -> None:
    with fakes():
        env = _make(delivery=_AlwaysLose())
        infos, rewards = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        assert sum(i["bytes_sent"] for i in infos) > 0
        assert all(i["n_delivered"] == 0 for i in infos)
        assert all(i["delta_map"] == pytest.approx(0.0) for i in infos)
        assert all(r <= 0.0 for r in rewards)  # Pure bandwidth penalty.


def test_set_delivery_swaps_channel_for_transfer_evaluation() -> None:
    with fakes():
        env = _make()
        a, _ = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        env.set_delivery(_AlwaysLose())
        b, _ = _run_episode(env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
        assert sum(i["n_delivered"] for i in a) > 0
        assert sum(i["n_delivered"] for i in b) == 0


def test_channel_features_reach_the_observation_under_v2x() -> None:
    class Link:
        def frame_error_rate(self, d): return 0.25
        def collision_probability(self, n, duty): return 0.1
        def channel_busy_ratio(self, load): return 0.4
        def evaluate(self, d, n, load, nbytes):
            return SimpleNamespace(loss_rate=0.3, latency_ms=5.0, fragments=1,
                                   frame_error_rate=0.25, collision_prob=0.1)

    with fakes():
        env = _make(delivery=V2XDelivery(Link()))
        obs, _ = env.reset()
        link_q, coll, busy = obs[-3:]
        assert (link_q, coll, busy) == pytest.approx((0.75, 0.1, 0.4))


def test_receiver_novelty_feature_is_in_unit_range_and_zero_padded() -> None:
    with fakes():
        env = _make()
        obs, _ = env.reset()
        f = obs[: env._num_obs_max * CommunicationEnv.FEATS].reshape(env._num_obs_max, -1)
        n = env.candidate_count()
        assert n > 0
        assert ((f[:n, 6] >= 0.0) & (f[:n, 6] <= 1.0)).all()
        assert (f[n:] == 0.0).all()


def test_dcc_throttles_under_a_busy_channel() -> None:
    class Busy(IdealDelivery):
        def observe(self, d, n, ob):
            from omnicopilot.rl.channel_sim import ChannelObservation
            return ChannelObservation(1.0, 0.0, 0.9)

    with fakes():
        plain = _make(delivery=Busy(), per_step_cap=8)
        dcc = _make(delivery=Busy(), per_step_cap=8, use_dcc=True)
        a, _ = _run_episode(plain, lambda o: np.full(plain.action_space.shape[0], 5.0, np.float32))
        b, _ = _run_episode(dcc, lambda o: np.full(dcc.action_space.shape[0], 5.0, np.float32))
        assert sum(i["n_transmitted"] for i in b) < sum(i["n_transmitted"] for i in a)


def test_seed_eval_makes_scenario_sequence_independent_of_policy() -> None:
    """Paired evaluation: what a policy sends must not change which scenarios follow."""
    with fakes():
        env = _make(delivery=V2XDelivery(SimpleNamespace(
            frame_error_rate=lambda d: 0.3, collision_probability=lambda n, duty: 0.1,
            channel_busy_ratio=lambda load: 0.2,
            evaluate=lambda d, n, load, nb: SimpleNamespace(
                loss_rate=0.4, latency_ms=1.0, fragments=1, frame_error_rate=0.3,
                collision_prob=0.1))))

        def scenarios(action_value: float) -> list[str]:
            env.seed_eval(123)
            seq = []
            for _ in range(4):
                env.reset()
                seq.append(env._scenario)
                done = False
                while not done:
                    _, _, t, tr, _ = env.step(np.full(env.action_space.shape[0], action_value, np.float32))
                    done = t or tr
            return seq

        assert scenarios(5.0) == scenarios(-5.0)


def test_bandwidth_lambda_changes_reward_but_not_accuracy_delta() -> None:
    def total(lam: float):
        with fakes():
            env = _make()
            env.set_bandwidth_lambda(lam)
            infos, rewards = _run_episode(
                env, lambda o: np.full(env.action_space.shape[0], 5.0, np.float32))
            return sum(rewards), sum(i["delta_map"] for i in infos)

    cheap_r, cheap_d = total(0.0)
    dear_r, dear_d = total(1.0)
    assert dear_d == pytest.approx(cheap_d)  # Same actions -> same accuracy delta.
    assert dear_r < cheap_r  # Sending costs more.


def test_negative_bandwidth_lambda_rejected() -> None:
    with fakes():
        with pytest.raises(ValueError, match=">= 0"):
            _make().set_bandwidth_lambda(-0.1)


def test_info_reports_candidate_count() -> None:
    with fakes():
        env = _make()
        env.reset()
        n = env.candidate_count()
        _, _, _, _, info = env.step(np.full(env.action_space.shape[0], -5.0, np.float32))
        assert info["n_candidates"] == n > 0
