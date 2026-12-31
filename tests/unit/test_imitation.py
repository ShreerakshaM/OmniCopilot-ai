"""Tests for the imitation warm start (toy env and teacher; no SB3 needed)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from omnicopilot.rl.imitation import behavior_clone, collect_demonstrations  # noqa: E402
from omnicopilot.rl.policy import CandidateScorer  # noqa: E402

N, F, G = 8, 7, 4


class ToyEnv:
    """Candidates with random confidences; the teacher sends those above 0.6."""

    def __init__(self, steps: int = 20, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.steps = steps
        self.t = 0

    def _obs(self) -> np.ndarray:
        cand = self.rng.uniform(0.05, 1.0, (N, F)).astype(np.float32)
        n_valid = int(self.rng.integers(2, N + 1))
        cand[n_valid:] = 0.0
        glob = self.rng.uniform(0, 1, G).astype(np.float32)
        return np.concatenate([cand.reshape(-1), glob])

    def reset(self):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        return self._obs(), 0.0, self.t >= self.steps, False, {}


def teacher(obs: np.ndarray) -> np.ndarray:
    conf = obs[: N * F].reshape(N, F)[:, 0]
    return np.where(conf > 0.6, 5.0, -5.0).astype(np.float32)


def valid_mask(obs: np.ndarray) -> np.ndarray:
    return obs[:, : N * F].reshape(len(obs), N, F)[:, :, 0] > 0.0


def test_collect_demonstrations_shapes() -> None:
    obs, act = collect_demonstrations(ToyEnv(steps=10), teacher, episodes=3)
    assert obs.shape == (30, N * F + G)
    assert act.shape == (30, N)
    assert set(np.unique(act)) <= {-5.0, 5.0}


def test_collect_demonstrations_rejects_nonpositive_episodes() -> None:
    with pytest.raises(ValueError, match="positive"):
        collect_demonstrations(ToyEnv(), teacher, episodes=0)


def test_behavior_clone_learns_the_teacher_rule() -> None:
    torch.manual_seed(0)
    obs, act = collect_demonstrations(ToyEnv(steps=50), teacher, episodes=20)
    net = CandidateScorer(N, F, G, hidden=32)
    before = behavior_clone(net, net.parameters(), obs, act, valid_mask_fn=valid_mask, epochs=0 + 1)
    res = behavior_clone(net, net.parameters(), obs, act, valid_mask_fn=valid_mask, epochs=60)
    assert res.agreement > 0.95
    assert res.final_loss < before.final_loss
    assert res.losses[-1] < res.losses[0]


def test_cloned_policy_generalizes_to_fresh_observations() -> None:
    torch.manual_seed(1)
    obs, act = collect_demonstrations(ToyEnv(steps=50, seed=0), teacher, episodes=20)
    net = CandidateScorer(N, F, G, hidden=32)
    behavior_clone(net, net.parameters(), obs, act, valid_mask_fn=valid_mask, epochs=60)
    test_obs, test_act = collect_demonstrations(ToyEnv(steps=50, seed=99), teacher, episodes=4)
    with torch.no_grad():
        pred = net(torch.as_tensor(test_obs)).numpy()
    m = valid_mask(test_obs)
    agree = (np.sign(pred) == np.sign(test_act))[m].mean()
    assert agree > 0.93


def test_targets_are_scaled_down_so_exploration_stays_possible() -> None:
    torch.manual_seed(2)
    obs, act = collect_demonstrations(ToyEnv(steps=50), teacher, episodes=10)
    net = CandidateScorer(N, F, G, hidden=32)
    behavior_clone(net, net.parameters(), obs, act, valid_mask_fn=valid_mask,
                   target_logit=2.0, epochs=60)
    with torch.no_grad():
        pred = net(torch.as_tensor(obs)).numpy()
    valid = valid_mask(obs)
    assert np.abs(pred[valid]).mean() < 3.0  # Nowhere near the teacher's +/-5.


def test_behavior_clone_rejects_mismatched_data() -> None:
    net = CandidateScorer(N, F, G)
    with pytest.raises(ValueError, match="same length"):
        behavior_clone(net, net.parameters(), np.zeros((3, N * F + G), np.float32),
                       np.zeros((2, N), np.float32))
