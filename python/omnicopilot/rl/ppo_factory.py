"""PPO construction for the communication environment (stable-baselines3).

Variants are named ``<kind>[+bc][+bandit]``:
  - ``mlp``        SB3's default flat MLP policy.
  - ``candidate``  permutation-equivariant per-candidate scorer (``rl.policy``).
  - ``+bc``        warm-start by behavior-cloning the hand-designed prioritizer first.
  - ``+bandit``    contextual-bandit formulation: gamma = 0, so each frame is a one-step
                   decision with no credit assignment through the shared episode budget.
                   Comparing with the same variant without it tests whether the sequential
                   budget coupling matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from omnicopilot.rl.imitation import CloneResult, Teacher, behavior_clone, collect_demonstrations

KINDS = ("mlp", "candidate")


@dataclass(frozen=True)
class Variant:
    """A parsed policy variant."""

    kind: str
    bc: bool = False
    bandit: bool = False

    @property
    def name(self) -> str:
        return self.kind + ("+bc" if self.bc else "") + ("+bandit" if self.bandit else "")

    @property
    def gamma(self) -> float:
        return 0.0 if self.bandit else 0.99


def parse_variant(text: str) -> Variant:
    """Parse ``"candidate+bc+bandit"`` etc. Raises ValueError on anything else."""
    kind, *flags = text.split("+")
    if kind not in KINDS or len(set(flags)) != len(flags) or not set(flags) <= {"bc", "bandit"}:
        msg = f"unknown variant '{text}' (kind in {KINDS}, optional +bc / +bandit, no repeats)"
        raise ValueError(msg)
    return Variant(kind=kind, bc="bc" in flags, bandit="bandit" in flags)


def make_ppo(env: Any, kind: str, seed: int, verbose: int = 0, gamma: float = 0.99) -> Any:
    """Create a PPO model with the project's standard hyperparameters."""
    from stable_baselines3 import PPO  # noqa: PLC0415

    common: dict[str, Any] = {
        "verbose": verbose, "seed": seed, "device": "cpu", "learning_rate": 3e-4,
        "n_steps": 512, "batch_size": 128, "gamma": gamma, "gae_lambda": 0.95,
        "clip_range": 0.2, "ent_coef": 0.01,
    }
    if kind == "mlp":
        return PPO("MlpPolicy", env, **common)
    if kind == "candidate":
        from omnicopilot.rl.policy import make_candidate_policy_class  # noqa: PLC0415

        n_slots = int(env.action_space.shape[0])
        if env.observation_space.shape[0] != n_slots * env.FEATS + env.GLOBAL:
            msg = "observation layout does not match (n_slots * FEATS + GLOBAL)"
            raise ValueError(msg)
        policy_kwargs = {"n_slots": n_slots, "n_feats": env.FEATS, "n_glob": env.GLOBAL,
                         "hidden": 64}
        return PPO(make_candidate_policy_class(), env, policy_kwargs=policy_kwargs, **common)
    msg = f"unknown policy kind '{kind}'"
    raise ValueError(msg)


def warm_start(model: Any, env: Any, teacher: Teacher, episodes: int = 20,
               epochs: int = 30) -> CloneResult:
    """Behavior-clone `teacher` into `model.policy` (actor only; the critic learns in PPO)."""
    import torch  # noqa: PLC0415

    obs, act = collect_demonstrations(env, teacher, episodes)
    policy = model.policy
    n_slots, feats = int(env.action_space.shape[0]), env.FEATS

    def predict(x: torch.Tensor) -> torch.Tensor:
        return policy.get_distribution(x.to(policy.device)).distribution.mean

    def valid_mask(o: np.ndarray) -> np.ndarray:
        return o[:, : n_slots * feats].reshape(len(o), n_slots, feats)[:, :, 0] > 0.0

    return behavior_clone(predict, policy.parameters(), obs, act, valid_mask_fn=valid_mask,
                          epochs=epochs)
