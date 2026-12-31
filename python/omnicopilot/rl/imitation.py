"""Imitation warm start: clone a hand-designed teacher, then fine-tune with RL.

This is the plan's Kill-Gate-C fallback (Task 5.3b) and also a good default: PPO starts at
the hand-designed prioritizer instead of at random, so reaching "at least as good as the
baseline" is free and RL only has to find improvements.

Teacher actions are +/-5 logits (send / do not send). They are rescaled to
``+/-target_logit`` for the regression targets: PPO explores with Gaussian noise around the
policy mean, so a mean sitting at +/-5 would make exploration flip nothing and learning
stall. A smaller target keeps decisions confident but still explorable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Teacher = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float32]]


def collect_demonstrations(
    env: Any, teacher: Teacher, episodes: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Roll out `teacher` and record (observation, teacher action) pairs.

    Args:
        env: Gymnasium-style env (reset() -> (obs, info); step() -> 5-tuple).
        teacher: Maps an observation to an action vector.
        episodes: Number of episodes to roll out.

    Returns:
        (obs (T, obs_dim), actions (T, act_dim)) as float32.
    """
    if episodes <= 0:
        msg = "episodes must be positive"
        raise ValueError(msg)
    obs_buf: list[npt.NDArray[np.float32]] = []
    act_buf: list[npt.NDArray[np.float32]] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action = np.asarray(teacher(obs), dtype=np.float32)
            obs_buf.append(np.asarray(obs, dtype=np.float32))
            act_buf.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
    return np.stack(obs_buf), np.stack(act_buf)


@dataclass(frozen=True)
class CloneResult:
    """Outcome of behavior cloning."""

    final_loss: float
    agreement: float  # Fraction of (valid) slots where sign(prediction) == sign(teacher).
    losses: list[float]


def behavior_clone(
    predict: Callable[[Any], Any],
    parameters: Any,
    obs: npt.NDArray[np.float32],
    actions: npt.NDArray[np.float32],
    *,
    valid_mask_fn: Callable[[npt.NDArray[np.float32]], npt.NDArray[np.bool_]] | None = None,
    target_logit: float = 2.0,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
) -> CloneResult:
    """Supervised regression of the policy's mean action onto the teacher's decisions.

    Args:
        predict: torch callable mapping an observation batch to the policy's mean action.
        parameters: iterable of the torch parameters to optimize.
        obs / actions: demonstrations from ``collect_demonstrations``.
        valid_mask_fn: observations -> (T, act_dim) bool mask of slots that count (padding
            slots are trivially "do not send" and would otherwise dominate the loss).
        target_logit: magnitude of the regression targets (+/-).
    """
    import torch  # noqa: PLC0415

    if len(obs) != len(actions) or len(obs) == 0:
        msg = "obs and actions must be non-empty and the same length"
        raise ValueError(msg)

    x = torch.as_tensor(obs, dtype=torch.float32)
    sign = torch.as_tensor(np.sign(actions) * 1.0, dtype=torch.float32)
    y = sign * target_logit
    if valid_mask_fn is not None:
        w = torch.as_tensor(valid_mask_fn(obs), dtype=torch.float32)
    else:
        w = torch.ones_like(y)

    opt = torch.optim.Adam(parameters, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = len(x)
    losses: list[float] = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = predict(x[idx])
            denom = w[idx].sum().clamp(min=1.0)
            loss = (((pred - y[idx]) ** 2) * w[idx]).sum() / denom
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / n)

    with torch.no_grad():
        pred = predict(x)
        agree = ((torch.sign(pred) == sign) * w).sum() / w.sum().clamp(min=1.0)
    return CloneResult(final_loss=losses[-1], agreement=float(agree), losses=losses)
