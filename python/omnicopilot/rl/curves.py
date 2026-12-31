"""Learning-curve logging for PPO training (Task 9.1: "the system gets smarter").

``EpisodeAccumulator`` turns the per-step stream of a (single-env) vectorized training loop
into per-episode records; it has no SB3 dependency so it can be tested directly.
``make_episode_logger_callback`` wraps it in an SB3 callback. ``smooth`` is a causal moving
average for plotting noisy episode returns.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class EpisodeRecord:
    timesteps: int  # Training timesteps at the END of the episode.
    episode_return: float
    episode_length: int
    mean_delta_map: float
    frac_sent: float  # Share of candidate detections transmitted over the episode.


class EpisodeAccumulator:
    """Accumulates per-step (reward, info) into episode records."""

    def __init__(self) -> None:
        self.records: list[EpisodeRecord] = []
        self._ret = 0.0
        self._len = 0
        self._deltas: list[float] = []
        self._sent = 0
        self._cands = 0

    def step(self, timesteps: int, reward: float, done: bool, info: dict[str, Any]) -> None:
        self._ret += float(reward)
        self._len += 1
        self._deltas.append(float(info.get("delta_map", 0.0)))
        self._sent += int(info.get("n_transmitted", 0))
        self._cands += int(info.get("n_candidates", 0))
        if done:
            self.records.append(EpisodeRecord(
                timesteps=timesteps, episode_return=self._ret, episode_length=self._len,
                mean_delta_map=float(np.mean(self._deltas)),
                frac_sent=self._sent / self._cands if self._cands else 0.0))
            self._ret, self._len, self._deltas, self._sent, self._cands = 0.0, 0, [], 0, 0

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(r) for r in self.records], indent=1))


def load_records(path: Path) -> list[EpisodeRecord]:
    return [EpisodeRecord(**r) for r in json.loads(Path(path).read_text())]


def smooth(values: npt.ArrayLike, window: int) -> npt.NDArray[np.float64]:
    """Causal moving average: element i averages values[max(0, i-window+1) : i+1]."""
    if window < 1:
        msg = "window must be >= 1"
        raise ValueError(msg)
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    idx = np.arange(1, v.size + 1)
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def make_episode_logger_callback(acc: EpisodeAccumulator) -> Any:
    """SB3 callback feeding `acc` (single-env training; built lazily, needs SB3)."""
    from stable_baselines3.common.callbacks import BaseCallback  # noqa: PLC0415

    class EpisodeLogger(BaseCallback):  # type: ignore[misc]
        def _on_step(self) -> bool:
            rewards = self.locals.get("rewards")
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")
            if rewards is not None and dones is not None and infos is not None:
                acc.step(self.num_timesteps, float(rewards[0]), bool(dones[0]), infos[0])
            return True

    return EpisodeLogger()
