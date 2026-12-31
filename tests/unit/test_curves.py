"""Tests for learning-curve logging helpers (no SB3 needed)."""

from __future__ import annotations

import numpy as np
import pytest

from omnicopilot.rl.curves import EpisodeAccumulator, load_records, smooth


def _feed(acc: EpisodeAccumulator, rewards, deltas, sent, cands, t0=0):
    for i, (r, d, s, c) in enumerate(zip(rewards, deltas, sent, cands)):
        acc.step(t0 + i + 1, r, i == len(rewards) - 1,
                 {"delta_map": d, "n_transmitted": s, "n_candidates": c})


def test_episode_is_closed_on_done_with_aggregates() -> None:
    acc = EpisodeAccumulator()
    _feed(acc, [1.0, 2.0, 3.0], [0.1, 0.2, 0.3], [2, 0, 1], [4, 4, 2])
    (r,) = acc.records
    assert r.episode_return == pytest.approx(6.0) and r.episode_length == 3
    assert r.timesteps == 3 and r.mean_delta_map == pytest.approx(0.2)
    assert r.frac_sent == pytest.approx(3 / 10)


def test_state_resets_between_episodes() -> None:
    acc = EpisodeAccumulator()
    _feed(acc, [1.0, 1.0], [0.0, 0.0], [1, 1], [2, 2])
    _feed(acc, [5.0], [0.5], [0], [3], t0=2)
    assert [r.episode_return for r in acc.records] == [2.0, 5.0]
    assert acc.records[1].frac_sent == 0.0 and acc.records[1].timesteps == 3


def test_partial_episode_is_not_recorded() -> None:
    acc = EpisodeAccumulator()
    acc.step(1, 1.0, False, {})
    assert acc.records == []


def test_zero_candidates_does_not_divide_by_zero() -> None:
    acc = EpisodeAccumulator()
    acc.step(1, 0.0, True, {})
    assert acc.records[0].frac_sent == 0.0


def test_save_and_load_round_trip(tmp_path) -> None:
    acc = EpisodeAccumulator()
    _feed(acc, [1.0], [0.1], [1], [2])
    acc.save(tmp_path / "sub" / "curve.json")
    assert load_records(tmp_path / "sub" / "curve.json") == acc.records


def test_smooth_is_a_causal_moving_average() -> None:
    out = smooth([1, 2, 3, 4, 5], 2)
    assert np.allclose(out, [1.0, 1.5, 2.5, 3.5, 4.5])
    assert np.allclose(smooth([1, 2, 3], 10), [1.0, 1.5, 2.0])  # Window larger than the data.
    assert smooth([], 3).size == 0
    with pytest.raises(ValueError, match="window"):
        smooth([1], 0)
