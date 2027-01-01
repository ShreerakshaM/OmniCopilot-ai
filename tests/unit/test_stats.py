"""Tests for paired-comparison statistics."""

from __future__ import annotations

import numpy as np
import pytest

from omnicopilot.evaluation.stats import bootstrap_ci, mean_std, paired_compare


def test_mean_std_single_value_has_zero_std() -> None:
    assert mean_std([2.0]) == (2.0, 0.0)


def test_mean_std_uses_sample_std() -> None:
    m, s = mean_std([1.0, 3.0])
    assert m == 2.0
    assert s == pytest.approx(np.sqrt(2.0))


def test_mean_std_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        mean_std([])


def test_bootstrap_ci_brackets_the_mean() -> None:
    vals = np.random.default_rng(0).normal(5.0, 1.0, 50)
    lo, hi = bootstrap_ci(vals, seed=1)
    assert lo < vals.mean() < hi


def test_bootstrap_ci_is_deterministic_for_seed() -> None:
    v = [1.0, 2.0, 3.0, 4.0]
    assert bootstrap_ci(v, seed=3) == bootstrap_ci(v, seed=3)


def test_bootstrap_ci_rejects_bad_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci([1.0, 2.0], confidence=1.0)


def test_paired_compare_detects_consistent_advantage() -> None:
    a = np.array([0.52, 0.55, 0.50, 0.54, 0.53])
    b = a - np.array([0.04, 0.05, 0.03, 0.05, 0.04])
    r = paired_compare(a, b, seed=0)
    assert r.n == 5
    assert r.mean_diff == pytest.approx(0.042)
    assert r.wins == 5
    assert r.ci_low > 0.0
    pytest.importorskip("scipy")
    assert r.p_value is not None
    assert r.p_value < 0.01


def test_paired_compare_no_difference() -> None:
    a = np.array([0.5, 0.6, 0.55, 0.52])
    b = np.array([0.52, 0.58, 0.56, 0.51])
    r = paired_compare(a, b, seed=0)
    assert r.ci_low < 0.0 < r.ci_high
    if r.p_value is not None:
        assert r.p_value > 0.05


def test_paired_compare_identical_inputs_has_no_p_value() -> None:
    r = paired_compare([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert r.mean_diff == 0.0
    assert r.p_value is None
    assert r.wins == 0


def test_paired_compare_single_pair_has_no_p_value() -> None:
    assert paired_compare([2.0], [1.0]).p_value is None


def test_paired_compare_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="equal length"):
        paired_compare([1.0, 2.0], [1.0])


def test_near_constant_differences_give_no_p_value_and_no_warning() -> None:
    import warnings

    base = np.array([0.30, 0.31, 0.29, 0.30])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # The project runs tests with warnings as errors.
        r = paired_compare(base + 0.03, base)  # Differences equal up to float rounding.
    assert r.mean_diff == pytest.approx(0.03)
    assert r.p_value is None
    assert r.wins == 4
