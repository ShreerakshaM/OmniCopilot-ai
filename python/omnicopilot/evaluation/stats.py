"""Paired-comparison statistics for experiment results.

The evaluation protocol (see ARCHITECTURE_AND_PLAN.md) requires paired comparisons over
several seeds, a confidence interval, and a significance test for every headline claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class PairedResult:
    """Summary of a paired comparison A - B over matched units (e.g. seeds)."""

    n: int
    mean_diff: float
    std_diff: float
    ci_low: float
    ci_high: float
    p_value: float | None  # None when it cannot be computed (n < 2 or zero variance).
    wins: int  # Units where A > B.


def mean_std(values: npt.ArrayLike) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1; 0.0 for a single value)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        msg = "mean_std needs at least one value"
        raise ValueError(msg)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def bootstrap_ci(
    values: npt.ArrayLike,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        msg = "bootstrap_ci needs at least one value"
        raise ValueError(msg)
    if not 0.0 < confidence < 1.0:
        msg = "confidence must be in (0, 1)"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_resamples, v.size))
    means = v[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def paired_compare(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> PairedResult:
    """Compare matched samples a and b (same length, paired by index).

    The p-value is a two-sided paired t-test (scipy); it is None if scipy is missing,
    there are fewer than 2 pairs, or the differences are (numerically) constant -- a t-test
    on identical values is undefined, and scipy's cancellation warning would otherwise
    surface as a misleading p-value.
    """
    av = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    if av.shape != bv.shape or av.ndim != 1:
        msg = "a and b must be 1-D arrays of equal length"
        raise ValueError(msg)
    if av.size == 0:
        msg = "need at least one pair"
        raise ValueError(msg)

    diff = av - bv
    mean_d, std_d = mean_std(diff)
    lo, hi = bootstrap_ci(diff, confidence, n_resamples, seed)

    p: float | None = None
    constant = float(np.ptp(diff)) <= 1e-9 * max(1.0, abs(mean_d))
    if diff.size >= 2 and std_d > 0.0 and not constant:
        try:
            from scipy import stats  # noqa: PLC0415

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                value = float(stats.ttest_1samp(diff, 0.0).pvalue)
            p = value if np.isfinite(value) else None
        except ImportError:
            p = None
    return PairedResult(
        n=int(diff.size),
        mean_diff=mean_d,
        std_diff=std_d,
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        wins=int(np.sum(diff > 0)),
    )
