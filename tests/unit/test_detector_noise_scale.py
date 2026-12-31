"""Tests for DetectorNoiseConfig.scaled (sensitivity-sweep support)."""

from __future__ import annotations

import numpy as np
import pytest

from omnicopilot.perception.simulated_detector import DetectorNoiseConfig, SimulatedDetector


def test_scale_one_is_identity() -> None:
    assert DetectorNoiseConfig().scaled(1.0) == DetectorNoiseConfig()


def test_scale_multiplies_imperfections_only() -> None:
    base = DetectorNoiseConfig()
    c = base.scaled(2.0)
    assert c.pos_noise_std_m == pytest.approx(2 * base.pos_noise_std_m)
    assert c.false_positive_rate == pytest.approx(2 * base.false_positive_rate)
    assert c.base_miss_rate == pytest.approx(2 * base.base_miss_rate)
    assert c.range_full_miss_m == base.range_full_miss_m
    assert c.conf_base == base.conf_base


def test_miss_rates_are_capped() -> None:
    c = DetectorNoiseConfig().scaled(100.0)
    assert c.base_miss_rate <= 0.95
    assert c.max_range_miss_rate <= 0.95


def test_negative_scale_rejected() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        DetectorNoiseConfig().scaled(-0.1)


def test_scale_zero_is_a_perfect_detector() -> None:
    det = SimulatedDetector(DetectorNoiseConfig().scaled(0.0), seed=0)
    centers = np.array([[10.0, 0, 0], [50.0, 5, 0], [90.0, -5, 0]])
    dims = np.tile([4.5, 2.0, 1.5], (3, 1))
    out = det.detect(centers, dims, np.zeros(3), np.zeros(3))
    assert len(out) == 3
    got = np.array([d.position for d in out])
    assert np.allclose(got, centers)


def test_more_noise_loses_more_objects() -> None:
    centers = np.column_stack([np.linspace(5, 95, 60), np.zeros(60), np.zeros(60)])
    dims = np.tile([4.5, 2.0, 1.5], (60, 1))

    def recall(scale: float) -> float:
        det = SimulatedDetector(DetectorNoiseConfig().scaled(scale), seed=1)
        n = 0
        for _ in range(30):
            n += len(det.detect(centers, dims, np.zeros(60), np.zeros(3)))
        return n / (30 * 60)

    assert recall(0.5) > recall(1.0) > recall(2.0)
