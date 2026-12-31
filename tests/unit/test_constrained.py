"""Tests for dual ascent and variant parsing (no SB3 needed)."""

from __future__ import annotations

import pytest

from omnicopilot.rl.constrained import DualAscent
from omnicopilot.rl.ppo_factory import parse_variant


def test_lambda_rises_when_over_budget_and_falls_when_under() -> None:
    d = DualAscent(target=0.3, lam0=0.1, lr=0.5)
    assert d.update(0.8) > 0.1
    lam_high = d.lam
    assert d.update(0.0) < lam_high


def test_lambda_is_clipped_to_valid_range() -> None:
    d = DualAscent(target=0.5, lam0=0.01, lr=10.0, max_lambda=2.0)
    for _ in range(5):
        d.update(0.0)
    assert d.lam == 0.0
    for _ in range(5):
        d.update(1.0)
    assert d.lam == 2.0


def test_converges_to_target_on_a_monotone_plant() -> None:
    """Plant: sent fraction falls as lambda rises (a higher price means less sending)."""
    d = DualAscent(target=0.4, lam0=0.0, lr=0.5, ema=0.0)
    frac = 1.0
    for _ in range(200):
        frac = max(0.0, min(1.0, 1.0 - 1.2 * d.lam))
        d.update(frac)
    assert abs(frac - 0.4) < 0.02
    assert d.satisfied(0.03)


def test_ema_smooths_a_noisy_measurement() -> None:
    raw = DualAscent(target=0.5, lam0=1.0, lr=1.0, ema=0.0)
    smooth = DualAscent(target=0.5, lam0=1.0, lr=1.0, ema=0.9)
    smooth.update(0.5)
    raw.update(0.5)
    # One wild sample moves the smoothed multiplier far less than the raw one.
    raw.update(1.0)
    smooth.update(1.0)
    assert abs(smooth.lam - 1.0) < abs(raw.lam - 1.0)


def test_history_records_every_update() -> None:
    d = DualAscent(target=0.5)
    d.update(0.2)
    d.update(0.9)
    assert [round(f, 2) for f, _ in d.history] == [0.2, 0.9]


@pytest.mark.parametrize("kwargs", [{"target": 0.0}, {"target": 1.5}, {"target": 0.5, "lr": 0.0},
                                    {"target": 0.5, "lam0": -1.0}, {"target": 0.5, "ema": 1.0},
                                    {"target": 0.5, "max_lambda": 0.0}])
def test_invalid_parameters_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="need|must"):
        DualAscent(**kwargs)


def test_update_rejects_out_of_range_fraction() -> None:
    with pytest.raises(ValueError, match="measured_fraction"):
        DualAscent(target=0.5).update(1.2)


def test_parse_variant_accepts_all_combinations() -> None:
    assert parse_variant("mlp").name == "mlp"
    assert parse_variant("candidate+bc").bc
    v = parse_variant("candidate+bandit+bc")
    assert (v.kind, v.bc, v.bandit) == ("candidate", True, True)
    assert v.name == "candidate+bc+bandit"  # Canonical order.
    assert v.gamma == 0.0
    assert parse_variant("mlp").gamma == 0.99


@pytest.mark.parametrize("text", ["", "cnn", "mlp+foo", "mlp+bc+bc", "+bc", "mlp++bc"])
def test_parse_variant_rejects_garbage(text: str) -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        parse_variant(text)
