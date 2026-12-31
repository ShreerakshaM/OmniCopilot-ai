"""Tests for the ablation-table aggregator (synthetic result dicts)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnicopilot.evaluation.ablation_table import (
    AblationRow,
    build_table,
    rank,
    rows_active,
    rows_communication,
    rows_cooperation,
    rows_learned,
    rows_trust,
    to_markdown,
)

COOP = {"single_agent": {"mAP@[0.5,0.7]": 0.25}, "cooperative": {"mAP@[0.5,0.7]": 0.40}}
TRUST = {"with_trust": {"mAP": 0.166}, "without_trust": {"mAP": 0.122}}
COMM = {"results": {
    "prioritized": {"0.5": {"mAP": 0.40, "bandwidth_frac": 0.5},
                    "0.25": {"mAP": 0.35, "bandwidth_frac": 0.25}},
    "random": {"0.5": {"mAP": 0.30, "bandwidth_frac": 0.5},
               "0.25": {"mAP": 0.20, "bandwidth_frac": 0.25}},
    "receiver_aware": {"0.5": {"mAP": 0.41, "bandwidth_frac": 0.35},
                       "0.25": {"mAP": 0.36, "bandwidth_frac": 0.2}}}}
ACTIVE = {"summary": {"rows": [{"passive_k": 1, "active_mean_ttd": [3.0, 0.1],
                                "passive_mean_ttd": [6.0, 0.1],
                                "active_bytes_per_frame": [600.0, 1], "passive_bytes_per_frame": [300.0, 1]}]}}
RL = {"summary": {"primary": "candidate", "table": {
    "learned_candidate": {"mean_return": {"mean": 0.35, "std": 0.01}},
    "matched_candidate": {"mean_return": {"mean": 0.30, "std": 0.01}}},
    "comparisons": {"learned_candidate_vs_matched_candidate:mean_return": {
        "mean_diff": 0.05, "ci95": [0.03, 0.07]}}}}


def test_cooperation_and_trust_rows() -> None:
    c = rows_cooperation(COOP)[0]
    assert c.effect == pytest.approx(0.15) and c.relative_effect_pct == pytest.approx(60.0)
    assert rows_trust(TRUST)[0].effect == pytest.approx(0.044)


def test_communication_rows_pick_the_requested_budget() -> None:
    p, r = rows_communication(COMM, "0.25")
    assert p.with_component == 0.35 and p.without_component == 0.20
    assert r.with_component == 0.36 and r.without_component == 0.35
    assert "EQUAL bandwidth" in r.note


def test_communication_without_receiver_policy_is_not_evaluated() -> None:
    d = {"results": {k: v for k, v in COMM["results"].items() if k != "receiver_aware"}}
    p, r = rows_communication(d)
    assert p.evaluated and not r.evaluated


def test_active_row_is_sign_corrected_because_lower_ttd_is_better() -> None:
    row = rows_active(ACTIVE, 1)[0]
    assert row.higher_is_better is False
    assert row.effect == pytest.approx(3.0)  # 6 -> 3 frames is a +3 benefit.
    assert row.relative_effect_pct == pytest.approx(50.0)


def test_learned_row_reads_the_primary_variant() -> None:
    row = rows_learned(RL)[0]
    assert row.effect == pytest.approx(0.05) and "0.03" in row.note


def test_missing_inputs_are_reported_not_dropped(tmp_path: Path) -> None:
    rows = build_table({"cooperation": tmp_path / "nope.json"})
    names = [r.component for r in rows]
    assert names == ["cooperation", "trust", "prioritization", "receiver_awareness",
                     "active_acquisition", "learned_policy", "uncertainty_gating",
                     "temporal_tracking"]
    assert not any(r.evaluated for r in rows)
    assert "NOT EVALUATED" in to_markdown(rows)


def test_build_table_reads_files_and_ranks(tmp_path: Path) -> None:
    (tmp_path / "coop.json").write_text(json.dumps(COOP))
    (tmp_path / "trust.json").write_text(json.dumps(TRUST))
    (tmp_path / "comm.json").write_text(json.dumps(COMM))
    rows = build_table({"cooperation": tmp_path / "coop.json", "trust": tmp_path / "trust.json",
                        "communication": tmp_path / "comm.json"}, budget="0.5")
    ranked = rank(rows)
    assert [r.component for r in ranked][0] == "cooperation"  # +60% beats the rest.
    assert {"cooperation", "trust", "prioritization", "receiver_awareness"} == {
        r.component for r in ranked}


def test_zero_baseline_has_no_relative_effect() -> None:
    row = AblationRow("x", "m", 0.5, 0.0, True)
    assert row.effect == 0.5 and row.relative_effect_pct is None
