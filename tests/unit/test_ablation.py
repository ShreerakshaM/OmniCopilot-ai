"""Tests for the ablation framework (no experiments run; evaluators are fakes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnicopilot.evaluation.ablation import deep_merge, load_config, run_ablation_suite


def _write(p: Path, text: str) -> Path:
    p.write_text(text)
    return p


def test_deep_merge_overrides_nested_without_mutating_inputs() -> None:
    base = {"trust": {"enabled": True, "alpha": 0.1}, "seed": 1}
    over = {"trust": {"enabled": False}}
    merged = deep_merge(base, over)
    assert merged == {"trust": {"enabled": False, "alpha": 0.1}, "seed": 1}
    assert base["trust"]["enabled"] is True
    assert over == {"trust": {"enabled": False}}


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    p = _write(tmp_path / "bad.yaml", "- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(p)


def test_load_config_empty_file_is_empty_mapping(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path / "e.yaml", "")) == {}


def _fake_evaluator(config: dict, seed: int) -> dict[str, float]:
    # Trust is the most valuable component, prioritization a little.
    m = 0.50 + 0.001 * seed
    if not config["trust"]["enabled"]:
        m -= 0.10
    if not config["communication"]["prioritize"]:
        m -= 0.02
    return {"mAP": m, "bandwidth": 1.0}


def _setup(tmp_path: Path) -> tuple[Path, list[Path]]:
    base = _write(tmp_path / "base.yaml",
                  "name: base\ntrust:\n  enabled: true\ncommunication:\n  prioritize: true\n")
    a = _write(tmp_path / "no_trust.yaml",
               "name: ablation_no_trust\ndescription: x\ntrust:\n  enabled: false\n")
    b = _write(tmp_path / "no_prioritization.yaml",
               "name: ablation_no_prioritization\ncommunication:\n  prioritize: false\n")
    return base, [b, a]


def test_suite_ranks_components_by_performance_lost(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)
    suite = run_ablation_suite(base, abls, tmp_path / "out", _fake_evaluator)
    assert suite.most_important_component == "no_trust"
    names = [n for n, _ in suite.importance_ranking]
    assert names == ["no_trust", "no_prioritization"]
    loss = dict(suite.importance_ranking)
    assert loss["no_trust"] == pytest.approx(0.10)
    assert loss["no_prioritization"] == pytest.approx(0.02)


def test_suite_reports_paired_stats_and_component_name(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)
    suite = run_ablation_suite(base, abls, tmp_path / "out", _fake_evaluator)
    trust = next(a for a in suite.ablations if a.ablation_name == "no_trust")
    assert trust.component_removed == "trust"
    assert trust.delta_vs_full == pytest.approx(-0.10)
    assert trust.delta_ci95[1] < 0.0
    assert trust.seeds == [0, 1, 2, 3, 4]


def test_suite_writes_json(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)
    run_ablation_suite(base, abls, tmp_path / "out", _fake_evaluator, seeds=(0, 1, 2))
    data = json.loads((tmp_path / "out" / "ablation_results.json").read_text())
    assert data["most_important_component"] == "no_trust"
    assert len(data["ablations"]) == 2
    assert data["full_system"]["seeds"] == [0, 1, 2]


def test_evaluator_receives_independent_config_copies(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)

    def mutating(config: dict, seed: int) -> dict[str, float]:
        config["trust"]["enabled"] = False  # Must not leak into later runs.
        return {"mAP": 0.5}

    run_ablation_suite(base, abls, tmp_path / "out", mutating, seeds=(0, 1))
    seen: list[bool] = []

    def spy(config: dict, seed: int) -> dict[str, float]:
        seen.append(config["trust"]["enabled"])
        return {"mAP": 0.5}

    run_ablation_suite(base, abls[:1], tmp_path / "out2", spy, seeds=(0,))
    assert seen[0] is True  # The full-system run still sees the base value.


def test_missing_primary_metric_is_an_error(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)
    with pytest.raises(KeyError, match="mAP"):
        run_ablation_suite(base, abls, tmp_path / "out", lambda c, s: {"recall": 1.0})


def test_requires_a_seed(tmp_path: Path) -> None:
    base, abls = _setup(tmp_path)
    with pytest.raises(ValueError, match="seed"):
        run_ablation_suite(base, abls, tmp_path / "out", _fake_evaluator, seeds=())
