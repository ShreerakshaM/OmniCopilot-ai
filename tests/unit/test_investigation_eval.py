"""Tests for the investigation evaluation (synthetic scenarios, heuristic stand-in)."""

from __future__ import annotations

import pytest

from omnicopilot.evaluation.investigation_eval import (
    Outcome,
    evaluate,
    heuristic_llm_reply,
    make_scenarios,
    score,
    summarize,
)
from omnicopilot.reasoning.investigation import (
    HazardHypothesis,
    InvestigationAgent,
    InvestigationResult,
    InvestigationTeam,
)
from omnicopilot.reasoning.llm import MockLLM


def test_scenarios_are_deterministic_and_cover_all_kinds_and_benign() -> None:
    a, b = make_scenarios(40, seed=3), make_scenarios(40, seed=3)
    assert [s.truth_kind for s in a] == [s.truth_kind for s in b]
    kinds = {s.truth_kind for s in a}
    assert {"black_ice", "debris", "stalled_vehicle", None} <= kinds
    assert all(len(s.anomalies) >= 3 for s in a)
    assert make_scenarios(5, seed=1)[0].anomalies[0].x != make_scenarios(5, seed=2)[0].anomalies[0].x


def test_hazard_scenarios_cluster_and_benign_scenarios_spread() -> None:
    import math
    for s in make_scenarios(30, seed=0):
        xs = [a.x for a in s.anomalies]
        ys = [a.y for a in s.anomalies]
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if s.truth_kind is None:
            assert s.entities == [] and s.truth_xy is None
        else:
            assert spread < 80 and s.truth_xy is not None


def test_scenario_validation() -> None:
    with pytest.raises(ValueError, match="need n"):
        make_scenarios(0)


def test_world_query_filters_by_radius() -> None:
    s = next(s for s in make_scenarios(10, seed=0) if s.truth_kind == "debris")
    cx, cy = s.truth_xy
    assert len(s.world_query(cx, cy, 30.0)) == 1
    assert s.world_query(cx + 500, cy, 30.0) == []


def _res(kind, x=0.0, y=0.0, conf=0.8, inconclusive=False) -> InvestigationResult:
    return InvestigationResult("h", conf, [], [], "", hazard=HazardHypothesis(kind, x, y) if kind else None,
                               inconclusive=inconclusive, n_llm_calls=2)


def test_score_correct_wrong_and_false_alarm() -> None:
    haz = next(s for s in make_scenarios(10, seed=0) if s.truth_kind == "black_ice")
    ok = score(_res("black_ice", haz.truth_xy[0] + 3, haz.truth_xy[1] + 4), haz)
    assert ok.correct and ok.loc_error_m == pytest.approx(5.0) and not ok.false_alarm
    assert not score(_res("debris", *haz.truth_xy), haz).correct
    assert not score(_res(None), haz).correct  # Missed the hazard.
    benign = next(s for s in make_scenarios(20, seed=0, benign_fraction=0.9) if s.truth_kind is None)
    assert score(_res(None), benign).correct
    fa = score(_res("black_ice", 0, 0, conf=0.9), benign)
    assert fa.false_alarm and not fa.correct
    assert not score(_res("black_ice", 0, 0, conf=0.1), benign).false_alarm  # Too unsure to alarm.
    assert not score(_res("black_ice", inconclusive=True), benign).false_alarm


def test_summarize_metrics() -> None:
    scs = make_scenarios(8, seed=0, benign_fraction=0.5)
    outs = [Outcome(True, 4.0, False, 0.9, 1, False) for _ in scs]
    m = summarize(outs, scs)
    assert m["accuracy"] == 1.0 and m["brier"] == pytest.approx(0.01)
    assert m["mean_llm_calls"] == 1.0 and m["false_alarm_rate"] == 0.0
    assert summarize([], []) == {}


def test_heuristic_stand_in_solves_the_synthetic_task_through_the_real_agent() -> None:
    scenarios = make_scenarios(24, seed=5)

    def build(sc):
        return InvestigationAgent(MockLLM(heuristic_llm_reply), world_query=sc.world_query)

    m = summarize(evaluate(build, scenarios), scenarios)
    assert m["accuracy"] == 1.0 and m["false_alarm_rate"] == 0.0
    assert m["mean_loc_error_m"] < 15.0 and m["mean_llm_calls"] == 1.0


def test_team_pipeline_runs_end_to_end_with_the_stand_in() -> None:
    scenarios = make_scenarios(12, seed=2)

    def build(sc):
        return InvestigationTeam(MockLLM(heuristic_llm_reply), world_query=sc.world_query)

    m = summarize(evaluate(build, scenarios), scenarios)
    assert m["mean_llm_calls"] == 4.0 and m["inconclusive_rate"] == 0.0
