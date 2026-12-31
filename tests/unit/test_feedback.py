"""Tests for the LLM feedback loop (fake world model / request manager)."""

from __future__ import annotations

import json
import types
from types import SimpleNamespace

import pytest

from omnicopilot.reasoning.feedback import (
    REPORTING_AGENT,
    FeedbackConfig,
    SpatialPriors,
    explanation_record,
    format_narrative,
    inject_event,
    log_line,
    submit_acquisition_requests,
    to_world_event,
)
from omnicopilot.reasoning.investigation import (
    AcquisitionTarget,
    HazardHypothesis,
    InvestigationResult,
)


def _result(conf: float = 0.9, hazard: bool = True, inconclusive: bool = False) -> InvestigationResult:
    return InvestigationResult(
        hypothesis="black ice", confidence=conf, evidence=["3 slips"],
        recommended_actions=["slow down"], explanation="consistent", sources_consulted=["h.md"],
        hazard=HazardHypothesis("black_ice", 10.0, 5.0, 20.0) if hazard else None,
        inconclusive=inconclusive)


# ── (i) advisory ────────────────────────────────────────────────────────────
def test_narrative_and_record_are_serializable_and_complete() -> None:
    r = _result()
    text = format_narrative(r)
    assert "90% confidence" in text and "black_ice" in text and "h.md" in text
    rec = json.loads(log_line(r))
    assert rec["hypothesis"] == "black ice" and rec["hazard"]["x"] == 10.0
    assert explanation_record(r)["inconclusive"] is False


def test_inconclusive_narrative_says_so() -> None:
    assert "inconclusive" in format_narrative(_result(inconclusive=True))


# ── (ii) world event ────────────────────────────────────────────────────────
def test_event_confidence_is_capped_below_certainty() -> None:
    e = to_world_event(_result(conf=0.99), now_s=12.0)
    assert e.confidence == FeedbackConfig().max_event_confidence < 0.99
    assert e.reporting_agent == REPORTING_AGENT and e.event_type == "HAZARD_DETECTED"
    assert (e.x, e.y, e.radius_m) == (10.0, 5.0, 20.0)


@pytest.mark.parametrize("res", [_result(conf=0.2), _result(hazard=False),
                                 _result(inconclusive=True)])
def test_no_event_for_weak_hazardless_or_inconclusive_results(res) -> None:
    assert to_world_event(res, 1.0) is None


def test_no_event_for_non_finite_location() -> None:
    r = _result()
    r.hazard = HazardHypothesis("x", float("nan"), 0.0)
    assert to_world_event(r, 1.0) is None


class _WM:
    def __init__(self) -> None:
        self.calls: list[tuple[list, float]] = []

    def ingest_observations(self, obs, trust) -> None:
        self.calls.append((obs, trust))


class _Pos:
    x = y = z = 0.0


def _oc() -> types.ModuleType:
    m = types.ModuleType("fake_oc")
    m.Observation = lambda: SimpleNamespace(position=_Pos(), confidence=0.0, agent_id="",
                                            observation_id="", object_class=None, timestamp_s=0.0)
    m.ObjectClass = SimpleNamespace(STATIC_OBSTACLE="STATIC")
    m.Position3D = _Pos
    return m


def test_inject_event_uses_low_trust_and_capped_confidence() -> None:
    wm = _WM()
    event = to_world_event(_result(conf=0.99), 3.0)
    obs = inject_event(_oc(), wm, event)
    (batch, trust), = wm.calls
    assert batch == [obs] and trust == FeedbackConfig().llm_trust < 0.7
    assert obs.agent_id == REPORTING_AGENT and obs.object_class == "STATIC"
    assert (obs.position.x, obs.position.y) == (10.0, 5.0)
    assert obs.confidence == FeedbackConfig().max_event_confidence


class _RM:
    def __init__(self, accept: bool = True) -> None:
        self.calls: list[tuple] = []
        self.accept = accept

    def submit_request(self, agent, entity, loc, now, gain):
        self.calls.append((agent, entity, (loc.x, loc.y), now, gain))
        return f"req_{len(self.calls)}" if self.accept else None


def test_acquisition_targets_go_to_the_named_or_nearest_agent() -> None:
    rm = _RM()
    ids = submit_acquisition_requests(
        _oc(), rm,
        [AcquisitionTarget(10, 5, agent_id="b"), AcquisitionTarget(100, 0, agent_id="ghost"),
         AcquisitionTarget(-50, 0)],
        {"a": (0.0, 0.0), "b": (20.0, 0.0), "c": (120.0, 0.0)}, now_s=4.0)
    assert ids == ["req_1", "req_2", "req_3"]
    assert [c[0] for c in rm.calls] == ["b", "c", "a"]  # named; nearest to (100,0); nearest to (-50,0)
    assert all(c[1] == "" and c[3] == 4.0 for c in rm.calls)  # Location queries.


def test_acquisition_respects_limits_and_rejections() -> None:
    t = [AcquisitionTarget(i, 0) for i in range(10)]
    assert len(submit_acquisition_requests(_oc(), _RM(), t, {"a": (0, 0)}, 0.0)) == 3
    assert submit_acquisition_requests(_oc(), _RM(accept=False), t, {"a": (0, 0)}, 0.0) == []
    assert submit_acquisition_requests(_oc(), _RM(), t, {}, 0.0) == []


# ── (iii) spatial priors ────────────────────────────────────────────────────
def test_priors_lower_the_threshold_where_hazards_were_concluded() -> None:
    p = SpatialPriors(cell_m=50, half_life_s=100, min_factor=0.5)
    base = 0.8
    assert p.alert_threshold(10, 5, 0.0, base) == base
    p.record(to_world_event(_result(conf=0.9), 0.0))
    near = p.alert_threshold(12, 6, 0.0, base)
    assert 0.5 * base <= near < base
    assert p.alert_threshold(500, 500, 0.0, base) == base  # Elsewhere unchanged.


def test_priors_strengthen_with_repeats_and_decay_with_time() -> None:
    p = SpatialPriors(cell_m=50, half_life_s=100)
    e = to_world_event(_result(conf=0.9), 0.0)
    p.record(e)
    once = p.strength(10, 5, 0.0)
    p.record(e)
    assert p.strength(10, 5, 0.0) > once
    assert p.strength(10, 5, 1000.0) < 0.005  # Ten half-lives later (1.4 * 2**-10 ~ 0.0014).


def test_priors_validate_parameters() -> None:
    with pytest.raises(ValueError, match="need"):
        SpatialPriors(cell_m=0)
