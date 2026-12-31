"""Tests for the investigation agent, trigger and team (scripted mock LLM)."""

from __future__ import annotations

import json

import pytest

from omnicopilot.reasoning.investigation import (
    Anomaly,
    AnomalyTrigger,
    InvestigationAgent,
    InvestigationTeam,
    describe_anomalies,
    parse_result,
)
from omnicopilot.reasoning.llm import LLMError, MockLLM
from omnicopilot.reasoning.rag.store import KnowledgeStore


def _final(**over) -> str:
    res = {"hypothesis": "black ice at the bridge", "confidence": 0.8,
           "evidence": ["3 agents slipped"], "recommended_actions": ["slow down"],
           "explanation": "consistent slips", "hazard": {"kind": "black_ice", "x": 10.0,
                                                        "y": 5.0, "radius_m": 20},
           "acquisition_targets": [{"x": 12.0, "y": 5.0, "agent_id": "b", "reason": "confirm"}]}
    res.update(over)
    return json.dumps({"action": "final", "result": res})


def _tool(name: str, **args) -> str:
    return json.dumps({"action": "tool", "tool": name, "args": args})


def _store() -> KnowledgeStore:
    s = KnowledgeStore()
    s.add_text("Black ice forms on bridges first; vehicles slip and decelerate abruptly.",
               "hazards.md")
    return s


def _agent(replies, **kw):
    return InvestigationAgent(MockLLM(replies), store=_store(),
                              world_query=lambda x, y, r: [{"id": "e1", "x": x, "y": y}], **kw)


# ── agent ───────────────────────────────────────────────────────────────────
def test_tool_then_final_produces_a_grounded_result() -> None:
    a = _agent([_tool("search_knowledge", query="bridge slip"), _final()])
    r = a.investigate("3 slips", {})
    assert r.hypothesis == "black ice at the bridge" and not r.inconclusive
    assert r.confidence == 0.8 and r.n_llm_calls == 2
    assert r.sources_consulted == ["hazards.md"]
    assert r.hazard.kind == "black_ice" and r.hazard.radius_m == 20
    assert r.acquisition_targets[0].agent_id == "b"
    assert r.trace[0]["tool"] == "search_knowledge"


def test_tool_output_reaches_the_next_prompt() -> None:
    llm = MockLLM([_tool("query_world_model", x=1.0, y=2.0, radius_m=10), _final()])
    InvestigationAgent(llm, world_query=lambda x, y, r: [{"id": "ent7"}]).investigate("s", {})
    assert "ent7" in llm.calls[1][-1]["content"]


def test_json_wrapped_in_prose_is_accepted() -> None:
    r = _agent(["Here you go:\n```json\n" + _final() + "\n```"]).investigate("s", {})
    assert not r.inconclusive


def test_format_errors_are_retried_then_give_up() -> None:
    ok = _agent(["nonsense", "still nonsense", _final()], max_format_retries=2).investigate("s", {})
    assert not ok.inconclusive and ok.n_llm_calls == 3
    bad = _agent(["x", "y", "z", _final()], max_format_retries=2).investigate("s", {})
    assert bad.inconclusive and bad.confidence == 0.0 and "valid answer" in bad.explanation


def test_llm_failure_becomes_inconclusive_not_an_exception() -> None:
    def boom(msgs):
        raise LLMError("server down")

    r = InvestigationAgent(MockLLM(boom)).investigate("s", {})
    assert r.inconclusive and "server down" in r.explanation


def test_disallowed_tool_is_refused_and_the_model_can_recover() -> None:
    llm = MockLLM([_tool("search_knowledge", query="x"), _final()])
    r = InvestigationAgent(llm, store=_store()).investigate("s", {}, available_tools=["query_world_model"])
    assert "not allowed" in llm.calls[1][-1]["content"]
    assert r.sources_consulted == []  # The refused call did not touch the store.


def test_unknown_tool_and_bad_args_are_reported_back_as_text() -> None:
    llm2 = MockLLM([_tool("rm_rf"), _tool("query_world_model", x="west"), _final()])
    InvestigationAgent(llm2, world_query=lambda *a: []).investigate("s", {})
    assert "not allowed" in llm2.calls[1][-1]["content"]
    assert "finite number" in llm2.calls[2][-1]["content"]


def test_tool_budget_forces_a_final_answer() -> None:
    llm = MockLLM([_tool("search_knowledge", query="a"), _tool("search_knowledge", query="b"), _final()])
    r = InvestigationAgent(llm, store=_store(), max_steps=2).investigate("s", {})
    assert not r.inconclusive
    assert "NOW" in llm.calls[2][-1]["content"]


def test_confidence_is_clamped_and_bad_finals_are_retried() -> None:
    r = _agent([_final(confidence=7.5)]).investigate("s", {})
    assert r.confidence == 1.0
    r2 = _agent([_final(hypothesis=""), _final(confidence="high"), _final()]).investigate("s", {})
    assert not r2.inconclusive and r2.n_llm_calls == 3


def test_request_observation_is_recorded_not_executed() -> None:
    r = _agent([_tool("request_observation", x=3.0, y=4.0, agent_id="c", reason="blind spot"),
                _final(acquisition_targets=[])]).investigate("s", {})
    assert [(t.x, t.y, t.agent_id) for t in r.acquisition_targets] == [(3.0, 4.0, "c")]


def test_investigation_requires_sane_limits() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        InvestigationAgent(MockLLM([]), max_steps=0)


def test_parse_result_drops_malformed_hazard_but_keeps_the_rest() -> None:
    r = parse_result({"hypothesis": "h", "confidence": 0.5,
                      "hazard": {"kind": "ice", "x": "far", "y": 1}})
    assert r is not None and r.hazard is None
    assert parse_result({"hypothesis": "h", "confidence": float("nan")}) is None
    assert parse_result({"confidence": 0.5}) is None


# ── trigger ─────────────────────────────────────────────────────────────────
def _an(agent: str, t: float, x: float = 0.0, y: float = 0.0) -> Anomaly:
    return Anomaly("wheel_slip", agent, x, y, t)


def test_trigger_needs_enough_signals_from_enough_agents() -> None:
    tr = AnomalyTrigger(min_signals=3, min_agents=2)
    assert tr.update([_an("a", 0), _an("a", 0.1), _an("a", 0.2)], 0.3) is None  # one agent only
    tr2 = AnomalyTrigger(min_signals=3, min_agents=2)
    assert tr2.update([_an("a", 0), _an("b", 0.1)], 0.2) is None  # too few
    cluster = tr2.update([_an("c", 0.3)], 0.4)
    assert cluster is not None and {a.agent_id for a in cluster} == {"a", "b", "c"}


def test_trigger_ignores_spread_out_and_stale_signals() -> None:
    tr = AnomalyTrigger(min_signals=3, min_agents=2, radius_m=30, window_s=5)
    assert tr.update([_an("a", 0, 0), _an("b", 0, 100), _an("c", 0, 200)], 1.0) is None
    tr2 = AnomalyTrigger(min_signals=3, min_agents=2, window_s=5)
    tr2.update([_an("a", 0), _an("b", 0)], 1.0)
    assert tr2.update([_an("c", 20)], 20.0) is None  # earlier ones expired


def test_trigger_cooldown_rate_limits_the_llm() -> None:
    tr = AnomalyTrigger(min_signals=2, min_agents=2, cooldown_s=30)
    assert tr.update([_an("a", 0), _an("b", 0.1)], 0.2) is not None
    assert tr.update([_an("a", 1), _an("b", 1.1)], 1.2) is None  # in cooldown
    assert tr.update([_an("a", 40), _an("b", 40.1)], 40.2) is not None


def test_trigger_validates_parameters() -> None:
    with pytest.raises(ValueError, match="need"):
        AnomalyTrigger(min_signals=0)


def test_describe_anomalies_lists_every_signal() -> None:
    text = describe_anomalies([_an("a", 1.0, 3, 4), _an("b", 2.0)])
    assert "2 unusual signals from 2 agents" in text and "agent a" in text and "(3.0, 4.0)" in text


# ── team ────────────────────────────────────────────────────────────────────
def test_team_uses_exactly_four_llm_calls_and_returns_the_same_type() -> None:
    llm = MockLLM(["hyp: black ice", "verified, no contradictions", "high risk", _final()])
    r = InvestigationTeam(llm, store=_store(), world_query=lambda x, y, r: [{"id": "e"}]
                          ).investigate("slips", {"center_x": 10.0, "center_y": 5.0})
    assert r.n_llm_calls == 4 and not r.inconclusive
    assert r.sources_consulted == ["hazards.md"]
    assert "black ice" in llm.calls[1][-1]["content"]  # Verification saw the hypothesis.
    assert "verified" in llm.calls[3][-1]["content"]  # Decision saw verification.


def test_team_with_invalid_decision_is_inconclusive() -> None:
    r = InvestigationTeam(MockLLM(["h", "v", "r", "no json here"])).investigate("s", {})
    assert r.inconclusive and r.n_llm_calls == 4


def test_team_survives_llm_failure() -> None:
    r = InvestigationTeam(MockLLM(["only one reply"])).investigate("s", {})
    assert r.inconclusive and "unavailable" in r.explanation
