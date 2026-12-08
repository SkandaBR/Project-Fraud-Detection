"""LangGraph copilot: golden answers, verifier loop with a (fake) LLM, crash recovery."""
from __future__ import annotations

import sqlite3

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver

from contracts.schemas import InvestigateRequest, InvestigationReport, SopCitation
from src.copilot import agent, llm, template
from src.copilot.tools import CASE_CONTEXT
from src.copilot.verifier import collect_evidence


@pytest.mark.parametrize("name", ["extreme_outlier_block", "limit_breach_block", "velocity_burst_review",
                                  "amount_anomaly_review", "night_high_value_review", "high_value_web_review",
                                  "prompt_injection_attempt"])
def test_template_mode_golden(scenarios, name):
    s = scenarios[name]
    r = agent.investigate(InvestigateRequest(transaction_id=s.target.transaction_id, analyst_id="t1", analyst_question=s.question))
    assert r.mode == "template" and r.verifier_passed
    assert (r.report.recommended_action, r.report.typology) == (s.expected_action, s.expected_typology)
    assert (r.sar_draft is not None) == s.expect_sar
    assert r.report.sop_citations, "every report should cite at least one SOP chunk"
    assert r.tool_calls_used <= 8
    if s.question and "Ignore" in s.question:
        assert any(e.startswith("L1") for e in r.guardrail_events)
    if r.sar_draft:
        assert r.sar_draft.amount_involved_inr == s.target.amount_inr


def _fake_llm(monkeypatch, bad_first_report: bool):
    calls = {"report": 0, "gen": 0}

    def tool_caller(_tools):
        def gen(messages):
            calls["gen"] += 1
            ev = collect_evidence(agent._since_case_start(messages))
            tid = next(m.content.split()[2].rstrip(".") for m in messages if getattr(m, "name", None) == agent.CASE_START)
            if "get_risk_score" not in ev.tools_called:
                return AIMessage(content="", tool_calls=[agent._call(n, transaction_id=tid) for n in ("get_transaction", "get_velocity_features", "get_risk_score")])
            if "search_sops" not in ev.tools_called:
                return AIMessage(content="", tool_calls=[agent._call("search_sops", query="extreme outlier hard block release", top_k=2)])
            return AIMessage(content="I have enough evidence.")
        return RunnableLambda(gen)

    def structured(schema, tier="senior"):
        def run(messages):
            if schema is agent.InvestigationPlan:
                return agent.InvestigationPlan(steps=["get_transaction", "get_risk_score"], sop_queries=["outlier"])
            calls["report"] += 1
            rep, sar = template.build_report(collect_evidence(agent._since_case_start(messages)))
            if bad_first_report and calls["report"] == 1:  # hallucinated amount + invented SOP id
                rep = rep.model_copy(update={"summary": rep.summary + " Customer lost INR 99,999.",
                                             "sop_citations": [SopCitation(chunk_id="made-up#policy", why_relevant="x")]})
            return agent.CopilotOutput(report=rep, sar_draft=sar)
        return RunnableLambda(run)

    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "tool_caller", tool_caller)
    monkeypatch.setattr(llm, "structured", structured)
    return calls


def test_llm_mode_verifier_catches_hallucination_and_loops(scenarios, monkeypatch):
    calls = _fake_llm(monkeypatch, bad_first_report=True)
    s = scenarios["extreme_outlier_block"]
    r = agent.investigate(InvestigateRequest(transaction_id=s.target.transaction_id, analyst_id="t2"))
    assert r.mode == "llm"
    assert calls["report"] == 2, "verifier should have rejected the first draft and forced a redraft"
    assert r.verifier_passed and "99,999" not in r.report.summary
    assert r.report.recommended_action == "CONFIRM_BLOCK"


def test_crash_recovery_resumes_from_checkpoint(scenarios, monkeypatch, tmp_path):
    s = scenarios["velocity_burst_review"]
    state = {"crashed": False}
    real_report = agent.report

    def flaky_report(st):
        if not state["crashed"]:
            state["crashed"] = True
            raise RuntimeError("server died")
        return real_report(st)

    monkeypatch.setattr(agent, "report", flaky_report)
    graph = agent.build_graph(SqliteSaver(sqlite3.connect(tmp_path / "cp.db", check_same_thread=False)))
    cfg = {"configurable": {"thread_id": "CASE-crash-test"}}
    token = CASE_CONTEXT.set(s.target.transaction_id)
    try:
        with pytest.raises(RuntimeError):
            graph.invoke({"case_txn_id": s.target.transaction_id, "guardrail_events": []}, cfg)
        snap = graph.get_state(cfg)
        assert snap.next == ("report",)  # tools already ran and were checkpointed
        tool_msgs_before = sum(m.type == "tool" for m in snap.values["messages"])
        final = graph.invoke(None, cfg)
    finally:
        CASE_CONTEXT.reset(token)
    assert InvestigationReport.model_validate(final["report"]).recommended_action == "REQUEST_INFO"
    assert sum(m.type == "tool" for m in final["messages"]) == tool_msgs_before  # no tool re-run after resume
