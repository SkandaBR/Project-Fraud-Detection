"""Investigator Copilot — LangGraph StateGraph (architecture.md Patterns 2, 5, 6, 8, 10).

    START → input_guard → planner → generator ⇄ tools (ToolNode)
                                       ↓
                                   report → verifier ──fail & loops<MAX──→ generator
                                               ↓ pass / give-up
                                          output_guard → END

* Checkpointed after every node under thread_id = case_id (SqliteSaver locally;
  swap for a Cosmos DB checkpointer in Azure). `resume(case_id)` continues a crashed run.
* LLM mode (LLM_PROVIDER=foundry|gemini) or deterministic template mode (no LLM) —
  both run through the same graph, tools, verifier and guardrails.
"""
from __future__ import annotations

import sqlite3
import uuid
from functools import lru_cache
from typing import Annotated, List, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from contracts.schemas import InvestigateRequest, InvestigateResponse, InvestigationReport, SARDraft, ScoreResponse
from src.common import clients, config
from src.copilot import guardrails, jev, llm, template
from src.copilot.case_store import case_id_for, get_case_store
from src.copilot.tools import CASE_CONTEXT, TOOLS
from src.copilot.tracing import run_config
from src.copilot.verifier import collect_evidence, verify

SYSTEM_PROMPT = (config.ROOT / "src" / "copilot" / "prompts" / "system.md").read_text(encoding="utf-8")
CASE_START = "case_start"
CORE_TOOLS = ("get_transaction", "get_velocity_features", "get_risk_score", "get_unstructured_intel")


class RateLimitExceeded(RuntimeError):
    pass


class InvestigationPlan(BaseModel):
    steps: List[str] = Field(max_length=6, description="Ordered evidence-gathering steps.")
    sop_queries: List[str] = Field(min_length=1, max_length=3, description="Plain-words SOP search queries.")


class CopilotOutput(BaseModel):
    report: InvestigationReport
    sar_draft: Optional[SARDraft] = Field(default=None, description="Only when recommending CONFIRM_BLOCK or ESCALATE.")


_RESET = "__reset__"


def _events_reducer(old: List[str], new: List[str]) -> List[str]:
    """Append events; a leading _RESET marker starts a fresh log for a new run on the same thread."""
    if new and new[0] == _RESET:
        return list(new[1:])
    return list(old or []) + list(new or [])


class CaseState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    case_txn_id: str
    analyst_question: Optional[str]
    plan: Optional[dict]
    report: Optional[dict]
    sar: Optional[dict]
    jev_assessment: Optional[dict]
    jev_l1: Optional[dict]
    jev_nexus: Optional[dict]
    verifier_notes: List[str]
    verifier_passed: bool
    loop_count: int
    mode: str
    guardrail_events: Annotated[List[str], _events_reducer]


# ------------------------------------------------------------------ helpers -- #
def _since_case_start(messages: List[BaseMessage]) -> List[BaseMessage]:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and messages[i].name == CASE_START:
            return messages[i:]
    return messages


def _tool_calls_used(messages: List[BaseMessage]) -> int:
    return sum(isinstance(m, ToolMessage) for m in _since_case_start(messages))


def _answered_only(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Drop AI tool-call messages whose calls were never executed (budget cut-off)."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls and not all(tc["id"] in answered for tc in m.tool_calls):
            if m.content:
                out.append(AIMessage(content=m.content))
            continue
        out.append(m)
    return out


def _short_error(exc: Exception) -> str:
    """Exception type + first line of the message, API keys masked, for the analyst-visible event log."""
    msg = str(exc).splitlines()[0] if str(exc) else ""
    for secret in (config.GEMINI_API_KEY, config.FOUNDRY_API_KEY, config.TYPESAFE_API_KEY, config.OPENROUTER_API_KEY):
        if secret:
            msg = msg.replace(secret, "[KEY]")
    return f"{type(exc).__name__}: {msg[:300]}"


def _call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}


# -------------------------------------------------------------------- nodes -- #
def input_guard(state: CaseState) -> dict:
    events, question = [], state.get("analyst_question")
    blocked, event, l1_detail = guardrails.check_l1_detailed(question)
    if blocked:
        if event:
            events.append(event)
        question = None
    text = f"Investigate transaction {state['case_txn_id']}."
    if question:
        text += f"\nAnalyst question (answer it within the report summary): {question}"
    return {
        "messages": [HumanMessage(content=text, name=CASE_START)],
        "analyst_question": question,
        "guardrail_events": [_RESET, *events],
        "loop_count": 0,
        "report": None,
        "sar": None,
        "jev_assessment": None,
        "jev_l1": l1_detail,
        "jev_nexus": None,
        "verifier_notes": [],
        "mode": "llm" if llm.llm_available() else "template",
    }


def planner(state: CaseState) -> dict:
    tid = state["case_txn_id"]
    default = InvestigationPlan(
        steps=[f"get_transaction {tid}", f"get_velocity_features {tid}", f"get_risk_score {tid}", "search_sops for the risk factors found"],
        sop_queries=["analyst actions for this alert type"],
    )
    plan = default
    runner = llm.structured(InvestigationPlan, tier="junior") if state.get("mode") == "llm" else None
    if runner is not None:
        try:
            plan = runner.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"], HumanMessage("Write a short evidence-gathering plan.")])
        except Exception:  # noqa: BLE001 - P4: planner failure is not fatal
            plan = default
    return {"plan": plan.model_dump()}


def _system(state: CaseState) -> SystemMessage:
    plan = state.get("plan")
    if not plan:
        return SystemMessage(SYSTEM_PROMPT)
    return SystemMessage(SYSTEM_PROMPT + "\n\nInvestigation plan: " + " -> ".join(plan["steps"])
                         + "\nSuggested SOP queries: " + "; ".join(plan["sop_queries"]))


def _llm_turns(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Conversation for the LLM. Some models (Gemini 4) reject a request whose last turn is the
    assistant's ("prefilling"), so it must end with a user message or a tool result."""
    msgs = _answered_only(messages)
    if msgs and isinstance(msgs[-1], AIMessage):
        msgs = msgs + [HumanMessage("Continue the investigation.")]
    return msgs


def generator(state: CaseState) -> dict:
    msgs = state["messages"]
    extra: dict = {}
    if state.get("mode") == "llm":
        runner = llm.tool_caller(TOOLS)
        try:
            return {"messages": [runner.invoke([_system(state), *_llm_turns(msgs)])]}
        except Exception as exc:  # noqa: BLE001 - P4: continue deterministically in this same step
            extra = {"mode": "template", "guardrail_events": [f"P4: LLM tool-calling failed ({_short_error(exc)}); switched to template mode."]}
    # Template mode: deterministic tool plan, executed through the same ToolNode + guards.
    ev = collect_evidence(_since_case_start(msgs))
    tid = state["case_txn_id"]
    missing = [t for t in CORE_TOOLS if t not in ev.tools_called]
    if missing:  # after an LLM failure some core tools may already have run
        return {**extra, "messages": [AIMessage(content="", tool_calls=[_call(t, transaction_id=tid) for t in missing])]}
    if "search_sops" not in ev.tools_called:
        rule_ids = [h["rule_id"] for h in (ev.score or {}).get("rule_hits", [])]
        return {**extra, "messages": [AIMessage(content="", tool_calls=[_call("search_sops", query=q, top_k=2) for q in template.plan_queries(rule_ids)])]}
    return {**extra, "messages": [AIMessage(content="Evidence gathered.")]}


def route_after_generator(state: CaseState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        if _tool_calls_used(state["messages"]) + len(last.tool_calls) <= config.MAX_TOOL_CALLS:
            return "tools"
        return "budget_exhausted"
    return "report"


def budget_exhausted(state: CaseState) -> dict:
    return {"guardrail_events": [f"L3: tool budget of {config.MAX_TOOL_CALLS} calls reached; drafting with evidence so far."]}


def report(state: CaseState) -> dict:
    msgs = _since_case_start(state["messages"])
    ev = collect_evidence(msgs)
    jev_ass = jev.classify_case(ev) if (ev.transaction and ev.score) else None
    jev_dict = jev_ass.model_dump() if jev_ass else None
    jev_nex = (
        jev.analyze_unstructured_nexus(ev.unstructured_intel, ev.transaction, ev.score)
        if (ev.unstructured_intel and ev.unstructured_intel.get("available"))
        else None
    )
    jev_nex_dict = jev_nex.model_dump() if jev_nex else None
    jev_events: List[str] = []
    if jev_ass and (ev.score or {}).get("decision") == "BLOCK" and jev_ass.recommended_action == "RELEASE":
        jev_events.append("L4 (Jev): RELEASE is not allowed for a BLOCK decision; overridden to ESCALATE.")

    if state.get("mode") == "llm":
        runner = llm.structured(CopilotOutput, tier="senior")
        prompt = (
            "Now write the InvestigationReport (and a SARDraft only if recommending CONFIRM_BLOCK or ESCALATE). "
            "Use only facts from the tool results above; cite SOP chunk_ids exactly."
        )
        if jev_ass is not None:
            prompt += (
                f"\nSystem One (Jev) classification prior (advisory; obey all hard rules above): "
                f"typology={jev_ass.typology} (conf={jev_ass.typology_confidence:.2f}), "
                f"recommended_action={jev_ass.recommended_action} (conf={jev_ass.action_confidence:.2f}), "
                f"confidence={jev_ass.confidence}, needs_sar_prob={jev_ass.needs_sar_prob:.2f}."
            )
        if jev_nex is not None:
            prompt += (
                f"\nSystem One (Jev) unstructured nexus prior: severity={jev_nex.nexus_severity_score:.1f}/4, "
                f"primary_driver={jev_nex.primary_driver}, story_mismatch_p={jev_nex.payment_story_mismatch_prob:.2f}, "
                f"qr_mismatch_p={jev_nex.qr_payee_mismatch_prob:.2f}, pressure_call_p={jev_nex.call_sms_pressure_prob:.2f}, "
                f"shared_chat_p={jev_nex.shared_chat_complaint_prob:.2f}, spend_shift_p={jev_nex.expenditure_shift_prob:.2f}."
            )
        try:
            out: CopilotOutput = runner.invoke([_system(state), *_answered_only(msgs), HumanMessage(prompt)])
            return {
                "report": out.report.model_dump(),
                "sar": out.sar_draft.model_dump() if out.sar_draft else None,
                "jev_assessment": jev_dict,
                "jev_nexus": jev_nex_dict,
            }
        except Exception as exc:  # noqa: BLE001 - P4 fallback: deterministic, grounded report
            event = f"P4: LLM report failed ({_short_error(exc)}); switched to template report."
            if any(t not in ev.tools_called for t in CORE_TOOLS) or "search_sops" not in ev.tools_called:
                return {"report": None, "sar": None, "mode": "template", "guardrail_events": [event]}  # gather evidence first
            rep, sar = template.build_report(ev, jev_assessment=jev_ass, jev_nexus=jev_nex)
            return {
                "report": rep.model_dump(),
                "sar": sar.model_dump() if sar else None,
                "jev_assessment": jev_dict,
                "jev_nexus": jev_nex_dict,
                "mode": "template",
                "guardrail_events": [event, *jev_events],
            }
    rep, sar = template.build_report(ev, jev_assessment=jev_ass, jev_nexus=jev_nex)
    out_state: dict = {
        "report": rep.model_dump(),
        "sar": sar.model_dump() if sar else None,
        "jev_assessment": jev_dict,
        "jev_nexus": jev_nex_dict,
    }
    if jev_events:
        out_state["guardrail_events"] = jev_events
    return out_state


def verifier(state: CaseState) -> dict:
    ev = collect_evidence(_since_case_start(state["messages"]))
    rep = InvestigationReport.model_validate(state["report"])
    sar = SARDraft.model_validate(state["sar"]) if state.get("sar") else None
    problems = verify(rep, sar, ev)
    if not problems:
        return {"verifier_passed": True, "verifier_notes": []}
    loops = state.get("loop_count", 0)
    if state.get("mode") == "llm" and loops < config.MAX_VERIFIER_LOOPS:
        feedback = "Verifier rejected the draft. Fix these problems (gather evidence if needed), then stop:\n- " + "\n- ".join(problems)
        return {"verifier_passed": False, "verifier_notes": problems, "loop_count": loops + 1, "messages": [HumanMessage(feedback)]}
    # Give up: fall back to the grounded template report and escalate to a human.
    t_rep, t_sar = template.build_report(ev)
    t_rep = t_rep.model_copy(update={"recommended_action": "ESCALATE" if t_rep.recommended_action != "CONFIRM_BLOCK" else "CONFIRM_BLOCK", "confidence": "low"})
    return {"verifier_passed": False, "verifier_notes": problems, "report": t_rep.model_dump(), "sar": t_sar.model_dump() if t_sar else None,
            "guardrail_events": ["P5: verifier failed after max loops; grounded template report used and case escalated."]}


def route_after_report(state: CaseState) -> str:
    return "generator" if state.get("report") is None else "verifier"


def route_after_verifier(state: CaseState) -> str:
    return "generator" if isinstance(state["messages"][-1], HumanMessage) and not state.get("verifier_passed") else "output_guard"


def output_guard(state: CaseState) -> dict:
    ev = collect_evidence(_since_case_start(state["messages"]))
    score = ScoreResponse.model_validate(ev.score) if ev.score else None
    rep, events = guardrails.enforce_output(InvestigationReport.model_validate(state["report"]), score)
    sar = state.get("sar")
    if sar and rep.recommended_action not in ("CONFIRM_BLOCK", "ESCALATE"):
        sar, events = None, events + ["L4: SAR draft dropped because the recommendation does not warrant one."]
    if sar:
        sar = guardrails.mask_obj(sar)
    return {"report": rep.model_dump(), "sar": sar, "guardrail_events": events}


# -------------------------------------------------------------------- graph -- #
def build_graph(checkpointer=None):
    g = StateGraph(CaseState)
    g.add_node("input_guard", input_guard)
    g.add_node("planner", planner)
    g.add_node("generator", generator)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_node("budget_exhausted", budget_exhausted)
    g.add_node("report", report)
    g.add_node("verifier", verifier)
    g.add_node("output_guard", output_guard)
    g.add_edge(START, "input_guard")
    g.add_edge("input_guard", "planner")
    g.add_edge("planner", "generator")
    g.add_conditional_edges("generator", route_after_generator, ["tools", "budget_exhausted", "report"])
    g.add_edge("tools", "generator")
    g.add_edge("budget_exhausted", "report")
    g.add_conditional_edges("report", route_after_report, ["generator", "verifier"])
    g.add_conditional_edges("verifier", route_after_verifier, ["generator", "output_guard"])
    g.add_edge("output_guard", END)
    return g.compile(checkpointer=checkpointer)


_CHECKPOINT_CONN: Optional[sqlite3.Connection] = None


@lru_cache(maxsize=1)
def get_graph():
    global _CHECKPOINT_CONN
    from langgraph.checkpoint.sqlite import SqliteSaver

    _CHECKPOINT_CONN = sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
    return build_graph(SqliteSaver(_CHECKPOINT_CONN))


def reset_graph_cache() -> None:
    """Close checkpoint SQLite connection and clear cached compiled graph."""
    global _CHECKPOINT_CONN
    get_graph.cache_clear()
    if _CHECKPOINT_CONN is not None:
        _CHECKPOINT_CONN.close()
        _CHECKPOINT_CONN = None


# --------------------------------------------------------------- public API -- #
def _ensure_case(transaction_id: str) -> tuple[str, Optional[str]]:
    store = get_case_store()
    cid = case_id_for(transaction_id)
    case = store.get_case(cid)
    if case is None:
        txn = clients.fetch_transaction(transaction_id)
        if txn is None:
            raise LookupError(f"Unknown transaction {transaction_id}")
        score = clients.fetch_score(txn)
        store.open_case(score, txn.timestamp, txn.amount_inr)
        return cid, score.model_version
    return cid, ScoreResponse.model_validate_json(case["score_json"]).model_version


def _response(cid: str, state: dict) -> InvestigateResponse:
    return InvestigateResponse(
        case_id=cid,
        report=InvestigationReport.model_validate(state["report"]),
        sar_draft=SARDraft.model_validate(state["sar"]) if state.get("sar") else None,
        mode=state.get("mode", "template"),
        verifier_passed=bool(state.get("verifier_passed")),
        verifier_notes=state.get("verifier_notes", []),
        tool_calls_used=_tool_calls_used(state["messages"]),
        guardrail_events=state.get("guardrail_events", []),
        jev_assessment=state.get("jev_assessment"),
        jev_l1=state.get("jev_l1"),
        jev_nexus=state.get("jev_nexus"),
    )


def investigate(req: InvestigateRequest) -> InvestigateResponse:
    if not guardrails.rate_limiter.allow(req.analyst_id):
        raise RateLimitExceeded(f"L3: analyst {req.analyst_id} exceeded {config.MAX_INVESTIGATIONS_PER_MIN} investigations/minute.")
    cid, model_version = _ensure_case(req.transaction_id)
    token = CASE_CONTEXT.set(req.transaction_id)
    try:
        state = get_graph().invoke(
            {"case_txn_id": req.transaction_id, "analyst_question": req.analyst_question, "guardrail_events": []},
            run_config(cid, req.analyst_id, model_version),
        )
    finally:
        CASE_CONTEXT.reset(token)
    resp = _response(cid, state)
    get_case_store().save_report(resp)
    return resp


def resume(case_id: str, analyst_id: str = "system") -> Optional[InvestigateResponse]:
    """Crash recovery (P10): continue an unfinished run from its last checkpoint."""
    graph = get_graph()
    cfg = run_config(case_id, analyst_id, None)
    snap = graph.get_state(cfg)
    if not snap.next:
        return None
    token = CASE_CONTEXT.set(snap.values["case_txn_id"])
    try:
        state = graph.invoke(None, cfg)
    finally:
        CASE_CONTEXT.reset(token)
    resp = _response(case_id, state)
    get_case_store().save_report(resp)
    return resp
