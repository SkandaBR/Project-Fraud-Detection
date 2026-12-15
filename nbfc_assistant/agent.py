"""System 2 Investigation Agent orchestrating Skills + Dual MCP + Critic + Approval Queue."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from nbfc_assistant import config
from nbfc_assistant.approval_queue import propose_action
from nbfc_assistant.critic import verify_case_note
from nbfc_assistant.llm_backend import LLMBackend, get_backend
from nbfc_assistant.mcp_client import DualMCPClient, run_sync
from nbfc_assistant.schemas import CaseNoteDraft, CriticResult, InvestigationOutcome, ToolStep
from nbfc_assistant.skills_loader import REQUIRED_SKILLS, format_skills_for_prompt
from nbfc_assistant.triage import RuleTriage, Triage


async def _run_system2_mcp(
    transaction_id: str,
    triage_dict: Dict[str, Any],
    backend: LLMBackend,
    max_steps: int,
    skills_text: str,
) -> tuple[CaseNoteDraft, CriticResult, List[ToolStep], int]:
    hard_budget = min(int(max_steps), config.MAX_AGENT_STEPS)
    tool_trace: List[ToolStep] = []
    history: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Investigate transaction_id={transaction_id}. "
                f"System 1 triage output: {json.dumps(triage_dict, default=str)}. "
                "Use the MCP tools to gather evidence and draft a cited CaseNoteDraft."
            ),
        }
    ]

    async with DualMCPClient() as mcp:
        tool_schemas = mcp.tool_schemas
        server_by_tool = {t["name"]: t["server"] for t in tool_schemas}
        draft: Optional[CaseNoteDraft] = None
        steps_used = 0

        while steps_used < hard_budget:
            turn = backend.step(skills_text, history, tool_schemas, force_final=False)
            if turn.tool_calls:
                for tc in turn.tool_calls:
                    if steps_used >= hard_budget:
                        break
                    steps_used += 1
                    obs = await mcp.call_tool(tc.name, tc.args)
                    tool_trace.append(
                        ToolStep(
                            step=steps_used,
                            server=server_by_tool.get(tc.name, "unknown"),
                            tool=tc.name,
                            args=tc.args,
                            output=obs,
                        )
                    )
                    history.append({
                        "role": "tool",
                        "tool": tc.name,
                        "content": json.dumps(obs, default=str),
                    })
                continue
            if turn.draft is not None:
                draft = turn.draft
                break

        if draft is None:
            draft = backend.step(skills_text, history, tool_schemas, force_final=True).draft

        assert draft is not None
        critic_res = verify_case_note(draft, tool_trace)

        # Force exactly 1 revision on Critic failure
        if not critic_res.passed:
            history.append({
                "role": "user",
                "content": (
                    "Critic rejected your draft for these exact violations:\n- "
                    + "\n- ".join(critic_res.violations)
                    + "\nFix all violations using ONLY the tool outputs above and return a corrected CaseNoteDraft."
                ),
            })
            revised = backend.step(skills_text, history, tool_schemas, force_final=True).draft
            if revised is not None:
                draft = revised
            critic_res = verify_case_note(draft, tool_trace)
            critic_res = CriticResult(
                passed=critic_res.passed,
                violations=critic_res.violations,
                revision_forced=True,
            )
            if not critic_res.passed and draft.risk_level == "HIGH" and draft.recommended_action == "approve":
                draft = draft.model_copy(update={"recommended_action": "escalate_rbi_review"})

        return draft, critic_res, tool_trace, steps_used


def investigate_transaction(
    transaction_id: str,
    triage: Optional[Triage] = None,
    backend: Optional[LLMBackend] = None,
    max_steps: int = 14,
    db_path: Optional[Path] = None,
    queue_db: Optional[Path] = None,
) -> InvestigationOutcome:
    """Run System 1 triage, gate System 2 on route=='investigate', verify via Critic, and queue proposal."""
    triage_impl = triage or RuleTriage()
    triage_res = triage_impl.evaluate(transaction_id, db_path=db_path)
    skills_loaded = ["triage-review"]

    if triage_res.route == "auto_clear":
        return InvestigationOutcome(
            transaction_id=transaction_id,
            triage=triage_res,
            system2_ran=False,
            steps_used=0,
            skills_loaded=skills_loaded,
            status="AUTO_CLEARED",
        )

    if triage_res.route == "human":
        pid = propose_action(
            transaction_id=transaction_id,
            customer_id=triage_res.signals.get("customer_id", "UNKNOWN"),
            triage_provider=triage_res.provider,
            route=triage_res.route,
            risk_level=triage_res.signals.get("risk_level", "HIGH"),
            risk_score=triage_res.fraud_risk,
            proposed_action="escalate_rbi_review",
            db_path=queue_db,
        )
        return InvestigationOutcome(
            transaction_id=transaction_id,
            triage=triage_res,
            system2_ran=False,
            steps_used=0,
            skills_loaded=skills_loaded,
            proposal_id=pid,
            status="PENDING_HUMAN_TRIAGE",
        )

    # route == "investigate": run System 2 agent
    skills_loaded = list(REQUIRED_SKILLS)
    skills_text = format_skills_for_prompt(skills_loaded)
    llm_impl = backend or get_backend()
    draft, critic_res, tool_trace, steps_used = run_sync(
        _run_system2_mcp(
            transaction_id=transaction_id,
            triage_dict=triage_res.model_dump(),
            backend=llm_impl,
            max_steps=max_steps,
            skills_text=skills_text,
        )
    )
    proposed_act = draft.recommended_action if critic_res.passed else "escalate_rbi_review"
    pid = propose_action(
        transaction_id=transaction_id,
        customer_id=triage_res.signals.get("customer_id", "UNKNOWN"),
        triage_provider=triage_res.provider,
        route=triage_res.route,
        risk_level=draft.risk_level,
        risk_score=draft.risk_score,
        proposed_action=proposed_act,
        case_note=draft.model_dump(),
        tool_trace=[s.model_dump() for s in tool_trace],
        critic=critic_res.model_dump(),
        db_path=queue_db,
    )
    return InvestigationOutcome(
        transaction_id=transaction_id,
        triage=triage_res,
        system2_ran=True,
        steps_used=steps_used,
        skills_loaded=skills_loaded,
        tool_trace=tool_trace,
        case_note=draft,
        critic=critic_res,
        proposal_id=pid,
        status="PENDING_APPROVAL",
    )
