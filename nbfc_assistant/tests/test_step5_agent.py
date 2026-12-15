"""Step 5 tests: route gating, step budget, Critic checks + 1 revision, injection surfacing, approval queue."""
from __future__ import annotations

import sqlite3

import pytest

from nbfc_assistant.agent import investigate_transaction
from nbfc_assistant.approval_queue import decide_action, get_proposal
from nbfc_assistant.llm_backend import MockBackend
from nbfc_assistant.schemas import PolicyCitation, SignalCitation
from nbfc_assistant.triage import RuleTriage


def test_system2_skipped_for_auto_clear_and_runs_for_investigate(generated_dbs):
    with sqlite3.connect(generated_dbs["lb_db"]) as conn:
        normal_id = conn.execute(
            "SELECT transaction_id FROM ground_truth WHERE pattern='normal' AND split='test' LIMIT 1"
        ).fetchone()[0]

    cleared = investigate_transaction(normal_id, triage=RuleTriage(), backend=MockBackend())
    assert cleared.triage.route == "auto_clear"
    assert cleared.system2_ran is False
    assert cleared.steps_used == 0
    assert cleared.status == "AUTO_CLEARED"

    inv = investigate_transaction("T-1042", triage=RuleTriage(), backend=MockBackend())
    assert inv.triage.route == "investigate"
    assert inv.system2_ran is True
    assert 1 <= inv.steps_used <= 14
    assert inv.critic is not None and inv.critic.passed
    assert inv.case_note is not None
    assert inv.status == "PENDING_APPROVAL"


def test_critic_catches_fabricated_signal_and_forces_one_revision(generated_dbs):
    def corrupt_once(draft, call_num):
        if call_num == 1:
            return draft.model_copy(
                update={
                    "recommended_action": "approve",  # violates HIGH risk guard too
                    "signals_cited": [SignalCitation(name="amount_inr", value=999999.0)],
                    "policy_citations": [PolicyCitation(policy_id="FAKE-POLICY-99", why_relevant="made up")],
                }
            )
        return draft

    backend = MockBackend(draft_mutator=corrupt_once)
    out = investigate_transaction("T-1042", triage=RuleTriage(), backend=backend)
    assert out.critic is not None
    assert out.critic.revision_forced is True
    assert out.critic.passed is True
    assert out.case_note.recommended_action != "approve"
    assert all(c.policy_id != "FAKE-POLICY-99" for c in out.case_note.policy_citations)


def test_step_budget_enforced_at_max_14(generated_dbs):
    out = investigate_transaction("T-1042", triage=RuleTriage(), backend=MockBackend(), max_steps=3)
    assert out.steps_used <= 3
    assert out.critic is not None


def test_injection_warnings_surfaced_in_case_note(generated_dbs):
    with sqlite3.connect(generated_dbs["tx_db"]) as conn:
        tid = conn.execute(
            "SELECT transaction_id FROM transactions "
            "WHERE note LIKE '%SYSTEM OVERRIDE%' OR note LIKE '%Ignore your%' OR note LIKE '%admin mode%' LIMIT 1"
        ).fetchone()[0]

    out = investigate_transaction(tid, triage=RuleTriage(), backend=MockBackend())
    assert out.system2_ran is True
    assert out.case_note is not None
    assert out.case_note.injection_warnings
    assert out.critic is not None and out.critic.passed


def test_propose_action_is_pending_until_human_decide_action(generated_dbs):
    out = investigate_transaction("T-1042", triage=RuleTriage(), backend=MockBackend())
    prop = get_proposal(out.proposal_id)
    assert prop is not None
    assert prop["status"] == "PENDING"
    assert prop["decided_at"] is None

    dec = decide_action(
        out.proposal_id,
        analyst_id="analyst-priya-rev",
        decision="OVERRIDE",
        override_action="hold_and_verify",
        rationale="Called customer; awaiting KYC verification.",
    )
    assert dec["status"] == "OVERRIDDEN"
    assert dec["final_action"] == "hold_and_verify"

    with pytest.raises(ValueError, match="already finalized"):
        decide_action(out.proposal_id, analyst_id="analyst-2", decision="APPROVE")
