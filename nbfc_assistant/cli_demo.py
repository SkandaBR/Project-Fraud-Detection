"""CLI demo: investigates showcase case T-1042 (Priya Nair) and prints trace + cited case note."""
from __future__ import annotations

import argparse
import json

from nbfc_assistant import config
from nbfc_assistant.agent import investigate_transaction
from nbfc_assistant.data.generate import generate_databases
from nbfc_assistant.llm_backend import get_backend
from nbfc_assistant.triage import JevTriage, RuleTriage, jev_available


def run_demo(transaction_id: str = "T-1042", use_jev: bool = True, backend_name: str = "auto") -> dict:
    if not config.transactions_db_path().exists():
        generate_databases()

    triage = JevTriage() if (use_jev and jev_available()) else RuleTriage()
    backend = get_backend(backend_name)
    out = investigate_transaction(transaction_id, triage=triage, backend=backend)

    print("=" * 72)
    print(f"NBFC FRAUD INVESTIGATION ASSISTANT — SHOWCASE CASE {transaction_id}")
    print("=" * 72)
    print(
        f"[System 1 Triage] provider={out.triage.provider}  route={out.triage.route} "
        f"(conf={out.triage.route_confidence:.2f})  fraud_risk={out.triage.fraud_risk:.2f} "
        f"(P(med+)={out.triage.fraud_risk_prob:.2f})"
    )
    if out.triage.fallback_reason:
        print(f"  fallback: {out.triage.fallback_reason}")
    print(f"  skills_loaded : {out.skills_loaded}")
    print(f"  system2_ran   : {out.system2_ran}  steps_used={out.steps_used}/{config.MAX_AGENT_STEPS}")

    print("\n--- MCP TOOL TRACE ---")
    for step in out.tool_trace:
        summary_keys = list(step.output.keys())[:6]
        print(f"  Step {step.step:02d} [{step.server}] {step.tool}({json.dumps(step.args)}) -> keys={summary_keys}")
        if step.output.get("injection_warnings"):
            print(f"    ! INJECTION WARNING: {step.output['injection_warnings']}")
        if step.tool == "search_policy":
            print(
                f"    grade={step.output.get('grade')} attempts={step.output.get('attempts')} "
                f"abstained={step.output.get('abstained')} "
                f"ids={[r.get('policy_id') for r in step.output.get('results', [])]}"
            )

    if out.critic:
        print(
            f"\n--- CRITIC VERIFICATION ---\n"
            f"  passed={out.critic.passed}  revision_forced={out.critic.revision_forced}  "
            f"violations={out.critic.violations or 'none'}"
        )

    if out.case_note:
        cn = out.case_note
        print("\n--- CITED CASE NOTE ---")
        print(f"Risk: {cn.risk_level} ({cn.risk_score}) | Proposed Action: {cn.recommended_action}")
        print(f"Summary: {cn.summary}")
        print("Signals:")
        for s in cn.signals_cited:
            print(f"  - {s.name}: {s.value}")
        print("Policy Citations:")
        for c in cn.policy_citations:
            print(f"  - [{c.policy_id}] {c.why_relevant}")
        if cn.injection_warnings:
            print(f"Injection Warnings: {cn.injection_warnings}")
        print(f"RBI Note: {cn.rbi_verification_note}")

    print(f"\n[Approval Queue] proposal_id={out.proposal_id}  status={out.status} (awaiting human decide_action)")
    return out.model_dump()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--txn", default="T-1042")
    ap.add_argument("--rule-only", action="store_true")
    ap.add_argument("--backend", default="auto")
    args = ap.parse_args()
    run_demo(args.txn, use_jev=not args.rule_only, backend_name=args.backend)
