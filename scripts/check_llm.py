"""Smoke-test the configured LLM, then run one real investigation.

    uv run python -m scripts.check_llm

Never prints the API key.
"""
from __future__ import annotations

import sys
import time

from src.common import config
from src.copilot import llm


def main() -> int:
    print(f"provider={config.LLM_PROVIDER}  senior={config.GEMINI_MODEL_SENIOR if config.LLM_PROVIDER == 'gemini' else config.FOUNDRY_MODEL_SENIOR}"
          f"  junior={config.GEMINI_MODEL_JUNIOR if config.LLM_PROVIDER == 'gemini' else config.FOUNDRY_MODEL_JUNIOR}")
    if not llm.llm_available():
        print("No LLM configured (check LLM_PROVIDER and the API key in .env). Copilot will use template mode.")
        return 1
    for tier in ("junior", "senior"):
        t0 = time.time()
        try:
            r = llm._chat(tier).invoke("Reply with the single word OK.")
            print(f"[ok]   {tier:<6} replied {str(r.content)[:30]!r} in {time.time() - t0:.1f}s")
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).replace(config.GEMINI_API_KEY or "\0", "[KEY]").replace(config.FOUNDRY_API_KEY or "\0", "[KEY]")
            print(f"[FAIL] {tier:<6} {type(exc).__name__}: {msg[:300]}")
            return 2

    from contracts.schemas import InvestigateRequest
    from src.copilot.agent import investigate
    from src.copilot.case_store import get_case_store

    cases = get_case_store().list_cases()
    if not cases:
        print("LLM works. No cases yet: run `python -m scripts.replay --reset --live-days 30` to try a full investigation.")
        return 0
    case = cases[0]
    print(f"\nInvestigating {case['transaction_id']} ({case['decision']}/{case['decision_source']}, rules: {case['rule_ids'] or '-'}) ...")
    t0 = time.time()
    resp = investigate(InvestigateRequest(transaction_id=case["transaction_id"], analyst_id="llm-check"))
    print(f"mode={resp.mode}  verifier_passed={resp.verifier_passed}  tool_calls={resp.tool_calls_used}  {time.time() - t0:.1f}s")
    print(f"recommendation: {resp.report.recommended_action} / {resp.report.typology} / confidence {resp.report.confidence}")
    print(f"summary: {resp.report.summary}")
    print(f"citations: {[c.chunk_id for c in resp.report.sop_citations]}")
    for e in resp.guardrail_events + resp.verifier_notes:
        print(f"note: {e}")
    return 0 if resp.mode == "llm" else 3


if __name__ == "__main__":
    sys.exit(main())
