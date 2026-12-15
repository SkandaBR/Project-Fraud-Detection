"""Smoke-test the configured LLM, then run one real investigation.

    uv run python -m scripts.check_llm

Never prints the API key.
"""
from __future__ import annotations

import sys
import time

from src.common import config
from src.copilot import jev, llm


def _models_for_provider() -> tuple[str | None, str | None]:
    p = (config.LLM_PROVIDER or "none").lower()
    if p == "gemini":
        return config.GEMINI_MODEL_SENIOR, config.GEMINI_MODEL_JUNIOR
    if p == "openrouter":
        return config.OPENROUTER_MODEL_SENIOR, config.OPENROUTER_MODEL_JUNIOR
    return config.FOUNDRY_MODEL_SENIOR, config.FOUNDRY_MODEL_JUNIOR


def main() -> int:
    senior_m, junior_m = _models_for_provider()
    _, _, jev_model = jev._effective_config()
    print(f"provider={config.LLM_PROVIDER}  senior={senior_m}  junior={junior_m}"
          f"  jev={'on (' + jev_model + ')' if jev.jev_available() else 'off'}")
    if jev.jev_available():
        t0 = time.time()
        res = jev.check_injection("Is this amount unusual for this customer?")
        if res is not None:
            print(f"[ok]   jev    noul={res.probability:.4f} (injection={res.is_injection}) in {time.time() - t0:.1f}s")
        else:
            print("[FAIL] jev    check_injection returned None")
    if not llm.llm_available():
        print("No chat LLM configured (check LLM_PROVIDER and the API key in .env). Copilot will use template mode.")
        return 0 if jev.jev_available() else 1
    for tier in ("junior", "senior"):
        t0 = time.time()
        try:
            r = llm._chat(tier).invoke("Reply with the single word OK.")
            print(f"[ok]   {tier:<6} replied {str(r.content)[:30]!r} in {time.time() - t0:.1f}s")
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            for secret in (config.GEMINI_API_KEY, config.FOUNDRY_API_KEY, config.OPENROUTER_API_KEY):
                if secret:
                    msg = msg.replace(secret, "[KEY]")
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
