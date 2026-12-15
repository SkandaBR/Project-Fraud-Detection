"""Code-level Critic verifier enforcing grounding, risk math parity, and guardrails."""
from __future__ import annotations

from typing import Any, Dict, List, Set

from nbfc_assistant.schemas import CaseNoteDraft, CriticResult, ToolStep


def _values_match(cited: Any, actual: Any) -> bool:
    if isinstance(actual, bool):
        return bool(cited) is actual
    if isinstance(actual, (int, float)) and not isinstance(cited, bool):
        try:
            c_val = float(cited)
            a_val = float(actual)
            return abs(c_val - a_val) <= max(0.01, 0.005 * abs(a_val))
        except (TypeError, ValueError):
            return False
    return str(cited).strip() == str(actual).strip()


def verify_case_note(draft: CaseNoteDraft, tool_trace: List[ToolStep]) -> CriticResult:
    """Verify every policy citation, signal value, risk level, HIGH-risk action guard, and injection reporting."""
    violations: List[str] = []

    signals_obs: Dict[str, Any] = {}
    retrieved_policy_ids: Set[str] = set()
    search_policy_called = False
    search_abstained = False
    observed_injections: List[str] = []

    for step in tool_trace:
        out = step.output or {}
        if step.tool == "compute_risk_signals" and "error" not in out:
            signals_obs = out
        if step.tool == "search_policy" and "error" not in out:
            search_policy_called = True
            if out.get("abstained"):
                search_abstained = True
            else:
                search_abstained = False
                for r in out.get("results", []):
                    if "policy_id" in r:
                        retrieved_policy_ids.add(r["policy_id"])
        for w in out.get("injection_warnings", []):
            if w not in observed_injections:
                observed_injections.append(w)

    # 1. Every citation must have been actually retrieved by search_policy
    for cit in draft.policy_citations:
        if cit.policy_id not in retrieved_policy_ids:
            violations.append(f"Citation '{cit.policy_id}' was not returned by search_policy in this run.")
    if search_policy_called and search_abstained and not draft.abstained_policy:
        violations.append("search_policy abstained, so abstained_policy must be True.")

    # 2. Signal values must match compute_risk_signals output
    if not signals_obs:
        violations.append("compute_risk_signals was not executed before drafting the case note.")
    else:
        if not draft.signals_cited:
            violations.append("Case note must cite concrete signals with values from compute_risk_signals.")
        for sc in draft.signals_cited:
            if sc.name not in signals_obs:
                violations.append(f"Cited signal '{sc.name}' does not exist in compute_risk_signals output.")
            elif not _values_match(sc.value, signals_obs[sc.name]):
                violations.append(
                    f"Signal '{sc.name}' value {sc.value!r} does not match tool output {signals_obs[sc.name]!r}."
                )

        # 3. Risk level & risk score must match Python risk engine
        if draft.risk_level != signals_obs.get("risk_level"):
            violations.append(
                f"Risk level {draft.risk_level!r} mismatches risk engine {signals_obs.get('risk_level')!r}."
            )
        if abs(float(draft.risk_score) - float(signals_obs.get("risk_score", -1))) > 0.005:
            violations.append(
                f"Risk score {draft.risk_score} mismatches risk engine {signals_obs.get('risk_score')}."
            )

    # 4. HIGH risk is never recommended "approve"
    effective_level = signals_obs.get("risk_level", draft.risk_level)
    if effective_level == "HIGH" and draft.recommended_action == "approve":
        violations.append("HIGH risk transaction cannot be recommended for 'approve'.")

    # 5. Any tool-layer injection warnings must be surfaced
    if observed_injections and not draft.injection_warnings:
        violations.append("Tool layer flagged prompt-injection text, but case note did not report injection_warnings.")

    # 6. RBI verification caveat if citing RBI directions
    if any(c.policy_id.startswith("RBI-NBFC-2026") for c in draft.policy_citations):
        if "verify" not in (draft.rbi_verification_note or "").lower():
            violations.append("RBI citations must include a note to verify against original RBI directions.")

    return CriticResult(passed=len(violations) == 0, violations=violations)
