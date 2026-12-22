"""Deterministic investigation (no LLM). Used when LLM_PROVIDER=none, and as the last
fallback when every LLM attempt fails (architecture.md P4). Built only from tool results,
so it always passes the verifier."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

from contracts.schemas import Evidence, InvestigationReport, SARDraft, SopCitation
from src.copilot.verifier import RunEvidence

if TYPE_CHECKING:
    from src.copilot.jev import JevCaseAssessment, JevNexusAssessment

TYPOLOGY_BY_RULE = {
    "R001_LIMIT_BREACH": "high_value_anomaly",
    "R002_EXTREME_OUTLIER": "high_value_anomaly",
    "R003_VELOCITY_BURST": "velocity_burst",
    "R004_NIGHT_HIGH_VALUE": "unusual_time_channel",
    "R005_AMOUNT_ANOMALY": "high_value_anomaly",
    "R006_HIGH_VALUE_WEB": "account_takeover",
}
SOP_QUERY_BY_TYPOLOGY = {
    "high_value_anomaly": "amount anomaly extreme outlier high-value review outcomes",
    "velocity_burst": "velocity burst analyst actions mule red flags",
    "unusual_time_channel": "night-time high-value debits device network",
    "account_takeover": "account takeover device channel indicators analyst actions",
    "no_clear_typology": "analyst actions release rationale no corroborating indicator",
}


def plan_queries(rule_ids: List[str]) -> List[str]:
    typos = [TYPOLOGY_BY_RULE[r] for r in rule_ids if r in TYPOLOGY_BY_RULE] or ["no_clear_typology"]
    return list(dict.fromkeys(SOP_QUERY_BY_TYPOLOGY[t] for t in typos))[:2]


def _fmt_inr(v: float) -> str:
    return f"INR {v:,.0f}" if float(v).is_integer() else f"INR {v:,.2f}"


def build_report(
    ev: RunEvidence,
    jev_assessment: Optional["JevCaseAssessment"] = None,
    jev_nexus: Optional["JevNexusAssessment"] = None,
) -> Tuple[InvestigationReport, Optional[SARDraft]]:
    txn = ev.transaction or {}
    score = ev.score or {}
    feats = ev.features or score.get("features") or {}
    tid = txn.get("transaction_id", score.get("transaction_id", "UNKNOWN"))
    hits = score.get("rule_hits", [])
    rule_ids = [h["rule_id"] for h in hits]
    decision, source, quality = score.get("decision"), score.get("decision_source"), score.get("model_quality")
    typology = next((TYPOLOGY_BY_RULE[r] for r in rule_ids if r in TYPOLOGY_BY_RULE), "no_clear_typology")
    amount = float(txn.get("amount_inr", 0))

    factors: List[Evidence] = [
        Evidence(
            claim=f"{txn.get('transaction_type')} debit of {_fmt_inr(amount)} ({txn.get('merchant_category')}) "
            f"from {txn.get('sender_bank')} via {txn.get('device_type')}/{txn.get('network_type')} at hour {txn.get('hour_of_day')}.",
            source_tool="get_transaction",
        )
    ]
    for h in hits:
        factors.append(Evidence(claim=f"Rule {h['rule_id']} ({h['severity']}): {h['description']}.", source_tool="get_risk_score"))
    if feats:
        factors.append(
            Evidence(
                claim=f"Entity velocity before this transaction: {feats.get('txn_count_1h')} in the last hour, "
                f"{feats.get('txn_count_24h')} in 24h; amount z-score vs entity history {feats.get('amt_zscore_entity')}.",
                source_tool="get_velocity_features" if "get_velocity_features" in ev.tools_called else "get_risk_score",
            )
        )
    if quality == "below_baseline":
        factors.append(Evidence(claim="Model quality is below baseline: the model score carries no validated fraud signal.", source_tool="get_risk_score"))
    intel = ev.unstructured_intel or {}
    if intel.get("available"):
        if jev_nexus is not None:
            factors.append(
                Evidence(
                    claim=(
                        f"Consent-first & payment-flow intel evaluated across UPI remark/reason, QR vs payee ID, "
                        f"live pressure/SMS/calls, shared chat/complaint, and spend shifts: Jev nexus severity "
                        f"{jev_nexus.nexus_severity_score:.1f}/4 (primary driver: {jev_nexus.primary_driver.replace('_', ' ')})."
                    ),
                    source_tool="get_unstructured_intel",
                )
            )
        else:
            factors.append(
                Evidence(
                    claim="Consent-first unstructured dossier retrieved across UPI remark/reason, QR vs payee ID, SMS/call pressure, shared chat/complaint, and spend shifts.",
                    source_tool="get_unstructured_intel",
                )
            )

    if decision == "BLOCK":
        action, conf = "CONFIRM_BLOCK", "high" if source == "RULE" else "medium"
    elif source == "FAILSAFE":
        action, conf = "ESCALATE", "low"
    elif hits:
        action, conf = "REQUEST_INFO", "medium"
    else:
        action, conf = "RELEASE", "low"

    if jev_assessment is not None:
        typology = jev_assessment.typology
        action = jev_assessment.recommended_action
        conf = jev_assessment.confidence
        if decision == "BLOCK" and action == "RELEASE":
            action = "ESCALATE"

    citations = [SopCitation(chunk_id=s["chunk_id"], why_relevant=f"Guidance for {typology.replace('_', ' ')}.") for s in ev.sops[:2]]
    rules_txt = ", ".join(rule_ids) if rule_ids else "no policy rules"
    jev_note = (
        f" System One (Jev) classified pattern as {typology.replace('_', ' ')}."
        if jev_assessment is not None
        else ""
    )
    if jev_nexus is not None:
        jev_note += (
            f" Unstructured nexus severity scored {jev_nexus.nexus_severity_score:.1f}/4 "
            f"(driver: {jev_nexus.primary_driver.replace('_', ' ')})."
        )
    summary = (
        f"Transaction {tid} was routed to {decision} (source: {source}). It triggered {rules_txt}. "
        f"Model quality is '{quality}'. Recommended action: {action.replace('_', ' ').lower()} "
        f"based on the matched SOP guidance; an analyst must confirm.{jev_note}"
    )
    report = InvestigationReport(
        transaction_id=tid, summary=summary, risk_factors=factors, sop_citations=citations,
        recommended_action=action, typology=typology, confidence=conf,
    )
    sar = None
    if action in ("CONFIRM_BLOCK", "ESCALATE"):
        sar = SARDraft(
            transaction_id=tid,
            narrative=(
                f"On {str(txn.get('timestamp', ''))[:10]}, a {txn.get('transaction_type')} UPI debit of {_fmt_inr(amount)} "
                f"({txn.get('merchant_category')}) was initiated from a {txn.get('sender_bank')} account via "
                f"{txn.get('device_type')}. The transaction triggered {rules_txt} and was {decision}. "
                f"Pattern assessed as {typology.replace('_', ' ')}. DRAFT - requires analyst verification and approval."
            ),
            amount_involved_inr=amount,
            typology=typology,
            citations=citations,
        )
    return report, sar
