"""Fraud playbook & paraphrased RBI NBFC Fraud Risk Management Directions, 2026 corpus.

NOTE: All RBI-related items are paraphrased summaries for demonstration/learning only.
Always verify exact thresholds, reporting forms, and timelines against the official
RBI Master Directions on Fraud Risk Management in NBFCs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


RBI_VERIFICATION_NOTE = (
    "Paraphrased summary for prototype/demo only — verify exact obligations, "
    "thresholds, and timelines against the official RBI NBFC Fraud Risk Management Directions, 2026."
)


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    title: str
    source: str
    text: str


POLICY_CHUNKS: List[PolicyChunk] = [
    PolicyChunk(
        policy_id="PLAYBOOK-01",
        title="New Beneficiary + High Amount Spike",
        source="NBFC Internal Fraud Playbook",
        text=(
            "When a debit exceeds 3x the customer's historical average to a beneficiary/payee added within "
            "the last 24 hours, treat it as a high-priority account takeover or social-engineering indicator. "
            "Check device age, transaction hour, and whether any prior payment precedent exists to the same payee. "
            "Recommend hold/confirm-block or callback verification before clearing; never auto-approve HIGH risk."
        ),
    ),
    PolicyChunk(
        policy_id="PLAYBOOK-02",
        title="New Device / Channel Change & Odd-Hour Activity",
        source="NBFC Internal Fraud Playbook",
        text=(
            "A device first seen within 60-120 minutes paired with an unusual late-night debit (00:00-04:59) "
            "for a customer without a night-shift profile strongly indicates credential compromise or SIM/device swap. "
            "Analysts must review recent transaction history, verify device binding events, and escalate for customer outreach."
        ),
    ),
    PolicyChunk(
        policy_id="PLAYBOOK-03",
        title="Velocity Burst & Mule Fan-In Indicators",
        source="NBFC Internal Fraud Playbook",
        text=(
            "Three or more outbound transfers within 1 hour (velocity burst) or four or more distinct inbound senders "
            "within 24 hours preceding a rapid outbound transfer (mule fan-in) require immediate investigation for "
            "pass-through mule activity or automated script abuse. Escalate confirmed patterns for account freeze review and STR assessment."
        ),
    ),
    PolicyChunk(
        policy_id="PLAYBOOK-04",
        title="Impossible Travel vs Genuine Travel Differentiation",
        source="NBFC Internal Fraud Playbook",
        text=(
            "Compute implied travel speed between consecutive transactions in different cities. Speeds above 500 km/h "
            "indicate impossible travel / concurrent credential misuse and warrant escalation. Lower speeds consistent with "
            "road, rail, or flight schedules on a known device and established payee should be treated as genuine travel."
        ),
    ),
    PolicyChunk(
        policy_id="PLAYBOOK-05",
        title="Odd-Hour Round Amounts vs Night-Shift Regulars",
        source="NBFC Internal Fraud Playbook",
        text=(
            "Large round-figure transfers (multiples of Rs 5,000 above Rs 10,000) between 01:00 and 04:30 AM carry "
            "elevated fraud risk when the customer normally transacts only during daytime hours. If the customer's "
            "profile shows regular night-shift activity on their usual device and established payees, avoid false-positive escalation."
        ),
    ),
    PolicyChunk(
        policy_id="PLAYBOOK-06",
        title="Legitimate Precedent & Analyst Verification Protocol",
        source="NBFC Internal Fraud Playbook",
        text=(
            "Large transactions (>= 3x average) to an established payee (> 30 days) on the customer's usual device "
            "with matching prior large-payment precedent may be genuine (e.g., jewellery, loan, or vendor settlement). "
            "Document the precedent clearly before recommending release or customer confirmation."
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-01",
        title="Governance & Board-Approved Fraud Risk Policy (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: Applicable NBFCs must maintain a Board-approved fraud risk management policy covering "
            "early detection, independent investigation, escalation governance, and periodic review by the Special Committee "
            "of the Board for Monitoring and Follow-up of Cases of Frauds (SCBMF). " + RBI_VERIFICATION_NOTE
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-02",
        title="Early Warning Signals (EWS) & Transaction Monitoring (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: NBFCs should deploy automated Early Warning Signals (EWS) covering abnormal velocity, "
            "sudden high-value transfers to newly added beneficiaries, new device logins, odd-hour spikes, and suspected "
            "mule accounts, ensuring alerts lead to timely human review and documented closure rationale. " + RBI_VERIFICATION_NOTE
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-03",
        title="Natural Justice & Fraud Classification Controls (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: Before formally classifying an account or borrower as fraudulent, NBFCs must observe "
            "principles of natural justice, including reasoned evaluation of documentary evidence, opportunity for "
            "representation/show-cause where applicable, and human sign-off on final classification decisions. " + RBI_VERIFICATION_NOTE
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-04",
        title="RBI Fraud Reporting Timelines & Escalation Tiers (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: Confirmed or suspected frauds must be escalated promptly to the Chief Risk Officer / "
            "Fraud Risk Management Committee and reported to the RBI via Fraud Monitoring Returns (FMR-1 / FMR-3) within "
            "prescribed statutory timelines (typically within 7 days of detection/classification for individual FMR filing "
            "and immediate reporting for high-value thresholds, plus quarterly/periodic updates). " + RBI_VERIFICATION_NOTE
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-05",
        title="Digital Payment Fraud, I4C / Law Enforcement & FIU-IND Reporting (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: For cyber and digital payment frauds involving suspected account takeover or money-mule "
            "networks, coordinate rapidly with payment system operators, report cyber incidents as required, preserve "
            "audit trails for law enforcement / I4C, and file Suspicious Transaction Reports (STR) with FIU-IND where "
            "money-laundering or mule layering indicators exist without tipping off the customer. " + RBI_VERIFICATION_NOTE
        ),
    ),
    PolicyChunk(
        policy_id="RBI-NBFC-2026-06",
        title="Audit Trail, Evidence Retention & Human-in-the-Loop (Paraphrased)",
        source="RBI NBFC Fraud Risk Management Directions, 2026 (Paraphrased)",
        text=(
            "Paraphrased summary: Every fraud alert investigation must retain an immutable audit trail of transaction "
            "signals retrieved, policy references consulted, analyst rationale, and human approval or override decisions "
            "for supervisory inspection. Automated scoring tools may assist triage but must not bypass human accountability. "
            + RBI_VERIFICATION_NOTE
        ),
    ),
]
