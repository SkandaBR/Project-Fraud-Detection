---
name: escalation-and-reporting
description: RBI NBFC Fraud Risk Management Directions, 2026 escalation tiers and reporting timelines (paraphrased).
---

# Escalation and Reporting Skill

> **Verification Notice:** All RBI timelines and reporting references below are paraphrased demo notes. Verify exact thresholds, forms, and statutory deadlines against the official RBI NBFC Fraud Risk Management Directions, 2026.

1. **Internal Escalation:**
   - `HIGH` risk with multiple corroborated signals (e.g. new payee + high amount + new device + odd hour) -> recommend `hold_and_verify` or `escalate_rbi_review` for human analyst confirmation.
   - Ambiguous `MEDIUM` risk or single-signal alert -> recommend `request_info` (customer callback / verification).
   - `LOW` risk with strong legitimate precedent (`big_payment_with_precedent`, `genuine_travel`, `night_shift_regular`) -> `approve` may be proposed for human sign-off.
2. **External / Regulatory Timelines (Paraphrased):**
   - Suspected/confirmed frauds: escalate to Fraud Risk Management / CRO and track for RBI Fraud Monitoring Returns (e.g., FMR-1 within prescribed statutory window, typically 7 days of detection/classification per `RBI-NBFC-2026-04`).
   - Cyber/ATO or mule fan-in cases: preserve audit trail for I4C / law enforcement and evaluate FIU-IND STR filing without tipping off the customer (`RBI-NBFC-2026-05`).
3. **Human Accountability:** All escalations and filings require explicit human decision via `decide_action` (`RBI-NBFC-2026-06`).
