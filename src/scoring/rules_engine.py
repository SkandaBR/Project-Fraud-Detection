"""Deterministic BFSI policy rules — evaluated BEFORE the model (architecture.md P2/P12).

Rules are data, not code paths: thresholds live in RULES so the compliance team can
tune them without touching the engine. Velocity rules act on the cohort entity key
(no customer id in the UPI dataset); tighten them once a real sender VPA is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from contracts.schemas import RuleHit, Transaction, VelocityFeatures

UPI_PER_TXN_LIMIT_INR = 100_000  # standard UPI per-transaction cap; adjust per bank/merchant category


@dataclass(frozen=True)
class Rule:
    rule_id: str
    severity: str  # "BLOCK" | "REVIEW"
    description: str
    check: Callable[[Transaction, VelocityFeatures], bool]


RULES: List[Rule] = [
    Rule(
        "R001_LIMIT_BREACH",
        "BLOCK",
        f"Amount exceeds UPI per-transaction limit of INR {UPI_PER_TXN_LIMIT_INR:,}",
        lambda t, f: t.amount_inr > UPI_PER_TXN_LIMIT_INR,
    ),
    Rule(
        "R002_EXTREME_OUTLIER",
        "BLOCK",
        "Amount >= INR 20,000 and >= 8 std-devs above the entity's prior amounts",
        lambda t, f: t.amount_inr >= 20_000 and f.amt_zscore_entity >= 8,
    ),
    Rule(
        "R003_VELOCITY_BURST",
        "REVIEW",
        ">= 3 prior transactions from the same entity in the last hour",
        lambda t, f: f.txn_count_1h >= 3,
    ),
    Rule(
        "R004_NIGHT_HIGH_VALUE",
        "REVIEW",
        "Amount >= INR 20,000 between 00:00 and 04:59",
        lambda t, f: t.amount_inr >= 20_000 and t.hour_of_day <= 4,
    ),
    Rule(
        "R005_AMOUNT_ANOMALY",
        "REVIEW",
        "Amount >= INR 10,000 and >= 4 std-devs above the entity's prior amounts",
        lambda t, f: t.amount_inr >= 10_000 and f.amt_zscore_entity >= 4,
    ),
    Rule(
        "R006_HIGH_VALUE_WEB",
        "REVIEW",
        "Amount >= INR 25,000 initiated from a Web device",
        lambda t, f: t.amount_inr >= 25_000 and t.device_type == "Web",
    ),
    Rule(
        "R007_LIVE_PRESSURE",
        "REVIEW",
        "Live coaching/pressure signal during checkout (screen sharing, new remote-access app, or >= INR 5,000 on active call)",
        lambda t, f: t.screen_sharing_active or t.remote_access_app_new or (t.ongoing_call and t.amount_inr >= 5_000),
    ),
]


def evaluate(txn: Transaction, features: VelocityFeatures) -> List[RuleHit]:
    return [
        RuleHit(rule_id=r.rule_id, severity=r.severity, description=r.description)  # type: ignore[arg-type]
        for r in RULES
        if r.check(txn, features)
    ]
