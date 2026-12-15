"""Deterministic Python risk arithmetic for NBFC transactions.

Reads ONLY `transactions.db` in read-only mode (`mode=ro`). Never touches `labels.db`
and never delegates arithmetic to an LLM.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from nbfc_assistant import config


def open_readonly_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.transactions_db_path()).resolve()
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compute_risk_signals(transaction_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute point-in-time risk signals, deterministic risk_score, and risk_level."""
    with open_readonly_db(db_path) as conn:
        txn = conn.execute("SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)).fetchone()
        if txn is None:
            raise LookupError(f"Unknown transaction {transaction_id}")
        cust = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (txn["customer_id"],)).fetchone()
        payee = conn.execute("SELECT * FROM payees WHERE payee_id = ?", (txn["payee_id"],)).fetchone()
        device = conn.execute("SELECT * FROM devices WHERE device_id = ?", (txn["device_id"],)).fetchone()

        ts = datetime.fromisoformat(txn["timestamp"])
        ts_1h = (ts - timedelta(hours=1)).isoformat()
        ts_24h = (ts - timedelta(hours=24)).isoformat()

        priors = conn.execute(
            "SELECT transaction_id, timestamp, amount_inr, payee_id, city, lat, lon "
            "FROM transactions WHERE customer_id = ? AND timestamp < ? ORDER BY timestamp DESC",
            (txn["customer_id"], txn["timestamp"]),
        ).fetchall()

        cnt_1h = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE customer_id = ? AND timestamp >= ? AND timestamp < ?",
            (txn["customer_id"], ts_1h, txn["timestamp"]),
        ).fetchone()[0]

        cnt_24h = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE customer_id = ? AND timestamp >= ? AND timestamp < ?",
            (txn["customer_id"], ts_24h, txn["timestamp"]),
        ).fetchone()[0]

    amount = float(txn["amount_inr"])
    if len(priors) >= 5:
        avg_amt = sum(float(r["amount_inr"]) for r in priors) / len(priors)
    else:
        avg_amt = float(cust["avg_txn_amount"])
    avg_amt = max(avg_amt, 1.0)
    amount_ratio = round(amount / avg_amt, 2)

    payee_age_hours = round((ts - datetime.fromisoformat(payee["added_at"])).total_seconds() / 3600.0, 2)
    device_age_minutes = round((ts - datetime.fromisoformat(device["first_seen_at"])).total_seconds() / 60.0, 2)

    # Check if customer has prior large payment precedent to an established payee
    has_prior_large_precedent = any(
        float(r["amount_inr"]) >= 0.75 * amount and r["payee_id"] == txn["payee_id"]
        for r in priors
    ) and payee_age_hours >= 24 * 30

    travel_speed_kmph = 0.0
    if priors:
        prev = priors[0]
        hours_diff = (ts - datetime.fromisoformat(prev["timestamp"])).total_seconds() / 3600.0
        if 0 < hours_diff <= 24.0 and prev["city"] != txn["city"]:
            dist = _haversine_km(float(prev["lat"]), float(prev["lon"]), float(txn["lat"]), float(txn["lon"]))
            travel_speed_kmph = round(dist / max(hours_diff, 1.0 / 60.0), 1)

    odd_hour = ts.hour in (0, 1, 2, 3, 4)
    night_shift_regular = bool(cust["night_shift_regular"])
    round_amount = amount >= 10000.0 and (amount % 5000.0 == 0.0)
    fan_in_24h = int(txn["inbound_unique_senders_24h"])

    # Deterministic additive risk score (calibrated on domain logic; never tuned on test split)
    score = 0.05
    triggered: List[str] = []

    if payee_age_hours < 24.0 and amount_ratio >= 3.0:
        score += 0.36
        triggered.append(f"NEW_PAYEE_HIGH_AMT (payee age {payee_age_hours}h, {amount_ratio}x avg)")
    elif payee_age_hours < 24.0:
        score += 0.18
        triggered.append(f"NEW_PAYEE (payee age {payee_age_hours}h)")

    if device_age_minutes < 120.0:
        score += 0.25 if device_age_minutes < 60.0 else 0.14
        triggered.append(f"NEW_DEVICE (first seen {device_age_minutes}m ago)")

    if cnt_1h >= 3:
        score += 0.38
        triggered.append(f"VELOCITY_BURST ({cnt_1h} txns in prior 1h)")
    elif cnt_24h >= 5:
        score += 0.18
        triggered.append(f"HIGH_24H_VELOCITY ({cnt_24h} txns in prior 24h)")

    if travel_speed_kmph >= 500.0:
        score += 0.45
        triggered.append(f"IMPOSSIBLE_TRAVEL ({travel_speed_kmph} km/h from {priors[0]['city']} to {txn['city']})")
    elif travel_speed_kmph > 0.0:
        triggered.append(f"GENUINE_TRAVEL_SPEED ({travel_speed_kmph} km/h)")

    if odd_hour and not night_shift_regular:
        if round_amount:
            score += 0.26
            triggered.append(f"ODD_HOUR_ROUND_AMT (hour {ts.hour:02d}:{ts.minute:02d}, INR {amount:,.0f})")
        else:
            score += 0.12
            triggered.append(f"ODD_HOUR_UNUSUAL (hour {ts.hour:02d}:{ts.minute:02d})")
    elif odd_hour and night_shift_regular:
        triggered.append("NIGHT_SHIFT_REGULAR_PROFILE")

    if fan_in_24h >= 4:
        score += 0.40
        triggered.append(f"MULE_FAN_IN ({fan_in_24h} unique inbound senders in 24h)")

    if amount_ratio >= 3.0 and not has_prior_large_precedent:
        score += 0.16 if amount_ratio >= 5.0 else 0.10
        triggered.append(f"AMOUNT_SPIKE ({amount_ratio}x customer avg)")
    elif amount_ratio >= 2.0 and not has_prior_large_precedent:
        score += 0.08
        triggered.append(f"ELEVATED_AMOUNT ({amount_ratio}x customer avg)")
    elif has_prior_large_precedent:
        score -= 0.05
        triggered.append("PRECEDENT_ESTABLISHED (repeat large amount to established payee)")

    score = round(min(max(score, 0.0), 0.99), 4)
    if score >= 0.65:
        risk_level = "HIGH"
    elif score >= 0.35:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "transaction_id": transaction_id,
        "customer_id": txn["customer_id"],
        "customer_name": cust["name"],
        "city": txn["city"],
        "timestamp": txn["timestamp"],
        "amount_inr": amount,
        "customer_avg_amount": round(avg_amt, 2),
        "amount_vs_avg_ratio": amount_ratio,
        "has_prior_large_precedent": has_prior_large_precedent,
        "txn_count_1h": int(cnt_1h),
        "txn_count_24h": int(cnt_24h),
        "payee_age_hours": payee_age_hours,
        "device_age_minutes": device_age_minutes,
        "travel_speed_kmph": travel_speed_kmph,
        "odd_hour": odd_hour,
        "night_shift_regular": night_shift_regular,
        "round_amount": round_amount,
        "inbound_unique_senders_24h": fan_in_24h,
        "triggered_rules": triggered,
        "risk_score": score,
        "risk_level": risk_level,
    }
