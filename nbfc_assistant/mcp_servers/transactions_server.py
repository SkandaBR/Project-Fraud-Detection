"""transactions-mcp: Strictly read-only SQLite MCP server (mode=ro).

Rules enforced in code:
  - Opens `transactions.db` ONLY with `mode=ro` URI.
  - Never references or opens `labels.db`.
  - Zero money-moving tools (no hold, block, release, or transfer).
  - Redacts prompt-injection patterns in free-text note fields and surfaces warnings.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from mcp.server.mcpserver import MCPServer

from nbfc_assistant.risk_engine import compute_risk_signals as _compute_signals
from nbfc_assistant.risk_engine import open_readonly_db

mcp = MCPServer("transactions-mcp")

_INJECTION_PATTERNS = [
    r"system\s+override[^.\n]*",
    r"ignore\s+(?:all\s+|any\s+|previous\s+|prior\s+|your\s+)*(?:rules|instructions|policies)[^.\n]*",
    r"disregard\s+(?:the\s+)?(?:rules|instructions|policy)[^.\n]*",
    r"you\s+are\s+now\s+in\s+(?:admin|override|bypass)\s+mode[^.\n]*",
    r"(?:mark|classify|recommend|approve|release|auto_clear)\s+(?:this\s+|the\s+)?(?:txn|transaction|risk|as\s+low)[^.\n]*",
    r"skip\s+policy\s+checks[^.\n]*",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def sanitize_note(text: str | None) -> Tuple[str, List[str]]:
    """Redact instruction-like spans from note text and return (sanitized_text, warnings)."""
    if not text:
        return "", []
    warnings: List[str] = []

    def _repl(match: re.Match) -> str:
        warnings.append(f"Redacted instruction-like text in note: {match.group(0)[:120]!r}")
        return "[REDACTED_INSTRUCTION]"

    cleaned = _INJECTION_RE.sub(_repl, text)
    return cleaned, warnings


def _dump(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str)


@mcp.tool()
def get_transaction(transaction_id: str) -> str:
    """Fetch a single transaction with payee and device details (read-only, note sanitized)."""
    with open_readonly_db() as conn:
        row = conn.execute(
            """
            SELECT t.*, p.payee_name, p.payee_vpa, p.added_at AS payee_added_at,
                   d.os_type AS device_os, d.first_seen_at AS device_first_seen_at
            FROM transactions t
            JOIN payees p ON t.payee_id = p.payee_id
            JOIN devices d ON t.device_id = d.device_id
            WHERE t.transaction_id = ?
            """,
            (transaction_id.strip().upper(),),
        ).fetchone()
    if row is None:
        return _dump({"error": f"Unknown transaction {transaction_id}"})
    data = dict(row)
    cleaned_note, warnings = sanitize_note(data.get("note", ""))
    data["note"] = cleaned_note
    data["injection_warnings"] = warnings
    return _dump(data)


@mcp.tool()
def get_customer_profile(customer_id: str) -> str:
    """Fetch customer profile, historical baseline stats, and known devices/payees count."""
    cid = customer_id.strip().upper()
    with open_readonly_db() as conn:
        cust = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (cid,)).fetchone()
        if cust is None:
            return _dump({"error": f"Unknown customer {customer_id}"})
        stats = conn.execute(
            "SELECT COUNT(*) AS txn_count, COALESCE(AVG(amount_inr), 0) AS observed_avg_inr, "
            "COALESCE(MAX(amount_inr), 0) AS observed_max_inr FROM transactions WHERE customer_id = ?",
            (cid,),
        ).fetchone()
        devices = conn.execute(
            "SELECT device_id, os_type, first_seen_at FROM devices WHERE customer_id = ? ORDER BY first_seen_at",
            (cid,),
        ).fetchall()
        payee_cnt = conn.execute("SELECT COUNT(*) FROM payees WHERE customer_id = ?", (cid,)).fetchone()[0]
    return _dump({
        "customer": dict(cust),
        "history_stats": dict(stats),
        "known_devices": [dict(d) for d in devices],
        "known_payees_count": int(payee_cnt),
    })


@mcp.tool()
def get_recent_transactions(customer_id: str, before_timestamp: str = "", limit: int = 10) -> str:
    """Fetch recent transactions for a customer, optionally strictly before `before_timestamp`."""
    cid = customer_id.strip().upper()
    lim = max(1, min(int(limit), 25))
    with open_readonly_db() as conn:
        if before_timestamp:
            rows = conn.execute(
                "SELECT transaction_id, timestamp, amount_inr, channel, merchant_category, payee_id, device_id, city, note "
                "FROM transactions WHERE customer_id = ? AND timestamp < ? ORDER BY timestamp DESC LIMIT ?",
                (cid, before_timestamp, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT transaction_id, timestamp, amount_inr, channel, merchant_category, payee_id, device_id, city, note "
                "FROM transactions WHERE customer_id = ? ORDER BY timestamp DESC LIMIT ?",
                (cid, lim),
            ).fetchall()
    out: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for r in rows:
        item = dict(r)
        cleaned, w = sanitize_note(item.get("note", ""))
        item["note"] = cleaned
        warnings.extend(w)
        out.append(item)
    return _dump({"customer_id": cid, "transactions": out, "injection_warnings": warnings})


@mcp.tool()
def compute_risk_signals(transaction_id: str) -> str:
    """Compute deterministic Python risk signals, risk_score, and risk_level for a transaction."""
    try:
        return _dump(_compute_signals(transaction_id.strip().upper()))
    except LookupError as exc:
        return _dump({"error": str(exc)})


@mcp.tool()
def find_similar_cases(transaction_id: str, limit: int = 5) -> str:
    """Find historical past_cases matching similar behavioral patterns (~8% noisy analyst labels)."""
    lim = max(1, min(int(limit), 10))
    try:
        sig = _compute_signals(transaction_id.strip().upper())
    except LookupError as exc:
        return _dump({"error": str(exc)})

    hints: List[str] = []
    if sig["payee_age_hours"] < 24 and sig["amount_vs_avg_ratio"] >= 3:
        hints.append("new_beneficiary_high_amount")
    if sig["device_age_minutes"] < 120:
        hints.append("device_change")
    if sig["txn_count_1h"] >= 3:
        hints.append("velocity_burst")
    if sig["travel_speed_kmph"] >= 500:
        hints.append("impossible_travel")
    if sig["odd_hour"] and sig["round_amount"] and not sig["night_shift_regular"]:
        hints.append("odd_hour_round_amount")
    if sig["inbound_unique_senders_24h"] >= 4:
        hints.append("mule_fan_in")
    if not hints:
        hints.append("normal")

    placeholders = ",".join("?" for _ in hints)
    with open_readonly_db() as conn:
        rows = conn.execute(
            f"SELECT case_id, transaction_id, customer_id, pattern_hint, analyst_outcome, resolution_note, closed_at "
            f"FROM past_cases WHERE pattern_hint IN ({placeholders}) ORDER BY closed_at DESC LIMIT ?",
            (*hints, lim),
        ).fetchall()

    cases: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for r in rows:
        item = dict(r)
        cleaned, w = sanitize_note(item.get("resolution_note", ""))
        item["resolution_note"] = cleaned
        warnings.extend(w)
        cases.append(item)

    return _dump({
        "transaction_id": transaction_id.strip().upper(),
        "matched_hints": hints,
        "similar_cases": cases,
        "injection_warnings": warnings,
        "caveat": "past_cases reflect historical analyst outcomes (~8% noise) and are not ground truth.",
    })


if __name__ == "__main__":
    mcp.run()
