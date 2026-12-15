"""Approval queue: `propose_action` writes ONLY PENDING proposals; human uses `decide_action`."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from nbfc_assistant import config


def _conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.queue_db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS approval_queue (
            proposal_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            triage_provider TEXT NOT NULL,
            route TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            risk_score REAL NOT NULL,
            proposed_action TEXT NOT NULL,
            status TEXT NOT NULL,
            case_note_json TEXT,
            tool_trace_json TEXT,
            critic_json TEXT,
            analyst_id TEXT,
            final_action TEXT,
            analyst_note TEXT,
            created_at TEXT NOT NULL,
            decided_at TEXT
        );
        CREATE TABLE IF NOT EXISTS decision_audit (
            audit_id TEXT PRIMARY KEY,
            proposal_id TEXT NOT NULL,
            analyst_id TEXT NOT NULL,
            decision TEXT NOT NULL,
            final_action TEXT NOT NULL,
            rationale TEXT NOT NULL,
            decided_at TEXT NOT NULL
        );
        """
    )
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def propose_action(
    transaction_id: str,
    customer_id: str,
    triage_provider: str,
    route: str,
    risk_level: str,
    risk_score: float,
    proposed_action: str,
    case_note: Optional[dict] = None,
    tool_trace: Optional[list] = None,
    critic: Optional[dict] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Create a PENDING human-approval proposal. Never executes or approves any action."""
    pid = f"PROP-{uuid.uuid4().hex[:10].upper()}"
    with _conn(db_path) as conn:
        conn.execute(
            "INSERT INTO approval_queue VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                pid,
                transaction_id,
                customer_id,
                triage_provider,
                route,
                risk_level,
                float(risk_score),
                proposed_action,
                "PENDING",
                json.dumps(case_note, default=str) if case_note else None,
                json.dumps(tool_trace, default=str) if tool_trace else "[]",
                json.dumps(critic, default=str) if critic else None,
                None,
                None,
                None,
                _now(),
                None,
            ),
        )
    return pid


def decide_action(
    proposal_id: str,
    analyst_id: str,
    decision: str,
    override_action: Optional[str] = None,
    rationale: str = "",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Human analyst approves or overrides a PENDING proposal."""
    dec = decision.strip().upper()
    if dec not in ("APPROVE", "OVERRIDE"):
        raise ValueError("decision must be 'APPROVE' or 'OVERRIDE'.")
    if dec == "OVERRIDE" and not override_action:
        raise ValueError("override_action is required when decision is 'OVERRIDE'.")

    with _conn(db_path) as conn:
        row = conn.execute("SELECT * FROM approval_queue WHERE proposal_id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise LookupError(f"Unknown proposal_id {proposal_id}")
        if row["status"] != "PENDING":
            raise ValueError(f"Proposal {proposal_id} is already finalized ({row['status']}).")

        final_action = row["proposed_action"] if dec == "APPROVE" else override_action
        new_status = "APPROVED" if dec == "APPROVE" else "OVERRIDDEN"
        ts = _now()
        conn.execute(
            "UPDATE approval_queue SET status=?, analyst_id=?, final_action=?, analyst_note=?, decided_at=? WHERE proposal_id=?",
            (new_status, analyst_id, final_action, rationale, ts, proposal_id),
        )
        conn.execute(
            "INSERT INTO decision_audit VALUES (?,?,?,?,?,?,?)",
            (f"AUD-{uuid.uuid4().hex[:10].upper()}", proposal_id, analyst_id, dec, final_action, rationale, ts),
        )
    return {
        "proposal_id": proposal_id,
        "status": new_status,
        "final_action": final_action,
        "analyst_id": analyst_id,
        "decided_at": ts,
    }


def get_proposal(proposal_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    with _conn(db_path) as conn:
        row = conn.execute("SELECT * FROM approval_queue WHERE proposal_id = ?", (proposal_id,)).fetchone()
    return dict(row) if row else None


def list_proposals(status: Optional[str] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    with _conn(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM approval_queue WHERE status = ? ORDER BY created_at DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM approval_queue ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]
