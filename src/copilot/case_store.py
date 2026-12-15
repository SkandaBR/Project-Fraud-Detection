"""Case store = long-term memory (architecture.md P6) + SAR idempotency (P10) + L5 approval.

Rule-based writes only: case decisions, investigation reports, analyst approvals.
SQLite for the MVP; mirror these two tables as Cosmos containers in Azure.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from contracts.schemas import InvestigateResponse, SARApproval, ScoreResponse
from src.common import config


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def case_id_for(transaction_id: str) -> str:
    return f"CASE-{transaction_id}"


class CaseStore:
    def __init__(self, path: Path = config.CASE_DB_PATH):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY, transaction_id TEXT UNIQUE NOT NULL,
                    txn_time TEXT, amount_inr REAL, decision TEXT, decision_source TEXT,
                    fraud_score REAL, rule_ids TEXT, status TEXT NOT NULL DEFAULT 'OPEN',
                    score_json TEXT, report_json TEXT, created_at TEXT, updated_at TEXT);
                CREATE TABLE IF NOT EXISTS sar_submissions (
                    idempotency_key TEXT PRIMARY KEY, case_id TEXT NOT NULL, version INTEGER NOT NULL,
                    analyst_id TEXT NOT NULL, approved_at TEXT NOT NULL, narrative TEXT, note TEXT);
                """
            )

    def open_case(self, score: ScoreResponse, txn_time: datetime, amount: float) -> str:
        cid = case_id_for(score.transaction_id)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO cases(case_id, transaction_id, txn_time, amount_inr, decision, decision_source, "
                "fraud_score, rule_ids, score_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (cid, score.transaction_id, txn_time.isoformat(), amount, score.decision, score.decision_source,
                 score.fraud_score, ",".join(h.rule_id for h in score.rule_hits), score.model_dump_json(), _now(), _now()),
            )
        return cid

    def list_cases(self, status: Optional[str] = None, limit: int = 500) -> List[dict]:
        q, args = "SELECT * FROM cases", []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY CASE decision WHEN 'BLOCK' THEN 0 ELSE 1 END, txn_time DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self._conn.execute(q, args).fetchall()]

    def get_case(self, case_id: str) -> Optional[dict]:
        r = self._conn.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        return dict(r) if r else None

    def save_report(self, resp: InvestigateResponse) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE cases SET report_json=?, status=CASE WHEN status='OPEN' THEN 'INVESTIGATED' ELSE status END, "
                "updated_at=? WHERE case_id=?",
                (resp.model_dump_json(), _now(), resp.case_id),
            )

    def approve_sar(self, approval: SARApproval, narrative: str) -> dict:
        """L5: only an explicit human approval files a SAR. Idempotent per (case, version)."""
        case = self.get_case(approval.case_id)
        if case is None:
            raise ValueError(f"Unknown case {approval.case_id}")
        if not approval.approve:
            with self._lock, self._conn:
                self._conn.execute("UPDATE cases SET status='CLOSED_NO_ACTION', updated_at=? WHERE case_id=?", (_now(), approval.case_id))
            return {"status": "CLOSED_NO_ACTION", "duplicate": False}
        existing = self._conn.execute("SELECT idempotency_key, version FROM sar_submissions WHERE case_id=? AND narrative=?", (approval.case_id, narrative)).fetchone()
        if existing:  # same narrative approved twice (double-click, retry after crash) => no second filing
            return {"status": "SAR_APPROVED", "duplicate": True, "idempotency_key": existing[0]}
        version = 1 + self._conn.execute("SELECT COUNT(*) FROM sar_submissions WHERE case_id=?", (approval.case_id,)).fetchone()[0]
        key = f"{approval.case_id}:v{version}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO sar_submissions VALUES (?,?,?,?,?,?,?)",
                (key, approval.case_id, version, approval.analyst_id, _now(), narrative, approval.note),
            )
            self._conn.execute("UPDATE cases SET status='SAR_APPROVED', updated_at=? WHERE case_id=?", (_now(), approval.case_id))
        return {"status": "SAR_APPROVED", "duplicate": False, "idempotency_key": key}

    def sar_submissions(self, case_id: str) -> List[dict]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM sar_submissions WHERE case_id=? ORDER BY version", (case_id,)).fetchall()]

    def stats(self) -> dict:
        rows = self._conn.execute("SELECT decision, status, COUNT(*) n FROM cases GROUP BY decision, status").fetchall()
        return {f"{r['decision']}/{r['status']}": r["n"] for r in rows}

    def clear(self) -> None:
        """Delete all cases and SAR filings in-place (safe on Windows when DB file is open)."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sar_submissions")
            self._conn.execute("DELETE FROM cases")


_store: Optional[CaseStore] = None


def get_case_store() -> CaseStore:
    global _store
    if _store is None:
        _store = CaseStore()
    return _store


def reset_case_store() -> None:
    """Close and clear the cached case store singleton (safe for DB resets)."""
    global _store
    if _store is not None:
        _store._conn.close()
        _store = None


__all__ = ["CaseStore", "get_case_store", "reset_case_store", "case_id_for"]
