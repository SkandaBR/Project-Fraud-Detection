"""Replay the UPI dataset chronologically through Module 1 → Module 2 and open cases.

    python -m scripts.replay                       # history bulk-loaded, last 7 days scored live
    python -m scripts.replay --live-days 3 --reset

1. Bulk-ingest everything before the live window (idempotent: INSERT OR IGNORE).
2. For each live transaction, in TransactionDT order: features (point-in-time) → score → ingest.
3. REVIEW / BLOCK decisions open a case for the copilot. A replay cursor is saved so a crash
   resumes without double-counting (architecture.md P10).
"""
from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import pandas as pd

from src.common import config
from src.copilot.case_store import get_case_store
from src.ingestion.loader import iter_transactions, load_upi
from src.ingestion.velocity_store import SqliteVelocityStore, get_store, to_epoch
from src.scoring.scorer import load_model, score


def main(live_days: int = 7, reset: bool = False, data_path: str | None = None) -> dict:
    if reset:
        for p in (config.SQLITE_PATH, config.CASE_DB_PATH, config.CHECKPOINT_DB_PATH):
            for suffix in ("", "-wal", "-shm"):
                p.with_name(p.name + suffix).unlink(missing_ok=True)
    t0 = time.time()
    df = load_upi(Path(data_path) if data_path else config.DATA_PATH)
    start = df["timestamp"].max().normalize() - pd.Timedelta(days=live_days - 1)
    history, live = df[df.timestamp < start], df[df.timestamp >= start]

    store = get_store()
    inserted = store.ingest_many(iter_transactions(history))
    print(f"history: {len(history):,} rows ({inserted:,} new) before {start.date()}")

    cursor = store.load_cursor() if isinstance(store, SqliteVelocityStore) else None
    model = load_model()
    print(f"model: {'unavailable (fail-safe)' if model is None else model.quality + ' v' + model.version}")

    cases, counts, n = get_case_store(), collections.Counter(), 0
    for txn in iter_transactions(live):
        if cursor and (to_epoch(txn.timestamp), txn.transaction_id) <= (cursor[0], cursor[1]):
            continue  # already processed before a crash
        feats = store.get_features(txn.entity_key, txn.timestamp, txn.amount_inr)
        res = score(txn, feats)
        store.ingest(txn)
        counts[f"{res.decision}/{res.decision_source}"] += 1
        if res.decision != "APPROVE":
            cases.open_case(res, txn.timestamp, txn.amount_inr)
        n += 1
        if isinstance(store, SqliteVelocityStore) and n % 500 == 0:
            store.save_cursor(txn.timestamp, txn.transaction_id)
    if isinstance(store, SqliteVelocityStore) and n:
        store.save_cursor(txn.timestamp, txn.transaction_id)
    summary = {"live_scored": n, "decisions": dict(counts), "open_cases": len(cases.list_cases()), "seconds": round(time.time() - t0, 1)}
    print(summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-days", type=int, default=7)
    ap.add_argument("--reset", action="store_true", help="delete local databases first")
    ap.add_argument("--data", default=None, help="CSV path; default UPI_DATA_PATH")
    a = ap.parse_args()
    main(a.live_days, a.reset, a.data)
