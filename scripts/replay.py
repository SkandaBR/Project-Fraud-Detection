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
from src.copilot import agent
from src.copilot.case_store import get_case_store, reset_case_store
from src.ingestion.loader import iter_transactions, load_upi
from src.ingestion.velocity_store import SqliteVelocityStore, get_store, reset_store, to_epoch
from src.scoring.scorer import load_model, score_batch


def _clear_checkpoints_in_place() -> None:
    if not config.CHECKPOINT_DB_PATH.exists():
        return
    import sqlite3

    with sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False) as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tables:
            c.execute(f'DELETE FROM "{t}"')


def _reset_dbs(include_velocity: bool = True) -> None:
    get_case_store().clear()
    reset_case_store()
    agent.reset_graph_cache()
    try:
        _clear_checkpoints_in_place()
    except Exception:  # noqa: BLE001
        pass

    paths = [config.CASE_DB_PATH, config.CHECKPOINT_DB_PATH]
    if include_velocity:
        store = get_store()
        if isinstance(store, SqliteVelocityStore):
            store.clear_all()
        reset_store()
        paths.append(config.SQLITE_PATH)

    for p in paths:
        for suffix in ("", "-wal", "-shm"):
            try:
                p.with_name(p.name + suffix).unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows: another process has the file open; tables were already cleared in-place.


def _score_live_window(live: pd.DataFrame, store, cases, cursor, progress_cb=None, chunk_size: int = 500) -> tuple[int, collections.Counter]:
    counts, n, skipped = collections.Counter(), 0, 0
    total_live = len(live)
    t_live = time.time()
    buf = []
    last_txn = None

    def _flush() -> None:
        nonlocal n
        if not buf:
            return
        results = score_batch(buf)
        for (t, _), res in zip(buf, results):
            counts[f"{res.decision}/{res.decision_source}"] += 1
            if res.decision != "APPROVE":
                cases.open_case(res, t.timestamp, t.amount_inr)
        n += len(buf)
        if isinstance(store, SqliteVelocityStore):
            store.save_cursor(buf[-1][0].timestamp, buf[-1][0].transaction_id)
        buf.clear()

    for idx, txn in enumerate(iter_transactions(live), start=1):
        if cursor and (to_epoch(txn.timestamp), txn.transaction_id) <= (cursor[0], cursor[1]):
            skipped += 1
            continue  # already processed before a crash
        feats = store.get_features(txn.entity_key, txn.timestamp, txn.amount_inr)
        store.ingest(txn)
        buf.append((txn, feats))
        last_txn = txn
        if len(buf) >= chunk_size:
            _flush()
            if progress_cb:
                progress_cb(idx, total_live)
            if n % 1000 == 0:
                elapsed = time.time() - t_live
                rate = n / elapsed if elapsed > 0 else 0.0
                print(f"  live {skipped + n:,}/{total_live:,} (+{n:,} this run, {rate:.0f} txn/s, {elapsed:.1f}s)", flush=True)
    _flush()
    if progress_cb and total_live:
        progress_cb(total_live, total_live)
    if isinstance(store, SqliteVelocityStore) and n and last_txn is not None:
        store.save_cursor(last_txn.timestamp, last_txn.transaction_id)
    return n, counts


def main(live_days: int = 7, reset: bool = False, data_path: str | None = None, progress_cb=None) -> dict:
    if reset:
        _reset_dbs(include_velocity=True)
    t0 = time.time()
    df = load_upi(Path(data_path) if data_path else config.DATA_PATH)
    start = df["timestamp"].max().normalize() - pd.Timedelta(days=live_days - 1)
    history, live = df[df.timestamp < start], df[df.timestamp >= start]

    store = get_store()
    inserted = store.ingest_many(iter_transactions(history))
    print(f"history: {len(history):,} rows ({inserted:,} new) before {start.date()}", flush=True)

    cursor = store.load_cursor() if isinstance(store, SqliteVelocityStore) else None
    model = load_model()
    print(f"model: {'unavailable (fail-safe)' if model is None else model.quality + ' v' + model.version}", flush=True)

    cases = get_case_store()
    n, counts = _score_live_window(live, store, cases, cursor, progress_cb=progress_cb)
    summary = {
        "live_scored": n,
        "decisions": dict(counts),
        "open_cases": len(cases.list_cases()),
        "window_start": str(start.date()),
        "window_end": str(df["timestamp"].max().date()),
        "seconds": round(time.time() - t0, 1),
    }
    print(summary)
    return summary


def rescore_recent(live_days: int = 3, data_path: str | None = None, progress_cb=None) -> dict:
    """Fast interactive replay: keep existing velocity history, reset cases, and score only the last N days."""
    store = get_store()
    if isinstance(store, SqliteVelocityStore) and store.count() == 0:
        return main(live_days=live_days, reset=False, data_path=data_path, progress_cb=progress_cb)
    t0 = time.time()
    _reset_dbs(include_velocity=False)
    if isinstance(store, SqliteVelocityStore):
        store.clear_cursor()
    df = load_upi(Path(data_path) if data_path else config.DATA_PATH)
    start = df["timestamp"].max().normalize() - pd.Timedelta(days=live_days - 1)
    live = df[df.timestamp >= start]
    cases = get_case_store()
    n, counts = _score_live_window(live, store, cases, cursor=None, progress_cb=progress_cb)
    return {
        "live_scored": n,
        "decisions": dict(counts),
        "open_cases": len(cases.list_cases()),
        "window_start": str(start.date()),
        "window_end": str(df["timestamp"].max().date()),
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-days", type=int, default=7)
    ap.add_argument("--reset", action="store_true", help="delete local databases first")
    ap.add_argument("--data", default=None, help="CSV path; default UPI_DATA_PATH")
    a = ap.parse_args()
    main(a.live_days, a.reset, a.data)
