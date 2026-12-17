"""Velocity store: entity state + point-in-time features.

Backends (VELOCITY_BACKEND):
  * sqlite — local MVP, zero setup.
  * cosmos — Azure Cosmos DB Free tier (container partitioned by /entity_key).

Zero-leakage rule (approach.md): every aggregate uses ONLY rows with ts < current ts.
The same formula (`features_from_aggregates`) is used online and offline, and
tests/test_leakage.py proves both paths give identical numbers.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Protocol

import numpy as np
import pandas as pd

from contracts.schemas import IngestResponse, Transaction, VelocityFeatures
from src.common import config
from src.common.resilience import retry

HOUR = 3600
DAY = 24 * HOUR
MIN_PRIORS_FOR_ZSCORE = 5


def to_epoch(ts: datetime) -> int:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return int(ts.timestamp())


@dataclass
class Aggregates:
    count_1h: int
    count_24h: int
    sum_24h: float
    prior_count: int
    prior_sum: float
    prior_sumsq: float


def features_from_aggregates(entity_key: str, as_of: datetime, amount: float, agg: Aggregates) -> VelocityFeatures:
    """Single feature formula shared by the online store and offline training."""
    z = 0.0
    if agg.prior_count >= MIN_PRIORS_FOR_ZSCORE:
        mean = agg.prior_sum / agg.prior_count
        var = max(agg.prior_sumsq / agg.prior_count - mean * mean, 0.0)
        std = math.sqrt(var)
        if std > 1e-9:
            z = (amount - mean) / std
    return VelocityFeatures(
        entity_key=entity_key,
        as_of=as_of,
        txn_count_1h=int(agg.count_1h),
        txn_count_24h=int(agg.count_24h),
        amt_sum_24h=round(float(agg.sum_24h), 2),
        prior_txn_count=int(agg.prior_count),
        amt_zscore_entity=round(float(z), 4),
    )


class VelocityStore(Protocol):
    def ingest(self, txn: Transaction) -> IngestResponse: ...
    def ingest_many(self, txns: Iterable[Transaction]) -> int: ...
    def get_transaction(self, transaction_id: str) -> Optional[Transaction]: ...
    def get_features(self, entity_key: str, as_of: datetime, amount: float) -> VelocityFeatures: ...
    def get_entity_history(self, entity_key: str, before: datetime, limit: int = 20) -> List[Transaction]: ...


# --------------------------------------------------------------------------- #
# SQLite backend (local MVP)
# --------------------------------------------------------------------------- #
class SqliteVelocityStore:
    def __init__(self, path: Path = config.SQLITE_PATH):
        self.path = Path(path)
        self._local = threading.local()
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS txns (
                    transaction_id TEXT PRIMARY KEY,
                    entity_key TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    payload TEXT NOT NULL)"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS ix_entity_ts ON txns(entity_key, ts)")
            c.execute("CREATE TABLE IF NOT EXISTS replay_cursor (id INTEGER PRIMARY KEY CHECK (id=1), last_ts INTEGER, last_id TEXT)")

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def clear_cursor(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM replay_cursor")

    def clear_all(self) -> None:
        """Delete all transactions and replay cursor in-place (safe on Windows when DB file is open)."""
        with self._conn() as c:
            c.execute("DELETE FROM txns")
            c.execute("DELETE FROM replay_cursor")

    @staticmethod
    def _row(txn: Transaction) -> tuple:
        return (txn.transaction_id, txn.entity_key, to_epoch(txn.timestamp), txn.amount_inr, txn.model_dump_json())

    def ingest(self, txn: Transaction) -> IngestResponse:
        """Idempotent: re-ingesting the same transaction_id is a no-op (replay-safe)."""
        with self._conn() as c:
            cur = c.execute("INSERT OR IGNORE INTO txns VALUES (?,?,?,?,?)", self._row(txn))
        return IngestResponse(transaction_id=txn.transaction_id, entity_key=txn.entity_key, inserted=cur.rowcount == 1)

    def ingest_many(self, txns: Iterable[Transaction]) -> int:
        rows = [self._row(t) for t in txns]
        with self._conn() as c:
            before = c.total_changes
            c.executemany("INSERT OR IGNORE INTO txns VALUES (?,?,?,?,?)", rows)
            return c.total_changes - before

    def save_cursor(self, last_ts: datetime, last_id: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO replay_cursor VALUES (1, ?, ?)", (to_epoch(last_ts), last_id))

    def load_cursor(self) -> Optional[tuple]:
        row = self._conn().execute("SELECT last_ts, last_id FROM replay_cursor WHERE id=1").fetchone()
        return tuple(row) if row else None

    def count(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM txns").fetchone()[0]

    def get_transaction(self, transaction_id: str) -> Optional[Transaction]:
        row = self._conn().execute("SELECT payload FROM txns WHERE transaction_id=?", (transaction_id,)).fetchone()
        return Transaction.model_validate_json(row[0]) if row else None

    def _aggregates(self, entity_key: str, t: int) -> Aggregates:
        c = self._conn()
        n1 = c.execute(
            "SELECT COUNT(*) FROM txns WHERE entity_key=? AND ts>=? AND ts<?", (entity_key, t - HOUR, t)
        ).fetchone()[0]
        n24, s24 = c.execute(
            "SELECT COUNT(*), COALESCE(SUM(amount),0) FROM txns WHERE entity_key=? AND ts>=? AND ts<?",
            (entity_key, t - DAY, t),
        ).fetchone()
        n, s, q = c.execute(
            "SELECT COUNT(*), COALESCE(SUM(amount),0), COALESCE(SUM(amount*amount),0) FROM txns WHERE entity_key=? AND ts<?",
            (entity_key, t),
        ).fetchone()
        return Aggregates(n1, n24, s24, n, s, q)

    def get_features(self, entity_key: str, as_of: datetime, amount: float) -> VelocityFeatures:
        return features_from_aggregates(entity_key, as_of, amount, self._aggregates(entity_key, to_epoch(as_of)))

    def get_entity_stats(self, entity_key: str, before: Optional[datetime] = None) -> dict:
        """Return prior count, mean, std, min, and max amounts for `entity_key` (strictly before `before` if set)."""
        c = self._conn()
        if before is not None:
            row = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(amount),0), COALESCE(SUM(amount*amount),0), MIN(amount), MAX(amount) "
                "FROM txns WHERE entity_key=? AND ts<?",
                (entity_key, to_epoch(before)),
            ).fetchone()
        else:
            row = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(amount),0), COALESCE(SUM(amount*amount),0), MIN(amount), MAX(amount) "
                "FROM txns WHERE entity_key=?",
                (entity_key,),
            ).fetchone()
        n, s, q, lo, hi = int(row[0]), float(row[1]), float(row[2]), row[3], row[4]
        mean = s / n if n > 0 else 0.0
        var = max(q / n - mean * mean, 0.0) if n > 0 else 0.0
        std = math.sqrt(var)
        return {
            "entity_key": entity_key,
            "prior_count": n,
            "mean": round(mean, 2),
            "std": round(std, 2),
            "raw_mean": mean,
            "raw_std": std,
            "min": round(float(lo), 2) if lo is not None else 0.0,
            "max": round(float(hi), 2) if hi is not None else 0.0,
        }

    def get_entity_history(self, entity_key: str, before: datetime, limit: int = 20) -> List[Transaction]:
        rows = self._conn().execute(
            "SELECT payload FROM txns WHERE entity_key=? AND ts<? ORDER BY ts DESC LIMIT ?",
            (entity_key, to_epoch(before), int(limit)),
        ).fetchall()
        return [Transaction.model_validate_json(r[0]) for r in rows]


# --------------------------------------------------------------------------- #
# Cosmos DB backend (Azure Free tier). Same contract, same formula.
# --------------------------------------------------------------------------- #
class CosmosVelocityStore:  # pragma: no cover - needs a live Cosmos account
    def __init__(self) -> None:
        from azure.cosmos import CosmosClient, PartitionKey

        client = CosmosClient(config.COSMOS_ENDPOINT, credential=config.COSMOS_KEY)
        db = client.create_database_if_not_exists(config.COSMOS_DATABASE)
        self.txns = db.create_container_if_not_exists("transactions", partition_key=PartitionKey(path="/entity_key"))

    @retry(attempts=3)
    def ingest(self, txn: Transaction) -> IngestResponse:
        doc = json.loads(txn.model_dump_json())
        doc.update(id=txn.transaction_id, entity_key=txn.entity_key, ts=to_epoch(txn.timestamp))
        self.txns.upsert_item(doc)  # upsert keyed by id => idempotent replay
        return IngestResponse(transaction_id=txn.transaction_id, entity_key=txn.entity_key, inserted=True)

    def ingest_many(self, txns: Iterable[Transaction]) -> int:
        return sum(1 for t in txns if self.ingest(t))

    @retry(attempts=3)
    def _agg(self, entity_key: str, lo: int, hi: int) -> tuple:
        q = (
            "SELECT COUNT(1) AS n, SUM(c.amount_inr) AS s, SUM(c.amount_inr * c.amount_inr) AS q "
            "FROM c WHERE c.entity_key=@e AND c.ts>=@lo AND c.ts<@hi"
        )
        params = [{"name": "@e", "value": entity_key}, {"name": "@lo", "value": lo}, {"name": "@hi", "value": hi}]
        r = list(self.txns.query_items(q, parameters=params, partition_key=entity_key))[0]
        return r.get("n", 0) or 0, r.get("s", 0) or 0.0, r.get("q", 0) or 0.0

    def get_features(self, entity_key: str, as_of: datetime, amount: float) -> VelocityFeatures:
        t = to_epoch(as_of)
        n1, _, _ = self._agg(entity_key, t - HOUR, t)
        n24, s24, _ = self._agg(entity_key, t - DAY, t)
        n, s, q = self._agg(entity_key, 0, t)
        return features_from_aggregates(entity_key, as_of, amount, Aggregates(n1, n24, s24, n, s, q))

    def get_transaction(self, transaction_id: str) -> Optional[Transaction]:
        q = "SELECT * FROM c WHERE c.id=@id"
        items = list(self.txns.query_items(q, parameters=[{"name": "@id", "value": transaction_id}], enable_cross_partition_query=True))
        return Transaction.model_validate({k: items[0][k] for k in Transaction.model_fields}) if items else None

    def get_entity_history(self, entity_key: str, before: datetime, limit: int = 20) -> List[Transaction]:
        q = "SELECT TOP @n * FROM c WHERE c.entity_key=@e AND c.ts<@t ORDER BY c.ts DESC"
        params = [{"name": "@n", "value": int(limit)}, {"name": "@e", "value": entity_key}, {"name": "@t", "value": to_epoch(before)}]
        return [Transaction.model_validate({k: d[k] for k in Transaction.model_fields}) for d in self.txns.query_items(q, parameters=params, partition_key=entity_key)]


_store: Optional[VelocityStore] = None


def get_store() -> VelocityStore:
    global _store
    if _store is None:
        _store = CosmosVelocityStore() if config.VELOCITY_BACKEND == "cosmos" else SqliteVelocityStore()
    return _store


def reset_store() -> None:
    """Close and clear the cached velocity store singleton (safe for DB resets)."""
    global _store
    if isinstance(_store, SqliteVelocityStore):
        _store.close()
    _store = None


# --------------------------------------------------------------------------- #
# Offline (training) features — vectorised, identical semantics to the store.
# --------------------------------------------------------------------------- #
def compute_features_offline(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with velocity columns, using only strictly-earlier rows per entity."""
    out = df.copy()
    ts = out["timestamp"].map(lambda x: to_epoch(x.to_pydatetime())).to_numpy(dtype=np.int64)
    amt = out["amount_inr"].to_numpy(dtype=float)
    cols = {k: np.zeros(len(out)) for k in ["txn_count_1h", "txn_count_24h", "amt_sum_24h", "prior_txn_count", "amt_zscore_entity"]}

    for _, idx in out.groupby("entity_key", sort=False).indices.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(ts[idx], kind="mergesort")]
        t, a = ts[order], amt[order]
        csum = np.concatenate([[0.0], np.cumsum(a)])
        csq = np.concatenate([[0.0], np.cumsum(a * a)])
        prior = np.searchsorted(t, t, side="left")          # rows with ts < t
        lo1 = np.searchsorted(t, t - HOUR, side="left")      # rows with ts >= t-1h
        lo24 = np.searchsorted(t, t - DAY, side="left")
        n1, n24 = prior - lo1, prior - lo24
        s24 = csum[prior] - csum[lo24]
        s, q = csum[prior], csq[prior]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(prior > 0, s / np.maximum(prior, 1), 0.0)
            var = np.maximum(np.where(prior > 0, q / np.maximum(prior, 1), 0.0) - mean**2, 0.0)
            std = np.sqrt(var)
            z = np.where((prior >= MIN_PRIORS_FOR_ZSCORE) & (std > 1e-9), (a - mean) / np.where(std > 1e-9, std, 1), 0.0)
        cols["txn_count_1h"][order] = n1
        cols["txn_count_24h"][order] = n24
        cols["amt_sum_24h"][order] = np.round(s24, 2)
        cols["prior_txn_count"][order] = prior
        cols["amt_zscore_entity"][order] = np.round(z, 4)

    for k, v in cols.items():
        out[k] = v
    return out
