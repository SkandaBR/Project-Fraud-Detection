"""Service clients. SERVICE_MODE=local calls modules in-process (MVP);
SERVICE_MODE=http calls the deployed Azure Functions with retries (P4)."""
from __future__ import annotations

import urllib.parse
import urllib.request
from datetime import datetime
from typing import List, Optional

from contracts.schemas import ScoreRequest, ScoreResponse, Transaction, VelocityFeatures
from src.common import config
from src.common.resilience import retry


@retry(attempts=3)
def _http(method: str, url: str, body: Optional[str] = None) -> Optional[str]:
    req = urllib.request.Request(url, data=body.encode() if body else None, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 - URLs come from config
            return r.read().decode()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def fetch_transaction(transaction_id: str) -> Optional[Transaction]:
    if config.SERVICE_MODE == "http":
        raw = _http("GET", f"{config.INGESTION_URL}/api/transactions/{urllib.parse.quote(transaction_id)}")
        return Transaction.model_validate_json(raw) if raw else None
    from src.ingestion.velocity_store import get_store

    return get_store().get_transaction(transaction_id)


def fetch_features(entity_key: str, as_of: datetime, amount: float) -> VelocityFeatures:
    if config.SERVICE_MODE == "http":
        q = urllib.parse.urlencode({"as_of": as_of.isoformat(), "amount": amount})
        raw = _http("GET", f"{config.INGESTION_URL}/api/features/{urllib.parse.quote(entity_key, safe='')}?{q}")
        return VelocityFeatures.model_validate_json(raw)
    from src.ingestion.velocity_store import get_store

    return get_store().get_features(entity_key, as_of, amount)


def fetch_history(entity_key: str, before: datetime, limit: int) -> List[Transaction]:
    from src.ingestion.velocity_store import get_store  # history endpoint: add to M1 API when needed

    return get_store().get_entity_history(entity_key, before, limit)


def fetch_score(txn: Transaction) -> ScoreResponse:
    if config.SERVICE_MODE == "http":
        raw = _http("POST", f"{config.SCORING_URL}/api/score", ScoreRequest(transaction=txn).model_dump_json())
        return ScoreResponse.model_validate_json(raw)
    from src.scoring.scorer import score

    return score(txn, fetch_features(txn.entity_key, txn.timestamp, txn.amount_inr))


__all__ = ["fetch_transaction", "fetch_features", "fetch_history", "fetch_score"]
