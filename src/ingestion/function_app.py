"""Module 1 HTTP API — Azure Functions Python v2 decorator model.

GET  /api/features/{entity_key}?as_of=<ISO>&amount=<float>
POST /api/ingest              body: Transaction JSON
GET  /api/transactions/{transaction_id}
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: contracts/, src/

import azure.functions as func  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from contracts.schemas import Transaction  # noqa: E402
from src.ingestion.velocity_store import get_store  # noqa: E402

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)


def _json(body: str, status: int = 200) -> func.HttpResponse:
    return func.HttpResponse(body, status_code=status, mimetype="application/json")


@app.route(route="ingest", methods=["POST"])
def ingest(req: func.HttpRequest) -> func.HttpResponse:
    try:
        txn = Transaction.model_validate_json(req.get_body())
    except ValidationError as exc:
        return _json(exc.json(), 422)
    return _json(get_store().ingest(txn).model_dump_json())


@app.route(route="features/{entity_key}", methods=["GET"])
def features(req: func.HttpRequest) -> func.HttpResponse:
    entity_key = req.route_params["entity_key"]
    try:
        as_of = datetime.fromisoformat(req.params["as_of"])
        amount = float(req.params.get("amount", "0"))
    except (KeyError, ValueError):
        return _json('{"error": "as_of (ISO datetime) is required; amount must be a number"}', 400)
    return _json(get_store().get_features(entity_key, as_of, amount).model_dump_json())


@app.route(route="transactions/{transaction_id}", methods=["GET"])
def transaction(req: func.HttpRequest) -> func.HttpResponse:
    txn = get_store().get_transaction(req.route_params["transaction_id"])
    return _json(txn.model_dump_json()) if txn else _json('{"error": "not found"}', 404)
