"""Module 2 HTTP API — Azure Functions Python v2 decorator model.

POST /api/score   body: ScoreRequest JSON -> ScoreResponse JSON
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import azure.functions as func  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from contracts.schemas import ScoreRequest  # noqa: E402
from src.common.clients import fetch_features  # noqa: E402
from src.scoring.scorer import score  # noqa: E402

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)


@app.route(route="score", methods=["POST"])
def score_txn(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = ScoreRequest.model_validate_json(req.get_body())
    except ValidationError as exc:
        return func.HttpResponse(exc.json(), status_code=422, mimetype="application/json")
    txn = body.transaction
    feats = body.features or fetch_features(txn.entity_key, txn.timestamp, txn.amount_inr)
    return func.HttpResponse(score(txn, feats).model_dump_json(), mimetype="application/json")
