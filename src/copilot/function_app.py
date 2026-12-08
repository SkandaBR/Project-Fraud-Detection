"""Module 3 HTTP API — Azure Functions Python v2 decorator model.

POST /api/investigate      body: InvestigateRequest  -> InvestigateResponse
POST /api/sar/approve      body: SARApproval         -> filing status (L5 human approval, idempotent)
POST /api/investigate/resume?case_id=...              -> continue a crashed run from its checkpoint
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import azure.functions as func  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from contracts.schemas import InvestigateRequest, InvestigateResponse, SARApproval  # noqa: E402
from src.copilot.agent import RateLimitExceeded, investigate, resume  # noqa: E402
from src.copilot.case_store import get_case_store  # noqa: E402

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)


def _json(obj, status: int = 200) -> func.HttpResponse:
    body = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return func.HttpResponse(body, status_code=status, mimetype="application/json")


@app.route(route="investigate", methods=["POST"])
def investigate_http(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = InvestigateRequest.model_validate_json(req.get_body())
        return _json(investigate(body).model_dump_json())
    except ValidationError as exc:
        return _json(exc.json(), 422)
    except RateLimitExceeded as exc:
        return _json({"error": str(exc)}, 429)
    except LookupError as exc:
        return _json({"error": str(exc)}, 404)


@app.route(route="investigate/resume", methods=["POST"])
def resume_http(req: func.HttpRequest) -> func.HttpResponse:
    resp = resume(req.params.get("case_id", ""))
    return _json(resp.model_dump_json()) if resp else _json({"status": "nothing to resume"})


@app.route(route="sar/approve", methods=["POST"])
def approve_sar_http(req: func.HttpRequest) -> func.HttpResponse:
    try:
        approval = SARApproval.model_validate_json(req.get_body())
    except ValidationError as exc:
        return _json(exc.json(), 422)
    case = get_case_store().get_case(approval.case_id)
    if not case or not case.get("report_json"):
        return _json({"error": "Investigate the case before approving a SAR."}, 409)
    sar = InvestigateResponse.model_validate_json(case["report_json"]).sar_draft
    if approval.approve and sar is None:
        return _json({"error": "No SAR draft exists for this case."}, 409)
    return _json(get_case_store().approve_sar(approval, sar.narrative if sar else ""))
