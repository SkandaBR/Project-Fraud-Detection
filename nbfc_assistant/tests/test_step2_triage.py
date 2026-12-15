"""Step 2 tests: deterministic risk arithmetic, RuleTriage, and JevTriage (Score + Choice)."""
from __future__ import annotations

import json
import sqlite3

import httpx2
import pytest
from typesafe_sdk import RetryPolicy, TypeSafeClient

from nbfc_assistant.risk_engine import compute_risk_signals
from nbfc_assistant.triage import JevTriage, RuleTriage


def test_compute_risk_signals_t1042(generated_dbs):
    sig = compute_risk_signals("T-1042", db_path=generated_dbs["tx_db"])
    assert sig["customer_id"] == "C-221"
    assert sig["amount_inr"] == 85000.0
    assert sig["amount_vs_avg_ratio"] == pytest.approx(8.5, abs=0.3)
    assert sig["payee_age_hours"] == 2.0
    assert sig["device_age_minutes"] == 18.0
    assert sig["odd_hour"] is True
    assert sig["risk_level"] == "HIGH"
    assert sig["risk_score"] >= 0.65


def test_rule_triage_routes_t1042_to_investigate(generated_dbs):
    res = RuleTriage().evaluate("T-1042", db_path=generated_dbs["tx_db"])
    assert res.provider == "rule"
    assert res.route == "investigate"
    assert res.fraud_risk >= 0.65


def test_hard_legit_patterns_score_lower_than_t1042(generated_dbs):
    with sqlite3.connect(generated_dbs["lb_db"]) as conn:
        legit_id = conn.execute(
            "SELECT transaction_id FROM ground_truth WHERE pattern='genuine_travel' LIMIT 1"
        ).fetchone()[0]
        night_id = conn.execute(
            "SELECT transaction_id FROM ground_truth WHERE pattern='night_shift_regular' LIMIT 1"
        ).fetchone()[0]

    assert compute_risk_signals(legit_id)["risk_level"] == "LOW"
    assert compute_risk_signals(night_id)["risk_level"] == "LOW"


def test_jev_triage_score_and_choice_wire_protocol(generated_dbs):
    captured = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx2.Response(
            200,
            json={
                "model": "~typesafe/jev-latest",
                "usage": {"input_tokens": 90, "output_tokens": 2},
                "answers": {
                    "fraud_risk": {
                        "type": "score",
                        "score": 1.84,
                        "confidence": 0.91,
                        "legend": {"0": "Low", "1": "Medium", "2": "High"},
                        "probabilities": {"0": 0.03, "1": 0.10, "2": 0.87},
                    },
                    "route": {
                        "type": "choice",
                        "choice": "investigate",
                        "confidence": 0.89,
                        "probabilities": {"auto_clear": 0.02, "investigate": 0.89, "human": 0.09},
                    },
                },
            },
        )

    client = TypeSafeClient(
        api_key="test-key",
        model="~typesafe/jev-latest",
        transport=httpx2.MockTransport(handler),
        retry=RetryPolicy(max_retries=0),
    )
    res = JevTriage(client=client).evaluate("T-1042", db_path=generated_dbs["tx_db"])
    assert res.provider == "jev"
    assert res.route == "investigate"
    assert res.fraud_risk == pytest.approx(0.92, abs=0.01)
    assert res.fraud_risk_prob == pytest.approx(0.97, abs=0.01)
    assert captured[0]["questions"]["fraud_risk"]["type"] == "score"
    assert captured[0]["questions"]["route"]["type"] == "choice"


def test_jev_triage_falls_back_to_rules_on_error(generated_dbs):
    client = TypeSafeClient(
        api_key="test-key",
        model="~typesafe/jev-latest",
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(503, json={"error": "down"})),
        retry=RetryPolicy(max_retries=0),
    )
    res = JevTriage(client=client).evaluate("T-1042", db_path=generated_dbs["tx_db"])
    assert res.provider == "rule"
    assert res.fallback_reason is not None
    assert res.route == "investigate"
