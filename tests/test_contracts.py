"""Contract-first gate (approach.md): field names, types and enum values are locked."""
from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from contracts import schemas as S
from tests.evals.scenarios import txn


def test_transaction_roundtrip_and_entity_key():
    t = txn(datetime(2025, 1, 1, 10), 500, bank="HDFC")
    assert S.Transaction.model_validate_json(t.model_dump_json()) == t
    assert t.entity_key == "HDFC|Delhi|26-35|Android"


@pytest.mark.parametrize("bad", [{"transaction_id": "12345"}, {"amount_inr": 0}, {"transaction_type": "NEFT"}, {"hour_of_day": 24}])
def test_transaction_rejects_invalid(bad):
    data = txn(datetime(2025, 1, 1, 10), 500, bank="HDFC").model_dump() | bad
    with pytest.raises(ValidationError):
        S.Transaction.model_validate(data)


def test_entity_key_prefers_sender_id():
    t = txn(datetime(2025, 1, 1, 10), 500, bank="HDFC").model_copy(update={"sender_id": "U000042"})
    assert t.entity_key == "VPA:U000042"


def test_transaction_has_no_label_field():
    assert "fraud_flag" not in S.Transaction.model_fields and "fraud_type" not in S.Transaction.model_fields  # outcome label can never reach the API


def test_investigate_request_normalises_id():
    assert S.InvestigateRequest(transaction_id=" txn0000000001 ", analyst_id="a1").transaction_id == "TXN0000000001"


def test_llm_output_enums_are_closed():
    base = dict(transaction_id="TXN0000000001", summary="s", recommended_action="CONFIRM_BLOCK", typology="velocity_burst", confidence="high")
    S.InvestigationReport(**base)
    for field, bad in [("recommended_action", "REFUND"), ("typology", "made_up"), ("confidence", "certain")]:
        with pytest.raises(ValidationError):
            S.InvestigationReport(**(base | {field: bad}))


def test_locked_field_names():
    assert set(S.VelocityFeatures.model_fields) == {
        "entity_key", "as_of", "txn_count_1h", "txn_count_24h", "amt_sum_24h", "prior_txn_count", "amt_zscore_entity"}
    assert {"decision", "decision_source", "fraud_score", "model_quality", "rule_hits", "reason_codes", "features"} <= set(S.ScoreResponse.model_fields)
