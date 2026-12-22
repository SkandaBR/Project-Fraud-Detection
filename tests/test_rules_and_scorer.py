"""Rules fire as written, and the decision policy is fail-safe and quality-gated."""
from __future__ import annotations

import numpy as np
import pytest

from src.ingestion.velocity_store import get_store
from src.scoring import rules_engine, scorer


def _feats(s):
    return get_store().get_features(s.target.entity_key, s.target.timestamp, s.target.amount_inr)


@pytest.mark.parametrize("name", ["extreme_outlier_block", "limit_breach_block", "velocity_burst_review",
                                  "amount_anomaly_review", "night_high_value_review", "high_value_web_review"])
def test_expected_rules_fire(scenarios, name):
    s = scenarios[name]
    hits = [h.rule_id for h in rules_engine.evaluate(s.target, _feats(s))]
    assert hits == s.expected_rules


def test_expected_decisions(scenarios):
    for s in scenarios.values():
        assert scorer.score(s.target, _feats(s)).decision == s.expected_decision, s.name


class _FakeModel:
    def __init__(self, quality):
        self.quality, self.version, self.review_thr, self.block_thr = quality, "fake", 0.5, 0.9


def test_failsafe_when_model_missing(scenarios):
    s = scenarios["velocity_burst_review"]
    r = scorer.decide(s.target, _feats(s), None, None, None)
    assert (r.decision, r.decision_source, r.model_quality) == ("REVIEW", "FAILSAFE", "unavailable")


def test_rule_block_beats_missing_model(scenarios):
    s = scenarios["limit_breach_block"]
    assert scorer.decide(s.target, _feats(s), None, None, None).decision == "BLOCK"


def test_weak_model_can_never_block(scenarios):
    s = scenarios["velocity_burst_review"]
    contrib = np.zeros(len(scorer.FEATURES) + 1)
    weak = scorer.decide(s.target, _feats(s), 0.99, contrib, _FakeModel("below_baseline"))
    strong = scorer.decide(s.target, _feats(s), 0.99, contrib, _FakeModel("validated"))
    assert (weak.decision, weak.decision_source) == ("REVIEW", "MODEL")
    assert (strong.decision, strong.decision_source) == ("BLOCK", "MODEL")


def test_shap_reason_codes_are_positive_contributors(scenarios):
    s = scenarios["amount_anomaly_review"]
    r = scorer.score(s.target, _feats(s))
    if r.model_quality != "unavailable":
        assert all(rc.shap_contribution > 0 for rc in r.reason_codes)
        assert len(r.reason_codes) <= scorer.TOP_K_REASONS


def test_r007_live_pressure_triggers_review(scenarios):
    base = scenarios["velocity_burst_review"].target
    pressured = base.model_copy(update={"amount_inr": 6000.0, "ongoing_call": True, "screen_sharing_active": True})
    feats = get_store().get_features(pressured.entity_key, pressured.timestamp, pressured.amount_inr)
    hits = [h.rule_id for h in rules_engine.evaluate(pressured, feats)]
    assert "R007_LIVE_PRESSURE" in hits
    assert scorer.score(pressured, feats).decision in {"REVIEW", "BLOCK"}
