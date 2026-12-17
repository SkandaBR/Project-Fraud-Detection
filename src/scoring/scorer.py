"""LightGBM inference + TreeSHAP reason codes + the final decision policy.

Decision policy (architecture.md §2, P4):
  1. Any BLOCK rule            -> BLOCK  (source RULE)
  2. Model missing / broken    -> REVIEW unless a rule already blocked (source FAILSAFE; never fail-open)
  3. Model validated           -> BLOCK >= block threshold, REVIEW >= review threshold
  4. Model below_baseline      -> at most REVIEW (a weak model may route, never block)
  5. Any REVIEW rule           -> REVIEW (source RULE)
  6. Otherwise                 -> APPROVE
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

from contracts.schemas import ReasonCode, ScoreResponse, Transaction, VelocityFeatures
from src.common import config
from src.scoring import rules_engine
from src.scoring.features import FEATURES, row_from, to_frame

log = logging.getLogger(__name__)
TOP_K_REASONS = 3


class Model:
    def __init__(self) -> None:
        import lightgbm as lgb

        self.meta = json.loads(config.MODEL_META_PATH.read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=str(config.MODEL_PATH))
        self.levels = self.meta["category_levels"]
        self.version = self.meta["model_version"]
        self.quality = self.meta["quality"]
        self.review_thr = float(self.meta["thresholds"]["review"])
        self.block_thr = float(self.meta["thresholds"]["block"])

    def predict(self, rows: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        X = to_frame(rows, self.levels)
        p = self.booster.predict(X)
        contrib = self.booster.predict(X, pred_contrib=True)  # TreeSHAP, last column = bias
        return p, contrib


@lru_cache(maxsize=1)
def load_model() -> Optional[Model]:
    try:
        return Model()
    except Exception as exc:  # noqa: BLE001 - any load failure => fail-safe path
        log.error("Model unavailable, using rules-only fail-safe: %s", exc)
        return None


def _reason_codes(row: dict, contrib_row: np.ndarray) -> List[ReasonCode]:
    pairs = sorted(zip(FEATURES, contrib_row[:-1]), key=lambda kv: kv[1], reverse=True)
    return [
        ReasonCode(feature=f, value=str(row[f]), shap_contribution=round(float(c), 4))
        for f, c in pairs[:TOP_K_REASONS]
        if c > 0
    ]


def decide(txn: Transaction, feats: VelocityFeatures, score: Optional[float], contrib: Optional[np.ndarray], model: Optional[Model]) -> ScoreResponse:
    hits = rules_engine.evaluate(txn, feats)
    reasons = _reason_codes(row_from(txn, feats), contrib) if contrib is not None else []
    quality = model.quality if model else "unavailable"
    base = dict(
        transaction_id=txn.transaction_id,
        fraud_score=None if score is None else round(float(score), 6),
        model_quality=quality,
        model_version=model.version if model else None,
        rule_hits=hits,
        reason_codes=reasons,
        features=feats,
    )
    if any(h.severity == "BLOCK" for h in hits):
        return ScoreResponse(decision="BLOCK", decision_source="RULE", **base)
    if model is None or score is None:
        return ScoreResponse(decision="REVIEW", decision_source="FAILSAFE", **base)
    if model.quality == "validated" and score >= model.block_thr:
        return ScoreResponse(decision="BLOCK", decision_source="MODEL", **base)
    if score >= model.review_thr:
        return ScoreResponse(decision="REVIEW", decision_source="MODEL", **base)
    if hits:
        return ScoreResponse(decision="REVIEW", decision_source="RULE", **base)
    return ScoreResponse(decision="APPROVE", decision_source="NONE", **base)


def score(txn: Transaction, feats: VelocityFeatures) -> ScoreResponse:
    model = load_model()
    if model is None:
        return decide(txn, feats, None, None, None)
    try:
        p, contrib = model.predict([row_from(txn, feats)])
        return decide(txn, feats, float(p[0]), contrib[0], model)
    except Exception as exc:  # noqa: BLE001
        log.error("Scoring failed for %s, fail-safe REVIEW: %s", txn.transaction_id, exc)
        return decide(txn, feats, None, None, None)


def score_batch(pairs: List[Tuple[Transaction, VelocityFeatures]]) -> List[ScoreResponse]:
    if not pairs:
        return []
    model = load_model()
    if model is None:
        return [decide(t, f, None, None, None) for t, f in pairs]
    rows = [row_from(t, f) for t, f in pairs]
    p, contrib = model.predict(rows)
    return [decide(t, f, float(p[i]), contrib[i], model) for i, (t, f) in enumerate(pairs)]
