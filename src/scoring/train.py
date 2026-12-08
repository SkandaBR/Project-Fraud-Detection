"""Local LightGBM training + honest AUC-PR evaluation on a time-based holdout.

    python -m src.scoring.train            # uses UPI_DATA_PATH
    python -m src.scoring.train --valid-from 2024-10-01

Writes src/scoring/artifacts/model.txt (+ model_meta.json). The meta file records
metrics and a quality gate: if the model is not clearly better than the base rate
(lift < MIN_LIFT), it is marked `below_baseline` and the scorer will NOT let it
BLOCK anything on its own — it can only route to REVIEW.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common import config
from src.ingestion.loader import LABEL_COLUMN, load_upi
from src.ingestion.velocity_store import compute_features_offline
from src.scoring.features import CATEGORICAL, FEATURES, to_frame

MIN_LIFT = 2.0            # AUC-PR must be >= 2x the fraud base rate to be "validated"
REVIEW_PERCENTILE = 99.0  # alert budget: top 1% of scores go to REVIEW
BLOCK_PERCENTILE = 99.9   # top 0.1% may BLOCK, only if the model is validated

PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=42,
)


def _rules_only(valid: pd.DataFrame) -> dict:
    """Baseline: what the deterministic rules alone catch on the same holdout."""
    from contracts.schemas import VelocityFeatures
    from src.ingestion.loader import row_to_transaction
    from src.scoring import rules_engine

    hit = np.zeros(len(valid), dtype=bool)
    for i, r in enumerate(valid.to_dict("records")):
        t = row_to_transaction(r)
        f = VelocityFeatures(entity_key=r["entity_key"], as_of=t.timestamp, **{k: r[k] for k in (
            "txn_count_1h", "txn_count_24h", "amt_sum_24h", "prior_txn_count", "amt_zscore_entity")})
        hit[i] = bool(rules_engine.evaluate(t, f))
    y = valid[LABEL_COLUMN].to_numpy()
    return {"flagged_share": round(float(hit.mean()), 5),
            "precision": round(float(y[hit].mean()) if hit.any() else 0.0, 4),
            "recall": round(float(y[hit].sum() / max(y.sum(), 1)), 4)}


def main(valid_from: str | None = None, rounds: int = 400, data_path: str | None = None) -> dict:
    data_file = Path(data_path) if data_path else config.DATA_PATH
    df = compute_features_offline(load_upi(data_file))
    split = pd.Timestamp(valid_from) if valid_from else df["timestamp"].quantile(0.8)
    train, valid = df[df.timestamp < split], df[df.timestamp >= split]

    levels = {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    Xtr, Xva = to_frame(train.to_dict("records"), levels), to_frame(valid.to_dict("records"), levels)
    ytr, yva = train[LABEL_COLUMN].to_numpy(), valid[LABEL_COLUMN].to_numpy()

    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1)) ** 0.5  # dampened re-weighting
    dtrain = lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL, free_raw_data=False)
    dvalid = lgb.Dataset(Xva, yva, reference=dtrain)
    booster = lgb.train(
        {**PARAMS, "scale_pos_weight": pos_weight, "metric": "average_precision"},
        dtrain,
        num_boost_round=rounds,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    p = booster.predict(Xva, num_iteration=booster.best_iteration)
    base_rate = float(yva.mean())
    auc_pr = float(average_precision_score(yva, p)) if yva.sum() else 0.0
    roc = float(roc_auc_score(yva, p)) if 0 < yva.sum() < len(yva) else 0.5
    lift = auc_pr / base_rate if base_rate else 0.0
    review_thr = float(np.percentile(p, REVIEW_PERCENTILE))
    block_thr = float(np.percentile(p, BLOCK_PERCENTILE))
    flagged = p >= review_thr
    precision_at_review = float(yva[flagged].mean()) if flagged.any() else 0.0
    recall_at_review = float(yva[flagged].sum() / max(yva.sum(), 1))
    by_type = {}
    if "fraud_type" in valid.columns:  # evaluation only — fraud_type is never a feature
        for ftype, grp in valid.assign(_flag=flagged)[valid[LABEL_COLUMN] == 1].groupby("fraud_type"):
            by_type[ftype] = {"n": int(len(grp)), "recall_at_review": round(float(grp["_flag"].mean()), 3)}

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(config.MODEL_PATH), num_iteration=booster.best_iteration)
    version = hashlib.sha1(config.MODEL_PATH.read_bytes()).hexdigest()[:10]
    meta = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": data_file.name,
        "valid_from": str(split),
        "n_train": int(len(train)),
        "n_valid": int(len(valid)),
        "features": FEATURES,
        "category_levels": levels,
        "best_iteration": int(booster.best_iteration or rounds),
        "metrics": {
            "base_rate": round(base_rate, 6),
            "auc_pr": round(auc_pr, 6),
            "roc_auc": round(roc, 4),
            "lift_over_base": round(lift, 3),
            "precision_at_review": round(precision_at_review, 5),
            "recall_at_review": round(recall_at_review, 4),
        },
        "recall_by_fraud_type": by_type,
        "rules_only_baseline": _rules_only(valid),
        "thresholds": {"review": review_thr, "block": block_thr},
        "quality": "validated" if lift >= MIN_LIFT else "below_baseline",
        "min_lift_gate": MIN_LIFT,
    }
    config.MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_mb = config.MODEL_PATH.stat().st_size / 1e6
    print(json.dumps({"data": data_file.name, **meta["metrics"], "quality": meta["quality"], "model_mb": round(size_mb, 3),
                      "recall_by_fraud_type": by_type, "rules_only_baseline": meta["rules_only_baseline"]}, indent=2))
    if size_mb >= 15:
        raise SystemExit("Model artifact >= 15 MB violates approach.md guardrail")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid-from", default=None, help="ISO date; default = last 20%% of time range")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--data", default=None, help="CSV path; default UPI_DATA_PATH")
    a = ap.parse_args()
    main(a.valid_from, a.rounds, a.data)
