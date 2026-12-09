"""Score an UNLABELLED transaction file with the trained pipeline (rules + model).

    uv run python -m scripts.score_blind --input test_data/upi_blind_test_202501_90d.csv

* Refuses files that contain fraud_flag / fraud_type, so the run is genuinely blind.
* Velocity features need each customer's past: the training file (UPI_DATA_PATH) is used as
  history, labels stripped, and features are computed point-in-time over history + test.
* Writes <input>_predictions.csv: transaction id, score, decision, source, rule hits, top reasons.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.common import config
from src.ingestion.loader import EVAL_ONLY_COLUMNS, load_upi, row_to_transaction
from src.ingestion.velocity_store import compute_features_offline
from src.scoring.scorer import load_model, score_batch

FEATURE_COLS = ["txn_count_1h", "txn_count_24h", "amt_sum_24h", "prior_txn_count", "amt_zscore_entity"]


def main(input_path: Path, history_path: Path, out_path: Path | None = None) -> Path:
    t0 = time.time()
    raw_cols = pd.read_csv(input_path, nrows=0).columns
    leaked = [c for c in EVAL_ONLY_COLUMNS if c in raw_cols]
    if leaked:
        raise SystemExit(f"{input_path.name} contains label columns {leaked}; this script only scores blind data.")

    test = load_upi(input_path)
    hist = load_upi(history_path).drop(columns=EVAL_ONLY_COLUMNS, errors="ignore")  # history labels never used
    overlap = int((hist["timestamp"] >= test["timestamp"].min()).sum())
    if overlap:
        print(f"note: {overlap} history rows fall inside the test period; features still use only strictly-earlier rows.")
    combined = pd.concat([hist.assign(_test=False), test.assign(_test=True)], ignore_index=True)
    combined = combined.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    feats = compute_features_offline(combined)
    feats = feats[feats["_test"]].reset_index(drop=True)

    from contracts.schemas import VelocityFeatures

    pairs = []
    for r in feats.to_dict("records"):
        t = row_to_transaction(r)
        pairs.append((t, VelocityFeatures(entity_key=r["entity_key"], as_of=t.timestamp, **{k: r[k] for k in FEATURE_COLS})))
    model = load_model()
    results = score_batch(pairs)

    out = pd.DataFrame({
        "transaction id": [r.transaction_id for r in results],
        "timestamp": [t.timestamp for t, _ in pairs],
        "sender_id": [t.sender_id for t, _ in pairs],
        "amount (INR)": [t.amount_inr for t, _ in pairs],
        "fraud_score": [r.fraud_score for r in results],
        "decision": [r.decision for r in results],
        "decision_source": [r.decision_source for r in results],
        "rule_hits": [";".join(h.rule_id for h in r.rule_hits) for r in results],
        "top_reasons": [";".join(f"{c.feature}={c.value}" for c in r.reason_codes) for r in results],
    })
    out_path = out_path or input_path.with_name(input_path.stem + "_predictions.csv")
    out.to_csv(out_path, index=False)
    print(f"model {model.version if model else 'NONE'} ({model.quality if model else 'fail-safe'}) · history {history_path.name}")
    print(f"scored {len(out):,} transactions in {time.time() - t0:.0f}s → {out_path}")
    print(out["decision"].value_counts().to_string())
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--history", default=str(config.DATA_PATH), help="labelled-or-not past transactions for velocity")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(Path(a.input), Path(a.history), Path(a.out) if a.out else None)
