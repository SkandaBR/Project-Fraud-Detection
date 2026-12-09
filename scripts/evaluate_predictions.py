"""Compare blind predictions with the answer key (run this only after scoring).

    uv run python -m scripts.evaluate_predictions \
        --pred test_data/upi_blind_test_202501_90d_predictions.csv \
        --key  test_data/upi_blind_test_202501_90d_answer_key.csv

Reports ranking quality (AUC-PR, ROC-AUC), what the decisions caught (REVIEW+BLOCK = flagged),
how many genuine customers were blocked, and recall per fraud typology.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _share(num: float, den: float) -> float:
    return round(float(num) / float(den), 4) if den else 0.0


def main(pred_path: Path, key_path: Path) -> dict:
    pred, key = pd.read_csv(pred_path), pd.read_csv(key_path)
    df = pred.merge(key, on="transaction id", how="inner", validate="one_to_one")
    if len(df) != len(pred):
        raise SystemExit(f"{len(pred) - len(df)} predictions have no answer-key row")
    df["fraud_type"] = df["fraud_type"].fillna("")
    y = df["fraud_flag"].to_numpy()
    s = df["fraud_score"].fillna(0).to_numpy()
    flagged = df["decision"].isin(["REVIEW", "BLOCK"]).to_numpy()
    blocked = (df["decision"] == "BLOCK").to_numpy()
    top1 = s >= np.quantile(s, 0.99)

    res = {
        "transactions": int(len(df)),
        "fraud_rows": int(y.sum()),
        "base_rate": round(float(y.mean()), 5),
        "ranking": {"auc_pr": round(float(average_precision_score(y, s)), 4), "roc_auc": round(float(roc_auc_score(y, s)), 4),
                    "lift_over_base": round(float(average_precision_score(y, s)) / float(y.mean()), 1)},
        "flagged_review_or_block": {"share_of_traffic": _share(flagged.sum(), len(df)), "precision": _share(y[flagged].sum(), flagged.sum()),
                                    "recall": _share(y[flagged].sum(), y.sum())},
        "blocked": {"count": int(blocked.sum()), "precision": _share(y[blocked].sum(), blocked.sum()),
                    "recall": _share(y[blocked].sum(), y.sum()), "genuine_blocked": int((blocked & (y == 0)).sum())},
        "top_1pct_by_score": {"precision": _share(y[top1].sum(), top1.sum()), "recall": _share(y[top1].sum(), y.sum())},
        "decision_source_counts": df.groupby(["decision", "decision_source"]).size().rename("n").reset_index().to_dict("records"),
        "recall_by_fraud_type": {},
    }
    for ftype, g in df[df.fraud_flag == 1].groupby("fraud_type"):
        res["recall_by_fraud_type"][ftype] = {"rows": int(len(g)), "flagged": _share(g["decision"].isin(["REVIEW", "BLOCK"]).sum(), len(g)),
                                              "blocked": _share((g["decision"] == "BLOCK").sum(), len(g))}
    unl = df[(df.fraud_flag == 0) & (df.fraud_type != "")]
    if len(unl):
        res["unreported_fraud_rows"] = {"rows": int(len(unl)), "flagged": _share(unl["decision"].isin(["REVIEW", "BLOCK"]).sum(), len(unl)),
                                        "note": "labelled 0 in the key (fraud the bank never learned about), so these count as false positives"}

    r = res
    print(f"\nBlind test: {r['transactions']:,} transactions, {r['fraud_rows']} fraud ({r['base_rate']:.3%})")
    print(f"Ranking      : AUC-PR {r['ranking']['auc_pr']} ({r['ranking']['lift_over_base']}x base) · ROC-AUC {r['ranking']['roc_auc']}")
    f = r["flagged_review_or_block"]
    print(f"Flagged      : {f['share_of_traffic']:.2%} of traffic · precision {f['precision']:.1%} · recall {f['recall']:.1%}")
    b = r["blocked"]
    print(f"Blocked      : {b['count']} txns · precision {b['precision']:.1%} · recall {b['recall']:.1%} · genuine blocked {b['genuine_blocked']}")
    t = r["top_1pct_by_score"]
    print(f"Top 1% score : precision {t['precision']:.1%} · recall {t['recall']:.1%}")
    print("By type      : " + " · ".join(f"{k} {v['flagged']:.0%} flagged/{v['blocked']:.0%} blocked (n={v['rows']})" for k, v in r["recall_by_fraud_type"].items()))
    if "unreported_fraud_rows" in r:
        u = r["unreported_fraud_rows"]
        print(f"Unreported   : {u['rows']} rows of real-but-unlabelled fraud, {u['flagged']:.0%} flagged (counted as false positives)")
    out = pred_path.with_name(pred_path.stem + "_evaluation.json")
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nsaved {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    main(Path(a.pred), Path(a.key))
