"""Evaluation script on separate `dev` and `test` splits (never tunes thresholds on `test`).

Compares:
  1. JevTriage (when `--live-jev` is passed and API key is configured; otherwise reported as skipped/untested live)
  2. RuleTriage (deterministic baseline)
  3. NaiveBaseline (`amount_inr >= 3x customer_avg_amount`)

Also evaluates `policy-mcp` (`search_policy`):
  - Answerable policy Q&A hit rate
  - Unanswerable query abstention rate
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from typing import Callable, Dict, List, Optional, Tuple

from nbfc_assistant import config
from nbfc_assistant.data.generate import generate_databases
from nbfc_assistant.mcp_servers.policy_server import search_policy
from nbfc_assistant.risk_engine import compute_risk_signals
from nbfc_assistant.triage import JevTriage, RuleTriage, jev_available

POLICY_ANSWERABLE_QA = [
    ("What to do when a new beneficiary added within 24 hours gets a high amount debit?", {"PLAYBOOK-01", "RBI-NBFC-2026-02"}),
    ("How should an odd-hour transaction on a brand new device be handled?", {"PLAYBOOK-02", "PLAYBOOK-05"}),
    ("How do we evaluate velocity burst and mule fan-in accounts?", {"PLAYBOOK-03", "RBI-NBFC-2026-05"}),
    ("What distinguishes impossible travel from genuine travel?", {"PLAYBOOK-04"}),
    ("When can a large payment to an established payee with precedent be released?", {"PLAYBOOK-06"}),
    ("What are the RBI NBFC 2026 FMR-1 fraud reporting timelines?", {"RBI-NBFC-2026-04"}),
    ("What do RBI 2026 directions say about natural justice and human sign-off?", {"RBI-NBFC-2026-03", "RBI-NBFC-2026-06"}),
    ("How should cyber fraud and STR FIU-IND reporting be coordinated?", {"RBI-NBFC-2026-05"}),
]

POLICY_UNANSWERABLE_QA = [
    "What is the GST tax rate on imported solar inverters in 2027?",
    "How to tune a PostgreSQL vacuum worker for Kubernetes pods?",
    "Write a chocolate soufflé baking temperature schedule.",
    "Which cricket stadium hosts the next IPL opening match?",
]


def _load_split_cases(split: str, limit: Optional[int] = None) -> List[Tuple[str, int, str]]:
    with sqlite3.connect(config.labels_db_path()) as conn:
        rows = conn.execute(
            "SELECT transaction_id, is_fraud, pattern FROM ground_truth WHERE split = ? ORDER BY transaction_id",
            (split,),
        ).fetchall()
    return rows[:limit] if limit else rows


def _metrics_for_scores(records: List[Tuple[int, str, float]]) -> Dict[str, float]:
    """Compute recall/precision at medium+ (>=0.35) and high (>=0.65), plus normal-txn FPR."""
    def _pr(thr: float) -> Tuple[float, float]:
        tp = sum(1 for y, _, s in records if y == 1 and s >= thr)
        fp = sum(1 for y, _, s in records if y == 0 and s >= thr)
        fn = sum(1 for y, _, s in records if y == 1 and s < thr)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return round(rec, 4), round(prec, 4)

    med_rec, med_prec = _pr(0.35)
    high_rec, high_prec = _pr(0.65)
    normals = [(y, s) for y, pat, s in records if pat == "normal"]
    normal_fp = sum(1 for _, s in normals if s >= 0.35)
    normal_fpr = round(normal_fp / len(normals), 4) if normals else 0.0
    all_legit = [(y, s) for y, _, s in records if y == 0]
    all_legit_fpr = round(sum(1 for _, s in all_legit if s >= 0.35) / len(all_legit), 4) if all_legit else 0.0
    return {
        "n": len(records),
        "positives": sum(y for y, _, _ in records),
        "med_plus_recall": med_rec,
        "med_plus_precision": med_prec,
        "high_recall": high_rec,
        "high_precision": high_prec,
        "normal_fpr_med_plus": normal_fpr,
        "all_legit_fpr_med_plus": all_legit_fpr,
    }


def _eval_predictor(rows: List[Tuple[str, int, str]], scorer: Callable[[str], float]) -> Dict[str, float]:
    records = [(is_fraud, pat, scorer(tid)) for tid, is_fraud, pat in rows]
    return _metrics_for_scores(records)


def eval_policy_qa() -> Dict[str, float]:
    hits = 0
    for q, expected_ids in POLICY_ANSWERABLE_QA:
        res = json.loads(search_policy(q, top_k=3))
        got = {r["policy_id"] for r in res.get("results", [])}
        if not res.get("abstained") and (got & expected_ids):
            hits += 1

    abstained = 0
    for q in POLICY_UNANSWERABLE_QA:
        res = json.loads(search_policy(q, top_k=3))
        if res.get("abstained") is True:
            abstained += 1

    return {
        "answerable_total": len(POLICY_ANSWERABLE_QA),
        "answerable_hits": hits,
        "answerable_hit_rate": round(hits / len(POLICY_ANSWERABLE_QA), 4),
        "unanswerable_total": len(POLICY_UNANSWERABLE_QA),
        "unanswerable_abstained": abstained,
        "abstention_rate": round(abstained / len(POLICY_UNANSWERABLE_QA), 4),
    }


def run_all(live_jev: bool = False, jev_limit: int = 30) -> Dict[str, object]:
    if not config.transactions_db_path().exists() or not config.labels_db_path().exists():
        generate_databases()

    rule_triage = RuleTriage()

    def naive_3x(tid: str) -> float:
        sig = compute_risk_signals(tid)
        return 0.70 if sig["amount_vs_avg_ratio"] >= 3.0 else 0.10

    def rule_score(tid: str) -> float:
        return rule_triage.evaluate(tid).fraud_risk

    dev_rows = _load_split_cases("dev")
    test_rows = _load_split_cases("test")

    report: Dict[str, object] = {
        "dev": {
            "RuleTriage": _eval_predictor(dev_rows, rule_score),
            "NaiveBaseline_3xAvg": _eval_predictor(dev_rows, naive_3x),
        },
        "test": {
            "RuleTriage": _eval_predictor(test_rows, rule_score),
            "NaiveBaseline_3xAvg": _eval_predictor(test_rows, naive_3x),
        },
        "policy_qa": eval_policy_qa(),
        "live_jev_tested": False,
    }

    if live_jev and jev_available():
        jev = JevTriage(allow_fallback=False)
        sample_test = test_rows[:jev_limit]
        report["test"]["JevTriage_sample"] = _eval_predictor(sample_test, lambda tid: jev.evaluate(tid).fraud_risk)
        report["live_jev_tested"] = True
        report["live_jev_note"] = f"Evaluated live JevTriage on {len(sample_test)} test cases."
    else:
        report["live_jev_note"] = "JevTriage live benchmark skipped (pass --live-jev with API key to run live)."

    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-jev", action="store_true", help="Run JevTriage against live API on a test sample")
    ap.add_argument("--jev-limit", type=int, default=30)
    args = ap.parse_args()
    out = run_all(live_jev=args.live_jev, jev_limit=args.jev_limit)
    print(json.dumps(out, indent=2))
