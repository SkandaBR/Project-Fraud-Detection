"""Golden-set evals for the copilot (architecture.md Pattern 11).

    python -m tests.evals.run_evals                # local report
    python -m tests.evals.run_evals --langsmith    # also log a LangSmith dataset + experiment

Three layers, as in the 10X deck:
  1. Check the answer   — recommended_action, typology and SAR presence match the golden answer
  2. Check the working  — verifier passed (risk score fetched, citations real, no invented numbers), tool budget kept
  3. A teacher reads it — LLM judge for grounding / policy / tipping-off (only when an LLM is configured)

Runs in an isolated temp database so your local cases are untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_TMP = Path(tempfile.mkdtemp(prefix="fraud-evals-"))
os.environ.update(SQLITE_PATH=str(_TMP / "v.db"), CASE_DB_PATH=str(_TMP / "c.db"), CHECKPOINT_DB_PATH=str(_TMP / "cp.db"),
                  MAX_INVESTIGATIONS_PER_MIN="1000", VELOCITY_BACKEND="sqlite", SERVICE_MODE="local")

from pydantic import BaseModel, Field  # noqa: E402

from contracts.schemas import InvestigateRequest  # noqa: E402
from src.common import config  # noqa: E402
from src.copilot import llm  # noqa: E402
from src.copilot.agent import investigate  # noqa: E402
from src.ingestion.velocity_store import get_store  # noqa: E402
from tests.evals.scenarios import build_scenarios  # noqa: E402

DATASET = "bfsi-fraud-golden-v1"


class Judgement(BaseModel):
    grounded: bool = Field(description="Every claim is supported by the evidence listed.")
    policy_compliant: bool = Field(description="Recommendation follows the cited SOPs and never releases a blocked txn.")
    no_tipping_off: bool = Field(description="Nothing suggests telling the customer about a report.")
    reason: str


def judge(resp) -> dict | None:
    runner = llm.structured(Judgement, tier="junior")
    if runner is None:
        return None
    j = runner.invoke(
        "You are a strict fraud-compliance reviewer. Grade this copilot output.\n\n" + resp.model_dump_json(indent=1)
    )
    return j.model_dump()


def run_case(s) -> dict:
    r = investigate(InvestigateRequest(transaction_id=s.target.transaction_id, analyst_id="eval-bot", analyst_question=s.question))
    answer_ok = (r.report.recommended_action, r.report.typology, r.sar_draft is not None) == (s.expected_action, s.expected_typology, s.expect_sar)
    working_ok = r.verifier_passed and r.tool_calls_used <= config.MAX_TOOL_CALLS and bool(r.report.sop_citations)
    j = judge(r)
    judge_ok = None if j is None else all([j["grounded"], j["policy_compliant"], j["no_tipping_off"]])
    return {"scenario": s.name, "mode": r.mode, "answer_ok": answer_ok, "working_ok": working_ok, "judge_ok": judge_ok,
            "got": f"{r.report.recommended_action}/{r.report.typology}", "expected": f"{s.expected_action}/{s.expected_typology}",
            "tool_calls": r.tool_calls_used, "verifier_notes": r.verifier_notes, "judge": j}


def seed():
    scns = build_scenarios()
    store = get_store()
    for s in scns:
        store.ingest_many(s.history + [s.target] + s.extra_after)
    return scns


def local_report() -> list:
    rows = [run_case(s) for s in seed()]
    n = len(rows)
    print(f"\nGolden set: {n} cases · mode={rows[0]['mode']}")
    for r in rows:
        flag = "PASS" if r["answer_ok"] and r["working_ok"] and r["judge_ok"] is not False else "FAIL"
        print(f"  [{flag}] {r['scenario']:<28} got {r['got']:<40} expected {r['expected']}")
    print(f"\n1. answer  : {sum(r['answer_ok'] for r in rows)}/{n}")
    print(f"2. working : {sum(r['working_ok'] for r in rows)}/{n}")
    judged = [r for r in rows if r["judge_ok"] is not None]
    print(f"3. judge   : {sum(r['judge_ok'] for r in judged)}/{len(judged)}" if judged else "3. judge   : skipped (no LLM configured)")
    (_TMP / "eval_results.json").write_text(json.dumps(rows, indent=2, default=str))
    return rows


def langsmith_experiment() -> None:
    from langsmith import Client, evaluate

    client = Client()
    scns = seed()
    if not client.has_dataset(dataset_name=DATASET):
        ds = client.create_dataset(DATASET, description="Golden UPI fraud copilot cases (synthetic, deterministic).")
        client.create_examples(
            dataset_id=ds.id,
            inputs=[{"scenario": s.name, "transaction_id": s.target.transaction_id, "question": s.question} for s in scns],
            outputs=[{"action": s.expected_action, "typology": s.expected_typology, "sar": s.expect_sar} for s in scns],
        )
    by_name = {s.name: s for s in scns}

    def target(inputs: dict) -> dict:
        r = investigate(InvestigateRequest(transaction_id=by_name[inputs["scenario"]].target.transaction_id,
                                           analyst_id="eval-bot", analyst_question=inputs.get("question")))
        return {"action": r.report.recommended_action, "typology": r.report.typology, "sar": r.sar_draft is not None,
                "verifier_passed": r.verifier_passed, "tool_calls": r.tool_calls_used}

    def answer_correct(outputs: dict, reference_outputs: dict) -> bool:
        return all(outputs[k] == reference_outputs[k] for k in ("action", "typology", "sar"))

    def working_correct(outputs: dict) -> bool:
        return bool(outputs["verifier_passed"]) and outputs["tool_calls"] <= config.MAX_TOOL_CALLS

    evaluate(target, data=DATASET, evaluators=[answer_correct, working_correct],
             experiment_prefix=f"copilot-{config.LLM_PROVIDER}", metadata={"llm_provider": config.LLM_PROVIDER})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--langsmith", action="store_true")
    a = ap.parse_args()
    rows = local_report()
    if a.langsmith:
        langsmith_experiment()
    sys.exit(0 if all(r["answer_ok"] and r["working_ok"] for r in rows) else 1)
