"""Step 6 tests: CLI showcase T-1042, evals suite, and Streamlit app compilation."""
from __future__ import annotations

import py_compile
from pathlib import Path

from nbfc_assistant.cli_demo import run_demo
from nbfc_assistant.evals.run_evals import run_all


def test_cli_demo_t1042(generated_dbs):
    out = run_demo("T-1042", use_jev=False, backend_name="mock")
    assert out["transaction_id"] == "T-1042"
    assert out["system2_ran"] is True
    assert out["critic"]["passed"] is True
    assert out["case_note"]["risk_level"] == "HIGH"
    assert out["case_note"]["recommended_action"] != "approve"
    assert out["status"] == "PENDING_APPROVAL"


def test_evals_dev_test_and_policy_qa(generated_dbs):
    res = run_all(live_jev=False)
    rule_test = res["test"]["RuleTriage"]
    naive_test = res["test"]["NaiveBaseline_3xAvg"]
    assert rule_test["med_plus_recall"] > naive_test["med_plus_recall"]
    assert rule_test["normal_fpr_med_plus"] <= 0.05
    qa = res["policy_qa"]
    assert qa["answerable_hit_rate"] == 1.0
    assert qa["abstention_rate"] == 1.0


def test_streamlit_app_compiles():
    app_path = Path(__file__).resolve().parents[1] / "ui" / "app.py"
    py_compile.compile(str(app_path), doraise=True)
