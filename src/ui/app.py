"""Streamlit analyst workbench (Module 3 UI).

    streamlit run src/ui/app.py

Queue of REVIEW/BLOCK cases → transaction + score + reason codes → run the copilot →
grounded report with SOP citations → analyst approves or rejects the SAR draft (L5).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from contracts.schemas import InvestigateRequest, InvestigateResponse, SARApproval, ScoreResponse  # noqa: E402
from src.common import clients, config  # noqa: E402
from src.copilot import llm  # noqa: E402
from src.copilot.agent import RateLimitExceeded, investigate  # noqa: E402
from src.copilot.case_store import get_case_store  # noqa: E402
from src.copilot.retriever import get_retriever  # noqa: E402
from src.copilot.tracing import tracing_enabled  # noqa: E402

_RELOADABLE = ["src.copilot.guardrails", "src.copilot.verifier", "src.copilot.template", "src.copilot.tools", "src.copilot.agent"]


def _hot_reload() -> None:
    """Dev convenience: Streamlit only re-runs this script, not the modules it imports. Reload the
    copilot modules when their files change (and once per server process) so fixes apply without a restart."""
    import importlib

    state = sys.modules.setdefault("_fraud_hot_reload", type(sys)("_fraud_hot_reload"))
    mtimes = getattr(state, "mtimes", None)
    current = {n: Path(sys.modules[n].__file__).stat().st_mtime for n in _RELOADABLE if n in sys.modules}
    if mtimes is None or any(mtimes.get(n) != t for n, t in current.items()):
        for n in _RELOADABLE:
            if n in sys.modules:
                importlib.reload(sys.modules[n])
    state.mtimes = current


_hot_reload()
from src.copilot.agent import RateLimitExceeded, investigate  # noqa: E402,F811  (rebind after reload)

st.set_page_config(page_title="UPI Fraud Investigator", layout="wide")
store = get_case_store()

# ------------------------------------------------------------------ sidebar -- #
with st.sidebar:
    st.header("System status")
    analyst_id = st.text_input("Analyst ID", value=st.session_state.get("analyst_id", "analyst-01"))
    st.session_state["analyst_id"] = analyst_id
    st.write(f"**Copilot mode:** {'LLM (' + config.LLM_PROVIDER + ')' if llm.llm_available() else 'Template (no LLM configured)'}")
    st.write(f"**LangSmith tracing:** {'on' if tracing_enabled() else 'off'}")
    if config.MODEL_META_PATH.exists():
        meta = json.loads(config.MODEL_META_PATH.read_text())
        m = meta["metrics"]
        st.write(f"**Model:** v{meta['model_version']} · quality **{meta['quality']}**")
        st.caption(f"AUC-PR {m['auc_pr']} vs base rate {m['base_rate']} (lift {m['lift_over_base']}x), ROC-AUC {m['roc_auc']}")
        if meta["quality"] != "validated":
            st.warning("Model is not better than chance on this dataset. It can route to REVIEW (alert budget) but never BLOCK. Rely on rule hits.")
    else:
        st.error("No model artifact: scorer is in rules-only fail-safe mode.")
    st.write("**Cases:**", store.stats())
    status_filter = st.selectbox("Show cases", ["OPEN", "INVESTIGATED", "SAR_APPROVED", "CLOSED_NO_ACTION", "ALL"])

st.title("UPI Fraud Investigation Workbench")

cases = store.list_cases(None if status_filter == "ALL" else status_filter)
if not cases:
    st.info("No cases. Run `python -m scripts.replay` to score the live window and open cases.")
    st.stop()

queue = pd.DataFrame(cases)[["case_id", "decision", "decision_source", "rule_ids", "amount_inr", "fraud_score", "txn_time", "status"]]
st.dataframe(queue, hide_index=True, height=260)
case_id = st.selectbox("Open case", queue["case_id"].tolist())
case = store.get_case(case_id)
score = ScoreResponse.model_validate_json(case["score_json"])
txn = clients.fetch_transaction(score.transaction_id)

# ------------------------------------------------------------ case details -- #
c1, c2, c3 = st.columns([1.2, 1, 1])
with c1:
    st.subheader("Transaction")
    st.json(json.loads(txn.model_dump_json()) | {"entity_key (cohort)": txn.entity_key}, expanded=False)
with c2:
    st.subheader(f"Decision: {score.decision}")
    st.write(f"Source: **{score.decision_source}** · score {score.fraud_score} · model {score.model_quality}")
    for h in score.rule_hits:
        st.write(f"- `{h.rule_id}` ({h.severity}): {h.description}")
    if score.reason_codes:
        st.caption("Top SHAP reason codes (model)")
        st.dataframe(pd.DataFrame([r.model_dump() for r in score.reason_codes]), hide_index=True)
with c3:
    st.subheader("Velocity (point-in-time)")
    f = score.features
    st.metric("Txns last 1h", f.txn_count_1h)
    st.metric("Txns last 24h", f.txn_count_24h, help=f"INR {f.amt_sum_24h:,.0f} in 24h")
    st.metric("Amount z-score vs entity", f.amt_zscore_entity)

# ----------------------------------------------------------- investigation -- #
st.divider()
question = st.text_input("Optional question for the copilot", placeholder="e.g. Is this consistent with the entity's usual amounts?")
if st.button("Run investigation", type="primary"):
    with st.spinner("Copilot investigating…"):
        try:
            st.session_state[f"resp:{case_id}"] = investigate(
                InvestigateRequest(transaction_id=score.transaction_id, analyst_id=analyst_id, analyst_question=question or None)
            ).model_dump_json()
        except RateLimitExceeded as exc:
            st.error(str(exc))

raw = st.session_state.get(f"resp:{case_id}") or (store.get_case(case_id) or {}).get("report_json")
if raw:
    resp = InvestigateResponse.model_validate_json(raw)
    rep = resp.report
    st.subheader(f"Recommendation: {rep.recommended_action} · {rep.typology} · confidence {rep.confidence}")
    st.caption(f"mode={resp.mode} · verifier {'passed' if resp.verifier_passed else 'FAILED'} · tool calls {resp.tool_calls_used}")
    st.write(rep.summary)
    for ev in rep.risk_factors:
        st.write(f"- {ev.claim}  _(source: {ev.source_tool})_")
    if rep.sop_citations:
        st.markdown("**SOP citations**")
        chunks = {c.chunk_id: c for c in getattr(get_retriever(), "chunks", [])}
        for c in rep.sop_citations:
            with st.expander(f"{c.chunk_id} — {c.why_relevant}"):
                st.write(chunks[c.chunk_id].text if c.chunk_id in chunks else "(chunk text in Azure AI Search)")
    for note in resp.verifier_notes:
        st.warning(note)
    for e in resp.guardrail_events:
        st.info(e)

    st.divider()
    st.subheader("SAR / STR draft — requires analyst approval (L5)")
    if resp.sar_draft:
        st.text_area("Draft narrative (read-only; edit in your filing system)", resp.sar_draft.narrative, height=140, disabled=True)
        a, b = st.columns(2)
        if a.button("Approve SAR draft for filing"):
            st.success(store.approve_sar(SARApproval(case_id=case_id, analyst_id=analyst_id, approve=True), resp.sar_draft.narrative))
        if b.button("Reject — close with no action"):
            st.info(store.approve_sar(SARApproval(case_id=case_id, analyst_id=analyst_id, approve=False), ""))
    else:
        st.caption("No SAR draft: the recommendation does not warrant one.")
        if st.button("Close case — no action"):
            st.info(store.approve_sar(SARApproval(case_id=case_id, analyst_id=analyst_id, approve=False), ""))
    subs = store.sar_submissions(case_id)
    if subs:
        st.caption("Filing log")
        st.dataframe(pd.DataFrame(subs), hide_index=True)
