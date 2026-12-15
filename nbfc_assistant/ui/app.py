"""Streamlit Workbench for the NBFC Fraud Investigation Assistant.

Inspired by `jev-explained` (AnswerCard probability bars + Session Timeline TracePanel):
  - Flagged transaction queue + showcase T-1042 quick-select
  - System 1 Triage Answer Cards (`fraud_risk` Score bars + `route` Choice probabilities)
  - System 2 MCP Tool Trace Timeline (transactions-mcp + policy-mcp) & Critic status
  - Cited Case Note + Human Approval / Override queue (`decide_action`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from nbfc_assistant import config  # noqa: E402
from nbfc_assistant.agent import investigate_transaction  # noqa: E402
from nbfc_assistant.approval_queue import decide_action, list_proposals  # noqa: E402
from nbfc_assistant.data.generate import generate_databases  # noqa: E402
from nbfc_assistant.llm_backend import get_backend  # noqa: E402
from nbfc_assistant.risk_engine import compute_risk_signals, open_readonly_db  # noqa: E402
from nbfc_assistant.schemas import InvestigationOutcome  # noqa: E402
from nbfc_assistant.triage import JevTriage, RuleTriage, jev_available  # noqa: E402

st.set_page_config(page_title="NBFC Fraud Investigation Assistant", layout="wide")

if not config.transactions_db_path().exists():
    generate_databases()


def _render_prob_bars(title: str, subtitle: str, probs: dict, highlight_key: str) -> None:
    st.markdown(f"**{title}** — `{subtitle}`")
    for k, p in sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True):
        val = max(0.0, min(float(p), 1.0))
        prefix = "▶ " if str(k) == str(highlight_key) else ""
        st.progress(val, text=f"{prefix}{k}: {val * 100:.0f}%")


with st.sidebar:
    st.header("System Status")
    analyst_id = st.text_input("Analyst ID", value=st.session_state.get("analyst_id", "analyst-nbfc-01"))
    st.session_state["analyst_id"] = analyst_id

    triage_mode = st.radio(
        "System 1 Triage",
        ["JevTriage (if key set)" if jev_available() else "RuleTriage (no Jev key)", "RuleTriage (Baseline)"],
        index=0,
    )
    backend_choice = st.selectbox(
        "System 2 Backend",
        ["auto", "gemini", "openrouter", "mock"],
        index=0,
        help="auto uses GOOGLE_API_KEY (gemini), else OPENROUTER_API_KEY (openrouter), else MockBackend.",
    )
    st.caption(f"Jev configured: **{'yes' if jev_available() else 'no'}**")
    st.caption(f"Gemini key: **{'yes' if config.GOOGLE_API_KEY else 'no'}** | OpenRouter key: **{'yes' if config.OPENROUTER_API_KEY else 'no'}**")
    if st.button("Regenerate Synthetic DB"):
        info = generate_databases()
        st.session_state.clear()
        st.success(f"Regenerated {info['transactions']} txns ({info['customers']} customers).")

st.title("NBFC Fraud Investigation Assistant (India · BFSI)")
st.caption("Prototype using synthetic data only. Paraphrased RBI 2026 notes must be verified against official RBI directions.")

with open_readonly_db() as conn:
    flagged_rows = conn.execute(
        """
        SELECT t.transaction_id, t.customer_id, c.name AS customer_name, t.amount_inr,
               t.channel, t.city, t.timestamp, t.note
        FROM transactions t
        JOIN customers c ON t.customer_id = c.customer_id
        WHERE t.flagged = 1
        ORDER BY CASE WHEN t.transaction_id = 'T-1042' THEN 0 ELSE 1 END, t.timestamp DESC
        LIMIT 80
        """
    ).fetchall()

flagged_df = pd.DataFrame([dict(r) for r in flagged_rows])
tab_investigate, tab_queue = st.tabs(["Investigate Flagged Queue", "Human Approval Queue"])

with tab_investigate:
    col_q, col_d = st.columns([1.2, 1.8])
    with col_q:
        st.subheader("Flagged Transactions")
        st.dataframe(
            flagged_df[["transaction_id", "customer_name", "amount_inr", "channel", "city", "timestamp"]],
            hide_index=True,
            height=290,
        )
        txn_ids = flagged_df["transaction_id"].tolist()
        selected_txn = st.selectbox("Select transaction", txn_ids, index=0)

    with col_d:
        sig_preview = compute_risk_signals(selected_txn)
        st.subheader(f"Transaction {selected_txn} — {sig_preview['customer_name']} ({sig_preview['customer_id']})")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Amount (INR)", f"₹{sig_preview['amount_inr']:,.0f}", f"{sig_preview['amount_vs_avg_ratio']}x avg")
        m2.metric("Payee Age", f"{sig_preview['payee_age_hours']} h")
        m3.metric("Device Age", f"{sig_preview['device_age_minutes']} m")
        m4.metric("Python Risk", sig_preview["risk_level"], f"{sig_preview['risk_score']:.2f}")
        if sig_preview["triggered_rules"]:
            st.write("**Triggered Signals:** " + " · ".join(f"`{r}`" for r in sig_preview["triggered_rules"]))

        if st.button("Run Triage & Investigation", type="primary"):
            triage_impl = JevTriage() if (triage_mode.startswith("Jev") and jev_available()) else RuleTriage()
            with st.spinner("Running System 1 Triage → MCP System 2 → Critic..."):
                try:
                    outcome = investigate_transaction(
                        selected_txn,
                        triage=triage_impl,
                        backend=get_backend(backend_choice),
                    )
                    st.session_state[f"outcome:{selected_txn}"] = outcome.model_dump_json()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Investigation failed: {exc}")

    raw_out = st.session_state.get(f"outcome:{selected_txn}")
    if raw_out:
        out = InvestigationOutcome.model_validate_json(raw_out)
        st.divider()

        # System 1 AnswerCards (jev-explained style)
        c_s1a, c_s1b = st.columns(2)
        with c_s1a:
            _render_prob_bars(
                "System 1 · fraud_risk (Score)",
                f"provider={out.triage.provider} · risk={out.triage.fraud_risk:.2f} · P(med+)={out.triage.fraud_risk_prob:.2f}",
                {"0 (Low)": out.triage.risk_probabilities.get("0", 0),
                 "1 (Medium)": out.triage.risk_probabilities.get("1", 0),
                 "2 (High)": out.triage.risk_probabilities.get("2", 0)},
                max(out.triage.risk_probabilities, key=lambda k: out.triage.risk_probabilities[k], default="2"),
            )
        with c_s1b:
            _render_prob_bars(
                "System 1 · route (Choice)",
                f"route={out.triage.route} · conf={out.triage.route_confidence:.2f} · {out.triage.latency_ms}ms",
                out.triage.route_probabilities,
                out.triage.route,
            )
        if out.triage.fallback_reason:
            st.info(out.triage.fallback_reason)

        # Two-column layout: Case Note (left) + Session Trace Timeline (right)
        left, right = st.columns([1.25, 1.0])
        with left:
            st.subheader("Case Note & Critic Verdict")
            if not out.system2_ran:
                st.info(f"System 2 skipped (route={out.triage.route}; status={out.status}).")
            elif out.case_note:
                cn = out.case_note
                if out.critic:
                    badge = "PASSED" if out.critic.passed else "FAILED (safe fallback)"
                    st.write(f"**Critic:** `{badge}` · revision_forced=`{out.critic.revision_forced}`")
                    if out.critic.violations:
                        st.warning("Violations: " + "; ".join(out.critic.violations))
                if cn.injection_warnings:
                    st.error("Prompt-Injection Redacted: " + " | ".join(cn.injection_warnings))
                st.success(f"**Proposed Action (PENDING):** `{cn.recommended_action}` · Risk `{cn.risk_level}` ({cn.risk_score})")
                st.write(cn.summary)
                st.markdown("**Cited Risk Signals**")
                st.dataframe(pd.DataFrame([s.model_dump() for s in cn.signals_cited]), hide_index=True)
                st.markdown("**Policy Citations**")
                if cn.abstained_policy:
                    st.warning("Policy retrieval abstained (`abstained_policy=True`).")
                for cit in cn.policy_citations:
                    st.write(f"- `{cit.policy_id}`: {cit.why_relevant}")
                st.caption(cn.rbi_verification_note)

            if out.proposal_id:
                st.divider()
                st.subheader(f"Human Decision · {out.proposal_id}")
                rationale = st.text_input("Analyst rationale", key=f"rat:{out.proposal_id}", placeholder="Verified via customer callback / escalation notes")
                b1, b2 = st.columns(2)
                if b1.button("Approve Proposed Action", key=f"app:{out.proposal_id}"):
                    try:
                        res = decide_action(out.proposal_id, analyst_id=analyst_id, decision="APPROVE", rationale=rationale)
                        st.success(f"Approved: {res}")
                    except Exception as exc:  # noqa: BLE001
                        st.warning(str(exc))
                override_act = b2.selectbox(
                    "Override action",
                    ["hold_and_verify", "request_info", "escalate_rbi_review", "approve"],
                    key=f"ovr_sel:{out.proposal_id}",
                )
                if b2.button("Override Proposed Action", key=f"ovr:{out.proposal_id}"):
                    try:
                        res = decide_action(
                            out.proposal_id,
                            analyst_id=analyst_id,
                            decision="OVERRIDE",
                            override_action=override_act,
                            rationale=rationale,
                        )
                        st.info(f"Overridden: {res}")
                    except Exception as exc:  # noqa: BLE001
                        st.warning(str(exc))

        with right:
            st.subheader(f"Session Trace ({out.steps_used}/{config.MAX_AGENT_STEPS} steps)")
            st.caption("Skills loaded: " + ", ".join(f"`{s}`" for s in out.skills_loaded))
            for step in out.tool_trace:
                with st.expander(f"Step {step.step:02d} · [{step.server}] {step.tool}({json.dumps(step.args)})"):
                    st.json(step.output)

with tab_queue:
    st.subheader("Approval Queue (Pending & Decided)")
    props = list_proposals()
    if not props:
        st.info("No proposals queued yet. Investigate a transaction in the first tab.")
    else:
        q_df = pd.DataFrame(props)[
            ["proposal_id", "transaction_id", "customer_id", "risk_level", "risk_score", "proposed_action", "status", "analyst_id", "final_action", "created_at"]
        ]
        st.dataframe(q_df, hide_index=True)
