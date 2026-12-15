# Technical Walkthrough — UPI Real-Time Fraud Detection

A concise, peer-level walkthrough of how transactions flow from ingestion to scoring, AI-assisted investigation, and human SAR sign-off.

---

## 1. System Walkthrough (At a Glance)

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
    TXN["UPI Event"] --> M1["M1: Velocity Store\n(ts < current_ts)"]
    M1 --> M2["M2: Rules + LightGBM\n(+ TreeSHAP)"]
    M2 -- "APPROVE" --> DONE["Auto-Approved\n(No LLM / Jev)"]
    M2 -- "REVIEW / BLOCK" --> CASE["Open Case"]
    NOTE["Analyst Question"] --> L1["L1: Regex + Jev Noul"]
    L1 --> GEN["M3: LangGraph Copilot\n(Plan → Tools → Draft)"]
    CASE --> GEN
    GEN --> JEV["Jev classify_case\n(Advisory Prior)"]
    JEV --> VER["Verifier (V1–V6) + L4"]
    VER --> UI["Streamlit UI\n(L5 Human SAR Sign-off)"]
```

| Stage | Module | Mode / Pattern | Output | Source |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ingest** | M1 Velocity Store | Deterministic, idempotent | `VelocityFeatures` | [`src/ingestion/velocity_store.py`](src/ingestion/velocity_store.py) |
| **2. Score** | M2 Rules + LightGBM | Deterministic + ML (no LLM) | `APPROVE` / `REVIEW` / `BLOCK` + SHAP | [`src/scoring/scorer.py`](src/scoring/scorer.py) |
| **3. Investigate** | M3 Copilot + Jev | Bounded LangGraph + System One | `InvestigationReport` + `SARDraft` | [`src/copilot/agent.py`](src/copilot/agent.py) |
| **4. Decide** | Analyst Workbench | Human-in-the-loop (L5) | `SARApproval` / Case resolution | [`src/ui/app.py`](src/ui/app.py) |

> **Contract-First Rule:** Every boundary uses locked Pydantic v2 models in [`contracts/schemas.py`](contracts/schemas.py).

---

## 2. Module 1 — Ingestion & Zero-Leakage Velocity ([`src/ingestion/`](src/ingestion/))

Transactions are replayed in timestamp order (`INSERT OR IGNORE` by `transaction_id` for idempotency). Online inference and offline training share the exact same `features_from_aggregates()` function, filtering strictly on `ts < current_ts`.

| Feature | Definition | Constraint / Fallback |
| :--- | :--- | :--- |
| `entity_key` | `VPA:<sender_id>` when present | Falls back to `sender_bank\|sender_state\|sender_age_group\|device_type` |
| `txn_count_1h` | Prior txns for `entity_key` in `(ts - 3600, ts)` | Strictly excludes current txn |
| `txn_count_24h` | Prior txns for `entity_key` in `(ts - 86400, ts)` | Strictly excludes current txn |
| `amt_sum_24h` | Sum of prior amounts in last 24h (INR) | Rounded to 2 decimals |
| `prior_txn_count` | All-time prior txn count for `entity_key` | Used to gate z-score stability |
| `amt_zscore_entity` | `(amount - mean) / std` over prior txns | `0.0` if `prior_txn_count < 5` |

---

## 3. Module 2 — Policy Rules & LightGBM Scorer ([`src/scoring/`](src/scoring/))

### Decision Priority Order ([`scorer.py`](src/scoring/scorer.py))

| Priority | Condition | Decision | `decision_source` |
| :---: | :--- | :--- | :--- |
| **1** | Any `BLOCK` rule hits | `BLOCK` | `RULE` |
| **2** | Model missing or inference fails | `REVIEW` (never fail-open) | `FAILSAFE` |
| **3** | `quality == "validated"` and `score >= block_thr` | `BLOCK` | `MODEL` |
| **4** | `score >= review_thr` (even if `below_baseline`) | `REVIEW` | `MODEL` |
| **5** | Any `REVIEW` rule hits | `REVIEW` | `RULE` |
| **6** | Otherwise | `APPROVE` | `NONE` |

### Hard Policy Rules ([`rules_engine.py`](src/scoring/rules_engine.py))

| Rule ID | Severity | Condition |
| :--- | :--- | :--- |
| `R001_LIMIT_BREACH` | `BLOCK` | `amount_inr > 100,000` |
| `R002_EXTREME_OUTLIER` | `BLOCK` | `amount_inr >= 20,000` and `amt_zscore_entity >= 8` |
| `R003_VELOCITY_BURST` | `REVIEW` | `txn_count_1h >= 3` |
| `R004_NIGHT_HIGH_VALUE` | `REVIEW` | `amount_inr >= 20,000` and `hour_of_day <= 4` |
| `R005_AMOUNT_ANOMALY` | `REVIEW` | `amount_inr >= 10,000` and `amt_zscore_entity >= 4` |
| `R006_HIGH_VALUE_WEB` | `REVIEW` | `amount_inr >= 25,000` and `device_type == "Web"` |

### LightGBM + Quality Gate ([`train.py`](src/scoring/train.py), [`features.py`](src/scoring/features.py), [`model_meta.json`](src/scoring/artifacts/model_meta.json))

| Aspect | Detail |
| :--- | :--- |
| **Features (19)** | **11 categorical** (`transaction_type`, `merchant_category`, `transaction_status`, age groups, state, banks, `device_type`, `network_type`, `day_of_week`) + **8 numeric** (`amount_inr`, `hour_of_day`, `is_weekend`, 5 velocity features) |
| **Explainability** | `booster.predict(X, pred_contrib=True)` returns top-3 positive TreeSHAP `ReasonCode`s |
| **Thresholds & Gate** | `review_thr` = 99.0th pct (`0.1014`), `block_thr` = 99.9th pct (`0.8596`); requires `lift >= 2.0` (`MIN_LIFT`) to be `"validated"` |
| **Current Synthetic Holdout** | Version `cbf2108af1`: AUC-PR `0.3849` (98.2x lift), ROC-AUC `0.9801`, review recall `55.6%` (`ATO` 68.4%, `MULE` 36.4%, `SCAM` 72.0%, `TESTING` 86.7%) |

---

## 4. Module 3 — Copilot, TypeSafe Jev & Guardrails ([`src/copilot/`](src/copilot/))

Only `REVIEW` and `BLOCK` cases trigger the LangGraph `StateGraph` (`input_guard -> planner -> generator <-> tools -> report -> verifier -> output_guard`). State is checkpointed per `case_id` (`SqliteSaver` locally) for crash recovery via `resume()`.

### Read-Only Copilot Tools ([`tools.py`](src/copilot/tools.py))

| Tool | Purpose | Scoping / Guard |
| :--- | :--- | :--- |
| `get_transaction` | Core payment attributes + `entity_key` | Scoped to `CASE_CONTEXT`; flags injection in text fields |
| `get_velocity_features` | Point-in-time velocity metrics | Strictly `ts < current_ts` |
| `get_risk_score` | M2 decision, `rule_hits`, `reason_codes` | Model must never re-derive or contradict score |
| `get_entity_history` | Up to 20 prior txns for same entity | Strictly before current txn timestamp |
| `search_sops` | Searches `##` chunks in [`docs/sops/`](docs/sops/) | Local BM25 or Azure AI Search; returns `chunk_id` |

### Role of TypeSafe Jev ([`jev.py`](src/copilot/jev.py))

Jev is an optional System One integration (`uv sync --extra jev`). Every entry point returns `None` on missing keys or API failure so the pipeline degrades cleanly.

| Function | Where Called | Mechanism | Business / Technical Role |
| :--- | :--- | :--- | :--- |
| `check_injection()` | `input_guard` ([`guardrails.py`](src/copilot/guardrails.py)) | `Noul` probability (`>= 0.75` threshold) | Semantic L1 prompt-injection detection on analyst questions after regex check |
| `classify_case()` | `report` ([`agent.py`](src/copilot/agent.py)) | `Choice` + `Noul` on PII-masked `RunEvidence` | Outputs `typology`, `recommended_action`, `confidence`, and `needs_sar_prob` as an advisory prior for the LLM or directly into [`template.py`](src/copilot/template.py) |

### Guardrail Locks & Verifier Checks

| Lock | Control | Enforcement Point |
| :--- | :--- | :--- |
| **L1** | Prompt-injection regex + Jev `Noul` | [`guardrails.py`](src/copilot/guardrails.py) (`check_l1_text`) |
| **L2** | Read-only tools locked to `CASE_CONTEXT` txn | [`tools.py`](src/copilot/tools.py) (`_scoped`) |
| **L3** | `10` investigations/min per analyst; `8` tool calls/run; `2` verifier loops | [`guardrails.py`](src/copilot/guardrails.py), [`agent.py`](src/copilot/agent.py) |
| **L4** | `BLOCK` cannot become `RELEASE`; PII masked (`VPA`, email, phone, PAN, card/account) | [`guardrails.py`](src/copilot/guardrails.py) (`enforce_output`, `mask_obj`) |
| **L5** | Human-only SAR approval with idempotency key | [`case_store.py`](src/copilot/case_store.py) (`approve_sar`) |

**Deterministic Verifier ([`verifier.py`](src/copilot/verifier.py)):** Checks `V1` cited tools ran, `V2` SOP `chunk_id`s were retrieved, `V3` numbers >= 100 exist in tool output (no hallucinated amounts), `V4` `get_risk_score` ran, `V5` `BLOCK` != `RELEASE`, and `V6` SAR amount == txn amount. After `MAX_VERIFIER_LOOPS` (`2`), it falls back to a grounded template report and sets `ESCALATE`.

---

## 5. Configuration, Backends & Testing

### Environment & Backend Matrix ([`src/common/config.py`](src/common/config.py), [`llm.py`](src/copilot/llm.py))

| Concern | Local MVP Default | Production / Cloud Option | Env Var |
| :--- | :--- | :--- | :--- |
| **Velocity Store** | SQLite (`data/velocity.db`) | Azure Cosmos DB (Free tier) | `VELOCITY_BACKEND` |
| **SOP Retriever** | Local BM25 (`docs/sops/`) | Azure AI Search (Free tier) | `RETRIEVER_BACKEND` |
| **Service Calls** | In-process Python calls | Azure Functions v2 HTTP | `SERVICE_MODE` |
| **Copilot LLM** | `none` (deterministic template) | `foundry`, `openrouter`, `gemini` | `LLM_PROVIDER` |
| **Tracing** | Off | LangSmith (PII-masked via `mask_obj`) | `LANGSMITH_TRACING` |

### Quick Walkthrough Commands

| Step | Command | Purpose |
| :--- | :--- | :--- |
| **1. Generate data** | `uv run python -m scripts.generate_synthetic` | Generates seeded synthetic UPI dataset |
| **2. Train model** | `uv run python -m src.scoring.train` | Trains LightGBM + writes `model.txt` & `model_meta.json` |
| **3. Replay stream** | `uv run python -m scripts.replay --reset --live-days 30` | Populates velocity store, scores live window, opens cases |
| **4. Launch UI** | `uv run streamlit run src/ui/app.py` | Opens analyst workbench at `http://localhost:8501` |
| **5. Run tests** | `uv run pytest` | Runs contract, leakage, rules/scorer, guardrails, Jev, and agent tests |
| **6. Run evals** | `uv run python -m tests.evals.run_evals` | Runs scenario evaluations (answer / working / judge) |
