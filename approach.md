# BFSI Real-Time Fraud Detection Capstone — Repository Guide

## 1. Project Overview & Architecture
End-to-end Banking, Financial Services, and Insurance (BFSI) fraud detection pipeline built on the **IEEE-CIS Fraud Detection** dataset across three decoupled Python microservices deployed on Microsoft Azure:

1. **Module 1 — Ingestion & Velocity Store (`src/ingestion/`)** | *Owner: Member B*
   - Replays IEEE-CIS transactions chronologically (`TransactionDT`), persists entity state in **Azure Cosmos DB (Free Tier)**, and serves point-in-time rolling velocity features (`GET /api/features/{entity_key}`).
2. **Module 2 — Deterministic Rules + LightGBM Scorer (`src/scoring/`)** | *Owner: Member A*
   - Evaluates hard-block BFSI policy rules first, then scores grey-area transactions with a **LightGBM** classifier + **TreeSHAP** top reason codes (`POST /api/score`).
3. **Module 3 — Foundry Investigator Copilot & UI (`src/copilot/`, `src/ui/`)** | *Owner: Member C*
   - Retrieves matching compliance SOP sections from **Azure AI Search (Free Tier)**, generates grounded analyst explanations & SAR drafts via **Microsoft Foundry**, and renders a **Streamlit** investigator dashboard (`POST /api/investigate`).

---

## 2. Hard Architectural & Cost Guardrails
- **Contract-First Rule:** `contracts/schemas.py` is the single source of truth. Never change field names, types, or enum values without updating `contracts/schemas.py` and passing `pytest tests/test_contracts.py`.
- **Zero Target Leakage:** Velocity aggregations (`txn_count_1h`, `txn_count_24h`, `amt_sum_24h`, `amt_zscore_card`) MUST strictly exclude the current transaction (`TransactionDT < current_dt`). Never use post-transaction outcome columns.
- **Serverless & Scale-to-Zero Only:**
  - All HTTP APIs must use the **Azure Functions Python v2 decorator model** (`@app.route(...)` in `function_app.py`). Do NOT generate v1 `function.json` files.
  - Never create always-on Azure ML Managed Online Endpoints or VMs. Keep serialized LightGBM artifacts (`< 15 MB`) inside `src/scoring/artifacts/`.
  - Keep **Cosmos DB** and **Azure AI Search** strictly on their **Free (`F`)** tiers.
- **Current SDK Standards (2026):**
  - Use `azure-ai-projects` (`Foundry SDK`) or the standard `openai` SDK pointed at `https://<resource>.openai.azure.com/openai/v1` (or `anthropic` SDK at `/anthropic`). Do NOT use the retired `azure-ai-inference` beta package.
  - Use `pydantic>=2.7` (`model_dump()`, `model_validate_json()`).

---

## 3. Repository Layout
```text
bfsi-fraud-capstone/
├── CLAUDE.md
├── pyproject.toml                 # Managed via `uv`
├── contracts/
│   ├── __init__.py
│   └── schemas.py                 # Locked Pydantic v2 API contracts (A, B, C)
├── src/
│   ├── ingestion/
│   │   ├── function_app.py        # GET /api/features/{entity_key}, POST /api/ingest
│   │   └── velocity_store.py      # Cosmos DB read/write adapter
│   ├── scoring/
│   │   ├── function_app.py        # POST /api/score
│   │   ├── rules_engine.py        # Deterministic BFSI hard-block rules
│   │   ├── train.py               # Local LightGBM training + AUC-PR evaluation
│   │   ├── scorer.py              # LightGBM inference + TreeSHAP reason codes
│   │   └── artifacts/             # model.txt / lgbm_fraud.joblib (<15MB)
│   ├── copilot/
│   │   ├── function_app.py        # POST /api/investigate
│   │   ├── retriever.py           # Azure AI Search hybrid retriever
│   │   └── agent.py               # Microsoft Foundry grounded SAR generator
│   └── ui/
│       └── app.py                 # Streamlit analyst workbench
├── docs/
│   └── sops/                      # Markdown Fraud & AML SOPs indexed into AI Search
└── tests/
    ├── test_contracts.py
    ├── test_rules_and_scorer.py
    └── test_leakage.py