# Project-Fraud-Detection — UPI Real-Time Fraud MVP

Minimum viable product of the design in [`architecture.md`](architecture.md) / [`approach.md`](approach.md).

Two datasets, both committed in the repo root:

| File | What it is | Model result (time holdout) |
|---|---|---|
| `upi_transactions_synthetic.csv` **(default)** | Agent-based simulation, 5,000 customers, 4 fraud typologies, realistic overlap — `scripts/generate_synthetic.py` | AUC-PR 0.38 (98x lift), ROC-AUC 0.98, 56% of fraud caught in top 1% |
| `upi_transactions_2024.csv` | Original 250k-row file; labels are independent of every column | AUC-PR = base rate, ROC-AUC 0.50 → model gated `below_baseline` |

> The synthetic results show the pipeline works end-to-end. The model learns the behaviour the simulator
> encodes, so these numbers are **not** evidence of real-world detection performance.

```
Module 1  Ingestion & velocity store   src/ingestion/   point-in-time velocity, idempotent replay
Module 2  Rules + LightGBM scorer      src/scoring/     6 policy rules → LightGBM + TreeSHAP → APPROVE/REVIEW/BLOCK
Module 3  Investigator copilot + UI    src/copilot/     LangGraph planner → generator ⇄ tools → verifier, 5 guardrail locks
                                       src/ui/app.py    Streamlit analyst workbench with SAR approval (human-in-the-loop)
```

## Quick start (Windows / macOS / Linux)

```bash
uv sync --extra dev                       # or: pip install -e ".[dev]"
uv run python -m scripts.generate_synthetic   # writes upi_transactions_synthetic.csv (seeded, ~20 s)
uv run python -m src.scoring.train        # trains LightGBM, writes src/scoring/artifacts/ (+ per-typology recall)
uv run python -m scripts.replay --reset --live-days 30   # history + live-scores the last 30 days, opens cases
uv run streamlit run src/ui/app.py        # analyst workbench at http://localhost:8501
```

Tests and evals:

```bash
uv run pytest                             # contracts, leakage, rules/scorer, guardrails, agent (46 tests)
uv run python -m tests.evals.run_evals    # golden set: answer / working / LLM-judge
```

## Turning on the LLM and LangSmith

Copy `.env.example` to `.env`. Without an LLM the copilot runs in **template mode**: the same LangGraph,
tools, verifier and guardrails, with a deterministic report. To use a model:

| Provider | Settings |
|---|---|
| Microsoft Foundry (architecture default) | `LLM_PROVIDER=foundry`, `FOUNDRY_ENDPOINT`, `FOUNDRY_API_KEY`, model deployment names |
| OpenRouter (chat LLM) | `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY` |
| Gemini free tier | `uv sync --extra gemini`, `LLM_PROVIDER=gemini`, `GOOGLE_API_KEY` |
| TypeSafe Jev (System One L1 + classification) | `uv sync --extra jev`, `TYPESAFE_API_KEY` or `OPENROUTER_API_KEY` (falls back cleanly when unset) |

LangSmith: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`. Traces are PII-masked before upload
(`src/copilot/tracing.py`). `uv run python -m tests.evals.run_evals --langsmith` logs a dataset + experiment.

## Blind test (unlabelled data)

`test_data/` holds an out-of-time test set the model has never seen: the same 5,000 customers in
Jan–Mar 2025 (79,237 transactions, 240 fraud). The test file has **no label columns**; labels live
only in the answer key.

```bash
uv run python -m scripts.generate_synthetic --blind-test          # regenerate (seeded)
uv run python -m scripts.score_blind --input test_data/upi_blind_test_202501_90d.csv
uv run python -m scripts.evaluate_predictions --pred test_data/upi_blind_test_202501_90d_predictions.csv --key test_data/upi_blind_test_202501_90d_answer_key.csv
```

Result (model `cbf2108af1`): AUC-PR 0.45 (148x base rate), ROC-AUC 0.99; REVIEW+BLOCK flags 3.5% of
traffic and catches 73% of fraud. Model-driven blocks are 83% precise, but rule R002 blocked 175
genuine payments and no fraud, so R002 should be downgraded to REVIEW (decision for Compliance).

## Synthetic data: how it is generated

Simulation, not a generative model trained on the original CSV (that CSV has no signal to learn).
Genuine customers get a profile (typical amount, activity rate, active hours, primary device, home bank) and
produce everyday payments, legitimate big payments, shopping sprees, retries after bank failures, and
"trader" days. Fraud is injected as behaviour: **ATO** (bursts of 2-10x payments, often new device/Web),
**MULE** (sudden many mid-value P2P transfers), **SCAM** (1-2 large payments by an older customer on
their own device), **TESTING** (failed small attempts then a larger success). ~5% of fraud events are
left unlabelled. `sender_id` gives true per-customer velocity; `fraud_type` is for evaluation only.

Known gap surfaced by the synthetic data: the six rules were tuned on cohort data and are noisy per
customer (rules alone: 1.5% precision, 9.5% recall on the holdout; R003 fires on genuine shopping
sprees, R002 blocks some genuine big payments). Rule thresholds need tuning with Compliance.

## Original dataset: what it can and cannot show

| Finding | Consequence in the MVP |
|---|---|
| `fraud_flag` is statistically independent of every column (fraud rate 0.15–0.25% in every slice) | LightGBM gets AUC-PR ≈ base rate (ROC-AUC ≈ 0.50). `train.py` marks it **`below_baseline`**; the scorer lets it route its top 1% to REVIEW but **never BLOCK**. Rules carry the decisions. |
| No sender / customer id | Velocity is computed per **cohort** `sender_bank|sender_state|sender_age_group|device_type` (1,199 cohorts). Swap in a sender VPA by changing `make_entity_key`. |
| No free-text fields | Prompt-injection guard (L1) is exercised through the analyst question and tests. |

The pipeline is dataset-agnostic: point `UPI_DATA_PATH` at data with real signal (or adapt `loader.py` for
IEEE-CIS) and the quality gate will promote the model to `validated` automatically when lift ≥ 2×.

## Design patterns → code

| Pattern (10X deck) | Where |
|---|---|
| 1 Structured outputs | `contracts/schemas.py`, `with_structured_output` in `agent.py` |
| 2 Workflow vs agent | Modules 1–2 deterministic; only `agent.py` loops |
| 3 Typed tools | `src/copilot/tools.py` (Pydantic args, docstrings, errors → messages) |
| 4 Retry & fallback | `src/common/resilience.py`, `llm.py` (`with_retry` / `with_fallbacks`), template fallback, rules-only fail-safe |
| 5 Loops | LangGraph planner → generator ⇄ tools → verifier (`verifier.py`) |
| 6 Memory | velocity store (runtime), checkpointed thread per case (short-term), `case_store.py` (long-term) |
| 7 MCP | stretch goal (not in MVP) |
| 8 Guardrails | `guardrails.py` L1/L3/L4, tool scoping L2, SAR approval L5 |
| 9 Multi-agent | intentionally not used (lowest rung that works) |
| 10 Checkpointing | SqliteSaver per `case_id`, `resume()`, replay cursor, SAR idempotency key |
| 11 Tracing & evals | `tracing.py` (LangSmith), `tests/evals/` |
| 12 Latency & cost | rules → model → LLM only for REVIEW/BLOCK; junior model for planning, senior for reports |

## Azure deployment notes

Each module folder (`src/ingestion`, `src/scoring`, `src/copilot`) is an Azure Functions v2 app
(`function_app.py` + `host.json`). Package `contracts/` and `src/common/` with each app.
Set `VELOCITY_BACKEND=cosmos`, `RETRIEVER_BACKEND=azure`, `SERVICE_MODE=http` and the URLs in the
Function App settings. The Cosmos and Azure AI Search adapters are written but were not tested against
live services in this MVP; for durable copilot checkpoints in Azure, replace `SqliteSaver` in
`agent.get_graph()` with a Cosmos DB LangGraph checkpointer (`langchain-azure-cosmosdb`).

The SOPs in `docs/sops/` are illustrative samples, not real bank policy.
