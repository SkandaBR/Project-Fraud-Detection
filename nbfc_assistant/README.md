# Fraud Investigation Assistant for NBFCs (India, BFSI)

Prototype demonstrating two-tier fraud triage and investigation on **synthetic data only**:
- **System 1 Triage (`nbfc_assistant/triage.py`):** `Triage` interface with `JevTriage` (TypeSafe System One `Score` + `Choice`, verified against `typesafe-sdk` and https://docs.typesafe.ai/concepts/system-one) and `RuleTriage` (deterministic baseline & fallback). Routes every flagged transaction to `auto_clear`, `investigate`, or `human`.
- **System 2 Agent (`nbfc_assistant/agent.py`, `llm_backend.py`):** Runs **only** when `route == "investigate"`, max **14 steps**, via swappable backends (`GeminiBackend` via `google-genai`, `OpenRouterBackend`, or `MockBackend`).
- **Dual MCP Servers (`nbfc_assistant/mcp_servers/`):**
  - `transactions-mcp`: strictly read-only SQLite (`mode=ro`), 5 read-only tools, zero money-moving tools, tool-layer prompt-injection redaction & warnings, never accesses `labels.db`.
  - `policy-mcp`: hybrid BM25 + TF-IDF/SVD vector search fused with Reciprocal Rank Fusion (RRF) over the fraud playbook and paraphrased notes on the **RBI NBFC Fraud Risk Management Directions, 2026**, grading results `good`/`weak` with up to 3 query rewrites and abstention.
- **Agent Skills (`skills/`):** `triage-review`, `investigate-transaction`, `write-case-note`, and `escalation-and-reporting` (`SKILL.md` files).
- **Code-Level Critic (`nbfc_assistant/critic.py`):** Verifies retrieved citations, exact signal values, Python risk engine parity, never `"approve"` on `HIGH` risk, and surfaces tool-layer injection warnings—forcing one revision on failure.
- **Approval Queue (`nbfc_assistant/approval_queue.py`):** `propose_action` writes `PENDING` proposals only; human analysts approve or override via `decide_action`.

> **RBI Verification Notice:** All RBI NBFC Fraud Risk Management Directions, 2026 references in `policy_corpus.py` and `skills/` are paraphrased summaries for learning/demo use only. Verify exact obligations, thresholds, and timelines against the official RBI directions.

## Quick Start

```powershell
# 1. Install dependencies
uv sync --extra dev --extra jev

# 2. Generate synthetic databases (transactions.db + isolated labels.db)
uv run python -m nbfc_assistant.data.generate

# 3. Run the T-1042 showcase CLI demo (Priya Nair, C-221)
uv run python -m nbfc_assistant.cli_demo --txn T-1042

# 4. Launch the Streamlit MVP workbench (or double-click start_nbfc_mvp.bat)
.\start_nbfc_mvp.bat
```

## Tests & Evaluations

```powershell
# Run NBFC pytest suite (24 tests)
uv run pytest nbfc_assistant/tests -v

# Run dev/test triage comparison + Policy Q&A evals
uv run python -m nbfc_assistant.evals.run_evals

# Optional: run live JevTriage sample on test split (requires TYPESAFE_API_KEY or OPENROUTER_API_KEY)
uv run python -m nbfc_assistant.evals.run_evals --live-jev --jev-limit 20
```

## Verified vs Not Tested Live
- **Verified offline (`uv run pytest nbfc_assistant/tests -v`):** Synthetic dataset generation & `T-1042`, strict `labels.db` isolation, SQLite `mode=ro` write rejection, zero money-moving tools, prompt-injection redaction & surfacing, `policy-mcp` hybrid RRF + 3 rewrites + abstention, `JevTriage` `Score`+`Choice` wire serialization via `httpx2.MockTransport`, System 2 route gating & 14-step budget, Critic failure detection + 1 forced revision, pending-only approval queue, CLI demo, and Streamlit syntax compilation.
- **Not run live in automated CI:** `GeminiBackend` (`google-genai`) and `OpenRouterBackend` live tool-calling loops and full-dataset live `JevTriage` evals (these require live API keys at runtime).
