# CLAUDE.md — working rules for this repo

Read `approach.md` (what) and `architecture.md` (how) before changing code.

- `contracts/schemas.py` is the single source of truth. Change it only together with `tests/test_contracts.py`.
- Zero target leakage: velocity features use only rows with `ts < current ts`. Online (`velocity_store.py`) and
  offline (`compute_features_offline`) must stay identical — `tests/test_leakage.py` enforces it.
- `fraud_flag` never leaves `src/scoring/train.py`.
- The LLM never decides or overrides a fraud decision; it explains and drafts. SAR filing needs a human (L5).
- Guardrails are code (`src/copilot/guardrails.py`, tool scoping in `tools.py`), not prompt text.
- Azure Functions: Python v2 decorator model only (`function_app.py`), no `function.json`.
- Free tiers only (Cosmos F, AI Search F); model artifact < 15 MB.
- Before committing: `uv run pytest` and `uv run python -m tests.evals.run_evals`.
