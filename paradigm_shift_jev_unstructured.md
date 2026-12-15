# Paradigm Shift: Unstructured Cross-Channel Intelligence & TypeSafe Jev

A code-reviewer walkthrough and architectural illustration of how unstructured OSINT and behavioral feeds connect with **TypeSafe Jev (System One)** to expose multi-channel fraud nexuses beyond tabular UPI scoring.

---

## 1. Illustration — End-to-End Dot-Connecting Flow

![End-to-End Paradigm Shift Flowchart](docs/images/paradigm_shift_flow.svg)

---

## 2. Ten-Point Code Review Summary

1. **Contract-First Schema Extension ([`g:/Fraud-Detection/Project-Fraud-Detection/contracts/schemas.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/contracts/schemas.py)):** Added `"get_unstructured_intel"` to the closed `Literal` union on `Evidence.source_tool` and added the backwards-compatible optional field `jev_nexus: Optional[dict] = None` to `InvestigateResponse` so verifier checks and UI serialization stay strongly typed.
2. **Centralized Dossier Store Configuration ([`g:/Fraud-Detection/Project-Fraud-Detection/src/common/config.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/common/config.py)):** Added `INTEL_PATH` (`UNSTRUCTURED_INTEL_PATH`, defaulting to `data/unstructured_intel.json`) to decouple dossier storage location from code and allow clean test/deployment overrides.
3. **Synthetic 5-Signal Dossier Generator with Hard Negatives ([`g:/Fraud-Detection/Project-Fraud-Detection/scripts/generate_unstructured_intel.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/scripts/generate_unstructured_intel.py)):** Built a deterministic, seeded generator correlating `upi_transactions_synthetic.csv` and open cases in `data/cases.db` across `social_connections`, `adverse_media`, `call_registry`, `ecommerce_purchases`, and `expenditure_shifts`—including ~15% benign-anomaly/namesake traps (`benign_namesake_and_wedding`, `benign_trader_or_travel`) plus `NEXUS_PRESETS` for UI/test scenarios; generated `905` dossiers covering all `42` open-case entities into [`g:/Fraud-Detection/Project-Fraud-Detection/data/unstructured_intel.json`](file:///g:/Fraud-Detection/Project-Fraud-Detection/data/unstructured_intel.json).
4. **Mtime-Invalidated, Label-Free Intel Store ([`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/intel_store.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/intel_store.py)):** Implemented `get_intel()` and `intel_stats()` with file `st_mtime` cache invalidation (so UI regenerations take effect immediately without restart) and strict projection to `INTEL_FIELDS` so internal `dossier_profile` labels never leak to tools or models.
5. **6th Read-Only, Case-Scoped Tool with L1/L4 Controls ([`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/tools.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/tools.py)):** Added `get_unstructured_intel(transaction_id)` to `TOOLS`, enforcing `CASE_CONTEXT` isolation via `_scoped()`, scanning unstructured text for indirect prompt injections via `detect_injection()` (emitting `_guardrail_note`), and masking PII (`VPA`, email, phone, PAN, card/account) via `_out()`.
6. **Multi-Primitive System One Nexus Engine ([`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/jev.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/jev.py)):** Added `JevNexusAssessment` and `analyze_unstructured_nexus()`, combining 5 `Noul` classifiers with explicit `true`/`false` criteria (`social_nexus_exposed`, `adverse_media_relevant`, `call_registry_nexus`, `ecommerce_layering_signal`, `expenditure_shift_unexplained`), a `0–4` `Score` rubric (`nexus_severity_score`), and a `Choice` classifier (`primary_nexus_driver`) in a single PII-masked `client.system_one()` call with `None` fail-safe fallback; also enriched `_evidence_state()` so `classify_case()` consumes `unstructured_intel`.
7. **LangGraph & Prompt Integration Without Test Overhead ([`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/agent.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/agent.py), [`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/prompts/system.md`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/prompts/system.md)):** Added `"get_unstructured_intel"` to `CORE_TOOLS`, `jev_nexus` to `CaseState`/`_response()`, and gated `analyze_unstructured_nexus()` on `ev.unstructured_intel.get("available")` so entities without dossiers incur zero extra System One calls while active dossiers feed advisory nexus priors into the senior LLM report prompt.
8. **Deterministic Template Fallback & Verifier Grounding ([`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/template.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/template.py), [`g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/verifier.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/copilot/verifier.py)):** Added `RunEvidence.unstructured_intel` and updated `build_report(..., jev_nexus=...)` to emit a grounded `get_unstructured_intel` `Evidence` item and nexus summary note without introducing ungrounded numbers `>= 100` that would trip verifier check `V3`.
9. **Interactive Dossier Viewer & Live Jev Nexus Sandbox ([`g:/Fraud-Detection/Project-Fraud-Detection/src/ui/app.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/src/ui/app.py)):** Added dossier regeneration in Step 1, a 5-feed dossier expander in Step 2, `jev_nexus` telemetry cards in the case investigation tab, and a live **Jev Unstructured Nexus Sandbox** tab (`NEXUS_PRESETS` + editable text areas) for real-time System One dot-connecting demos.
10. **Expanded Test Coverage & Live Verification ([`g:/Fraud-Detection/Project-Fraud-Detection/tests/test_guardrails.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/tests/test_guardrails.py), [`g:/Fraud-Detection/Project-Fraud-Detection/tests/test_jev.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/tests/test_jev.py)):** Updated `test_l2_tools_are_read_only` for the 6-tool surface and added `test_jev_unstructured_nexus_noul_score_choice` and `test_unstructured_intel_tool_masks_pii_and_flags_injection`; verified `60 passed in 37.40s` (`pytest`), `7/7` answer & working ([`g:/Fraud-Detection/Project-Fraud-Detection/tests/evals/run_evals.py`](file:///g:/Fraud-Detection/Project-Fraud-Detection/tests/evals/run_evals.py)), and a live `typesafe/jev-1.14-20261014` call returning `nexus_severity_score=3.99/4` (`0.99` confidence).

---

## 3. Illustration — Runtime Investigation & Guardrail Sequence

![Runtime Investigation and Guardrail Sequence](docs/images/jev_nexus_sequence.svg)

---

## 4. Illustration — Contextual Reasoning vs. Hard-Negative Traps

Why Jev evaluates explicit `true`/`false` criteria instead of naive keyword rules:

![Contextual Reasoning vs Hard-Negative Traps](docs/images/hard_negative_filtering.svg)

---

## 5. Verification Snapshot

| Check | Command | Observed Result |
| :--- | :--- | :--- |
| **Intel Generation** | `.\.venv\Scripts\python.exe -m scripts.generate_unstructured_intel` | `905` dossiers (`42` open-case entities covered) written to `data/unstructured_intel.json` |
| **Unit & Guardrail Suite** | `.\.venv\Scripts\pytest.exe` | `60 passed in 37.40s` (temp DB isolation, `JEV_ENABLED=false`, mocked `httpx2` wire tests) |
| **Golden Scenario Evals** | `.\.venv\Scripts\python.exe -m tests.evals.run_evals` | `7/7` answer, `7/7` working (`template` mode; judge skipped with `LLM_PROVIDER=none`) |
| **Live Jev API Smoke Test** | `jev.analyze_unstructured_nexus(NEXUS_PRESETS["Mule Syndicate + Handler Call + Gift Cards"])` | `typesafe/jev-1.14-20261014` -> `nexus_severity_score=3.99/4` (`0.99` conf), `primary_driver='call_registry'` |
