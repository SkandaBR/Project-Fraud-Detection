---
name: triage-review
description: Interpret System 1 triage output (`fraud_risk`, `route`) and enforce route gating before launching System 2.
---

# Triage Review Skill

1. Inspect the System 1 `TriageResult` returned by `JevTriage` (TypeSafe System One) or `RuleTriage` (deterministic fallback).
2. Respect strict route gating:
   - `auto_clear`: Do NOT invoke the System 2 LLM loop. Log closure rationale directly.
   - `human`: Do NOT invoke the System 2 LLM loop. Route immediately to the senior analyst human queue.
   - `investigate`: Launch the System 2 agent (max 14 steps) to gather MCP evidence, check policies, and draft a cited case note.
3. Never treat triage scores as ground truth; always confirm numeric signals via `compute_risk_signals`.
