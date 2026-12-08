"""LangSmith tracing with PII masking (architecture.md Pattern 11).

Enable with env vars: LANGSMITH_TRACING=true, LANGSMITH_API_KEY=..., LANGSMITH_PROJECT=...
Kill switch for real data: LANGSMITH_HIDE_INPUTS=true / LANGSMITH_HIDE_OUTPUTS=true.
Every payload passes through guardrails.mask_obj before it leaves the system.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from src.common import config
from src.copilot.guardrails import mask_obj


def tracing_enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true" and bool(os.environ.get("LANGSMITH_API_KEY"))


@lru_cache(maxsize=1)
def _client():
    from langsmith import Client

    return Client(hide_inputs=mask_obj, hide_outputs=mask_obj)


def callbacks() -> List:
    if not tracing_enabled():
        return []
    from langchain_core.tracers import LangChainTracer

    return [LangChainTracer(client=_client(), project_name=config.LANGSMITH_PROJECT)]


def run_config(case_id: str, analyst_id: str, model_version: str | None) -> dict:
    import hashlib

    return {
        "configurable": {"thread_id": case_id},
        "callbacks": callbacks(),
        "run_name": f"investigate:{case_id}",
        "tags": ["fraud-copilot"],
        "metadata": {
            "case_id": case_id,
            "model_version": model_version,
            "analyst_id_hash": hashlib.sha256(analyst_id.encode()).hexdigest()[:12],
            "llm_provider": config.LLM_PROVIDER,
        },
        "recursion_limit": 40,
    }
