"""LLM factory with retry + fallback (architecture.md P4) and model routing (P12).

LLM_PROVIDER:
  foundry    -> ChatOpenAI against the Microsoft Foundry / Azure OpenAI v1 endpoint
                (base_url = <FOUNDRY_ENDPOINT>/openai/v1) — the openai SDK under the hood.
  openrouter -> ChatOpenAI against OpenRouter (https://openrouter.ai/api/v1).
  gemini     -> ChatGoogleGenerativeAI (optional extra: `uv sync --extra gemini`).
  none       -> no LLM; the copilot runs in deterministic template mode.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal, Optional, Type

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.common import config

log = logging.getLogger(__name__)
Tier = Literal["senior", "junior"]


@lru_cache(maxsize=4)
def _chat(tier: Tier) -> Optional[BaseChatModel]:
    provider = (config.LLM_PROVIDER or "none").lower()
    try:
        if provider == "foundry" and config.FOUNDRY_ENDPOINT and config.FOUNDRY_API_KEY:
            from langchain_openai import ChatOpenAI

            model = config.FOUNDRY_MODEL_SENIOR if tier == "senior" else config.FOUNDRY_MODEL_JUNIOR
            return ChatOpenAI(
                model=model,
                base_url=config.FOUNDRY_ENDPOINT.rstrip("/") + "/openai/v1",
                api_key=config.FOUNDRY_API_KEY,
                temperature=0,
                timeout=60,
                max_retries=0,  # retries handled by .with_retry below
            )
        if provider == "openrouter" and config.OPENROUTER_API_KEY:
            from langchain_openai import ChatOpenAI

            model = config.OPENROUTER_MODEL_SENIOR if tier == "senior" else config.OPENROUTER_MODEL_JUNIOR
            return ChatOpenAI(
                model=model,
                base_url="https://openrouter.ai/api/v1",
                api_key=config.OPENROUTER_API_KEY,
                temperature=0,
                timeout=60,
                max_retries=0,
            )
        if provider == "gemini" and config.GEMINI_API_KEY:
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = config.GEMINI_MODEL_SENIOR if tier == "senior" else config.GEMINI_MODEL_JUNIOR
            return ChatGoogleGenerativeAI(model=model, temperature=0, google_api_key=config.GEMINI_API_KEY)
    except Exception as exc:  # noqa: BLE001
        log.error("Could not create %s LLM (%s): %s", provider, tier, exc)
    return None


def llm_available() -> bool:
    return _chat("senior") is not None


def _resilient(primary: Runnable, backup: Optional[Runnable]) -> Runnable:
    r = primary.with_retry(stop_after_attempt=2, wait_exponential_jitter=True)
    if backup is not None:
        r = r.with_fallbacks([backup.with_retry(stop_after_attempt=2, wait_exponential_jitter=True)])
    return r


def tool_caller(tools: list) -> Optional[Runnable]:
    senior, junior = _chat("senior"), _chat("junior")
    if senior is None:
        return None
    return _resilient(senior.bind_tools(tools), junior.bind_tools(tools) if junior else None)


def structured(schema: Type[BaseModel], tier: Tier = "senior") -> Optional[Runnable]:
    primary = _chat(tier)
    if primary is None:
        return None
    other = _chat("junior" if tier == "senior" else "senior")
    return _resilient(primary.with_structured_output(schema), other.with_structured_output(schema) if other else None)
