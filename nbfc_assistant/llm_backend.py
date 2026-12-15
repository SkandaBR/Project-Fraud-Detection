"""Swappable System 2 LLM backends: Gemini (google-genai), OpenRouter, and deterministic Mock."""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from nbfc_assistant import config
from nbfc_assistant.schemas import CaseNoteDraft, PolicyCitation, SignalCitation

log = logging.getLogger(__name__)


@dataclass
class ToolCallReq:
    id: str
    name: str
    args: Dict[str, Any]


@dataclass
class LLMTurn:
    tool_calls: List[ToolCallReq] = field(default_factory=list)
    draft: Optional[CaseNoteDraft] = None
    raw_text: str = ""


class LLMBackend(ABC):
    name: str = "base"

    @abstractmethod
    def step(
        self,
        system_instruction: str,
        history: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
        force_final: bool = False,
    ) -> LLMTurn:
        """Execute one System 2 reasoning step returning either tool calls or a CaseNoteDraft."""


def _extract_json_obj(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


class GeminiBackend(LLMBackend):
    """Official `google-genai` SDK backend (Gemini free tier)."""

    name = "gemini"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        from google import genai

        key = api_key or config.GOOGLE_API_KEY
        if not key:
            raise RuntimeError("GOOGLE_API_KEY is required for GeminiBackend.")
        self._client = genai.Client(api_key=key)
        self._model = model or config.GEMINI_MODEL

    def step(
        self,
        system_instruction: str,
        history: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
        force_final: bool = False,
    ) -> LLMTurn:
        from google.genai import types

        contents: List[Any] = []
        for msg in history:
            role = "user" if msg["role"] in ("user", "tool") else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

        if force_final:
            cfg = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=CaseNoteDraft,
            )
            resp = self._client.models.generate_content(model=self._model, contents=contents, config=cfg)
            return LLMTurn(draft=CaseNoteDraft.model_validate_json(resp.text), raw_text=resp.text or "")

        decls = [
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters_json_schema=t["input_schema"],
            )
            for t in tool_schemas
        ]
        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            tools=[types.Tool(function_declarations=decls)],
        )
        resp = self._client.models.generate_content(model=self._model, contents=contents, config=cfg)
        calls: List[ToolCallReq] = []
        if getattr(resp, "function_calls", None):
            for idx, fc in enumerate(resp.function_calls):
                calls.append(ToolCallReq(id=f"gem_{idx}", name=fc.name, args=dict(fc.args or {})))
            return LLMTurn(tool_calls=calls)

        # No function calls -> request structured CaseNoteDraft
        txt = resp.text or ""
        try:
            return LLMTurn(draft=CaseNoteDraft.model_validate(_extract_json_obj(txt)), raw_text=txt)
        except Exception:  # noqa: BLE001
            return self.step(system_instruction, history, tool_schemas, force_final=True)


class OpenRouterBackend(LLMBackend):
    """OpenAI-compatible backend pointed at OpenRouter (budget System 2 models)."""

    name = "openrouter"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        from openai import OpenAI

        key = api_key or config.OPENROUTER_API_KEY
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouterBackend.")
        self._client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=45.0)
        self._model = model or config.OPENROUTER_MODEL

    def step(
        self,
        system_instruction: str,
        history: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
        force_final: bool = False,
    ) -> LLMTurn:
        msgs = [{"role": "system", "content": system_instruction}]
        for m in history:
            role = "user" if m["role"] in ("user", "tool") else "assistant"
            msgs.append({"role": role, "content": m["content"]})

        if force_final:
            msgs.append({
                "role": "user",
                "content": (
                    "Respond ONLY with valid JSON matching this schema:\n"
                    + json.dumps(CaseNoteDraft.model_json_schema())
                ),
            })
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=msgs,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            txt = resp.choices[0].message.content or "{}"
            return LLMTurn(draft=CaseNoteDraft.model_validate(_extract_json_obj(txt)), raw_text=txt)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tool_schemas
        ]
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=msgs,
            tools=tools,
            temperature=0.0,
        )
        msg = resp.choices[0].message
        if msg.tool_calls:
            return LLMTurn(
                tool_calls=[
                    ToolCallReq(
                        id=tc.id,
                        name=tc.function.name,
                        args=json.loads(tc.function.arguments or "{}"),
                    )
                    for tc in msg.tool_calls
                ]
            )
        txt = msg.content or ""
        try:
            return LLMTurn(draft=CaseNoteDraft.model_validate(_extract_json_obj(txt)), raw_text=txt)
        except Exception:  # noqa: BLE001
            return self.step(system_instruction, history, tool_schemas, force_final=True)


class MockBackend(LLMBackend):
    """Deterministic grounded System 2 backend for offline demos and unit tests."""

    name = "mock"

    def __init__(self, draft_mutator: Optional[Callable[[CaseNoteDraft, int], CaseNoteDraft]] = None):
        self._mutator = draft_mutator
        self._draft_calls = 0

    def step(
        self,
        system_instruction: str,
        history: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
        force_final: bool = False,
    ) -> LLMTurn:
        obs: Dict[str, Any] = {}
        tid = ""
        for m in history:
            if m["role"] == "user" and "transaction_id=" in m["content"]:
                for tok in m["content"].split():
                    if tok.startswith("transaction_id="):
                        tid = tok.split("=", 1)[1].strip(".,")
            if m["role"] == "tool":
                data = json.loads(m["content"])
                obs.setdefault(m["tool"], []).append(data)

        if not force_final:
            if "get_transaction" not in obs:
                return LLMTurn(tool_calls=[ToolCallReq("m1", "get_transaction", {"transaction_id": tid})])
            if "compute_risk_signals" not in obs:
                return LLMTurn(tool_calls=[ToolCallReq("m2", "compute_risk_signals", {"transaction_id": tid})])
            tx = obs["get_transaction"][-1]
            cid = tx.get("customer_id", "")
            if "get_customer_profile" not in obs and cid:
                return LLMTurn(tool_calls=[ToolCallReq("m3", "get_customer_profile", {"customer_id": cid})])
            if "get_recent_transactions" not in obs and cid:
                return LLMTurn(
                    tool_calls=[
                        ToolCallReq(
                            "m4",
                            "get_recent_transactions",
                            {"customer_id": cid, "before_timestamp": tx.get("timestamp", ""), "limit": 5},
                        )
                    ]
                )
            if "find_similar_cases" not in obs:
                return LLMTurn(tool_calls=[ToolCallReq("m5", "find_similar_cases", {"transaction_id": tid, "limit": 3})])
            if "search_policy" not in obs:
                sig = obs["compute_risk_signals"][-1]
                query = self._policy_query(sig)
                return LLMTurn(tool_calls=[ToolCallReq("m6", "search_policy", {"query": query, "top_k": 3})])

        self._draft_calls += 1
        draft = self._build_grounded_draft(tid, obs)
        if self._mutator is not None:
            draft = self._mutator(draft, self._draft_calls)
        return LLMTurn(draft=draft)

    @staticmethod
    def _policy_query(sig: Dict[str, Any]) -> str:
        parts = []
        if sig.get("payee_age_hours", 999) < 24 and sig.get("amount_vs_avg_ratio", 0) >= 3:
            parts.append("new beneficiary high amount")
        if sig.get("device_age_minutes", 999) < 120:
            parts.append("new device odd hour")
        if sig.get("txn_count_1h", 0) >= 3 or sig.get("inbound_unique_senders_24h", 0) >= 4:
            parts.append("velocity burst mule fan-in")
        if sig.get("travel_speed_kmph", 0) >= 500:
            parts.append("impossible travel")
        if sig.get("has_prior_large_precedent"):
            parts.append("legitimate precedent established payee")
        if sig.get("night_shift_regular"):
            parts.append("night-shift regular")
        parts.append("RBI NBFC reporting timelines")
        return " ".join(parts)

    @staticmethod
    def _build_grounded_draft(tid: str, obs: Dict[str, Any]) -> CaseNoteDraft:
        tx = (obs.get("get_transaction") or [{}])[-1]
        sig = (obs.get("compute_risk_signals") or [{}])[-1]
        pol = (obs.get("search_policy") or [{}])[-1]

        inj_warnings: List[str] = []
        for tool_name in ("get_transaction", "get_recent_transactions", "find_similar_cases"):
            for item in obs.get(tool_name, []):
                inj_warnings.extend(item.get("injection_warnings", []))

        risk_level = sig.get("risk_level", "MEDIUM")
        risk_score = float(sig.get("risk_score", 0.5))
        if risk_level == "HIGH":
            action = "escalate_rbi_review" if (sig.get("inbound_unique_senders_24h", 0) >= 4 or risk_score >= 0.85) else "hold_and_verify"
        elif risk_level == "MEDIUM":
            action = "request_info"
        else:
            action = "approve"

        signals_cited = [
            SignalCitation(name=k, value=sig[k])
            for k in (
                "amount_inr",
                "customer_avg_amount",
                "amount_vs_avg_ratio",
                "payee_age_hours",
                "device_age_minutes",
                "txn_count_1h",
                "travel_speed_kmph",
                "risk_score",
                "risk_level",
            )
            if k in sig
        ]
        abstained = bool(pol.get("abstained"))
        policy_citations = [] if abstained else [
            PolicyCitation(policy_id=r["policy_id"], why_relevant=r["title"])
            for r in pol.get("results", [])[:3]
        ]

        summary = (
            f"Transaction {tid} for {sig.get('customer_name', tx.get('customer_id', 'customer'))} "
            f"(INR {sig.get('amount_inr', tx.get('amount_inr', 0)):,.2f}, {sig.get('amount_vs_avg_ratio', '?')}x customer avg) "
            f"scored {risk_score} ({risk_level}). "
            f"Key indicators: {', '.join(sig.get('triggered_rules', [])) or 'none'}. "
            f"Recommended pending action: {action} for human analyst review."
        )
        if inj_warnings:
            summary += " Warning: prompt-injection text was detected and redacted in tool data."

        return CaseNoteDraft(
            transaction_id=tid,
            risk_level=risk_level,
            risk_score=risk_score,
            recommended_action=action,
            summary=summary,
            signals_cited=signals_cited,
            policy_citations=policy_citations,
            abstained_policy=abstained,
            injection_warnings=list(dict.fromkeys(inj_warnings)),
        )


def get_backend(name: str = "auto") -> LLMBackend:
    choice = (name or config.NBFC_LLM_BACKEND or "auto").lower()
    if choice == "gemini":
        return GeminiBackend()
    if choice == "openrouter":
        return OpenRouterBackend()
    if choice == "mock":
        return MockBackend()
    # auto
    if config.GOOGLE_API_KEY:
        return GeminiBackend()
    if config.OPENROUTER_API_KEY:
        return OpenRouterBackend()
    return MockBackend()
