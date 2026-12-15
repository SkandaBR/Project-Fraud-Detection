"""System 1 Triage interface with JevTriage (TypeSafe SDK) and RuleTriage (baseline/fallback).

API verified against `typesafe-sdk` 0.7.6 and https://docs.typesafe.ai/concepts/system-one:
  - `Score` takes ordered `criteria: Sequence[str]` and returns `ScoreAnswer` with
    `.score` (probability-weighted expected value), `.confidence`, `.probabilities` (`dict[int, float]`),
    and `.legend` (`dict[int, str]`).
  - `Choice` takes `criteria: Mapping[str, str | None]` and returns `ChoiceAnswer` with
    `.choice`, `.confidence`, and `.probabilities`.
"""
from __future__ import annotations

import importlib.util
import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

from nbfc_assistant import config
from nbfc_assistant.risk_engine import compute_risk_signals

log = logging.getLogger(__name__)

Route = Literal["auto_clear", "investigate", "human"]


class TriageResult(BaseModel):
    transaction_id: str
    fraud_risk: float = Field(ge=0.0, le=1.0, description="Normalized fraud risk score (0..1).")
    fraud_risk_prob: float = Field(ge=0.0, le=1.0, description="Calibrated probability of medium+ fraud risk.")
    route: Route
    route_confidence: float = Field(ge=0.0, le=1.0)
    route_probabilities: Dict[str, float] = Field(default_factory=dict)
    risk_probabilities: Dict[str, float] = Field(default_factory=dict)
    provider: Literal["jev", "rule"]
    model: Optional[str] = None
    latency_ms: int = 0
    usage: Dict[str, Any] = Field(default_factory=dict)
    signals: Dict[str, Any]
    fallback_reason: Optional[str] = None


class Triage(ABC):
    """System 1 triage contract."""

    @abstractmethod
    def evaluate(self, transaction_id: str, db_path: Optional[Path] = None) -> TriageResult:
        """Score a transaction and return calibrated risk + route (`auto_clear|investigate|human`)."""


class RuleTriage(Triage):
    """Deterministic rule-based triage used both as benchmark baseline and fallback."""

    def evaluate(self, transaction_id: str, db_path: Optional[Path] = None) -> TriageResult:
        sig = compute_risk_signals(transaction_id, db_path=db_path)
        s = float(sig["risk_score"])
        extreme_human = (
            (sig["travel_speed_kmph"] >= 500.0 and sig["txn_count_1h"] >= 3)
            or (sig["inbound_unique_senders_24h"] >= 7 and sig["txn_count_1h"] >= 3)
        )
        if s < 0.30:
            route: Route = "auto_clear"
            probs = {"auto_clear": round(1.0 - s, 4), "investigate": round(s, 4), "human": 0.0}
        elif extreme_human:
            route = "human"
            probs = {"auto_clear": 0.0, "investigate": round(1.0 - s, 4), "human": round(s, 4)}
        else:
            route = "investigate"
            probs = {"auto_clear": 0.05, "investigate": 0.85, "human": 0.10}

        return TriageResult(
            transaction_id=transaction_id,
            fraud_risk=round(s, 4),
            fraud_risk_prob=round(min(max(s, 0.0), 1.0), 4),
            route=route,
            route_confidence=probs[route],
            route_probabilities=probs,
            risk_probabilities={"0": round(max(0.0, 1.0 - s), 4), "1": round(s * 0.4, 4), "2": round(s * 0.6, 4)},
            provider="rule",
            signals=sig,
        )


def _jev_auth() -> tuple[Optional[str], Optional[str], str]:
    if config.TYPESAFE_API_KEY:
        base = config.JEV_BASE_URL
        default_m = "~typesafe/jev-latest" if (base and "openrouter.ai" in base) else "jev-latest"
        return config.TYPESAFE_API_KEY, base, config.JEV_MODEL or default_m
    if config.OPENROUTER_API_KEY:
        base = config.JEV_BASE_URL or "https://openrouter.ai/api"
        default_m = "~typesafe/jev-latest" if "openrouter.ai" in base else "jev-latest"
        return config.OPENROUTER_API_KEY, base, config.JEV_MODEL or default_m
    return None, config.JEV_BASE_URL, config.JEV_MODEL or "jev-latest"


def jev_available() -> bool:
    api_key, _, _ = _jev_auth()
    return bool(api_key) and importlib.util.find_spec("typesafe_sdk") is not None


class JevTriage(Triage):
    """System 1 triage powered by TypeSafe's Jev (`Score` + `Choice`)."""

    def __init__(self, client: Any = None, fallback: Optional[Triage] = None, allow_fallback: bool = True):
        self._injected_client = client
        self._fallback = fallback or RuleTriage()
        self._allow_fallback = allow_fallback

    def _get_client(self):
        if self._injected_client is not None:
            return self._injected_client
        api_key, base_url, model = _jev_auth()
        if not api_key:
            return None
        from typesafe_sdk import TypeSafeClient

        kwargs: Dict[str, Any] = {"api_key": api_key, "model": model, "timeout": config.JEV_TIMEOUT}
        if base_url:
            kwargs["base_url"] = base_url
        return TypeSafeClient(**kwargs)

    def evaluate(self, transaction_id: str, db_path: Optional[Path] = None) -> TriageResult:
        sig = compute_risk_signals(transaction_id, db_path=db_path)
        client = self._get_client()
        if client is None:
            if not self._allow_fallback:
                raise RuntimeError("TypeSafe Jev client unavailable (no API key configured).")
            res = self._fallback.evaluate(transaction_id, db_path=db_path)
            res.fallback_reason = "Jev API key unavailable; used RuleTriage fallback."
            return res

        try:
            from typesafe_sdk import Choice, Score

            state = {
                "transaction_id": sig["transaction_id"],
                "city": sig["city"],
                "timestamp": sig["timestamp"],
                "amount_inr": sig["amount_inr"],
                "customer_avg_amount": sig["customer_avg_amount"],
                "amount_vs_avg_ratio": sig["amount_vs_avg_ratio"],
                "has_prior_large_precedent": sig["has_prior_large_precedent"],
                "txn_count_1h": sig["txn_count_1h"],
                "txn_count_24h": sig["txn_count_24h"],
                "payee_age_hours": sig["payee_age_hours"],
                "device_age_minutes": sig["device_age_minutes"],
                "travel_speed_kmph": sig["travel_speed_kmph"],
                "odd_hour": sig["odd_hour"],
                "night_shift_regular": sig["night_shift_regular"],
                "round_amount": sig["round_amount"],
                "inbound_unique_senders_24h": sig["inbound_unique_senders_24h"],
                "python_risk_score": sig["risk_score"],
                "python_risk_level": sig["risk_level"],
                "triggered_rules": sig["triggered_rules"],
            }
            t0 = time.perf_counter()
            resp = client.system_one(
                state=state,
                questions={
                    "fraud_risk": Score(
                        instructions=(
                            "Rate the fraud risk of this NBFC transaction on an ordered 0-2 scale "
                            "using the computed behavioral signals and hard-legitimate precedent flags."
                        ),
                        criteria=[
                            "Low risk: routine behavior, or hard-legitimate pattern (established precedent, plausible travel speed, or night-shift regular profile).",
                            "Medium risk: single anomaly or ambiguous signals needing System 2 investigation.",
                            "High risk: strong multi-signal fraud indicators (new payee + high amount, brand-new device, velocity burst, impossible travel, or mule fan-in).",
                        ],
                    ),
                    "route": Choice(
                        instructions="Select the operational triage route for this transaction.",
                        criteria={
                            "auto_clear": "Low risk routine activity or clear legitimate precedent requiring no investigation.",
                            "investigate": "Medium or high risk anomaly where System 2 should inspect history, policy, and draft a cited case note.",
                            "human": "Extreme multi-rule fraud spike (e.g. impossible travel + velocity burst) requiring immediate human queue without automated delay.",
                        },
                    ),
                },
            )
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            score_ans = resp.scores["fraud_risk"]
            route_ans = resp.choices["route"]
            # Score criteria has 3 ordered levels (0, 1, 2) -> normalize expected score to [0, 1]
            norm_risk = round(min(max(float(score_ans.score) / 2.0, 0.0), 1.0), 4)
            med_plus_prob = round(
                min(max(float(score_ans.probabilities.get(1, 0.0)) + float(score_ans.probabilities.get(2, 0.0)), 0.0), 1.0),
                4,
            )
            # Confidence-aware safety gate (inspired by jev-explained): never auto_clear uncertain cases
            chosen_route: Route = route_ans.choice
            if chosen_route == "auto_clear" and (route_ans.confidence < 0.60 or med_plus_prob >= 0.35):
                chosen_route = "investigate"

            return TriageResult(
                transaction_id=transaction_id,
                fraud_risk=norm_risk,
                fraud_risk_prob=med_plus_prob,
                route=chosen_route,
                route_confidence=round(float(route_ans.confidence), 4),
                route_probabilities={k: round(float(v), 4) for k, v in route_ans.probabilities.items()},
                risk_probabilities={str(k): round(float(v), 4) for k, v in score_ans.probabilities.items()},
                provider="jev",
                model=resp.model,
                latency_ms=latency_ms,
                usage=resp.usage.model_dump() if getattr(resp, "usage", None) else {},
                signals=sig,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("JevTriage failed for %s: %s", transaction_id, exc)
            if not self._allow_fallback:
                raise
            res = self._fallback.evaluate(transaction_id, db_path=db_path)
            res.fallback_reason = f"JevTriage error ({type(exc).__name__}); used RuleTriage fallback."
            return res
