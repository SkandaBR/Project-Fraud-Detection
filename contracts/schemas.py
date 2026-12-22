"""Locked Pydantic v2 API contracts for all three modules.

Single source of truth (approach.md "Contract-First Rule"). Any change here must
keep `pytest tests/test_contracts.py` green.

Dataset note: the UPI 2024 dataset has no sender/customer id, so velocity is
computed per *cohort* (see `make_entity_key`). The contract keeps the generic
name `entity_key` so a real sender VPA can replace the cohort later without
changing any API.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Enums (Literal so neither code nor an LLM can invent new values)
# --------------------------------------------------------------------------- #
TxnType = Literal["P2P", "P2M", "Bill Payment", "Recharge"]
TxnStatus = Literal["SUCCESS", "FAILED"]
Decision = Literal["APPROVE", "REVIEW", "BLOCK"]
DecisionSource = Literal["RULE", "MODEL", "FAILSAFE", "NONE"]
ModelQuality = Literal["validated", "below_baseline", "unavailable"]
RecommendedAction = Literal["CONFIRM_BLOCK", "RELEASE", "ESCALATE", "REQUEST_INFO"]
Confidence = Literal["low", "medium", "high"]
Typology = Literal[
    "velocity_burst",
    "high_value_anomaly",
    "account_takeover",
    "mule_activity",
    "unusual_time_channel",
    "no_clear_typology",
]
CaseStatus = Literal["OPEN", "INVESTIGATED", "SAR_APPROVED", "CLOSED_NO_ACTION"]

TXN_ID_PATTERN = r"^TXN\d{10}$"


def make_entity_key(sender_bank: str, sender_state: str, sender_age_group: str, device_type: str) -> str:
    """Cohort key: the velocity entity when the dataset has no sender id (Transaction.entity_key
    uses `VPA:<sender_id>` instead whenever a sender id is present)."""
    return "|".join([sender_bank, sender_state, sender_age_group, device_type])


# --------------------------------------------------------------------------- #
# Module 1 — Ingestion & Velocity Store
# --------------------------------------------------------------------------- #
class Transaction(BaseModel):
    """One UPI transaction, renamed from the CSV's human headers."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(pattern=TXN_ID_PATTERN)
    timestamp: datetime
    transaction_type: TxnType
    merchant_category: str
    amount_inr: float = Field(gt=0)
    transaction_status: TxnStatus
    sender_age_group: str
    receiver_age_group: str
    sender_state: str
    sender_bank: str
    receiver_bank: str
    device_type: str
    network_type: str
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: str
    is_weekend: int = Field(ge=0, le=1)
    sender_id: Optional[str] = Field(
        default=None, max_length=64,
        description="Customer id / VPA when the source has one. Enables per-customer velocity; never a model feature.",
    )
    ongoing_call: bool = Field(default=False, description="True when a voice call is active during UPI checkout.")
    screen_sharing_active: bool = Field(default=False, description="True when screen sharing or casting is active during checkout.")
    remote_access_app_new: bool = Field(default=False, description="True when a remote-access app was recently installed.")
    upi_remark: Optional[str] = Field(default=None, max_length=160, description="Optional UPI payment note/remark entered by sender.")

    @property
    def entity_key(self) -> str:
        if self.sender_id:
            return f"VPA:{self.sender_id}"
        return make_entity_key(self.sender_bank, self.sender_state, self.sender_age_group, self.device_type)


class IngestResponse(BaseModel):
    transaction_id: str
    entity_key: str
    inserted: bool = Field(description="False when the id already existed (idempotent upsert).")


class VelocityFeatures(BaseModel):
    """Point-in-time features. Computed ONLY from transactions strictly before `as_of`."""

    entity_key: str
    as_of: datetime
    txn_count_1h: int = Field(ge=0)
    txn_count_24h: int = Field(ge=0)
    amt_sum_24h: float = Field(ge=0)
    prior_txn_count: int = Field(ge=0, description="All prior txns of this entity.")
    amt_zscore_entity: float = Field(description="Current amount vs this entity's prior amounts; 0 if <5 priors.")


# --------------------------------------------------------------------------- #
# Module 2 — Rules + LightGBM scorer
# --------------------------------------------------------------------------- #
class ScoreRequest(BaseModel):
    transaction: Transaction
    features: Optional[VelocityFeatures] = Field(
        default=None, description="If omitted, the scorer fetches them from Module 1."
    )


class RuleHit(BaseModel):
    rule_id: str
    severity: Literal["BLOCK", "REVIEW"]
    description: str


class ReasonCode(BaseModel):
    feature: str
    value: str
    shap_contribution: float


class ScoreResponse(BaseModel):
    transaction_id: str
    decision: Decision
    decision_source: DecisionSource
    fraud_score: Optional[float] = Field(default=None, ge=0, le=1)
    model_quality: ModelQuality
    model_version: Optional[str] = None
    rule_hits: List[RuleHit] = Field(default_factory=list)
    reason_codes: List[ReasonCode] = Field(default_factory=list)
    features: VelocityFeatures


# --------------------------------------------------------------------------- #
# Module 3 — Investigator Copilot
# --------------------------------------------------------------------------- #
class InvestigateRequest(BaseModel):
    transaction_id: str = Field(pattern=TXN_ID_PATTERN)
    analyst_id: str = Field(min_length=2, max_length=64)
    analyst_question: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("transaction_id", mode="before")
    @classmethod
    def _normalise_id(cls, v: str) -> str:
        return str(v).strip().upper()


class Evidence(BaseModel):
    claim: str = Field(description="One factual statement supporting the assessment.")
    source_tool: Literal[
        "get_transaction",
        "get_velocity_features",
        "get_risk_score",
        "search_sops",
        "get_entity_history",
        "get_unstructured_intel",
    ]


class SopCitation(BaseModel):
    chunk_id: str = Field(description="Exact chunk_id returned by search_sops.")
    why_relevant: str


class InvestigationReport(BaseModel):
    transaction_id: str
    summary: str = Field(description="3-5 sentence analyst summary. Only facts returned by tools.")
    risk_factors: List[Evidence] = Field(default_factory=list)
    sop_citations: List[SopCitation] = Field(default_factory=list)
    recommended_action: RecommendedAction
    typology: Typology
    confidence: Confidence


class SARDraft(BaseModel):
    transaction_id: str
    narrative: str
    amount_involved_inr: float = Field(ge=0)
    typology: Typology
    citations: List[SopCitation] = Field(default_factory=list)


class InvestigateResponse(BaseModel):
    case_id: str
    report: InvestigationReport
    sar_draft: Optional[SARDraft] = None
    mode: Literal["llm", "template"] = Field(description="template = deterministic fallback (no LLM).")
    verifier_passed: bool
    verifier_notes: List[str] = Field(default_factory=list)
    tool_calls_used: int = 0
    guardrail_events: List[str] = Field(default_factory=list)
    jev_assessment: Optional[dict] = None
    jev_l1: Optional[dict] = None
    jev_nexus: Optional[dict] = None


class SARApproval(BaseModel):
    case_id: str
    analyst_id: str = Field(min_length=2, max_length=64)
    approve: bool
    note: Optional[str] = Field(default=None, max_length=1000)
