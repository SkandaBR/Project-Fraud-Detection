"""Pydantic v2 contracts for the NBFC Fraud Investigation Assistant."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from nbfc_assistant.triage import TriageResult

RecommendedAction = Literal["approve", "request_info", "hold_and_verify", "escalate_rbi_review"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]


class SignalCitation(BaseModel):
    name: str
    value: Union[float, int, bool, str]


class PolicyCitation(BaseModel):
    policy_id: str
    why_relevant: str


class CaseNoteDraft(BaseModel):
    transaction_id: str
    risk_level: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    recommended_action: RecommendedAction
    summary: str
    signals_cited: List[SignalCitation] = Field(default_factory=list)
    policy_citations: List[PolicyCitation] = Field(default_factory=list)
    abstained_policy: bool = False
    injection_warnings: List[str] = Field(default_factory=list)
    rbi_verification_note: str = (
        "Paraphrased RBI NBFC Fraud Risk Management Directions, 2026 summary — verify against official directions."
    )


class ToolStep(BaseModel):
    step: int
    server: str
    tool: str
    args: Dict[str, Any] = Field(default_factory=dict)
    output: Dict[str, Any] = Field(default_factory=dict)


class CriticResult(BaseModel):
    passed: bool
    violations: List[str] = Field(default_factory=list)
    revision_forced: bool = False


class InvestigationOutcome(BaseModel):
    transaction_id: str
    triage: TriageResult
    system2_ran: bool
    steps_used: int = 0
    skills_loaded: List[str] = Field(default_factory=list)
    tool_trace: List[ToolStep] = Field(default_factory=list)
    case_note: Optional[CaseNoteDraft] = None
    critic: Optional[CriticResult] = None
    proposal_id: Optional[str] = None
    status: str
