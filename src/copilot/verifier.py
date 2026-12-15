"""Verifier (architecture.md Pattern 5): deterministic checks that the draft is grounded.

Checks
  V1 every Evidence.source_tool was actually called in this run
  V2 every SopCitation.chunk_id was actually returned by search_sops in this run
  V3 every amount-like number in the text exists in the tool results (no invented amounts)
  V4 get_risk_score was called before the assessment ("check the working")
  V5 recommended_action is consistent with the scoring decision
  V6 SAR amount equals the transaction amount
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from langchain_core.messages import BaseMessage, ToolMessage

from contracts.schemas import InvestigationReport, SARDraft

_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d+))?")
SMALL_NUMBER = 100  # counts, hours, std-devs, percentages are not policed as amounts


@dataclass
class RunEvidence:
    tools_called: Set[str] = field(default_factory=set)
    results: Dict[str, List[Any]] = field(default_factory=dict)
    chunk_ids: Set[str] = field(default_factory=set)
    numbers: Set[float] = field(default_factory=set)

    @property
    def transaction(self) -> Optional[dict]:
        return (self.results.get("get_transaction") or [None])[-1]

    @property
    def score(self) -> Optional[dict]:
        return (self.results.get("get_risk_score") or [None])[-1]

    @property
    def features(self) -> Optional[dict]:
        return (self.results.get("get_velocity_features") or [None])[-1]

    @property
    def unstructured_intel(self) -> Optional[dict]:
        return (self.results.get("get_unstructured_intel") or [None])[-1]

    @property
    def sops(self) -> List[dict]:
        out: List[dict] = []
        for r in self.results.get("search_sops", []):
            out.extend(r.get("results", []))
        return out


def _walk_numbers(obj: Any, acc: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(round(float(obj), 2))
    elif isinstance(obj, str):
        for m in _NUM.finditer(obj):
            acc.add(round(float(m.group(0).replace(",", "")), 2))
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _walk_numbers(v, acc)


def collect_evidence(messages: List[BaseMessage]) -> RunEvidence:
    ev = RunEvidence()
    for m in messages:
        if not isinstance(m, ToolMessage) or getattr(m, "status", "success") == "error":
            continue
        try:
            data = json.loads(m.content) if isinstance(m.content, str) else m.content
        except (json.JSONDecodeError, TypeError):
            continue
        name = m.name or ""
        ev.tools_called.add(name)
        ev.results.setdefault(name, []).append(data)
        if name == "search_sops":
            ev.chunk_ids.update(r["chunk_id"] for r in data.get("results", []))
        _walk_numbers(data, ev.numbers)
    return ev


def _amounts_in(text: str) -> List[float]:
    vals = []
    for m in _NUM.finditer(text):
        raw = m.group(0).replace(",", "")
        v = float(raw)
        if v >= SMALL_NUMBER and not (1900 <= v <= 2100 and "." not in raw):  # skip years
            vals.append(round(v, 2))
    return vals


def verify(report: InvestigationReport, sar: Optional[SARDraft], ev: RunEvidence) -> List[str]:
    problems: List[str] = []
    for e in report.risk_factors:
        if e.source_tool not in ev.tools_called:
            problems.append(f"V1: evidence cites {e.source_tool}, which was not called in this run.")
    cites = list(report.sop_citations) + (list(sar.citations) if sar else [])
    for c in cites:
        if c.chunk_id not in ev.chunk_ids:
            problems.append(f"V2: SOP chunk_id '{c.chunk_id}' was not returned by search_sops.")
    texts = [report.summary] + [e.claim for e in report.risk_factors] + ([sar.narrative] if sar else [])
    known = ev.numbers
    for t in texts:
        for v in _amounts_in(t):
            if not any(abs(v - k) <= max(0.01, 0.005 * k) for k in known):
                problems.append(f"V3: number {v:g} in the text does not appear in any tool result.")
    if "get_risk_score" not in ev.tools_called:
        problems.append("V4: get_risk_score was not called before writing the assessment.")
    score = ev.score
    if score and score.get("decision") == "BLOCK" and report.recommended_action == "RELEASE":
        problems.append("V5: cannot recommend RELEASE for a transaction the scoring service BLOCKED.")
    txn = ev.transaction
    if sar and txn and abs(sar.amount_involved_inr - float(txn["amount_inr"])) > 0.01:
        problems.append(f"V6: SAR amount {sar.amount_involved_inr:g} != transaction amount {txn['amount_inr']}.")
    if txn and report.transaction_id != txn.get("transaction_id"):
        problems.append("V7: report transaction_id does not match the case transaction.")
    return sorted(set(problems))
