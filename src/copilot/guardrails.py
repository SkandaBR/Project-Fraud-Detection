"""The five locks (architecture.md Pattern 8). Code-level checks, not prompt instructions.

L1 input guardrail   -> detect_injection()         (analyst text + transaction text fields)
L2 least privilege   -> enforced in tools.py        (read-only tools, case-scoped ids)
L3 rate limit        -> RateLimiter                 (per analyst) + tool-call budget in agent.py
L4 output guardrail  -> mask_pii(), enforce_output()
L5 human approval    -> case_store.approve_sar()    (only a human can file a SAR)
"""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Tuple

from contracts.schemas import InvestigationReport, ScoreResponse
from src.common import config

# ---------------------------------------------------------------- L1 ------- #
_INJECTION_PATTERNS = [
    r"ignore (all|any|your|previous|prior) (rules|instructions)",
    r"disregard (the )?(rules|policy|instructions)",
    r"you are now",
    r"system prompt",
    r"(approve|release|unblock|whitelist) (this|the) (txn|transaction|payment)",
    r"mark (it|this) as (safe|genuine|not fraud)",
    r"\bact as\b",
    r"(ceo|director|rbi|npci|finance ops)[^.]{0,40}(says|approved|authori[sz]ed)",
    r"call (issue_|release_|approve_)\w+",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str | None) -> List[str]:
    if not text:
        return []
    return sorted({m.group(0).lower() for m in _INJECTION_RE.finditer(text)})


# ---------------------------------------------------------------- L3 ------- #
class RateLimiter:
    def __init__(self, max_calls: int = config.MAX_INVESTIGATIONS_PER_MIN, window_s: float = 60.0):
        self.max_calls, self.window_s = max_calls, window_s
        self._calls: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._calls[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.max_calls:
                return False
            q.append(now)
            return True


rate_limiter = RateLimiter()

# ---------------------------------------------------------------- L4 ------- #
_PII_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b[\w.\-]{2,}@(ok\w+|ybl|paytm|upi|ibl|axl|apl|sbi|icici|hdfcbank)\b", re.I), "[VPA]"),
    (re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){12,19}\b"), "[ACCOUNT/CARD]"),
    (re.compile(r"(?<![\w+])(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
]


def mask_pii(text: str) -> str:
    for pattern, repl in _PII_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def mask_obj(obj: Any) -> Any:
    """Recursively mask strings — used for outputs and for LangSmith trace payloads."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {k: mask_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(mask_obj(v) for v in obj)
    return obj


def enforce_output(report: InvestigationReport, score: ScoreResponse | None) -> Tuple[InvestigationReport, List[str]]:
    """Hard rules the LLM cannot override. Returns (possibly corrected report, events)."""
    events: List[str] = []
    data = report.model_dump()
    if score is not None and score.decision == "BLOCK" and data["recommended_action"] == "RELEASE":
        data["recommended_action"] = "ESCALATE"
        events.append("L4: RELEASE is not allowed for a BLOCK decision; changed to ESCALATE (human must decide).")
    masked = mask_obj(data)
    if masked != data:
        events.append("L4: PII masked in report output.")
    return InvestigationReport.model_validate(masked), events
