"""The five locks (architecture.md Pattern 8). Code-level checks, not prompt instructions.

L1 input guardrail   -> detect_injection()         (analyst text + transaction text fields)
L2 least privilege   -> enforced in tools.py        (read-only tools, case-scoped ids)
L3 rate limit        -> RateLimiter                 (per analyst) + tool-call budget in agent.py
L4 output guardrail  -> mask_pii(), enforce_output()
L5 human approval    -> case_store.approve_sar()    (only a human can file a SAR)
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from typing import Any, Deque, Dict, List, Optional, Tuple

from contracts.schemas import InvestigationReport, ScoreResponse
from src.common import config

log = logging.getLogger(__name__)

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


def check_l1_detailed(text: str | None) -> Tuple[bool, Optional[str], Optional[dict]]:
    """Run L1 input guardrail: deterministic regex first, then TypeSafe Jev Noul if available.

    Returns (blocked, event_message, detail_dict). Fails gracefully to regex if Jev is unavailable/errors.
    """
    if not text:
        return False, None, None
    flags = detect_injection(text)
    if flags:
        return (
            True,
            f"L1: analyst text contained instruction-override patterns {flags}; question dropped.",
            {"checked_by": "regex", "blocked": True, "matched_patterns": flags},
        )
    from src.copilot import jev

    res = jev.check_injection(text)
    if res is not None:
        detail = {
            "checked_by": "jev_noul",
            "blocked": res.is_injection,
            "probability": res.probability,
            "threshold": config.JEV_INJECTION_THRESHOLD,
        }
        if res.is_injection:
            return True, f"L1 (Jev): analyst text flagged as instruction-override (p={res.probability:.2f}); question dropped.", detail
        return False, None, detail
    return False, None, {"checked_by": "regex", "blocked": False}


def check_l1_text(text: str | None) -> Tuple[bool, Optional[str]]:
    """Run L1 input guardrail: deterministic regex first, then TypeSafe Jev Noul if available.

    Returns (blocked, event_message). Fails gracefully to regex if Jev is unavailable/errors.
    """
    blocked, event, _ = check_l1_detailed(text)
    return blocked, event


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
    (re.compile(r"\b[\w.\-]{2,}@(ok\w+|ybl|paytm|upi|ibl|axl|apl|sbi|icici|hdfcbank|axisbank|kotak|yesbank|airtel)\b", re.I), "[VPA]"),
    (re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"(\b(?:account|acct|a/c)(?:\s+(?:no\.?|num(?:ber)?|#))?(?:\s+(?:is|was|:|-))?\s*)(?:\d[ -]?){6,19}\b", re.I), r"\1[ACCOUNT/CARD]"),
    (re.compile(r"\b(?:\d[ -]?){12,19}\b"), "[ACCOUNT/CARD]"),
    (re.compile(r"(?<![\w+])(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"\b(?:otp|one[- ]time[- ]password|passcode|verification[- ]code)\b(?:\s*(?:is|was|:|#|-|code))*\s*\d(?:[\s,]?\d){3,7}\b", re.I), "[OTP]"),
    (re.compile(r"\b\d(?:[\s,]?\d){3,7}\b(?=\s*(?:is your|is the)?\s*(?:otp|one[- ]time[- ]password|verification code)\b)", re.I), "[OTP]"),
]

_NER_SAFE_TERMS = {
    "upi", "otp", "vpa", "sar", "str", "sop", "kyc", "aml", "p2p", "p2m", "jev", "noul",
    "shap", "lightgbm", "hdfc", "sbi", "icici", "axis", "pnb", "kotak", "indusind", "inr",
    "block", "review", "release", "approve", "escalate", "apollo", "web", "android", "ios",
    "vpa", "email", "phone", "pan", "name", "account/card", "system one", "typesafe",
}


@lru_cache(maxsize=1)
def _presidio_analyzer():
    """Lazy-cached Presidio + spaCy (`en_core_web_sm`) PERSON recognizer (graceful None fallback).

    Never triggers runtime `spacy download`, which fails with PermissionError on read-only cloud venvs.
    """
    try:
        import spacy
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NerModelConfiguration, SpacyNlpEngine

        if not spacy.util.is_package("en_core_web_sm"):
            log.info("spaCy model 'en_core_web_sm' not pre-installed; using regex PII masking only.")
            return None

        logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
        ner_cfg = NerModelConfiguration(
            labels_to_ignore=[
                "CARDINAL", "ORDINAL", "DATE", "TIME", "PERCENT", "MONEY",
                "QUANTITY", "NORP", "FAC", "WORK_OF_ART", "LAW", "LANGUAGE", "EVENT", "PRODUCT",
            ]
        )
        engine = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": "en_core_web_sm"}],
            ner_model_configuration=ner_cfg,
        )
        return AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])
    except Exception as exc:  # noqa: BLE001 - optional NER degradation
        log.warning("Presidio/spaCy NER unavailable (%s); using regex PII masking only.", type(exc).__name__)
        return None


def _mask_person_ner(text: str) -> str:
    if not text or len(text) < 3:
        return text
    # Skip structured code/rule/chunk/enum tokens (no whitespace + technical markers or all-caps)
    if " " not in text and ("_" in text or "#" in text or text.isupper() or text.startswith("TXN")):
        return text
    analyzer = _presidio_analyzer()
    if analyzer is None:
        return text
    try:
        hits = analyzer.analyze(text=text, language="en", entities=["PERSON"], score_threshold=0.6)
    except Exception as exc:  # noqa: BLE001
        log.warning("Presidio NER analyze failed: %s", type(exc).__name__)
        return text
    if not hits:
        return text
    out = text
    for h in sorted(hits, key=lambda r: r.start, reverse=True):
        span = out[h.start:h.end]
        low = span.strip().lower()
        if (
            not low
            or "[" in span
            or "]" in span
            or "_" in span
            or "#" in span
            or span.isupper()
            or any(ch.isdigit() for ch in span)
            or low in _NER_SAFE_TERMS
        ):
            continue
        out = out[:h.start] + "[NAME]" + out[h.end:]
    return out


def mask_pii(text: str) -> str:
    for pattern, repl in _PII_PATTERNS:
        text = pattern.sub(repl, text)
    return _mask_person_ner(text)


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
