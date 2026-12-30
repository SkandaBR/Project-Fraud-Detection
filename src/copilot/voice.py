"""Multimodal CDR / phone-call audio transcription for Jev unstructured evaluation.

Converts uploaded phone-call / CDR audio (.mp3, .wav, .m4a, .ogg, .webm, .flac)
to text via OpenRouter multimodal `input_audio`, then runs L4 PII/OTP masking
and L1 injection detection before feeding the transcript to TypeSafe Jev.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from src.common import config
from src.copilot.guardrails import detect_injection, mask_pii

log = logging.getLogger(__name__)

_AUDIO_EXT_MAP = {
    "mp3": "mp3",
    "mpeg": "mp3",
    "wav": "wav",
    "m4a": "m4a",
    "ogg": "ogg",
    "webm": "webm",
    "flac": "flac",
}


@dataclass(frozen=True)
class VoiceTranscript:
    raw_text: str
    masked_text: str
    executive_summary: str
    model: str
    audio_format: str
    guardrail_flags: List[str]


def _openrouter_key() -> Optional[str]:
    return config.OPENROUTER_API_KEY or config.st_secret("OPENROUTER_API_KEY")


def voice_stt_available() -> bool:
    return bool(_openrouter_key())


def audio_format(filename_or_fmt: str) -> str:
    ext = (filename_or_fmt or "wav").rsplit(".", 1)[-1].lower().strip()
    return _AUDIO_EXT_MAP.get(ext, "wav")


def _mask_secret(msg: str, secret: Optional[str]) -> str:
    return msg.replace(secret, "[KEY]") if secret else msg


_FILLER_RE = re.compile(r"\b(?:uh+|um+|er+|erm+|ah+|eh+|hmm+)\b[,.]?", re.I)
_STUTTER_RE = re.compile(r"\b([a-z]{2,})\s+\1\b", re.I)


def clean_transcript(text: str) -> str:
    """Remove spoken fillers ('uh', 'um', 'erm', 'hmm') and repeated stutters cleanly."""
    cleaned = _FILLER_RE.sub("", text or "")
    cleaned = _STUTTER_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", cleaned)
    cleaned = re.sub(r",(?:\s*,)+", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _fallback_executive_summary(masked_text: str) -> str:
    """Deterministic executive-intent fallback if the audio model returns plain text instead of JSON."""
    low = (masked_text or "").lower()
    has_otp = "otp" in low or "[otp]" in low or "verification code" in low or "pin" in low
    has_acct = "account" in low or "[account/card]" in low
    has_urgent = any(w in low for w in ("urgent", "immediately", "right now", "cutoff", "block", "suspend", "seize", "police"))
    has_remote = any(w in low for w in ("anydesk", "teamviewer", "screen share", "screen-share", "remote"))
    if has_otp and (has_urgent or has_acct):
        return "Showing unnecessary sense of urgency to extract OTP and account credentials for unauthorized account access."
    if has_remote and has_urgent:
        return "Pressuring customer toward live remote-access or screen sharing during checkout, indicating coached account takeover."
    if has_urgent and any(w in low for w in ("kyc", "customs", "parcel", "refund", "electricity", "pay", "transfer", "qr")):
        return "Applying artificial urgency and threat pretexts to coerce an immediate UPI transfer."
    return "Call audio reviewed for behavioral fraud signals; no explicit OTP coercion or emergency pretext detected."


def _parse_audio_response(raw_content: str) -> tuple[str, str]:
    """Extract (transcript, executive_interpretation) from JSON or plain-text model output."""
    txt = (raw_content or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I | re.DOTALL).strip()
    if txt.startswith("{"):
        try:
            data = json.loads(txt)
            tr = str(data.get("transcript") or data.get("raw_transcript") or "").strip()
            ex = str(data.get("executive_interpretation") or data.get("executive_summary") or "").strip()
            if tr:
                return tr, ex
        except json.JSONDecodeError:
            pass
    return raw_content.strip(), ""


def transcribe_audio(
    audio_bytes: bytes,
    filename_or_fmt: str = "wav",
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 45.0,
) -> Optional[VoiceTranscript]:
    """Transcribe CDR / call audio via OpenRouter `input_audio`, returning clean analyst transcript + executive interpretation."""
    key = api_key or _openrouter_key()
    if not key or not audio_bytes:
        return None

    fmt = audio_format(filename_or_fmt)
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    candidates = [
        model or config.OPENROUTER_AUDIO_MODEL or "~google/gemini-helium-latest",
        "~google/gemini-helium-latest",
        "google/gemini-4-hydrogen",
    ]
    seen: list[str] = []
    for mid in candidates:
        if mid not in seen:
            seen.append(mid)

    for mid in seen:
        payload = {
            "model": mid,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Analyze this customer/caller phone conversation (CDR audio) for BFSI UPI fraud review. "
                                "Return STRICT JSON with exactly two string keys:\n"
                                '1. "transcript": fluent clean verbatim transcript in plain English; omit spoken fillers '
                                "(uh, um, er, erm, ah, hmm) and repeated stutters while preserving factual phrasing and numbers; "
                                "replace spoken personal human names with [NAME], keeping bank or merchant names intact.\n"
                                '2. "executive_interpretation": one concise formal executive-summary sentence describing the '
                                "caller's behavioral intent and fraud risk (e.g., 'Showing unnecessary sense of urgency to extract "
                                "OTP and account details for unauthorized account access.' or 'Routine merchant booking confirmation "
                                "with no coercion or credential request.')."
                            ),
                        },
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": fmt}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str((body.get("choices") or [{}])[0].get("message", {}).get("content", "")).strip()
            if not content:
                continue
            raw_tr, raw_exec = _parse_audio_response(content)
            masked = mask_pii(clean_transcript(raw_tr))
            exec_clean = mask_pii(clean_transcript(raw_exec)) if raw_exec else _fallback_executive_summary(masked)
            flags = detect_injection(masked)
            return VoiceTranscript(
                raw_text=raw_tr,
                masked_text=masked,
                executive_summary=exec_clean,
                model=str(body.get("model") or mid),
                audio_format=fmt,
                guardrail_flags=flags,
            )
        except urllib.error.HTTPError as exc:
            err = _mask_secret(exc.read().decode("utf-8", errors="ignore")[:200], key)
            log.warning("OpenRouter audio failed on %s (%s): %s", mid, exc.code, err)
            if exc.code in (401, 402, 429):
                return None
        except Exception as exc:  # noqa: BLE001 - P4 graceful fallback
            log.warning("OpenRouter audio error on %s: %s", mid, _mask_secret(str(exc), key))
    return None
