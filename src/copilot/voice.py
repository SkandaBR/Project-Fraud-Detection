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


def transcribe_audio(
    audio_bytes: bytes,
    filename_or_fmt: str = "wav",
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 45.0,
) -> Optional[VoiceTranscript]:
    """Transcribe CDR / call audio via OpenRouter `input_audio`, masking PII/OTPs & scanning L1."""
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
                                "Transcribe this customer/caller phone conversation (CDR audio) cleanly in formal plain English "
                                "for UPI fraud screening. Omit spoken fillers and disfluencies (such as uh, um, er, erm, ah, hmm) "
                                "and repeated stutter words while preserving exact factual meaning, numbers, and timestamps. "
                                "Replace any spoken human personal names (first/full names) with [NAME], while keeping bank, "
                                "merchant, or institution names intact. Return only the clean transcript."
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
            raw = str((body.get("choices") or [{}])[0].get("message", {}).get("content", "")).strip()
            if not raw:
                continue
            masked = mask_pii(clean_transcript(raw))
            flags = detect_injection(masked)
            return VoiceTranscript(
                raw_text=raw,
                masked_text=masked,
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
