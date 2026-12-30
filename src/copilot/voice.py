"""Voice synthesis (gTTS) & OpenRouter audio transcription for unstructured voice clues.

Supports two directions for the analyst workbench demo:
  1. Text -> Speech (`synthesize_speech`): generates playable MP3 voice clips with gTTS
     (e.g., simulated scam call / customer voice note, or spoken Jev verdict).
  2. Speech -> Text (`transcribe_audio`): transcribes mic recordings or uploaded MP3/WAV
     audio via OpenRouter (`input_audio` multimodal chat API), then runs L4 PII/OTP
     masking + L1 injection check before passing text into Jev.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import logging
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


def gtts_available() -> bool:
    return importlib.util.find_spec("gtts") is not None


def _openrouter_key() -> Optional[str]:
    return config.OPENROUTER_API_KEY or config.st_secret("OPENROUTER_API_KEY")


def voice_stt_available() -> bool:
    return bool(_openrouter_key())


def synthesize_speech(
    text: str,
    *,
    tld: str = "co.in",
    mask_before_tts: bool = True,
) -> Optional[bytes]:
    """Convert text to an MP3 byte buffer via gTTS; returns None on unavailability or error."""
    cleaned = mask_pii(text) if mask_before_tts else text
    cleaned = (cleaned or "").strip()
    if not cleaned or not gtts_available():
        return None
    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=cleaned[:1500], lang="en", tld=tld).write_to_fp(buf)
        return buf.getvalue()
    except Exception as exc:  # noqa: BLE001 - P4 graceful degradation
        log.warning("gTTS synthesis failed: %s", type(exc).__name__)
        return None


def _audio_format(filename_or_fmt: str) -> str:
    ext = (filename_or_fmt or "wav").rsplit(".", 1)[-1].lower().strip()
    return _AUDIO_EXT_MAP.get(ext, "wav")


def _mask_secret(msg: str, secret: Optional[str]) -> str:
    return msg.replace(secret, "[KEY]") if secret else msg


def transcribe_audio(
    audio_bytes: bytes,
    filename_or_fmt: str = "wav",
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 45.0,
) -> Optional[VoiceTranscript]:
    """Transcribe audio bytes via OpenRouter `input_audio`, masking PII/OTPs & scanning L1."""
    key = api_key or _openrouter_key()
    if not key or not audio_bytes:
        return None

    fmt = _audio_format(filename_or_fmt)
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
                            "text": "Transcribe this UPI payment or fraud-complaint voice clip verbatim in plain English text. Return only the transcript.",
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
            masked = mask_pii(raw)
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
            log.warning("OpenRouter STT failed on %s (%s): %s", mid, exc.code, err)
            if exc.code in (401, 402, 429):
                return None
        except Exception as exc:  # noqa: BLE001 - P4 graceful fallback
            log.warning("OpenRouter STT error on %s: %s", mid, _mask_secret(str(exc), key))
    return None
