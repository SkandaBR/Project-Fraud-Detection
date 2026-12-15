"""Configuration for the NBFC Fraud Investigation Assistant."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data_store"
SKILLS_DIR = ROOT / "skills"


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def transactions_db_path() -> Path:
    return Path(env("NBFC_TRANSACTIONS_DB", str(DATA_DIR / "transactions.db")))


def labels_db_path() -> Path:
    return Path(env("NBFC_LABELS_DB", str(DATA_DIR / "labels.db")))


def queue_db_path() -> Path:
    return Path(env("NBFC_QUEUE_DB", str(DATA_DIR / "approval_queue.db")))


# Triage / TypeSafe Jev configuration
TYPESAFE_API_KEY = None if (env("TYPESAFE_API_KEY") or "").startswith("PASTE_") else env("TYPESAFE_API_KEY")
OPENROUTER_API_KEY = None if (env("OPENROUTER_API_KEY") or "").startswith("PASTE_") else env("OPENROUTER_API_KEY")
JEV_BASE_URL = env("JEV_BASE_URL")
JEV_MODEL = env("JEV_MODEL")
JEV_TIMEOUT = float(env("JEV_TIMEOUT", "10.0"))

# System 2 LLM configuration (swappable backend: gemini | openrouter | mock)
NBFC_LLM_BACKEND = (env("NBFC_LLM_BACKEND", "auto") or "auto").lower()
GOOGLE_API_KEY = None if (env("GOOGLE_API_KEY") or "").startswith("PASTE_") else env("GOOGLE_API_KEY")
GEMINI_MODEL = env("NBFC_GEMINI_MODEL", "gemini-2.5-flash")
OPENROUTER_MODEL = env("NBFC_OPENROUTER_MODEL", "google/gemini-2.5-flash-lite")
MAX_AGENT_STEPS = int(env("NBFC_MAX_AGENT_STEPS", "14"))
