"""Central settings, read from environment variables (or a local .env file)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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


def st_secret(name: str) -> str | None:
    """Read a key from Streamlit `st.secrets` when running inside a Streamlit app."""
    import sys

    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            if name in st.secrets:
                sval = str(st.secrets[name])
                if sval != "" and not sval.startswith("PASTE_"):
                    return sval
        except Exception:  # noqa: BLE001 - secrets unavailable outside Streamlit runtime
            pass
    return None


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value not in (None, ""):
        return value
    sval = st_secret(name)
    return sval if sval is not None else default


# Data
# Default: synthetic dataset with real fraud behaviour (scripts/generate_synthetic.py).
# Set UPI_DATA_PATH=upi_transactions_2024.csv to use the original file (no learnable signal).
DATA_PATH = Path(env("UPI_DATA_PATH", str(ROOT / "upi_transactions_synthetic.csv")))
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# Module 1 — velocity store: "sqlite" (local MVP) or "cosmos" (Azure Free tier)
VELOCITY_BACKEND = env("VELOCITY_BACKEND", "sqlite")
SQLITE_PATH = Path(env("SQLITE_PATH", str(DATA_DIR / "velocity.db")))
COSMOS_ENDPOINT = env("COSMOS_ENDPOINT")
COSMOS_KEY = env("COSMOS_KEY")
COSMOS_DATABASE = env("COSMOS_DATABASE", "fraud")

# Module 2 — model artifacts (< 15 MB, approach.md)
ARTIFACT_DIR = ROOT / "src" / "scoring" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.txt"
MODEL_META_PATH = ARTIFACT_DIR / "model_meta.json"

# Service wiring: "local" = in-process calls, "http" = call deployed Azure Functions
SERVICE_MODE = env("SERVICE_MODE", "local")
INGESTION_URL = env("INGESTION_URL", "http://localhost:7071")
SCORING_URL = env("SCORING_URL", "http://localhost:7072")

# Module 3 — LLM. provider: "foundry" (Azure OpenAI v1), "openrouter", "gemini", or "none" (template mode)
LLM_PROVIDER = env("LLM_PROVIDER", "none")
FOUNDRY_ENDPOINT = env("FOUNDRY_ENDPOINT")  # e.g. https://<resource>.openai.azure.com
FOUNDRY_API_KEY = env("FOUNDRY_API_KEY")
FOUNDRY_MODEL_SENIOR = env("FOUNDRY_MODEL_SENIOR", "gpt-4.1")
FOUNDRY_MODEL_JUNIOR = env("FOUNDRY_MODEL_JUNIOR", "gpt-4.1-mini")
GEMINI_API_KEY = None if (env("GOOGLE_API_KEY") or "").startswith("PASTE_") else env("GOOGLE_API_KEY")
GEMINI_MODEL_SENIOR = env("GEMINI_MODEL_SENIOR", "gemini-4-hydrogen")  # free tier (Dec 2026)
GEMINI_MODEL_JUNIOR = env("GEMINI_MODEL_JUNIOR", "gemini-3.5-flash-lite")  # free tier (Dec 2026)
OPENROUTER_API_KEY = None if (env("OPENROUTER_API_KEY") or "").startswith("PASTE_") else env("OPENROUTER_API_KEY")
OPENROUTER_MODEL_SENIOR = env("OPENROUTER_MODEL_SENIOR", "openai/gpt-4.1-mini")
OPENROUTER_MODEL_JUNIOR = env("OPENROUTER_MODEL_JUNIOR", "google/gemini-2.5-flash-lite")
OPENROUTER_AUDIO_MODEL = env("OPENROUTER_AUDIO_MODEL", "~google/gemini-helium-latest")

# Module 3 — TypeSafe Jev System One classifier (optional extra: `uv sync --extra jev`)
# Uses TYPESAFE_API_KEY (https://api.typesafe.ai) or falls back to OPENROUTER_API_KEY (https://openrouter.ai/api).
JEV_ENABLED = (env("JEV_ENABLED", "true") or "true").lower() not in ("0", "false", "no")
TYPESAFE_API_KEY = None if (env("TYPESAFE_API_KEY") or "").startswith("PASTE_") else env("TYPESAFE_API_KEY")
JEV_BASE_URL = env("JEV_BASE_URL")
JEV_MODEL = env("JEV_MODEL")
JEV_TIMEOUT = float(env("JEV_TIMEOUT", "10.0"))
JEV_INJECTION_THRESHOLD = float(env("JEV_INJECTION_THRESHOLD", "0.75"))

# Retrieval: "local" BM25 over docs/sops, or "azure" (Azure AI Search Free tier)
RETRIEVER_BACKEND = env("RETRIEVER_BACKEND", "local")
SOP_DIR = ROOT / "docs" / "sops"
AZURE_SEARCH_ENDPOINT = env("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_KEY = env("AZURE_SEARCH_KEY")
AZURE_SEARCH_INDEX = env("AZURE_SEARCH_INDEX", "fraud-sops")

# Copilot state
CASE_DB_PATH = Path(env("CASE_DB_PATH", str(DATA_DIR / "cases.db")))
CHECKPOINT_DB_PATH = Path(env("CHECKPOINT_DB_PATH", str(DATA_DIR / "checkpoints.db")))
INTEL_PATH = Path(env("UNSTRUCTURED_INTEL_PATH", str(DATA_DIR / "unstructured_intel.json")))

# Guardrail budgets (architecture.md P5/P8)
MAX_TOOL_CALLS = int(env("MAX_TOOL_CALLS", "8"))
MAX_VERIFIER_LOOPS = int(env("MAX_VERIFIER_LOOPS", "2"))
MAX_INVESTIGATIONS_PER_MIN = int(env("MAX_INVESTIGATIONS_PER_MIN", "10"))

# LangSmith (architecture.md P11)
LANGSMITH_PROJECT = env("LANGSMITH_PROJECT", "bfsi-fraud-copilot")
