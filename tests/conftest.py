"""Isolate every test session in a temp folder so local databases are never touched."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_TMP = Path(tempfile.mkdtemp(prefix="fraud-tests-"))


def pytest_configure(config):  # runs before test modules import src.common.config
    sys.path.insert(0, str(ROOT))
    os.environ.update(
        SQLITE_PATH=str(_TMP / "velocity.db"),
        CASE_DB_PATH=str(_TMP / "cases.db"),
        CHECKPOINT_DB_PATH=str(_TMP / "checkpoints.db"),
        LLM_PROVIDER="none",
        JEV_ENABLED="false",
        TYPESAFE_API_KEY="",
        OPENROUTER_API_KEY="",
        SERVICE_MODE="local",
        VELOCITY_BACKEND="sqlite",
        RETRIEVER_BACKEND="local",
        MAX_INVESTIGATIONS_PER_MIN="1000",
        LANGSMITH_TRACING="false",
    )


@pytest.fixture(scope="session")
def scenarios():
    from src.ingestion.velocity_store import get_store
    from tests.evals.scenarios import build_scenarios

    scns = build_scenarios()
    store = get_store()
    for s in scns:
        store.ingest_many(s.history + [s.target] + s.extra_after)
    return {s.name: s for s in scns}
