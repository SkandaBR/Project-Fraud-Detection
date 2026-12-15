"""Isolated temp database fixtures for the NBFC prototype tests."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="nbfc-tests-"))


def pytest_configure(config):
    os.environ.update(
        NBFC_TRANSACTIONS_DB=str(_TMP / "transactions.db"),
        NBFC_LABELS_DB=str(_TMP / "labels.db"),
        NBFC_QUEUE_DB=str(_TMP / "approval_queue.db"),
        NBFC_LLM_BACKEND="mock",
        TYPESAFE_API_KEY="",
        OPENROUTER_API_KEY="",
        GOOGLE_API_KEY="",
    )


@pytest.fixture(scope="session")
def generated_dbs():
    from nbfc_assistant.data.generate import generate_databases

    tx_db = Path(os.environ["NBFC_TRANSACTIONS_DB"])
    lb_db = Path(os.environ["NBFC_LABELS_DB"])
    info = generate_databases(tx_db, lb_db, seed=42)
    return {"tx_db": tx_db, "lb_db": lb_db, "info": info}
