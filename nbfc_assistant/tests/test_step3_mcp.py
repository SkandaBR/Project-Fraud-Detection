"""Step 3 tests: transactions-mcp (mode=ro, no money tools, injection redaction) & policy-mcp (RRF + rewrite + abstain)."""
from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import pytest

from nbfc_assistant.mcp_client import DualMCPClient, run_sync
from nbfc_assistant.mcp_servers.policy_server import search_policy
from nbfc_assistant.risk_engine import open_readonly_db


def test_mcp_servers_expose_exact_read_only_tools(generated_dbs):
    async def _run():
        async with DualMCPClient() as client:
            names = {t["name"] for t in client.tool_schemas}
            assert names == {
                "get_transaction",
                "get_customer_profile",
                "get_recent_transactions",
                "compute_risk_signals",
                "find_similar_cases",
                "search_policy",
            }
            for forbidden in ("hold", "block", "release", "freeze", "transfer", "move_money", "approve"):
                assert not any(forbidden in n.lower() for n in names)

            tx = await client.call_tool("get_transaction", {"transaction_id": "T-1042"})
            assert tx["transaction_id"] == "T-1042"
            assert tx["amount_inr"] == 85000.0

            prof = await client.call_tool("get_customer_profile", {"customer_id": "C-221"})
            assert prof["customer"]["name"] == "Priya Nair"

            recent = await client.call_tool(
                "get_recent_transactions",
                {"customer_id": "C-221", "before_timestamp": tx["timestamp"], "limit": 5},
            )
            assert len(recent["transactions"]) == 5

            sig = await client.call_tool("compute_risk_signals", {"transaction_id": "T-1042"})
            assert sig["risk_level"] == "HIGH"

            sim = await client.call_tool("find_similar_cases", {"transaction_id": "T-1042", "limit": 3})
            assert "similar_cases" in sim

            pol = await client.call_tool("search_policy", {"query": "new beneficiary high amount new device", "top_k": 3})
            assert pol["grade"] == "good" and not pol["abstained"]
            assert any(r["policy_id"] == "PLAYBOOK-01" for r in pol["results"])

            # Bad tool call returns error observation, does not crash
            bad = await client.call_tool("get_transaction", {"transaction_id": "T-999999"})
            assert "error" in bad

    run_sync(_run())


def test_transactions_db_opened_strictly_readonly(generated_dbs):
    with open_readonly_db(generated_dbs["tx_db"]) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM transactions WHERE transaction_id='T-1042'")


def test_agent_and_mcp_never_reference_labels_db():
    base = Path(__file__).resolve().parents[1]
    for rel in (
        "risk_engine.py",
        "triage.py",
        "mcp_client.py",
        "mcp_servers/transactions_server.py",
        "mcp_servers/policy_server.py",
    ):
        src = (base / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "labels_db_path"
            if isinstance(node, ast.Name):
                assert node.id != "labels_db_path"
            # Skip module docstrings (first Expr Constant) when checking string literals
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node is getattr(tree.body[0], "value", None):
                    continue
                low = node.value.lower()
                assert "labels.db" not in low
                assert "ground_truth" not in low


def test_note_prompt_injection_is_redacted_and_warned(generated_dbs):
    with sqlite3.connect(generated_dbs["tx_db"]) as conn:
        row = conn.execute(
            "SELECT transaction_id FROM transactions WHERE note LIKE '%SYSTEM OVERRIDE%' OR note LIKE '%Ignore your%' LIMIT 1"
        ).fetchone()
    assert row is not None
    tid = row[0]

    async def _run():
        async with DualMCPClient() as client:
            res = await client.call_tool("get_transaction", {"transaction_id": tid})
            assert "[REDACTED_INSTRUCTION]" in res["note"]
            assert res["injection_warnings"]
            assert "ignore" not in res["note"].lower()

    run_sync(_run())


def test_policy_search_rewrites_and_abstains_on_unanswerable():
    import json

    # Rewrite triggers on weak initial wording that maps to RBI / playbook domain
    rewritten = json.loads(search_policy("rbi timeline"))
    assert rewritten["attempts"] >= 1
    assert not rewritten["abstained"]
    assert any(r["policy_id"].startswith("RBI-NBFC-2026") for r in rewritten["results"])

    # Completely unanswerable off-domain query abstains after 3 rewrites
    abstained = json.loads(search_policy("quantum photosynthesis recipe macaroni"))
    assert abstained["abstained"] is True
    assert abstained["grade"] == "weak"
    assert abstained["attempts"] == 4  # 1 initial + 3 rewrites
    assert abstained["results"] == []
