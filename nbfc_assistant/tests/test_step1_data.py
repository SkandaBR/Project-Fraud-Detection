"""Step 1 tests: synthetic dataset fidelity, T-1042 showcase, and label DB isolation."""
from __future__ import annotations

import sqlite3
from datetime import datetime


def test_dataset_counts_and_noise(generated_dbs):
    info = generated_dbs["info"]
    assert 115 <= info["customers"] <= 125
    assert 4400 <= info["transactions"] <= 4600
    assert info["past_cases"] >= 300
    assert 0.06 <= info["noise_rate"] <= 0.10


def test_showcase_t1042_priya_nair(generated_dbs):
    with sqlite3.connect(generated_dbs["tx_db"]) as conn:
        conn.row_factory = sqlite3.Row
        txn = conn.execute("SELECT * FROM transactions WHERE transaction_id='T-1042'").fetchone()
        cust = conn.execute("SELECT * FROM customers WHERE customer_id=?", (txn["customer_id"],)).fetchone()
        payee = conn.execute("SELECT * FROM payees WHERE payee_id=?", (txn["payee_id"],)).fetchone()
        dev = conn.execute("SELECT * FROM devices WHERE device_id=?", (txn["device_id"],)).fetchone()

    assert cust["customer_id"] == "C-221"
    assert cust["name"] == "Priya Nair"
    assert cust["home_city"] == "Pune"
    assert cust["avg_txn_amount"] == 10000.0
    assert txn["amount_inr"] == 85000.0
    ts = datetime.fromisoformat(txn["timestamp"])
    assert ts.hour == 2 and ts.minute == 40
    payee_age_h = (ts - datetime.fromisoformat(payee["added_at"])).total_seconds() / 3600
    dev_age_m = (ts - datetime.fromisoformat(dev["first_seen_at"])).total_seconds() / 60
    assert abs(payee_age_h - 2.0) < 1e-6
    assert abs(dev_age_m - 18.0) < 1e-6


def test_transactions_db_has_no_ground_truth_labels(generated_dbs):
    with sqlite3.connect(generated_dbs["tx_db"]) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "ground_truth" not in tables
        cols = {r[1] for r in conn.execute("PRAGMA table_info(transactions)").fetchall()}
        assert "is_fraud" not in cols
        assert "pattern" not in cols
        assert "split" not in cols


def test_all_required_patterns_present_in_labels_db(generated_dbs):
    with sqlite3.connect(generated_dbs["lb_db"]) as conn:
        pats = {r[0] for r in conn.execute("SELECT DISTINCT pattern FROM ground_truth").fetchall()}
        splits = {r[0] for r in conn.execute("SELECT DISTINCT split FROM ground_truth").fetchall()}
    expected_fraud = {
        "new_beneficiary_high_amount", "velocity_burst", "device_change",
        "impossible_travel", "odd_hour_round_amount", "mule_fan_in", "subtle",
    }
    expected_legit = {"big_payment_with_precedent", "genuine_travel", "night_shift_regular", "normal"}
    assert expected_fraud.issubset(pats)
    assert expected_legit.issubset(pats)
    assert {"historical", "dev", "test"}.issubset(splits)
