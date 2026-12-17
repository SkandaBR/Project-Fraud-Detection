"""Zero target leakage (approach.md): features use only strictly-earlier transactions,
and the online store and offline training produce identical numbers."""
from __future__ import annotations

import random

import pandas as pd
import pytest

from src.common import config
from src.ingestion.velocity_store import compute_features_offline, get_store


def test_current_and_future_txns_excluded(scenarios):
    s = scenarios["extreme_outlier_block"]
    f = get_store().get_features(s.target.entity_key, s.target.timestamp, s.target.amount_inr)
    # history = 10 daily noon txns; target is 26h after the last one.
    # The target itself and the later INR 70,000 txn must both be excluded.
    assert f.prior_txn_count == 10
    assert (f.txn_count_1h, f.txn_count_24h, f.amt_sum_24h) == (0, 0, 0.0)
    after = get_store().get_features(s.target.entity_key, s.extra_after[0].timestamp, 70000)
    assert after.prior_txn_count == 11 and after.txn_count_1h == 1  # target counted only once it is in the past


def test_velocity_window_counts(scenarios):
    s = scenarios["velocity_burst_review"]
    f = get_store().get_features(s.target.entity_key, s.target.timestamp, s.target.amount_inr)
    assert f.txn_count_1h == 3


def _frame(txns):
    rows = [t.model_dump() | {"entity_key": t.entity_key} for t in txns]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def test_offline_matches_online(scenarios):
    allt = [t for s in scenarios.values() for t in s.history + [s.target] + s.extra_after]
    off = compute_features_offline(_frame(allt)).set_index("transaction_id")
    store = get_store()
    for t in allt:
        f = store.get_features(t.entity_key, t.timestamp, t.amount_inr)
        r = off.loc[t.transaction_id]
        assert (f.txn_count_1h, f.txn_count_24h, f.prior_txn_count) == (r.txn_count_1h, r.txn_count_24h, r.prior_txn_count)
        assert f.amt_sum_24h == pytest.approx(r.amt_sum_24h, abs=0.01)
        assert f.amt_zscore_entity == pytest.approx(r.amt_zscore_entity, abs=1e-3)


def test_entity_stats_matches_zscore(scenarios):
    s = scenarios["extreme_outlier_block"]
    store = get_store()
    f = store.get_features(s.target.entity_key, s.target.timestamp, s.target.amount_inr)
    st = store.get_entity_stats(s.target.entity_key, before=s.target.timestamp)
    assert st["prior_count"] == f.prior_txn_count == 10
    assert st["raw_std"] > 0
    assert (s.target.amount_inr - st["raw_mean"]) / st["raw_std"] == pytest.approx(f.amt_zscore_entity, rel=1e-4)


@pytest.mark.skipif(not config.DATA_PATH.exists(), reason="UPI CSV not present")
def test_offline_has_no_label_dependency():
    from src.ingestion.loader import load_upi

    df = load_upi(config.DATA_PATH).head(5000)
    a = compute_features_offline(df)
    b = compute_features_offline(df.assign(fraud_flag=random.Random(0).choices([0, 1], k=len(df))))
    cols = ["txn_count_1h", "txn_count_24h", "amt_sum_24h", "prior_txn_count", "amt_zscore_entity"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
