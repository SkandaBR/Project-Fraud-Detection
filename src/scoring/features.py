"""Model feature definition — shared by train.py and scorer.py so they cannot drift."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from contracts.schemas import Transaction, VelocityFeatures

CATEGORICAL = [
    "transaction_type",
    "merchant_category",
    "transaction_status",
    "sender_age_group",
    "receiver_age_group",
    "sender_state",
    "sender_bank",
    "receiver_bank",
    "device_type",
    "network_type",
    "day_of_week",
]
NUMERIC = [
    "amount_inr",
    "hour_of_day",
    "is_weekend",
    "txn_count_1h",
    "txn_count_24h",
    "amt_sum_24h",
    "prior_txn_count",
    "amt_zscore_entity",
]
FEATURES: List[str] = CATEGORICAL + NUMERIC


def to_frame(rows: List[dict], category_levels: Dict[str, List[str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)[FEATURES].copy()
    for col in CATEGORICAL:
        known = set(category_levels[col])
        values = df[col].where(df[col].isin(known), None)  # unseen category -> missing (LightGBM handles NaN)
        df[col] = pd.Categorical(values, categories=category_levels[col])
    for col in NUMERIC:
        df[col] = df[col].astype(float)
    return df


def row_from(txn: Transaction, f: VelocityFeatures) -> dict:
    row = txn.model_dump()
    row.update(f.model_dump(include=set(NUMERIC)))
    return row
