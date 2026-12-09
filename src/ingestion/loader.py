"""Load the UPI CSV and map its human-readable headers to the contract field names."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

from contracts.schemas import Transaction, make_entity_key

COLUMN_MAP = {
    "transaction id": "transaction_id",
    "timestamp": "timestamp",
    "transaction type": "transaction_type",
    "merchant_category": "merchant_category",
    "amount (INR)": "amount_inr",
    "transaction_status": "transaction_status",
    "sender_age_group": "sender_age_group",
    "receiver_age_group": "receiver_age_group",
    "sender_state": "sender_state",
    "sender_bank": "sender_bank",
    "receiver_bank": "receiver_bank",
    "device_type": "device_type",
    "network_type": "network_type",
    "fraud_flag": "fraud_flag",
    "hour_of_day": "hour_of_day",
    "day_of_week": "day_of_week",
    "is_weekend": "is_weekend",
}

OPTIONAL_COLUMNS = ["sender_id"]  # present in the synthetic dataset; real customer id / VPA

# Outcome label + ground-truth typology: NEVER passed to Module 1, the model or the copilot.
LABEL_COLUMN = "fraud_flag"
EVAL_ONLY_COLUMNS = [LABEL_COLUMN, "fraud_type"]


def load_upi(path: Path) -> pd.DataFrame:
    """Return the dataset sorted chronologically (replay order), with an entity_key column."""
    df = pd.read_csv(path)
    missing = set(COLUMN_MAP) - set(df.columns) - {"fraud_flag"}  # label is optional (blind / live data)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {sorted(missing)}")
    df = df.rename(columns=COLUMN_MAP)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["amount_inr"] = df["amount_inr"].astype(float)
    if "fraud_type" in df.columns:
        df["fraud_type"] = df["fraud_type"].fillna("")
    if "sender_id" in df.columns:
        df["sender_id"] = df["sender_id"].astype(str)
        df["entity_key"] = "VPA:" + df["sender_id"]
    else:
        df["entity_key"] = [
            make_entity_key(b, s, a, d)
            for b, s, a, d in zip(df.sender_bank, df.sender_state, df.sender_age_group, df.device_type)
        ]
    return df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)


def row_to_transaction(row: pd.Series | dict) -> Transaction:
    data = dict(row)
    for col in EVAL_ONLY_COLUMNS + ["entity_key"]:
        data.pop(col, None)
    ts = data["timestamp"]
    data["timestamp"] = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
    return Transaction.model_validate({k: data[k] for k in Transaction.model_fields if k in data})


def iter_transactions(df: pd.DataFrame) -> Iterator[Transaction]:
    for row in df.to_dict(orient="records"):
        yield row_to_transaction(row)
