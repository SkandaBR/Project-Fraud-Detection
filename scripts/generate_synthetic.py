"""Agent-based synthetic UPI transaction generator (PaySim-style simulation).

    python -m scripts.generate_synthetic                       # 5,000 customers, 2024, ~250k rows
    python -m scripts.generate_synthetic --customers 2000 --seed 7 --out my.csv

WHY SIMULATION (not CTGAN / copulas / SMOTE): those methods learn from the source CSV, and
the source CSV has no fraud signal, so they would faithfully reproduce "no signal". A
simulation encodes fraud *behaviour* explicitly instead.

HONESTY NOTE: a model trained on this data learns the patterns written below. High scores
prove the pipeline works end-to-end; they do NOT prove real-world detection performance.

Output: same columns as upi_transactions_2024.csv, plus
  sender_id  — customer id (enables real per-customer velocity instead of cohorts)
  fraud_type — ground-truth typology for per-typology evaluation; NEVER a model feature

Genuine behaviour (with deliberate overlap so fraud is not trivially separable):
  * per-customer typical amount, activity rate, active hours, primary device, home bank/state
  * legitimate big payments (2.5%: fees, rent, family transfers, hospital), shopping sprees
    (bursts), secondary-device and occasional Web use, late-night activity, ~4% failed
    transactions, failed-then-retry pairs (bank downtime), and 3% "trader" customers whose
    many mid-value P2P transfers look like mule activity
Fraud typologies:
  ATO       account takeover: 2-6 P2P debits at 2-10x usual amount within ~2h; new device
            or Web in ~65% of cases, at night in ~30%
  MULE      money-mule accounts: young, low-activity accounts suddenly sending many
            mid-value P2P transfers over a few days
  SCAM      authorised push-payment scam: one or two large (4-18x usual) P2P payments by an
            older victim on their own device in daytime (hard: overlaps genuine big payments)
  TESTING   failed small attempts from Web/new device, then a larger successful debit
Label noise: ~5% of fraud events are left unlabelled (unreported fraud), as in real data.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import config

STATES = ["Maharashtra", "Uttar Pradesh", "Karnataka", "Tamil Nadu", "Delhi", "Gujarat", "Rajasthan", "Telangana", "West Bengal", "Andhra Pradesh"]
STATE_P = [0.15, 0.13, 0.12, 0.10, 0.10, 0.09, 0.08, 0.08, 0.08, 0.07]
BANKS = ["SBI", "HDFC", "ICICI", "Axis", "PNB", "Kotak", "IndusInd", "Yes Bank"]
BANK_P = [0.25, 0.15, 0.12, 0.10, 0.10, 0.08, 0.10, 0.10]
AGES = ["18-25", "26-35", "36-45", "46-55", "56+"]
AGE_P = [0.25, 0.35, 0.25, 0.10, 0.05]
AGE_MEDIAN_AMT = {"18-25": 300, "26-35": 650, "36-45": 850, "46-55": 800, "56+": 550}
DEVICES = ["Android", "iOS", "Web"]
DEVICE_P = [0.75, 0.20, 0.05]
NETWORKS = ["4G", "5G", "WiFi", "3G"]
NETWORK_P = [0.60, 0.25, 0.10, 0.05]
P2M_CATS = ["Grocery", "Food", "Shopping", "Fuel", "Transport", "Entertainment", "Healthcare", "Education"]
P2M_CAT_P = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
TYPE_P = {"P2P": 0.45, "P2M": 0.35, "Bill Payment": 0.15, "Recharge": 0.05}
START, DAYS = datetime(2024, 1, 1), 366


@dataclass
class Customer:
    sid: str
    age: str
    state: str
    bank: str
    device: str
    device2: str | None
    network: str
    median_amt: float
    rate: float           # genuine txns per day
    peak_hour: float
    trader: bool = False  # legit high-volume P2P (small trader, rent collector): looks like a mule


def make_customers(n: int, rng: np.random.Generator) -> list[Customer]:
    out = []
    for i in range(n):
        age = rng.choice(AGES, p=AGE_P)
        dev = rng.choice(DEVICES, p=DEVICE_P)
        dev2 = rng.choice([d for d in DEVICES if d != dev]) if rng.random() < 0.12 else None
        out.append(Customer(
            sid=f"U{i + 1:06d}", age=age, state=rng.choice(STATES, p=STATE_P), bank=rng.choice(BANKS, p=BANK_P),
            device=dev, device2=dev2, network=rng.choice(NETWORKS, p=NETWORK_P),
            median_amt=AGE_MEDIAN_AMT[age] * float(rng.lognormal(0, 0.45)),
            rate=float(rng.gamma(2.0, 0.07)),  # mean ~0.14/day ≈ 50/year, heavy-tailed
            peak_hour=float(rng.normal(15, 3.5)),
            trader=bool(rng.random() < 0.03),
        ))
    return out


def _hour(c: Customer, rng) -> int:
    if rng.random() < 0.03:  # legitimate late-night activity
        return int(rng.integers(0, 5))
    return int(np.clip(round(rng.normal(c.peak_hour, 3.2)), 5, 23))


def _row(c: Customer, ts: datetime, amount: float, ttype: str, rng, *, device=None, network=None, status=None,
         category=None, fraud=0, ftype="") -> dict:
    if category is None:
        category = (rng.choice(P2M_CATS, p=P2M_CAT_P) if ttype == "P2M" else
                    "Utilities" if ttype == "Bill Payment" else "Other")
    if status is None:
        status = "FAILED" if rng.random() < 0.04 else "SUCCESS"
    return {
        "timestamp": ts, "transaction type": ttype, "merchant_category": category,
        "amount (INR)": int(max(10, round(amount))), "transaction_status": status,
        "sender_age_group": c.age, "receiver_age_group": rng.choice(AGES, p=AGE_P), "sender_state": c.state,
        "sender_bank": c.bank, "receiver_bank": rng.choice(BANKS, p=BANK_P), "device_type": device or c.device,
        "network_type": network or (c.network if rng.random() < 0.8 else rng.choice(NETWORKS, p=NETWORK_P)),
        "fraud_flag": fraud, "sender_id": c.sid, "fraud_type": ftype,
    }


def _ts(day: int, hour: int, rng) -> datetime:
    return START + timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))


def genuine(c: Customer, rng) -> list[dict]:
    rows = []
    types, tp = list(TYPE_P), list(TYPE_P.values())
    for day in range(DAYS):
        for _ in range(rng.poisson(c.rate)):
            ttype = rng.choice(types, p=tp)
            amt = c.median_amt * float(rng.lognormal(0, 0.7)) * (1.6 if ttype == "Bill Payment" else 0.3 if ttype == "Recharge" else 1.0)
            cat = None
            if rng.random() < 0.025:  # legitimate big payment: fees, rent, gifts to family, hospital
                amt *= float(rng.uniform(4, 20))
                ttype, cat = ("P2M", rng.choice(["Education", "Shopping", "Healthcare"])) if rng.random() < 0.5 else ("P2P", "Other")
            dev = c.device2 if c.device2 and rng.random() < 0.25 else ("Web" if rng.random() < 0.01 else c.device)
            ts = _ts(day, _hour(c, rng), rng)
            if rng.random() < 0.02:  # bank/server failure then retry: failed-then-success that is NOT card testing
                rows.append(_row(c, ts, amt, ttype, rng, device=dev, category=cat, status="FAILED"))
                ts += timedelta(minutes=int(rng.integers(1, 10)))
                rows.append(_row(c, ts, amt, ttype, rng, device=dev, category=cat, status="SUCCESS"))
            else:
                rows.append(_row(c, ts, amt, ttype, rng, device=dev, category=cat))
        if c.trader and rng.random() < 0.08:  # trader/collection day: many mid-value P2P transfers
            for _ in range(int(rng.integers(4, 10))):
                rows.append(_row(c, _ts(day, int(rng.integers(8, 22)), rng), float(rng.uniform(1500, 9000)), "P2P", rng, status="SUCCESS"))
        if rng.random() < c.rate * 0.03:  # legitimate shopping spree: velocity burst that is NOT fraud
            t0 = _ts(day, _hour(c, rng), rng)
            for k in range(int(rng.integers(3, 6))):
                rows.append(_row(c, t0 + timedelta(minutes=int(rng.integers(5, 25)) * (k + 1)), c.median_amt * float(rng.lognormal(0.3, 0.5)), "P2M", rng))
    return rows


def ato(c: Customer, rng) -> list[dict]:
    day = int(rng.integers(20, DAYS))
    hour = int(rng.integers(0, 5)) if rng.random() < 0.3 else int(rng.integers(8, 23))
    t = _ts(day, hour, rng)
    r = rng.random()  # SIM-swap/remote-access often keeps the victim's usual device type
    dev = c.device if r < 0.35 else ("Web" if r < 0.7 else rng.choice([d for d in DEVICES if d != c.device]))
    net = rng.choice(["WiFi", "3G", "4G", "5G"], p=[0.3, 0.15, 0.4, 0.15])
    rows = []
    for _ in range(int(rng.integers(2, 7))):
        t += timedelta(minutes=int(rng.integers(3, 40)))
        amt = min(c.median_amt * float(rng.uniform(2, 10)), float(rng.uniform(8000, 50000)))
        rows.append(_row(c, t, amt, "P2P", rng, device=dev, network=net, status="SUCCESS", fraud=1, ftype="ATO"))
    return rows


def mule(c: Customer, rng) -> list[dict]:
    day0 = int(rng.integers(30, DAYS - 7))
    rows = []
    for d in range(int(rng.integers(2, 6))):
        for _ in range(int(rng.integers(2, 9))):
            amt = float(rng.uniform(800, 9500))
            rows.append(_row(c, _ts(day0 + d, int(rng.integers(7, 24)), rng), amt, "P2P", rng, status="SUCCESS", fraud=1, ftype="MULE"))
    return rows


def scam(c: Customer, rng) -> list[dict]:
    t = _ts(int(rng.integers(20, DAYS)), int(rng.integers(10, 19)), rng)
    rows = [_row(c, t, c.median_amt * float(rng.uniform(4, 18)), "P2P", rng, device=c.device, status="SUCCESS", fraud=1, ftype="SCAM")]
    if rng.random() < 0.3:  # victim is persuaded to pay again
        rows.append(_row(c, t + timedelta(minutes=int(rng.integers(20, 180))), c.median_amt * float(rng.uniform(5, 15)), "P2P", rng,
                         device=c.device, status="SUCCESS", fraud=1, ftype="SCAM"))
    return rows


def testing(c: Customer, rng) -> list[dict]:
    t = _ts(int(rng.integers(20, DAYS)), int(rng.integers(0, 24)), rng)
    dev = "Web" if rng.random() < 0.5 else (c.device if rng.random() < 0.5 else rng.choice([d for d in DEVICES if d != c.device]))
    rows = []
    for _ in range(int(rng.integers(1, 4))):
        t += timedelta(minutes=int(rng.integers(1, 6)))
        rows.append(_row(c, t, float(rng.uniform(10, 150)), rng.choice(["P2M", "Recharge"]), rng, device=dev, status="FAILED", fraud=1, ftype="TESTING"))
    t += timedelta(minutes=int(rng.integers(2, 15)))
    rows.append(_row(c, t, float(rng.uniform(1000, 15000)), "P2M", rng, device=dev, status="SUCCESS",
                     category=rng.choice(["Shopping", "Entertainment", "Other"]), fraud=1, ftype="TESTING"))
    return rows


def generate(n_customers: int = 5000, seed: int = 42, n_ato: int = 80, n_mule: int = 20, n_scam: int = 120,
             n_testing: int = 60, unlabelled_share: float = 0.05, *, start: datetime | None = None,
             days: int | None = None, txn_seed: int | None = None, id_offset: int = 0) -> pd.DataFrame:
    """Default arguments reproduce upi_transactions_synthetic.csv exactly.

    Out-of-time holdout: keep `seed` (same customers, same profiles), pass a new `txn_seed`,
    a later `start`/`days` window and an `id_offset` so transaction ids never collide.
    """
    global START, DAYS
    if start is not None:
        START = start
    if days is not None:
        DAYS = days
    rng = np.random.default_rng(seed)
    customers = make_customers(n_customers, rng)  # profiles depend only on `seed`
    if txn_seed is not None:
        rng = np.random.default_rng(txn_seed)
    rows: list[dict] = []
    for c in customers:
        rows.extend(genuine(c, rng))

    idx = rng.permutation(n_customers)
    young = [i for i in idx if customers[i].age == "18-25"]
    older = [i for i in idx if customers[i].age in ("46-55", "56+")]
    others = [i for i in idx if i not in set(young[:n_mule]) | set(older[:n_scam])]
    events = ([(customers[i], mule) for i in young[:n_mule]] + [(customers[i], scam) for i in older[:n_scam]] +
              [(customers[i], ato) for i in others[:n_ato]] + [(customers[i], testing) for i in others[n_ato:n_ato + n_testing]])
    for c, fn in events:
        ev = fn(c, rng)
        if rng.random() < unlabelled_share:  # unreported fraud: real behaviour, label 0
            for r in ev:
                r["fraud_flag"] = 0
        rows.extend(ev)

    df = pd.DataFrame(rows).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df.insert(0, "transaction id", [f"TXN{id_offset + i + 1:010d}" for i in range(len(df))])
    ts = pd.to_datetime(df["timestamp"])
    df["hour_of_day"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_name()
    df["is_weekend"] = (ts.dt.weekday >= 5).astype(int)
    df["timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    cols = ["transaction id", "timestamp", "transaction type", "merchant_category", "amount (INR)", "transaction_status",
            "sender_age_group", "receiver_age_group", "sender_state", "sender_bank", "receiver_bank", "device_type",
            "network_type", "fraud_flag", "hour_of_day", "day_of_week", "is_weekend", "sender_id", "fraud_type"]
    return df[cols]


LABEL_COLUMNS = ["fraud_flag", "fraud_type"]


def write_blind_test(out_dir: Path, customers: int = 5000, seed: int = 42, txn_seed: int = 2025,
                     start: str = "2025-01-01", days: int = 90) -> None:
    """Out-of-time blind test set: same customers as training, unseen period, labels split off."""
    df = generate(customers, seed, n_ato=20, n_mule=5, n_scam=30, n_testing=15,
                  start=datetime.fromisoformat(start), days=days, txn_seed=txn_seed, id_offset=5_000_000_000)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{start[:7].replace('-', '')}_{days}d"
    blind = out_dir / f"upi_blind_test_{tag}.csv"
    key = out_dir / f"upi_blind_test_{tag}_answer_key.csv"
    df.drop(columns=LABEL_COLUMNS).to_csv(blind, index=False)
    df[["transaction id", "fraud_flag", "fraud_type"]].to_csv(key, index=False)
    print(f"blind test : {blind} ({len(df):,} rows, NO label columns)")
    print(f"answer key : {key} (keep away from whoever runs the model)")
    print(f"fraud rows : {int(df.fraud_flag.sum())} ({df.fraud_flag.mean():.3%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(config.ROOT / "upi_transactions_synthetic.csv"))
    ap.add_argument("--blind-test", action="store_true", help="write an unlabelled out-of-time test set + answer key")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--test-seed", type=int, default=2025)
    a = ap.parse_args()
    if a.blind_test:
        write_blind_test(config.ROOT / "test_data", a.customers, a.seed, a.test_seed, a.test_start, a.test_days)
        raise SystemExit(0)
    df = generate(a.customers, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows to {a.out}")
    print(f"fraud rows: {int(df.fraud_flag.sum()):,} ({df.fraud_flag.mean():.3%})")
    print(df[df.fraud_type != ""].groupby("fraud_type").agg(rows=("fraud_flag", "size"), labelled=("fraud_flag", "sum")).to_string())
