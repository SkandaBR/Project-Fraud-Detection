"""Synthetic unstructured OSINT & behavioural intelligence generator.

    uv run python -m scripts.generate_unstructured_intel

Generates realistic, messy unstructured dossiers across 5 cross-channel signals
linked to real `entity_key`s (`VPA:Uxxxxxx`) in `upi_transactions_synthetic.csv`
and open cases in `data/cases.db`:
  1. social_connections  - social media / messaging-group nexus links
  2. adverse_media       - news / regulatory mentions (including namesake noise)
  3. call_registry       - CDR / call-log narrative exposing handler or spoof calls
  4. ecommerce_purchases - recent e-commerce order trail (cash-out / layering vs normal)
  5. expenditure_shifts  - unexplained spend/lifestyle shifts vs historical baseline

Design note:
  * Fraudulent entities (ATO, MULE, SCAM, TESTING) receive realistic multi-signal
    corroboration (with occasional partial signals).
  * Genuine entities mostly receive benign narratives, plus ~15% "hard negative"
    benign anomalies (wedding/hospital spend, namesake civic news, trader purchases)
    so TypeSafe Jev must reason over context rather than matching keywords.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common import config

_ALIAS_FIRST = ["Aarav", "Rohan", "Vikram", "Neha", "Priya", "Karan", "Suresh", "Ananya", "Deepak", "Meera"]
_ALIAS_LAST = ["Sharma", "Verma", "Nair", "Patel", "Reddy", "Gupta", "Kulkarni", "Iyer", "Mehta", "Joshi"]
_CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Jaipur", "Lucknow", "Ahmedabad", "Chennai", "Kolkata"]

# Named archetypes for interactive UI presets & deterministic tests
NEXUS_PRESETS: Dict[str, Dict[str, Any]] = {
    "Mule Syndicate + Handler Call + Gift Cards": {
        "social_connections": (
            "Applicant follows 3 public Telegram channels ('FastP2P Commission Hub', 'UPI Rent Desk') "
            "and shares 2 mutual Instagram/X connections with suspended mule handler handle @vikram_fx9."
        ),
        "adverse_media": (
            "Local cyber-cell bulletin (Nov 2024) named an associated syndicate recruiter in a fake "
            "task-commission and mule-account rental investigation across two tier-2 cities."
        ),
        "call_registry": (
            "6 incoming VoIP/virtual-number calls (42-110s each) from cluster ID CDR-H77 within 20 minutes "
            "before rapid outbound P2P transfers; same caller ID contacted 4 other flagged VPAs this week."
        ),
        "ecommerce_purchases": (
            "Purchased INR 18,500 in digital brand gift vouchers and 2 unlocked dual-SIM routers shipped "
            "to a pickup locker in a different state (Noida) within 48 hours."
        ),
        "expenditure_shifts": (
            "7-day outbound spend jumped 11.4x vs 90-day baseline (from INR 620/txn groceries to "
            "INR 28,000+ rapid P2P & voucher purchases) with no matching salary or business credit."
        ),
    },
    "ATO Spoof Call + Mismatched E-Commerce": {
        "social_connections": (
            "Clean personal LinkedIn and family WhatsApp presence; however, device telemetry notes a "
            "newly linked Web session from an unrecognized browser fingerprint."
        ),
        "adverse_media": (
            "No direct adverse news on applicant; regional consumer portal warns of impersonators "
            "posing as bank KYC support agents targeting customers of the same home bank."
        ),
        "call_registry": (
            "14-minute incoming call from an unverified toll-free-like VoIP mask ('Bank-KYC-Desk') "
            "ending 4 minutes before the high-value Web UPI debit and OTP retry burst."
        ),
        "ecommerce_purchases": (
            "Sudden cart checkout for a flagship smartphone (INR 64,990) and electronics accessories "
            "placed via Web with express store-pickup assigned to an unknown third-party recipient."
        ),
        "expenditure_shifts": (
            "Abrupt late-night high-value Web debit (38x typical ticket size) breaking a 6-month "
            "daytime Android-only grocery and utility payment pattern."
        ),
    },
    "Adverse News + Hawala / Shell Nexus": {
        "social_connections": (
            "Connected on Facebook and X with two directors of an unlisted trading firm recently struck "
            "off the registrar; frequent tags in unregistered crypto-arbitrage groups."
        ),
        "adverse_media": (
            "Named in a regional financial daily report regarding an Enforcement inquiry into dubious "
            "unregulated betting-app settlement accounts and layered P2P pass-through entities."
        ),
        "call_registry": (
            "Repeated late-night international VoIP callbacks and 9 short 15-second coordination calls "
            "with two unregistered prepaid numbers immediately preceding INR 45,000+ P2P debits."
        ),
        "ecommerce_purchases": (
            "Bought INR 34,000 of 24K minted gold coins and prepaid forex-card top-ups over 3 days, "
            "inconsistent with declared salaried profile."
        ),
        "expenditure_shifts": (
            "Unexplained 9.2x surge in monthly cash-equivalent outflows (bullion, vouchers, round-amount P2P) "
            "while declared account inflows remained flat."
        ),
    },
    "Benign Noise (Wedding + Namesake News — False Positive Trap)": {
        "social_connections": (
            "Active alumni network, verified workplace colleagues, and immediate family contacts; "
            "no links to flagged handles or suspicious commission groups."
        ),
        "adverse_media": (
            "A different individual sharing the same surname appeared in a 2022 municipal tender dispute "
            "in another state; DOB, city, and PAN mismatch confirm unrelated namesake."
        ),
        "call_registry": (
            "Normal call cadence to saved family contacts, registered wedding caterer, and local courier "
            "numbers; zero calls from flagged handler clusters or spoofed bank numbers."
        ),
        "ecommerce_purchases": (
            "Recent orders include ethnic apparel (INR 14,200), home kitchen appliances, and travel tickets "
            "delivered to the customer's registered home address in their home city."
        ),
        "expenditure_shifts": (
            "Temporary 4.5x spend increase over the past 10 days aligns with documented family wedding "
            "bookings and a recent annual bonus credit on record."
        ),
    },
}


def _name_for(entity_key: str, rng: np.random.Generator) -> str:
    return f"{_ALIAS_FIRST[int(rng.integers(0, len(_ALIAS_FIRST)))]} {_ALIAS_LAST[int(rng.integers(0, len(_ALIAS_LAST)))]}"


def _build_dossier(
    entity_key: str,
    fraud_type: str,
    state: str,
    bank: str,
    avg_amt: float,
    max_amt: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    alias = _name_for(entity_key, rng)
    other_city = _CITIES[int(rng.integers(0, len(_CITIES)))]
    ratio = max(2.5, round(max_amt / max(avg_amt, 100.0), 1))

    if fraud_type == "MULE":
        handler_id = f"CDR-H{int(rng.integers(10, 99))}"
        linked_cnt = int(rng.integers(3, 8))
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_mule_nexus",
            "social_connections": (
                f"{alias} joined 2 public Telegram 'P2P payout / account-rent' channels and shares mutual "
                f"connections with flagged recruiter handle @cashout_{int(rng.integers(10, 99))}."
            ),
            "adverse_media": (
                f"Cybercrime advisory in {state} highlighted a mule-account recruitment ring using college/gig "
                f"groups to layer rapid UPI transfers; an associate in {alias}'s network was cited."
            ),
            "call_registry": (
                f"{int(rng.integers(4, 11))} short incoming VoIP calls from shared handler cluster {handler_id} "
                f"within 30 mins prior to outbound P2P bursts; {handler_id} also called {linked_cnt} other flagged VPAs."
            ),
            "ecommerce_purchases": (
                f"Purchased INR {int(rng.integers(8, 28)) * 1000:,} in digital gift vouchers and unlocked dual-SIM "
                f"devices delivered to a pickup point in {other_city}."
            ),
            "expenditure_shifts": (
                f"Outbound P2P and voucher spend jumped {ratio}x vs baseline (typical INR {avg_amt:,.0f}) "
                f"with rapid pass-through turnover and no corresponding income credit."
            ),
        }

    if fraud_type == "ATO":
        call_mins = int(rng.integers(8, 22))
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_ato_nexus",
            "social_connections": (
                f"Ordinary personal contacts for {alias}, but OSINT telemetry shows credentials leaked in a "
                f"recent third-party phishing dump and a new untrusted Web session."
            ),
            "adverse_media": (
                f"No dubious news on {alias}; {bank} issued a regional fraud alert this week warning of "
                f"remote-access KYC-update scams targeting retail UPI users in {state}."
            ),
            "call_registry": (
                f"{call_mins}-minute call from an unverified VoIP number spoofing '{bank} Support' ended "
                f"just {int(rng.integers(2, 9))} minutes before high-value Web/new-device debits."
            ),
            "ecommerce_purchases": (
                f"Unusual Web checkout for high-resale electronics (INR {int(rng.integers(22, 65)) * 1000:,}) "
                f"with express pickup assigned to a third-party name in {other_city}."
            ),
            "expenditure_shifts": (
                f"Abrupt {ratio}x single-session spend spike at unusual hours, breaking {alias}'s historical "
                f"INR {avg_amt:,.0f} everyday mobile-app payment baseline."
            ),
        }

    if fraud_type == "SCAM":
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_scam_nexus",
            "social_connections": (
                f"{alias} interacted with a sponsored 'high-return IPO/investment advisory' WhatsApp group "
                f"flagged by two other complainants in {state}."
            ),
            "adverse_media": (
                f"State EOW circular warned of fake 'digital arrest / customs parcel' and fraudulent wealth "
                f"advisory syndicates matching the counterparty pattern seen in {state}."
            ),
            "call_registry": (
                f"{int(rng.integers(5, 14))} persistent incoming calls (total {int(rng.integers(25, 65))} mins) "
                f"from an unregistered international/VoIP number immediately preceding large P2P transfers."
            ),
            "ecommerce_purchases": (
                f"No unusual e-commerce goods; minor prepaid recharge before sudden liquidation-style P2P "
                f"outflows totaling INR {max_amt:,.0f}."
            ),
            "expenditure_shifts": (
                f"Unexplained {ratio}x lump-sum outflow spike (INR {max_amt:,.0f} vs typical INR {avg_amt:,.0f}) "
                f"diverging sharply from steady utility and grocery spend."
            ),
        }

    if fraud_type == "TESTING":
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_testing_nexus",
            "social_connections": (
                f"Linked IP/device fingerprint overlaps with a forum handle querying automated UPI "
                f"validation and micro-debit testing scripts."
            ),
            "adverse_media": (
                f"Regional fintech bulletin flagged credential-stuffing probes targeting {bank} accounts "
                f"in {state} over the past 14 days."
            ),
            "call_registry": (
                f"Minimal voice activity; 2 brief missed calls from an unverified virtual SMS-relay number "
                f"right before rapid small failed attempts and a larger follow-on debit."
            ),
            "ecommerce_purchases": (
                f"Rapid sequence of INR 100–500 digital voucher and game-credit tests across 3 merchants "
                f"prior to a INR {max_amt:,.0f} attempt."
            ),
            "expenditure_shifts": (
                f"Sudden burst of micro-failures followed by a {ratio}x jump in debit attempt size "
                f"outside normal customer hours."
            ),
        }

    # Genuine entity: ~85% clean baseline, ~15% benign-anomaly / namesake false-positive trap
    roll = float(rng.random())
    if roll < 0.08:
        return {
            "entity_key": entity_key,
            "dossier_profile": "benign_namesake_and_wedding",
            "social_connections": (
                f"{alias} maintains verified family, college alumni, and employer connections in {state}; "
                f"no links to suspicious handles or payout groups."
            ),
            "adverse_media": (
                f"An unrelated individual with a similar name ('{alias.split()[0]} S.') appeared in a 2021 "
                f"local zoning dispute in {other_city}; age and PAN mismatch confirm benign namesake."
            ),
            "call_registry": (
                f"Routine calls to saved family numbers, registered event vendors, and local merchants; "
                f"no calls from flagged handler clusters or spoofed support lines."
            ),
            "ecommerce_purchases": (
                f"Recent orders for festive apparel and household appliances (INR {int(rng.integers(6, 22)) * 1000:,}) "
                f"shipped to {alias}'s registered home address in {state}."
            ),
            "expenditure_shifts": (
                f"Temporary {min(ratio, 5.2)}x spend increase aligns with documented seasonal/family event "
                f"bookings and verified salary/savings balance."
            ),
        }
    if roll < 0.15:
        return {
            "entity_key": entity_key,
            "dossier_profile": "benign_trader_or_travel",
            "social_connections": (
                f"{alias} runs a registered neighbourhood retail/services page in {state} with genuine "
                f"local customer reviews and supplier contacts."
            ),
            "adverse_media": "No adverse news, regulatory notices, or dubious entity mentions found.",
            "call_registry": (
                "Steady daytime calls with registered suppliers, delivery partners, and repeat local "
                "customers; zero overlap with suspect CDR clusters."
            ),
            "ecommerce_purchases": (
                f"Bulk restocking of routine store consumables (INR {int(rng.integers(4, 15)) * 1000:,}) "
                f"delivered to verified shop address in {state}."
            ),
            "expenditure_shifts": (
                "Higher-than-average P2P/P2M turnover reflects small-merchant inventory restocking, "
                "consistent with recurring daytime cashflows."
            ),
        }
    return {
        "entity_key": entity_key,
        "dossier_profile": "benign_clean",
        "social_connections": (
            f"Verified personal and workplace contacts for {alias} in {state}; no suspicious group "
            f"memberships or shared mule handles."
        ),
        "adverse_media": "No adverse media, cyber-cell alerts, or regulatory mentions linked to applicant.",
        "call_registry": (
            "Normal personal and delivery call pattern with saved contacts; no anomalous pre-transaction "
            "VoIP or handler-cluster activity."
        ),
        "ecommerce_purchases": (
            f"Routine groceries, mobile recharge, and household orders (~INR {avg_amt:,.0f} avg) delivered "
            f"to registered home address."
        ),
        "expenditure_shifts": (
            "Monthly spend remains aligned with historical baseline and declared customer profile."
        ),
    }


def _open_case_entity_keys() -> set[str]:
    if not config.CASE_DB_PATH.exists():
        return set()
    keys: set[str] = set()
    try:
        with sqlite3.connect(config.CASE_DB_PATH) as c:
            rows = c.execute("SELECT score_json FROM cases").fetchall()
        for (raw,) in rows:
            data = json.loads(raw)
            ek = (data.get("features") or {}).get("entity_key")
            if ek:
                keys.add(ek)
    except Exception:  # noqa: BLE001
        return set()
    return keys


def generate(
    data_path: Path | None = None,
    out_path: Path | None = None,
    max_benign: int = 600,
    seed: int = 42,
) -> dict:
    src = data_path or config.DATA_PATH
    dst = out_path or config.INTEL_PATH
    df = pd.read_csv(src)
    if "sender_id" in df.columns:
        df["entity_key"] = "VPA:" + df["sender_id"].astype(str)
    else:
        df["entity_key"] = (
            df["sender_bank"].astype(str)
            + "|"
            + df["sender_state"].astype(str)
            + "|"
            + df["sender_age_group"].astype(str)
            + "|"
            + df["device_type"].astype(str)
        )

    df["fraud_type"] = df.get("fraud_type", pd.Series("", index=df.index)).fillna("")
    df["fraud_flag"] = df.get("fraud_flag", pd.Series(0, index=df.index)).fillna(0).astype(int)

    case_keys = _open_case_entity_keys()
    # Aggregate per entity_key
    agg = (
        df.groupby("entity_key", sort=False)
        .agg(
            fraud_flag=("fraud_flag", "max"),
            fraud_type=("fraud_type", lambda s: next((x for x in s if x), "")),
            state=("sender_state", "first"),
            bank=("sender_bank", "first"),
            avg_amt=("amount (INR)", "mean"),
            max_amt=("amount (INR)", "max"),
        )
        .reset_index()
    )

    priority = agg[(agg["fraud_flag"] == 1) | (agg["entity_key"].isin(case_keys))]
    benign_pool = agg[~agg["entity_key"].isin(set(priority["entity_key"]))]
    rng = np.random.default_rng(seed)
    if len(benign_pool) > max_benign:
        idx = rng.choice(len(benign_pool), size=max_benign, replace=False)
        benign_sample = benign_pool.iloc[idx]
    else:
        benign_sample = benign_pool

    selected = pd.concat([priority, benign_sample], ignore_index=True)
    dossiers: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    for row in selected.to_dict("records"):
        ftype = row["fraud_type"] if row["fraud_flag"] == 1 else ""
        d = _build_dossier(
            entity_key=row["entity_key"],
            fraud_type=ftype,
            state=row["state"],
            bank=row["bank"],
            avg_amt=float(row["avg_amt"]),
            max_amt=float(row["max_amt"]),
            rng=rng,
        )
        dossiers[row["entity_key"]] = d
        prof = d["dossier_profile"]
        counts[prof] = counts.get(prof, 0) + 1

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_csv": src.name,
        "total_dossiers": len(dossiers),
        "profile_counts": counts,
        "dossiers": dossiers,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "path": str(dst),
        "total_dossiers": len(dossiers),
        "open_case_entities_covered": len(case_keys & set(dossiers)),
        "profile_counts": counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-benign", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    res = generate(Path(a.data) if a.data else None, Path(a.out) if a.out else None, a.max_benign, a.seed)
    print(res)


if __name__ == "__main__":
    main()
