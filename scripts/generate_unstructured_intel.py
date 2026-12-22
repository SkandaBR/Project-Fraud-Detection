"""Synthetic consent-first & payment-flow unstructured intelligence generator.

    uv run python -m scripts.generate_unstructured_intel

Generates realistic unstructured dossiers across 5 consent-first & in-flow signals
linked to real `entity_key`s (`VPA:Uxxxxxx`) in `upi_transactions_synthetic.csv`
and open cases in `data/cases.db`:
  1. upi_remark_and_reason - UPI payment remark ("refund", "customs charge") +
                             "Why are you paying?" check on flagged payments
  2. qr_payee_mismatch     - QR poster label vs. actual payee UPI handle mismatch
  3. call_registry         - Live pressure (active call / screen share / remote app)
                             + pre-payment fake KYC/OTP SMS or reported unknown call
  4. shared_chat_complaint - User-shared WhatsApp/Telegram screenshot or complaint text
                             (no silent background social-media scraping)
  5. expenditure_shifts    - Spend jumps / cash-out trail vs. normal customer baseline

Design note:
  * Fraudulent entities (ATO, MULE, SCAM, TESTING) receive realistic multi-signal
    corroboration across payment-flow and consented clues.
  * Genuine entities mostly receive clean baselines, plus ~15% "hard negative"
    benign anomalies (family wedding caterer, hospital deposit, shop restocking)
    so TypeSafe Jev reasons over payment story & context instead of keywords.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.common import config

_ALIAS_FIRST = ["Aarav", "Rohan", "Vikram", "Neha", "Priya", "Karan", "Suresh", "Ananya", "Deepak", "Meera"]
_ALIAS_LAST = ["Sharma", "Verma", "Nair", "Patel", "Reddy", "Gupta", "Kulkarni", "Iyer", "Mehta", "Joshi"]
_CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Jaipur", "Lucknow", "Ahmedabad", "Chennai", "Kolkata"]

# Named archetypes for interactive UI presets & deterministic tests
NEXUS_PRESETS: Dict[str, Dict[str, Any]] = {
    "Coached Scam Call + Fake QR + Customs Remark": {
        "upi_remark_and_reason": (
            "UPI remark: 'Customs parcel clearance fee'. When prompted 'Why are you paying?', "
            "user typed: 'Courier agent told me to pay urgently to release seized parcel'."
        ),
        "qr_payee_mismatch": (
            "Scanned QR poster displayed 'India Post Customs Helpdesk', but underlying UPI ID "
            "resolves to an unverified personal handle (amit.verify91@okaxis) registered 6 days ago."
        ),
        "call_registry": (
            "Live pressure: Ongoing 18-minute call from +91 9876543210 during checkout + SMS 2 mins "
            "earlier: 'Urgent customs hold, OTP 482910 to verify parcel'."
        ),
        "shared_chat_complaint": (
            "User shared WhatsApp chat screenshot from 'Customs Officer': 'Pay INR 28,000 in 10 mins "
            "on this QR or police verification starts; stay on call while paying.'"
        ),
        "expenditure_shifts": (
            "Sudden INR 28,000 lump-sum transfer to first-time personal VPA vs typical INR 620 "
            "daytime grocery and utility baseline."
        ),
    },
    "ATO Remote App + KYC SMS + Spend Spike": {
        "upi_remark_and_reason": (
            "UPI remark: 'KYC verification refund INR 1 -> 45,000'. User reason prompt timed out "
            "during unrecognized Web session; payee is a brand-new P2P VPA."
        ),
        "qr_payee_mismatch": (
            "Screen-casted QR labelled 'HDFC Reward Refund Portal' resolved to a third-party "
            "personal handle instead of an official merchant VPA."
        ),
        "call_registry": (
            "Live pressure: Active screen sharing + AnyDesk remote-access app installed 11 mins "
            "before debit; SMS received: 'Bank KYC suspended, call +91 9820112233, OTP 731904'."
        ),
        "shared_chat_complaint": (
            "User submitted post-alert support note: 'Caller asked me to install remote support "
            "app to claim cashback refund and told me not to hang up.'"
        ),
        "expenditure_shifts": (
            "Abrupt 38x late-night Web debit + digital gift voucher attempt breaking a 6-month "
            "daytime mobile grocery baseline."
        ),
    },
    "Mule Syndicate + Shared Chat + Voucher Cashout": {
        "upi_remark_and_reason": (
            "UPI remark: 'Commission settlement task-4'. On high-risk prompt 'Why are you paying?', "
            "sender gave vague reply: 'Online part-time job deposit to unlock payout'."
        ),
        "qr_payee_mismatch": (
            "Poster showed 'Instant Task Payout Portal', while destination UPI maps to 4 unrelated "
            "individual handles rotated within 48 hours."
        ),
        "call_registry": (
            "6 short incoming VoIP calls from cluster CDR-H77 right before outbound P2P bursts + "
            "SMS link to fake telegram-task settlement form."
        ),
        "shared_chat_complaint": (
            "Customer shared Telegram group chat ('FastP2P Task Desk' by @vikram_fx9): instructs "
            "recruits to forward incoming deposits into brand gift vouchers and dual-SIM payouts."
        ),
        "expenditure_shifts": (
            "7-day outbound spend jumped 11.4x (INR 18,500 gift vouchers + rapid P2P pass-throughs) "
            "with zero matching salary or business income."
        ),
    },
    "Benign Noise (Wedding + Verified Reason — False Positive Trap)": {
        "upi_remark_and_reason": (
            "UPI remark: 'Sister wedding catering advance'. On flagged prompt 'Why are you paying?', "
            "customer confirmed paying registered family event caterer with invoice attached."
        ),
        "qr_payee_mismatch": (
            "QR poster ('Shree Ganesh Caterers') matches verified merchant GST VPA cleanly; "
            "payee confirmed as established business account."
        ),
        "call_registry": (
            "No ongoing pressure call, zero screen sharing, zero remote-access apps; routine "
            "daytime calls only with family and the wedding caterer."
        ),
        "shared_chat_complaint": (
            "Customer voluntarily attached caterer quotation PDF and sister's wedding card to "
            "clear the high-value check; zero scam or coercion indicators."
        ),
        "expenditure_shifts": (
            "Temporary 4.5x spend jump this week aligns with documented wedding bookings, "
            "home appliances, and recent annual bonus credit on record."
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
            "upi_remark_and_reason": (
                f"UPI remark: 'Commission settlement / job fee'. On high-risk check 'Why are you paying?', "
                f"{alias} gave inconsistent explanation ('prepaid task deposit to unlock earnings')."
            ),
            "qr_payee_mismatch": (
                f"Scanned QR displayed 'E-Commerce Vendor Desk', but resolves to a newly created "
                f"personal VPA used across {linked_cnt} flagged accounts in {other_city}."
            ),
            "call_registry": (
                f"{int(rng.integers(4, 11))} short incoming VoIP calls from handler cluster {handler_id} "
                f"during checkout + SMS urging rapid forwarding of received credits."
            ),
            "shared_chat_complaint": (
                f"User-shared Telegram screenshot shows group 'P2P Task Payouts' run by recruiter "
                f"@cashout_{int(rng.integers(10, 99))} coaching members to split inflows."
            ),
            "expenditure_shifts": (
                f"Outbound P2P and digital gift voucher spend jumped {ratio}x vs baseline (typical INR {avg_amt:,.0f}) "
                f"with rapid pass-through turnover and no matching salary credit."
            ),
        }

    if fraud_type == "ATO":
        call_mins = int(rng.integers(8, 22))
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_ato_nexus",
            "upi_remark_and_reason": (
                f"UPI remark: 'KYC verification / cashback refund'. High-risk reason check flagged: "
                f"unfamiliar new payee and scripted refund wording."
            ),
            "qr_payee_mismatch": (
                f"Poster/link claimed '{bank} KYC Verification Desk', while underlying handle "
                f"is an unrelated personal account."
            ),
            "call_registry": (
                f"Live pressure: Screen sharing + remote-access app active during {call_mins}-minute "
                f"call from spoofed '{bank} Support'; pre-debit fake KYC SMS & OTP prompt arrived 3 mins prior."
            ),
            "shared_chat_complaint": (
                f"Customer submitted complaint note after alert: impersonator posed as bank agent on "
                f"call and sent fake KYC APK link via SMS."
            ),
            "expenditure_shifts": (
                f"Abrupt {ratio}x single-session spend spike + high-resale electronics attempt at unusual hour, "
                f"breaking {alias}'s historical INR {avg_amt:,.0f} baseline."
            ),
        }

    if fraud_type == "SCAM":
        return {
            "entity_key": entity_key,
            "dossier_profile": "synthetic_scam_nexus",
            "upi_remark_and_reason": (
                f"UPI remark: 'Customs charge / clearance release'. When asked 'Why are you paying?', "
                f"customer wrote: 'Urgent parcel/police verification settlement'."
            ),
            "qr_payee_mismatch": (
                f"QR card showed 'Electricity Board / Courier Clearance' but underlying payee is a "
                f"personal VPA mismatching the official biller name."
            ),
            "call_registry": (
                f"Live pressure: Ongoing {int(rng.integers(15, 45))}-min call from unknown number + "
                f"threatening SMS before lump-sum P2P transfer."
            ),
            "shared_chat_complaint": (
                f"User shared WhatsApp chat screenshot showing pressure tactics ('Pay immediately or face "
                f"legal disconnection / customs seizure; do not tell bank staff')."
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
            "upi_remark_and_reason": (
                "Repeated 'test refund / verification INR 1' remarks followed by sudden high-value "
                "transfer to unverified payee."
            ),
            "qr_payee_mismatch": (
                "Merchant label 'Wallet Top-up Test' mismatched personal VPAs rotating every few minutes."
            ),
            "call_registry": (
                "No live voice coercion, but 4 SMS OTP probes and virtual relay pings landed "
                "minutes before the micro-debit burst."
            ),
            "shared_chat_complaint": (
                f"Complaint log reports repeated unauthorized small OTP/UPI probes targeting {bank} "
                f"users in {state}."
            ),
            "expenditure_shifts": (
                f"Sudden burst of micro-failures followed by a {ratio}x jump in debit attempt size "
                f"outside normal customer hours."
            ),
        }

    # Genuine entity: ~85% clean baseline, ~15% benign-anomaly false-positive trap
    roll = float(rng.random())
    if roll < 0.08:
        return {
            "entity_key": entity_key,
            "dossier_profile": "benign_namesake_and_wedding",
            "upi_remark_and_reason": (
                f"UPI remark: 'Family wedding booking'. When asked 'Why are you paying?', {alias} "
                f"confirmed sister's wedding venue & caterer payment."
            ),
            "qr_payee_mismatch": (
                f"QR poster ('{state} Heritage Banquet & Caterers') matches verified GST merchant VPA cleanly."
            ),
            "call_registry": (
                "No ongoing pressure call, zero screen share, zero remote-access apps; normal calls "
                "only with family members and the registered wedding caterer."
            ),
            "shared_chat_complaint": (
                f"Customer voluntarily uploaded caterer invoice and wedding invite to confirm the payment; "
                f"no scam threat or manipulation found."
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
            "upi_remark_and_reason": (
                "UPI remark: 'Weekly shop inventory restock'. Customer confirmed routine wholesale supply order."
            ),
            "qr_payee_mismatch": (
                f"Wholesale supplier QR matches verified business VPA in {state}; zero mismatch."
            ),
            "call_registry": (
                "No pressure signals or fake KYC SMS; steady daytime calls with registered distributors "
                "and delivery partners."
            ),
            "shared_chat_complaint": (
                f"Verified supplier order receipt shared by merchant; zero customer complaint on file."
            ),
            "expenditure_shifts": (
                "Higher-than-average P2P/P2M turnover reflects small-merchant inventory restocking, "
                "consistent with recurring daytime cashflows."
            ),
        }
    return {
        "entity_key": entity_key,
        "dossier_profile": "benign_clean",
        "upi_remark_and_reason": (
            f"Routine UPI remark ('groceries / utility'); normal checkout outside high-risk prompt."
        ),
        "qr_payee_mismatch": (
            "Registered merchant QR poster matches verified payee UPI handle."
        ),
        "call_registry": (
            "No ongoing call, screen sharing, remote-access app, or suspicious pre-payment SMS."
        ),
        "shared_chat_complaint": (
            "No user-shared scam screenshot or fraud complaint on record."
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
    data_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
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
