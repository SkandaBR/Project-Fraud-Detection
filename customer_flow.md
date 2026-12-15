# Customer Journey Flow: Main Thread & Supporting Connectors

This document explains the end-to-end fraud detection experience **from the customer's point of view**, showing the **Main Thread** (what the UPI user experiences) alongside the **Supporting Connectors** (what runs behind the scenes), plus the recommended architecture order for **Basic ML vs. Unstructured Intel + Jev**.

---

## 1. Visual Flow — Main Thread & Supporting Connectors

![Customer Experience Main Thread and Supporting Connectors](docs/images/customer_journey_connectors.svg)

### Manager Review View (With JEV Callout Bubble)

Same original flow above with a highlighted **JEV Role** bubble for quick executive/manager review:

![Customer Experience with JEV Manager Callout Bubble](docs/images/customer_journey_connectors_jev_callout.svg)

---

## 2. Architect's Decision: Should Unstructured Intel Run Before ML or After Flagging?

### What the System Does Today
- **Before Flagging (Module 2 — Basic ML + Rules):** Only **structured transaction and velocity features** (amount, device, channel, 1h/24h frequency, spend z-score) run at payment time. Unstructured feeds are **not** passed into LightGBM.
- **After Flagging (Module 3 — TypeSafe Jev):** Only the **~3.5% of transactions** flagged as `REVIEW` or `BLOCK` trigger `get_unstructured_intel` and **Jev System One** (`Noul` + `Score` + `Choice`). Normal `APPROVE` payments (~96.5%) never incur Jev or OSINT latency.

### Recommended Target Order (AI Solution Architect & Risk Mitigator View)

Running live unstructured intelligence and Jev on **100% of transactions** at checkout would hurt payment latency, multiply AI/OSINT costs by ~25x, and pull private social/call/e-commerce data on innocent everyday payments. The optimal **3-tier order** is:

| Tier | Timing | What Runs | Why (Latency, Cost & Risk Mitigation) |
| :--- | :--- | :--- | :--- |
| **Tier 0 (Async Watchlist)** | Onboarding & periodic KYC refresh *(off the payment path)* | **Jev** screens **adverse media & social nexus** asynchronously to maintain a slow-moving **Entity Watch Flag** | Zero checkout latency; catches known bad actors before they even transact |
| **Tier 1 (Real-Time Gate)** | Synchronous at payment tap *(`~100%` of txns, `<50ms`)* | **Deterministic Policy Rules + LightGBM + Velocity** (+ Tier-0 watch flag) → `APPROVE` / `REVIEW` / `BLOCK` | Protects UPI checkout speed and keeps `~96.5%` of genuine users friction-free |
| **Tier 2 (Deep Nexus Review)** | Post-flagging *(flagged `REVIEW`/`BLOCK` + `1–2%` random/near-threshold audit)* | **5 Unstructured Feeds** (Call Registry, E-Commerce, Spend Shifts, Social, News) → **TypeSafe Jev** → **Verifier** → **Human Sign-Off** | Connects cross-channel dots, filters wedding/namesake false alarms, and controls cost & privacy |

---

## 3. Customer Experience Across Three Real-World Scenarios

| Customer Scenario | Main Thread (What Customer Sees) | Supporting Connectors Behind the Scenes | Final Outcome |
| :--- | :--- | :--- | :--- |
| **1. Everyday Coffee / Grocery (`₹450`)** | Taps Pay → **Instant "Payment Successful"** in under a second | **Connector A** (Velocity + Rules + LightGBM) approves immediately; **Connectors B & C never run** | Zero friction, zero privacy lookup, zero AI cost |
| **2. Legitimate Wedding Spend + Namesake News (`₹35,000`)** | Taps Pay → Brief **"Security Verification"** hold (or callback check) | **Connector A** flags spend spike → **Connector B** pulls 5 feeds → **Connector C (Jev)** sees city/ID mismatch on old news & bonus-backed wedding orders (`no_nexus`) → **Connector D** presents clear evidence to analyst | Analyst **releases payment** quickly; customer avoids an unfair block |
| **3. Account Takeover / Scam / Mule Ring (`₹9,260–₹50,000`)** | Taps Pay → **"Payment Blocked to Protect Your Account"** + security alert | **Connector A** flags velocity/Web/model anomaly → **Connector B** surfaces VoIP handler calls, gift-card drop, or EOW circular → **Connector C (Jev)** scores `3.99/4` nexus → **Connector D** blocks release (`L4`) & drafts SAR | Customer funds stay protected; **no tipping-off**; compliance analyst approves silent SAR (`L5`) |
