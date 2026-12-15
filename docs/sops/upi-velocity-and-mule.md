# SOP-01 UPI Velocity and Money-Mule Monitoring

## Scope
Applies to all UPI P2P and P2M debits monitored by the real-time scoring service. Velocity is measured per entity (customer VPA when available; cohort key in the capstone dataset).

## Velocity burst indicators
A velocity burst is three or more debits from the same entity within one hour, or a 24-hour debit total far above the entity's normal daily pattern. Bursts are typical of account takeover cash-out and of mule accounts forwarding received funds in quick succession.

## Mule account red flags
Red flags include many small inbound credits followed by rapid outbound P2P transfers, transfers to many new beneficiaries in a short window, round-figure amounts, and activity concentrated at unusual hours. A single red flag is not sufficient; analysts should look for at least two corroborating indicators.

## Analyst actions for velocity alerts
1. Confirm the burst using the entity's prior transaction history.
2. Check whether the amounts are consistent with the entity's historical average.
3. If the burst coincides with a new device or channel, treat as possible account takeover and escalate.
4. If no corroborating indicator exists, release the transaction and record the rationale.

## Escalation
Escalate to the Fraud Operations lead when a velocity alert is combined with any account takeover indicator, or when cumulative 24-hour debits exceed the customer's declared income profile.
