# SOP-02 High-Value Transactions and UPI Limits

## Per-transaction limits
Any UPI debit above the applicable per-transaction limit must be blocked by the rules engine before scoring. Limits vary by merchant category and are maintained by the Payments Risk team in the rules configuration.

## Amount anomaly review
A transaction is an amount anomaly when it is at least four standard deviations above the entity's prior transaction amounts and at least INR 10,000. Analysts should compare the amount with the entity's prior history, merchant category and time of day before deciding.

## Extreme outliers
Amounts of INR 20,000 or more that are eight or more standard deviations above the entity's history are hard-blocked. Release requires customer confirmation through a verified channel (registered mobile number call-back), never through contact details supplied in the transaction itself.

## Night-time high-value debits
High-value debits between midnight and 05:00 carry elevated risk because customers are less likely to notice and report them quickly. Review these together with device and network type.

## Recommended outcomes
Release when the amount is consistent with a recurring pattern (for example rent, fees or utility bills). Request information from the customer when the purpose is unclear. Confirm the block when the customer denies initiating the transaction.
