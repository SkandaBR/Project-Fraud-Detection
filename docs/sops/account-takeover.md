# SOP-03 Account Takeover (ATO) Indicators

## Definition
Account takeover is the use of a genuine customer's UPI credentials or device by a fraudster, commonly after SIM-swap, screen-sharing app installation, or social-engineering (fake support calls, KYC-update scams).

## Device and channel indicators
Indicators include a change of device type, transactions initiated from a Web channel for a customer who normally uses a mobile app, network changes immediately before high-value debits, and failed attempts followed by a successful debit.

## Behavioural indicators
Sudden change in merchant categories, first-time high-value P2P transfers, and debits at hours the customer has never transacted before are behavioural indicators. Combine behavioural and device indicators before concluding ATO.

## Analyst actions for suspected ATO
1. Keep the transaction blocked.
2. Trigger customer call-back on the registered mobile number.
3. Recommend temporary UPI suspension if the customer denies the transaction.
4. Escalate for SAR/STR assessment if funds have already moved.
