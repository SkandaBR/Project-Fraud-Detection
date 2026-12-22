# Demo Auto-Population Texts: FOR FRAUD vs AGAINST FRAUD

Use these in the Streamlit workbench under **Outside Clues & Customer Story (Checked by Jev)**.
Both stories start from the same customer claim ("sister's wedding catering advance"). The FOR FRAUD story contradicts that claim with live evidence, so Jev has to weigh the clues and cannot match a keyword.

## How to demo

1. Open a **REVIEW** case, for example the Rs 28,000 wedding-caterer simulation. A hard BLOCK payment cannot be flipped to RELEASE by the AI (L4 safety lock).
2. Set **Demo Clue Mode** to `Edit: AGAINST FRAUD`, check the boxes are filled, and click **Save Story & Run Jev Check**. Note the action and Jev severity.
3. Switch to `Edit: FOR FRAUD`, click **Save Story & Run Jev Check** again, and read the "Course Shift (Previous -> Latest)" line.
4. Edit any box live (for example remove the screen-sharing line in box 3) and run again to show the score move.

Jev needs `TYPESAFE_API_KEY`. Without it the app falls back to the regex and template path and the two stories may not give different results.

---

## STORY A: AGAINST FRAUD (Genuine Wedding Caterer)

**Why are you paying? + Core Bank Check**

```
[In-App Prompt]: User typed 'Sister wedding catering advance'. [Core Bank]: Annual salary bonus INR 1,80,000 credited 3 days ago.
```

**1. UPI Remark & Payment Reason**

```
UPI remark: 'Shree Ganesh Caterers booking'. User stated sister's wedding advance in-app before PIN.
```

**2. QR Poster vs. Payee ID**

```
QR label 'Shree Ganesh Caterers' resolves to GST-registered merchant VPA active for 4 years.
```

**3. Live Pressure, SMS & Calls**

```
No active call during checkout, zero screen-sharing, zero remote-access app; earlier calls only with saved contacts.
```

**4. Shared Chat / Complaint Upload**

```
No customer complaint or scam threat shared.
```

**5. Sudden Spending Changes**

```
Spend is 4.5x higher than grocery average, aligned with INR 1,80,000 bonus credited in core account 3 days prior.
```

**Expected reading:** every clue is consistent with a real wedding booking, so Jev should lean towards RELEASE with a low severity score.

---

## STORY B: FOR FRAUD (Scam Hiding Behind the Wedding Story)

**Why are you paying? + Core Bank Check**

```
[In-App Prompt]: User typed 'Sister wedding catering advance'. [Core Bank]: No recent bonus/salary credit; payee handle created 4 days ago.
```

**1. UPI Remark & Payment Reason**

```
UPI remark: 'Catering advance'. User typed 'wedding', but amount is first-time transfer to a new personal handle.
```

**2. QR Poster vs. Payee ID**

```
QR label reads 'Shree Ganesh Caterers', while underlying UPI handle is personal VPA ramesh.pay99@okaxis (not a GST merchant).
```

**3. Live Pressure, SMS & Calls**

```
Ongoing 14-min call from +91 9822011445 during checkout; screen-sharing flag active; SMS 3m prior: 'Urgent verification OTP 419820'.
```

**4. Shared Chat / Complaint Upload**

```
User shared WhatsApp chat threatening slot cancellation unless paid immediately to this personal VPA.
```

**5. Sudden Spending Changes**

```
Spend jumped 6.5x vs grocery baseline toward an unfamiliar personal VPA with zero prior relationship.
```

**Expected reading:** the stated reason does not match the payee, the QR label is spoofed, and live pressure signals are present, so Jev should raise the severity score and move away from RELEASE.

---

## What differs between the two stories

| Clue | Against fraud | For fraud |
|---|---|---|
| Money source | Bonus of INR 1,80,000 credited 3 days ago | No recent credit |
| Payee | GST merchant VPA, 4 years old | Personal VPA, created 4 days ago |
| QR label vs handle | Match | Label says caterer, handle is a personal VPA |
| Live pressure | None | 14-minute call and screen sharing |
| Chat or complaint | None | Threatening WhatsApp message |
| Spend change | 4.5x, explained by the bonus | 6.5x, to a stranger |

All names, handles, numbers and amounts are synthetic demo data.
