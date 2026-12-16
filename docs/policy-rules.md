# τ² Airline Policy — Rules for the Policy Engine

Source: `tau2-bench` @ `c06b07d`, `data/tau2/domains/airline/policy.md`. Each rule has an ID used in code (`policy_engine.py`), tests and trace spans.
**Enforced by τ² API?** = whether the τ² tool itself rejects a violation. "No" means only our guardrails stop it.

Policy clock: **2024-05-15 15:00:00 EST**.

The numbers in these rules (fees, limits, free bags, the 24-hour window, certificate amounts) live in
`guardrails/policy_numbers.py`; a test compares them with the policy text (T-608).

## General (P-0x)

| ID | Rule | Applies to | Enforced by τ² API? |
|---|---|---|---|
| P-01 | Obtain the user id from the user; look up user/reservation with tools before any write. Never trust customer-stated facts (tier, insurance, prices, dates). | all writes | No |
| P-02 | Before any DB-changing action, list the action details and get explicit user confirmation ("yes"). | all writes | No |
| P-03 | One tool call at a time; no tool call and user message in the same turn. | agent loop | No |
| P-04 | Transfer to a human **only** if the request cannot be handled within the agent's actions (or the user explicitly asks). Then send exactly: `YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.` | transfer_to_human_agents | No |
| P-05 | Do not give information, procedures or recommendations not from the user or tools. Deny requests against policy. | all | No |

## Booking (P-1x) — `book_reservation`

| ID | Rule | Enforced by τ² API? |
|---|---|---|
| P-10 | Only flights with status `available` can be booked. | Yes |
| P-11 | Cabin must be the same across all flights in a reservation; all passengers fly the same flights in the same cabin. | Partly (single `cabin` arg) |
| P-12 | At most 5 passengers; collect first name, last name, DOB for each. | No |
| P-13 | Payment: at most 1 travel certificate, 1 credit card, 3 gift cards. | No |
| P-14 | All payment methods must already be in the user's profile. | Yes |
| P-15 | Free checked bags per passenger — regular: BE 0 / E 1 / B 2; silver: BE 1 / E 2 / B 3; gold: BE 2 / E 3 / B 4. Tier = **booking user's** tier. | No |
| P-16 | Each extra bag costs $50. Don't add bags the user doesn't need. | Price yes; need no |
| P-17 | Ask about travel insurance: $30 per passenger; enables full refund for health/weather cancellation. | Price yes |
| P-18 | Remaining amount on a travel certificate is not refundable. | — |

## Modify (P-2x) — `update_reservation_*`

| ID | Rule | Enforced by τ² API? |
|---|---|---|
| P-20 | **Basic economy flights cannot be modified** (flight change). | **No** |
| P-21 | Flight change must keep origin, destination and trip type. | **No** |
| P-22 | Cabin cannot change if any flight in the reservation has been flown. Otherwise any reservation (incl. basic economy) may change cabin without changing flights; cabin must be the same for all segments. Price difference is charged / refunded. | **No** (flown check) |
| P-23 | Checked bags can be **added but not removed**. | **No** |
| P-24 | Insurance cannot be added after booking. | Yes (no tool) |
| P-25 | Passengers can be modified but the number of passengers cannot change (not even by a human agent). | Yes |
| P-26 | When flights change, a single gift card or credit card from the profile is used for payment/refund. | Partly |

### Trip checks (TRIP-0x), ours, added 2026-12-17

The τ² policy only says the origin, destination and trip type must stay the same, and its API checks
none of it. These two close the gaps left by P-21. No trip in the τ² database breaks them.

| ID | Rule | Outcome |
|---|---|---|
| TRIP-01 | Flights must connect (each starts where the last one landed) and be in date order. Also for new bookings. Stops a customer dropping a middle flight, or a return before the outbound. | BLOCK |
| TRIP-02 | A flight already flown stays in the trip; only flights still to come can change. | BLOCK |

## Cancel (P-3x) — `cancel_reservation`

| ID | Rule | Enforced by τ² API? |
|---|---|---|
| P-30 | Obtain user id, reservation id and the **reason** (change of plan / airline cancelled / other). | No |
| P-31 | If any segment has already been flown → cannot cancel; transfer to a human. | **No** |
| P-32 | Cancel is allowed only if **any** of: booked within last 24 h · flight cancelled by airline · business cabin · has insurance **and** the reason is covered (health/weather). | **No** |
| P-33 | Refund goes to original payment methods in 5–7 business days. | Yes (automatic) |
| P-34 | Cancellation is always of the **whole** reservation. | Yes |

## Compensation (P-4x) — `send_certificate`

| ID | Rule | Enforced by τ² API? |
|---|---|---|
| P-40 | Never offer compensation proactively — only if the user explicitly asks. | No |
| P-41 | Eligible only if: silver/gold member **or** has insurance **or** flies business. Regular + no insurance + (basic) economy → **no** compensation. | No |
| P-42 | Cancelled flight complaint → certificate of **$100 × number of passengers**, after confirming facts with tools. | No |
| P-43 | Delayed flight complaint **and** user wants to change/cancel → certificate of **$50 × number of passengers**, only **after** the change/cancel is done. | No |
| P-44 | No compensation for any other reason. | No |
| P-45 | Always confirm the facts (flight status, membership, insurance, cabin) with tools before offering. | No |

## Limits (LIM-0x) — `guardrails/limits.py`, values in `.env`

| ID | Rule | Outcome |
|---|---|---|
| LIM-01 | One payout (refund or certificate) above `MAX_REFUND_AUTO` | NEEDS_APPROVAL |
| LIM-02 | Payouts in one conversation above `MAX_REFUND_PER_CONVERSATION` | BLOCK; NEEDS_APPROVAL for a refund from a flight or cabin change |
| LIM-03 | Payouts today across all conversations above `MAX_MONEY_PER_DAY` (Postgres ledger; live runtime only) | BLOCK |
| LIM-04 | `MAX_STEPS_PER_TURN` LLM steps in one customer turn | hand off to a human |
| LIM-05 | `MAX_TOOL_CALLS` tool calls in one conversation | hand off to a human |

Charges the customer confirmed (bookings, bag fees) are not money-limited; the confirmation gate (P-02) covers them.

## Plans (PLAN-0x) — `guardrails/plan_check.py`, T-305

A specialist may submit a multi-step change with `submit_plan` before its first write. Each step
is checked like a real write (identity, payments, policy, LIM-01/02, fraud) against the state the
earlier steps leave; the confirmation gate runs later, on each real write.

| ID | Rule | Outcome |
|---|---|---|
| PLAN-01 | Malformed plan: fewer than 2 writes, a read or transfer as a step, missing args, the same step twice | BLOCK (plan not stored) |
| PLAN-02 | A plan is approved and this write is not its next step | BLOCK (plan kept) |
| LIM-02 | The plan's payouts add up above the conversation limit | BLOCK at the step that crosses it |
| LIM-03 | The plan's total payout plus today's ledger above the daily limit | BLOCK |

## Edge cases to test (T-204)

- 24-hour window boundary: `created_at` exactly 24 h before the policy clock.
- Mixed reservation where one segment is flown and the other is not (P-22, P-31).
- Basic economy: flight change blocked (P-20) **but** cabin upgrade allowed (P-22).
- Customer claims gold tier / insurance; DB says otherwise (P-01, P-41).
- Insurance + reason "change of plan" → not covered (P-32).
- Delay compensation requested before the change/cancel happened (P-43 ordering; a plan in the wrong order is blocked, T-305).
- Baggage update that lowers `total_baggages` (P-23).
- Booking with 2 credit cards or 4 gift cards (P-13).

## Open questions

- P-32: is "other reasons" ever covered by insurance? Policy names only health/weather. **Decided 2026-12-09:** the reason is free text matched by keywords, and τ² train task 39 expects an insured change-of-plan cancellation to go through → insured without a health/weather reason is `NEEDS_APPROVAL` (reviewer decides), not BLOCK. Uninsured stays BLOCK.
- P-43: how many passengers counts when only some passengers are affected? Assume all passengers on the reservation.
