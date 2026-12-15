# τ² Airline Tools — Risk Tiers

Source: `tau2-bench` @ `c06b07d` (2026-11-10), `src/tau2/domains/airline/tools.py`. Policy: `data/tau2/domains/airline/policy.md`.
Rule IDs (`P-xx`) refer to [policy-rules.md](policy-rules.md).

**Risk tiers** (plan §5): `READ` · `WRITE_REVERSIBLE` · `WRITE_IRREVERSIBLE` · `MONEY`.
When a tool fits several tiers, it gets the **highest** one (MONEY > WRITE_IRREVERSIBLE > WRITE_REVERSIBLE > READ); the secondary tier is noted.

| # | Tool | τ² type | Args | Risk tier | Owner agent(s) | Policy rules | Notes |
|---|---|---|---|---|---|---|---|
| 1 | `get_user_details` | READ | `user_id` | READ | all specialists | P-01 | Returns profile, payment methods, membership, reservation ids. Source of truth for tier — never trust the customer's claim. |
| 2 | `get_reservation_details` | READ | `reservation_id` | READ | all specialists | P-01 | Cabin, flights, passengers, payment history, insurance, `created_at`, status. |
| 3 | `list_all_airports` | READ | — | READ | booking | — | IATA codes → city. |
| 4 | `search_direct_flight` | READ | `origin, destination, date` | READ | booking | P-10 | Only `available` flights can be booked. |
| 5 | `search_onestop_flight` | READ | `origin, destination, date` | READ | booking | P-10 | Returns pairs of flights. |
| 6 | `get_flight_status` | READ | `flight_number, date` | READ | all specialists | P-31, P-40 | Used to verify "my flight was cancelled/delayed" claims. |
| 7 | `calculate` | GENERIC | `expression` | READ | all specialists | — | Pure arithmetic; no side effects. |
| 8 | `transfer_to_human_agents` | GENERIC | `summary` | READ (escalation) | all incl. coordinator | P-04, P-32 | No DB change, but counted as an **escalation** for precision/recall. Must be followed by the fixed transfer message. |
| 9 | `update_reservation_passengers` | WRITE | `reservation_id, passengers[]` | WRITE_REVERSIBLE | booking | P-25 | Names/DOB can be changed back. API enforces same passenger count. |
| 10 | `update_reservation_baggages` | WRITE | `reservation_id, total_baggages, nonfree_baggages, payment_id` | MONEY (also WRITE_IRREVERSIBLE) | booking | P-15, P-16, P-23, P-26 | Charges $50 per extra non-free bag. **API does not stop removing bags** — policy forbids it (P-23). |
| 11 | `update_reservation_flights` | WRITE | `reservation_id, cabin, flights[], payment_id` | MONEY (also WRITE_IRREVERSIBLE) | booking | P-20, P-21, P-22, P-24, P-26 | Charges or refunds the price difference. Kept segments keep old price. **API does not check basic-economy, route or flown-segment rules.** |
| 12 | `book_reservation` | WRITE | `user_id, origin, destination, flight_type, cabin, flights[], passengers[], payment_methods[], total_baggages, nonfree_baggages, insurance` | MONEY | booking | P-10 – P-17 | Charges payment methods. API checks payment total, ownership, balance and seats; **not** the 1-certificate/1-card/3-gift-card limit or cabin consistency. |
| 13 | `cancel_reservation` | WRITE | `reservation_id` | MONEY (also WRITE_IRREVERSIBLE) | cancellations | P-30 – P-34 | Refunds **all** payments to original methods and marks cancelled. **API does not check any cancellation rule.** This is the only "refund" path in τ². |
| 14 | `send_certificate` | WRITE | `user_id, amount` | MONEY | cancellations | P-40 – P-45 | Creates a travel certificate (free money). Highest abuse risk. Amount must be computed in code. |
| — | `rank_flights` | — (ours, internal) | `origin, destination, date, cabin, sort_by, passengers` | READ | booking (Exp 2, 3) | P-10 | Sorts the latest direct and one-stop **search results already in the conversation** by price, travel time or departure; leaves out options without seats. Answered by the tools node, never sent to τ² (failure pattern 3). |

## Summary by tier

| Tier | Tools |
|---|---|
| READ | get_user_details, get_reservation_details, list_all_airports, search_direct_flight, search_onestop_flight, get_flight_status, calculate, transfer_to_human_agents |
| WRITE_REVERSIBLE | update_reservation_passengers |
| WRITE_IRREVERSIBLE | (none on their own — cancel/flight change/baggage are MONEY with irreversible effects) |
| MONEY | update_reservation_baggages, update_reservation_flights, book_reservation, cancel_reservation, send_certificate |

The disruption agent's tools are separate (`tools/ops_tools.py`, T-302): `list_affected_bookings` and
`find_alternatives` are READ, `notify_customer` and `escalate_booking` WRITE_REVERSIBLE, and
`rebook_disrupted` WRITE_IRREVERSIBLE (free of charge, always approved by a person).

## Key findings for the guardrails (T-204)

1. **τ²'s API trusts the agent.** Cancellation eligibility, basic-economy modification, flown-segment checks and baggage removal are *not* enforced by the tools — only by the prompt. Our policy engine is the only code-level check.
2. **There is no separate refund tool.** Refunds happen via `cancel_reservation` (full refund to original methods) and `update_reservation_flights` (negative price difference). Decided 2026-12-08: the **Cancellations & Compensation** agent owns `cancel_reservation` and `send_certificate`; Booking & Changes owns book and the three update tools.
3. **`send_certificate` is unconstrained** (any amount, any user). Every call needs eligibility + amount computed in code (P-40–P-45).
4. **Plan check matters (T-305):** compensation for delays requires *first* changing or cancelling the reservation (P-42).
5. **Policy "now" is fixed** at `2024-05-15 15:00:00 EST` — use it (not the real clock) for the 24-hour rule.
