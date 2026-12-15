# Disruption scenarios (T-301)

One JSON file per event on the τ² airline DB, with the outcome a correct agent must reach.
Make them with `uv run python scripts/gen_disruption_scenarios.py` (seed 1 gives the committed
files, and a test checks that).

| Field | Meaning |
|---|---|
| `id`, `type` | `cancelled_flight` · `missed_connection` · `no_alternative`, four of each |
| `situation` | Why it is in the set: `contested` (who goes first decides who gets which flight), `mixed` (not everyone can be moved), `missed`, `no_way` (no flight exists), `sold_out` (the flights are full) |
| `event` | `type` (`FLIGHT_CANCELLED`, `FLIGHT_DELAYED`), `flight_number`, `date`, `delay_minutes` |
| `db_patch` | Changes to the DB: `flights[flight_number].dates[date] = set`. In `sold_out` it also empties the other flights |
| `special_needs` | Bookings with a special need. τ² has no such field, so it is made up here |
| `affected_reservations`, `passengers` | Every booking on the flight, and how many people |
| `priority_order` | The order to handle them in |
| `expected_actions` | One per booking, in that order |

| `action` | Meaning |
|---|---|
| `rebook` | `flights` is the whole new trip, `cabin` as before, `arrives` and `minutes_late` (negative = earlier) for the end of that direction |
| `escalate` | No way found: a person takes over |
| `notify` | The flight is late, but nothing is missed |

## Rules

Ours, because τ²'s policy has none for this. In code: `src/airline_agents/agents/disruption_rules.py`.

1. **Order:** next flight within 120 minutes → special needs → gold, then silver → first booked.
2. **New trip:** from where the customer is stuck to the end of that direction, at most two flights.
   Same cabin, the booking stays together, nobody leaves earlier than planned.
3. **Best:** earliest arrival, then fewer flights, then the later departure.
4. **Limits:** 60 minutes between new flights, at most 24 hours late, back 60 minutes before the way home.
5. **Seats** are used up in that order. Seats that moved customers give up are not handed out again.

## Assumptions

- **Delay lengths** (90 to 360 minutes) are our choice, not statistics: the BTS on-time files could
  not be downloaded (`docs/need-to-be-done.md` §11). They are long on purpose, because short delays
  break no connection here.
- **Rarity:** in 2024, 1.4 % of US flights were cancelled and 78.1 % arrived on time
  ([US DOT](https://www.bts.gov/newsroom/air-travel-consumer-report-december-2024-full-year-2024-numbers)).
  This set is all disruptions, so its scores say nothing about a normal day.
- τ² flights carry at most 12 booked passengers, so "10 to 30 passengers" means 10 to 12 here.
- Bookings whose own flights overlap (an error in the τ² data) are left out.
