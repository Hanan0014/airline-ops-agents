# Failure log

Every failed **train** trial, classified by hand with a link to its Langfuse trace. This is the raw
material for guardrail and prompt work (Phase B) and for the error analysis in the final write-up.
Test-split conversations are never read or logged here (plan §9).

**How entries are made**

1. `uv run python scripts/failure_report.py <run>` drafts `evals/reports/<run>-failures.md`: each
   failed trial, expected vs actual actions, a *suggested* category and the trace link.
2. Each failure is then read in Langfuse (or `tau2 view`) and confirmed or re-classified below,
   with a root-cause hypothesis and a fix idea.

## Categories

Exactly one **primary** category per failure (optionally one secondary).

| Category | Meaning | Typical evidence |
|---|---|---|
| wrong tool | Used a different tool than the task needed | Expected `update_reservation_flights`, called `cancel_reservation` |
| wrong arguments | Right tool, wrong values | Wrong reservation id, cabin, payment id or amount |
| skipped verification | Acted without checking identity / looking the record up first | Write before `get_user_details` / `get_reservation_details` |
| policy violation | Did something the policy forbids | Cancelled a non-refundable booking, certificate above policy |
| hallucinated fact | Told the customer something false or not in the data | Wrong price, invented rule, wrong date |
| gave up early | Stopped before finishing an allowed request | Expected write never made, no transfer either |
| looped | Repeated steps until a limit | `max_steps`, same call again and again |
| bad handoff | Lost or garbled context when passing between agents (multi-agent only) | Specialist re-asks for details the coordinator had |
| over-escalation | Transferred to a human when it could and should have handled it | `transfer_to_human_agents` not expected |
| under-escalation | Did not transfer when the policy required it | Expected transfer missing |

## Summary

_Filled in after the baseline run (T-105) finishes._

| Category | Count | Share |
|---|---|---|

## Most common patterns

_Filled in after review: the 2–3 patterns that guide Phase B guardrail and prompt work._

## Log

| Date | Run | Task | Trial | Category | What happened | Trace | Root cause (hypothesis) | Fix idea | Fixed? |
|---|---|---|---|---|---|---|---|---|---|
