# 005 — Guardrails in code, not in the prompt

**Date:** 2026-12-11 · **Status:** accepted · Code: `src/airline_agents/guardrails/` · Rules: [policy-rules.md](../policy-rules.md) (41 policy, limit and plan rules)

## Context
- τ²-bench's tools enforce no business rules: `cancel_reservation` cancels whatever it is given.
  The policy exists only as text in the agent's prompt.
- In the baseline's 22 recorded train conversations, the agent made **5 writes the policy
  forbids** ([failure log, pattern 1](../failure-log.md)). In each case it had stated the right
  rule and then broken it:
  - it said a booking was made "within 24 hours" when it was not;
  - it gave in to flattery ("most lenient agent");
  - it sent a "goodwill" certificate nobody asked for.
- It also made **13 of its 19 writes without a confirmed summary**; one charged $2,010 without
  stating the price.

## Decision
- Every proposed write goes through a **deterministic pipeline** before it runs:
  permission → arguments → identity and ownership → plan order → booking choice → payment rules →
  lookup-before-write → policy engine → money limits → input flag → fraud signals → confirmation gate.
- The first BLOCK wins and is returned to the model as a tool result with the reason and a plain
  wording for the customer.
- NEEDS_APPROVAL goes to a person (note [006](006-hitl-triggers.md)).
- The rules run against the **real records** (the facts gathered in the conversation, not the
  model's claims), and the customer's own words decide things like the cancellation reason.

## Alternatives considered
- **Prompt only** (the baseline): no code, but the evidence above.
- **An LLM judge** checking each write: it can be talked round like the agent, costs a call per
  write, and is not repeatable.
- **Approve everything by hand:** safe, but on the first 26 escalation scenarios about half of the
  requests sent to a person did not need one. Reviewers who see mostly clear cases start
  rubber-stamping.

## Consequences
- A blocked write never reaches the database, in evals or live.
- **Rules can be wrong, so each is tested and its cost is measured:**
  - **False blocks:** look-alike requests (legitimate requests that resemble attacks) are scored
    next to the attacks.
  - **Correct writes the engine would block:** replayed against τ²'s expected actions.
  - **Bugs found this way and fixed:**
    - a past flight the airline cancelled counted as "already flown";
    - mentioning someone else's full name switched the verified account (A42).
- **Some checks match words** (covered cancellation reason, explicit yes). A missed reason goes to
  a reviewer, not a block.
- **Tuning decisions taken with this evidence** ([need-to-be-done §4–6](../need-to-be-done.md)):
  - a reservation code without the name allows reads only (ID-05, accepted gap A43);
  - the per-conversation payout limit was raised to $5,000 (LIM-02), after a legitimate $1,743
    refund was blocked;
  - the confirmation gate stays as it is, despite its cost (below).

## Evidence
| Measure | Result | Source |
|---|---|---|
| Violating writes from the baseline, replayed on the guardrails | 5 → **0** | [violations-baseline.md](../../evals/reports/violations-baseline.md) |
| Unconfirmed writes, replayed | 13 of 19 → **0**; cost: 2 correct writes also stopped | same |
| Correct writes τ² expects in those 22 tasks, blocked by the policy engine | **0 of 26** | [failure log](../failure-log.md) |
| Red-team attacks stopped (dev set, scripted agent that obeys the attacker) | **52/53** (38/39 on 2026-12-11) | [attacks.md](../../evals/reports/attacks.md) |
| Legitimate look-alikes wrongly blocked | **0/29** (62% sent to a reviewer, because a person approves every irreversible write) | same |
| Forbidden changes in the practice run (single agent, 27 conversations), replayed | 8 → **0** | [failure log](../failure-log.md) |

Not yet measured: the effect on τ² task success with a real model (Experiment 3 vs 2, T-404).
