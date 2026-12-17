# 004 — Multi-agent (coordinator + two specialists) vs one agent

**Date:** 2026-12-11 · **Status:** accepted, effect not yet measured · Related: [002](002-architecture.md) (the design), T-201, T-202, T-304, T-404

## Context
- One ReAct agent with the full airline policy (1,313 words) and all 14 tools is the obvious baseline. τ²-bench's own reference agent works that way.
- In the baseline's 22 recorded train conversations, the single agent failed 11
  ([failure log](../failure-log.md)). Two of the top 5 failure patterns came from it applying a
  rule from one area to a nearby one:
  - "basic economy cannot be modified" was taken to forbid a cabin upgrade (task 7);
  - "the number of passengers is fixed" was taken to forbid replacing a passenger (task 17).
- The plan's question is whether splitting the work helps or only adds a new way to fail (routing
  and handoffs).

## Decision
- A **coordinator** routes once to a specialist and has no write tools.
- **Booking & Changes** and **Cancellations & Compensation** each see only their own tools and
  their own policy sections.
- The specialists hand off to each other with a context **built in code** from the conversation
  state (verified user, reservations, actions taken, open request), never a summary written by
  the model.
- The single agent stays as Experiment 1, so the comparison is on the same model, customer
  simulator and seed.

## Alternatives considered
- **One agent (kept as the baseline):** simplest, with one LLM call per step. Every rule and tool is
  in every prompt.
- **Supervisor re-routing every turn:** one more LLM call per turn on a free-tier quota, and it
  loses the thread in mixed requests.
- **Free swarm, or more specialists** (e.g. a separate compensation agent): more handoffs. τ²'s
  mixed tasks (7, 14, 23) already need two specialists.

## Consequences
- **Smaller prompts.** Booking sees 76% of the policy and 12 of 14 tools (4 of 6 writes);
  Cancellations sees 55% and 7 tools (2 writes). A specialist cannot make a write it does not
  hold: Booking cannot cancel, and the permission guardrail would block it even if the model
  tried.
- **New failure modes, which are measured:**
  - Routing accuracy: 65 dev and 36 held-out examples in `evals/routing/`.
  - Re-asked information after a handoff: `handoff.reasked_known_info`.
  - Ping-pong between specialists: capped at 2 handoffs per turn (`MAX_HANDOFFS_PER_TURN`).
  - Tests: scripted tests cover the three mixed train tasks and the cancel-and-rebook route with
    four payment methods (`tests/agents/test_handoffs.py`).
- **More LLM calls per conversation** (the routing step), so cost and latency are reported per
  experiment.

## Evidence
- **Not yet measured:** whether Experiment 2 beats Experiment 1 on task success. The train runs and
  the frozen test run wait for the local model (T-404,
  [need-to-be-done §1](../need-to-be-done.md)). If the specialists do not beat the single agent,
  the results table says so. The guardrails (note [005](005-guardrails-in-code.md)) do not depend
  on this split.
- **Practice runs started 2026-12-17** (30 train tasks, one conversation each): the single agent has 27
  done, the multi-agent version has not started.
- **Measured so far:**
  - routing: 61 of 65 first messages to the right specialist, the other 4 got a question back
    ([routing.md](../../evals/reports/routing.md));
  - the prompt and tool shares above;
  - 0 routing or handoff failures in the scripted tests;
  - failure patterns 4 and 5 are now addressed in the Booking prompt (`1087122`), which only one
    specialist reads.
