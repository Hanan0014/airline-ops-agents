# 007 — τ²-bench airline as the backend and the benchmark

**Date:** 2026-12-11 · **Status:** accepted · Code: `tools/backend.py`, `tools/tau2_adapter.py`, `runtime/tau2_agent.py` · T-101, T-102, T-105

## Context
- The agents need an airline system to act on (users, reservations, flights, payments) and a way to
  judge whole conversations, not single replies.
- There is no real airline API to use, and building a mock airline plus its own test set would
  take the time meant for agents and guardrails, and could be tuned to flatter them.
- Budget is $0: every eval run costs free-tier or local model calls.

## Decision
- **Use τ²-bench's airline domain** as both the backend and the benchmark:
  - its database and 14 tools;
  - its written policy;
  - an LLM customer simulator;
  - 50 tasks with the expected actions and end state;
  - pass^k over repeated trials.
- **Code against our own `AirlineBackend` interface** with risk tiers per tool. `Tau2Adapter` is the
  first implementation; a real airline API would be a second one with the same guardrails above it.
- **Keep τ²'s split:** 30 train tasks for development, 20 test tasks touched only by the frozen
  final run. Test runs are refused unless asked for and logged in `evals/reports/test-runs.log`.
- **Score with `--communicate-scorer substring`:** deterministic and free; τ²'s default judge needs
  an OpenAI key.
- **Pin τ²** at commit `c06b07d` (a path dependency locally, cloned at that commit in CI).

## Alternatives considered
- **Own mock airline and scenarios:** full control, but no outside ground truth.
- **τ²-bench retail or telecom:** no money-moving compensation rules, which this project is about.
  A second domain was dropped (2026-12-15): it does not improve the airline agent.
- **Only hand-written scenarios:** used where τ² has no coverage (50 escalation scenarios, 53 + 24
  attacks, 29 look-alikes), but they are not the headline.

## Consequences
- **τ²'s orchestrator runs the tools, not our graph.** The graph pauses on every tool call and the
  wrapper turns each pause into one τ² message. This was the riskiest glue code; it is tested
  against τ²'s own orchestrator with a scripted model and customer (22 tests, no LLM,
  `tests/agents/test_tau2_agent.py`).
- **τ² registers agents in-process,** so `scripts/run_tau2.py` registers ours and calls τ²
  directly.
- **The policy engine has an outside check:** replaying τ²'s expected actions finds 0 of 26 writes
  blocked, and our tool-accuracy counts can be compared with τ²'s own action checks.
- **Limits that come with τ²:**
  - customers are simulated;
  - there is one policy;
  - there are no disruption tasks (mass cancellations), so the disruption agent (T-301, T-302) moved
    to the backlog;
  - the reward checks only the end state, so a violation that happens not to change the graded
    state can still score 1 (hence the separate violation count).

## Evidence
- Tool accuracy matches τ²'s `action_checks` in every one of the 22 baseline conversations (note
  [003](003-tool-accuracy-matching.md)).
- All 30 train customers verify through our identity checks, and no expected action is blocked by
  the identity or payment rules (T-209 replay).
- Test-split discipline: no test task has been run during development. Parts of 5 were seen
  by accident (task 2, and the opening messages of 8, 16, 18 and 19; see the plan). The log of test
  runs, `evals/reports/test-runs.log`, has never been created.
