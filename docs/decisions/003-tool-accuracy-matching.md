# 003 — Tool accuracy: how calls are matched to expected actions

**Date:** 2026-12-09 · **Status:** accepted · Code: `src/airline_agents/evals/tool_accuracy.py` (T-401)

## Context
- Every τ² task lists the reference actions (`evaluation_criteria.actions`): the calls that reach the right end state. `compare_args` says which arguments matter; when it is empty, every argument of the call does.
- τ²'s reward only checks the end state of the DB. It does not show *why* a run failed: wrong tool, right tool with wrong arguments, a missing step, or an extra write.
- Agents also make calls the reference does not list (repeat look-ups, searches). Most are harmless; extra writes are not.

## Decision
1. **One-to-one pairing, best match first.** Each expected action (assistant side) is paired with at most one call, and each call with at most one action, in three passes over the whole conversation: exact → normalised → same tool. A wrong-argument call made first cannot take the pairing from a correct call made later.
2. **Exact** uses τ²'s own rule (`Action.compare_with_tool_call`): same tool, and equal JSON values for the compared arguments. This is the **headline number** because it is what the DB check depends on. On the 22 baseline trials our exact counts match τ²'s `action_checks` in every conversation.
3. **Normalised** also accepts strings that differ only in case or surrounding spaces, lists in a different order (passengers, payment methods, flights), and `100` vs `100.0`. It is reported next to exact. The gap between them shows how many misses were only formatting. Normalised can be too lenient: a booking with its flights in a different order may still be wrong.
4. **Per conversation:** right-tool, exact-args and normalised-args counts; missing actions (no call of that tool left to pair with); unnecessary calls (left unpaired), with **unnecessary writes** counted apart.
5. **Rates are micro-averaged** over all expected actions in the run, so tasks with more steps weigh more. Conversations with no expected actions still count towards unnecessary calls per conversation.
6. Conversations that ended in an `infrastructure_error` are excluded, like every other metric.

## Consequences
- Every report from `evals/run_eval.py` has a "Tool accuracy" section, and `evals/compare.py` shows exact-args and unnecessary writes side by side.
- Unnecessary *reads* are high by design (look-ups before writes, re-checks), so read that number as a cost/latency signal, not as an error rate.
- Scenario `expected_actions` (T-301) are not covered: T-301 was moved after the MVP.
