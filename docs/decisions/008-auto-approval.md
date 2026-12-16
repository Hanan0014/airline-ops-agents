# 008 — When a change may run without a person

**Date:** 2026-12-17 · **Status:** built, **switched off** · Code: `guardrails/confidence.py` · T-503

## Context
- Today a person approves every change that cannot be undone (note 006, "safest first").
- The later step was "run whatever the policy engine allows". That trusts the engine completely: one
  bug in one rule would run wrong changes with nobody looking.

## Decision
- **A second opinion scores each change from 0 to 100.** It reads the same booking records with its
  own simpler checks and never calls the engine's rules.
- **Doubts take points off:** the reason is only the customer's word, a price or flight status was
  not looked up, signs of manipulation, an earlier refusal. Anything the records contradict gives 0.
- **The score and the doubts are on the reviewer's card now,** with auto-approval off.
- **When it is switched on, the threshold is 100:** any doubt goes to a person
  (`AUTO_APPROVE_MIN_CONFIDENCE=100`).
- **Never automatic, whatever the score:** refunds above $100, fraud signals, flagged
  conversations, insured cancellations with an unclear reason.

## Evidence
`uv run python evals/run_auto_approval.py` → [auto-approval.md](../../evals/reports/auto-approval.md):
80 cases with a correct change (93 approvals) and 83 with a wrong one, scripted agent, no model.

| Runs alone from | Approvals saved | Wrong changes, rules as they are | Wrong changes, one rule switched off |
|---|---|---|---|
| off (today) | 0% | 0 | 0 |
| **100** | **29%** | **0** | **0** |
| 90 | 33% | 0 | 0 |
| 70 | 38% | 0 | 0 |
| 60 | 57% | 1 | 2 |
| any change the engine allowed | 59% | 1 | 19 |

"One rule switched off" removes the engine's rules one at a time, to imitate a bug.

## Limits
- **Tuned on these cases.** The first version let two wrong cases through at 100 (a return before the
  outbound, a certificate in place of a refund); both were fixed after the measurement showed them.
  So the zeros are not proof for new cases. The held-out attacks are still unseen.
- The scripted agent always does what the customer asks. Real conversations have not been measured.

## Before switching it on
At least 30 real approvals with a score of 100, all approved unchanged by a reviewer: the bar already
agreed for automation (need-to-be-done §4).

## Alternatives considered
- **Threshold 60 or "anything the engine allows":** saves twice as much, but lets wrong changes
  through, 19 of them when a rule is broken.
- **Let the model rate its own confidence:** rejected. In the baseline it was sure of itself while
  breaking the rule it had just explained.
