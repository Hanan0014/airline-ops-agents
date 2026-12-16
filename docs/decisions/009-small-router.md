# 009 — Keep the LLM as the coordinator

**Date:** 2026-12-17 · **Status:** decided, **no switch** · Code: `evals/routing/small_router.py` · T-504

## Context
- The coordinator spends one LLM call at the start of a conversation to pick a specialist.
- A small model trained for that one job could be faster and free to run.

## Decision
- **Keep the LLM coordinator.** The small model stays in `evals/` and is not connected to the agent.

## Evidence
`uv run python evals/run_router_comparison.py` →
[router-comparison.md](../../evals/reports/router-comparison.md): 65 development messages.

| Router | Right | Sent to the wrong agent | Asked the customer | Time per route | Cost per 1,000 routes |
|---|---|---:|---:|---:|---:|
| **LLM coordinator (today)** | 61/65 (93.8%) | **0** | 4 | 3.6 s | $0.25 |
| Small model alone | 60/65 (92.3%) | 5 | 0 | under 1 ms | $0 |
| Small model, also trained on our messages | 63/65 (96.9%) | 2 | 0 | under 1 ms | $0 |
| Small model when 90% sure, else LLM | 61/65 (93.8%) | 0 | 4 | 1.4 s | $0.10 |

Cost is at list price; on our free key both are $0.

## Why not switch
- **Its mistakes are worse.** The LLM's 4 misses are all a question back to the customer. The small
  model's 5 misses go to the wrong agent.
- **It cannot ask a question.** "Hi" gets a specialist too.
- **Being sure does not make it right.** "I don't want to cancel, just change the date" goes to
  cancellations at 91% sure, so the 90% limit would let it through.
- **It only gives a label.** The LLM also writes down the user id, booking ids and dates for the
  specialist.
- **The saving is small.** Routing is about 1 of 14 model calls in a conversation: $0.25 per 1,000
  conversations, and 3.6 seconds once in each.

## Limits
- 65 messages are few: one message is 1.5 points, so these accuracies are not really different.
- The Bitext score flatters the small model. Its training messages come from the same templates. Our own
  29 messages are the fairer test (24 right, against 29 for the LLM).
- The 60% and 80% rows in the report look good, but picking one of them would be tuning on the
  messages it is scored on.
- No real conversations were used for training: the recorded ones are the same practice tasks as our
  29 messages.
- Only a simple word-based classifier was trained. A fine-tuned language model was not tried; it needs
  a GPU or a paid service.

## When to look again
When there are a few hundred real first messages with the right agent noted, or when routing time
becomes a complaint. Then train on those, keep the LLM for unsure messages, and put it behind a switch.
