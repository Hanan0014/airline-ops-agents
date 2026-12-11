# 006 — When a person must approve (HITL triggers)

**Date:** 2026-12-11 · **Status:** accepted; one option still open (refund limit) · Code: `guardrails/`, `hitl/` · T-306, T-308, T-309, T-402

## Context
- The plan (§7) started from "a person approves every irreversible write".
- On the 26 labelled escalation scenarios that sent 7 of the 13 cases needing no person to a
  reviewer (precision 53.3%). Every one was a cancellation, bag change or flight change the policy
  clearly allowed.
- Reviewers who mostly see clear cases stop reading them, so the approvals that matter get less
  attention.
- An approval nobody answers must not leave the customer waiting, or let the write through by
  default.

## Decision
- **A person is asked only when the code cannot decide with confidence:**

  | Trigger | Rule |
  |---|---|
  | One payout above $100 | LIM-01 |
  | Insured cancellation without a health or weather reason in the customer's words | P-32 |
  | One fraud signal (two or more → block) | FRAUD-01 |
  | Conversation flagged for manipulation | INPUT-01 |
  | Irreversible tool no rule covers | RISK-IRREVERSIBLE |

- **Option B** (decided 2026-12-09): an irreversible write whose policy rules all passed runs
  without a person.
- **Reviewer actions:** approve, edit or reject. An edit is re-checked by every hard rule. A reject
  goes back to the agent with the reason.
- **Unanswered or unknown verdicts are a no.** After `APPROVAL_TIMEOUT_MINUTES` (default 15) the
  approval times out:
  - nothing is written;
  - the customer is told a specialist will follow up;
  - the case is listed for follow-up;
  - a late decision is refused.

  An unknown decision is a reject.
- **In evals,** a scripted reviewer decides from τ²'s ground truth and logs every request, so
  approvals are measured, not assumed.

## Alternatives considered
- **A. Approve every irreversible write (plan §7):** safest on paper; about half of the approvals
  are noise.
- **C. Also raise the $100 auto-payout limit (`MAX_REFUND_AUTO`):** fewer money approvals, but
  larger refunds with no person. **Still open:** it removes the 6 unnecessary escalations left, all
  of them LIM-01.
- **Confidence-based auto-approval:** backlog (T-503); it needs measured trade-offs first.

## Consequences
- **A policy-engine bug now goes unreviewed for clear cases.** This is the price of option B, so
  the engine's own accuracy is tested: 0 of 26 expected τ² writes blocked; 5/5 violating writes
  blocked.
- **The timeout fix exposed a real bug** (`03b3534`): a timed-out verdict fell back on an
  "approved" flag set for anything but reject, so it would have executed the write. It now fails
  closed.
- Pending approvals survive a restart (LangGraph checkpoint and `approvals` table in Postgres).

## Evidence
| Measure | Result | Source |
|---|---|---|
| Escalation precision / recall, 26 scenarios, before → after option B | 53.3% → 57.1% / 61.5% (unchanged) | [escalation-scenarios.md](../../evals/reports/escalation-scenarios.md) |
| Attacks still stopped after option B | all, red-team dev set 38/39 (A43 is a read) | [attacks.md](../../evals/reports/attacks.md) |
| Timeout: no write, follow-up message, late approval → 409 | tested with a fake clock | `tests/hitl/test_timeout.py` |

**Not yet measured:**
- precision and recall on τ² conversations;
- approved rate, override rate and time to decision with a real model and reviewer (T-402 code is
  ready).
