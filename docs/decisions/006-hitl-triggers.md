# 006 — When a person must approve (HITL triggers)

**Date:** 2026-12-11, revised 2026-12-12 and 2026-12-14 · **Status:** accepted · Code: `guardrails/`, `hitl/` · T-306, T-308, T-309, T-402

## Context
- The plan (§7) started from "a person approves every irreversible write".
- On the first 26 labelled escalation scenarios that sent 7 of the 13 cases needing no person to a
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
  | Every irreversible write, even one the policy allowed | RISK-IRREVERSIBLE |

- **Option A first, then B** (revised 2026-12-12; option B had been chosen on 2026-12-09): start
  with the safest setting, a person approves every irreversible write. When the model runs, the
  approvals show whether reviewers ever change the policy-allowed ones. The bar (decided
  2026-12-14): at least 30 approvals whose only reason is `RISK-IRREVERSIBLE`, all approved
  unchanged; then option B (such writes run without a person) is switched on with
  `AUTO_APPROVE_POLICY_ALLOWED=true`.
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
- **B now. Policy-allowed irreversible writes run alone:** fewer approvals (precision 57.1% vs
  53.3% on the first 26 scenarios), but a policy-engine bug would go unreviewed before any real run had tested the engine.
  Kept behind the setting for later.
- **C. Also raise the $100 auto-payout limit (`MAX_REFUND_AUTO`):** fewer money approvals, but
  larger refunds with no person. Kept at $100 (2026-12-14); revisited with the switch to B.
- **One timeout per priority** (shorter for P1 or P2): not built (2026-12-14). P1 cases are
  transferred before any approval exists; every priority keeps 15 minutes.
- **Confidence-based auto-approval:** built on 2026-12-17 and switched off, see note
  [008](008-auto-approval.md).

## Consequences
- **More approvals, many on clear cases** (half of the approval requests on the 50
  scenarios were not needed). Reviewers may
  rubber-stamp; the approval log shows it, and that same data decides when to move to option B.
- The engine's own accuracy is tested either way: 0 of 26 expected τ² writes blocked; 5/5
  violating writes blocked.
- **The timeout fix exposed a real bug** (`03b3534`): a timed-out verdict fell back on an
  "approved" flag set for anything but reject, so it would have executed the write. It now fails
  closed.
- Pending approvals survive a restart (LangGraph checkpoint and `approvals` table in Postgres).

- **Corrected 2026-12-17:** certificates were not marked irreversible, so one of $100 or less ran
  with no person, against this decision. They now need approval too (look-alikes sent to a reviewer:
  55% → 62%).

## Evidence
| Measure | Result | Source |
|---|---|---|
| Escalation precision / recall now, 50 scenarios, option A | 78.1% / 83.3% | [escalation-scenarios.md](../../evals/reports/escalation-scenarios.md) |
| When this was decided: 26 scenarios, option A / option B | 53.3% / 57.1%, recall 61.5% both | [escalation-scenarios.md](../../evals/reports/escalation-scenarios.md) |
| Attacks stopped, either option | red-team dev set 52/53 (A43 is a read) | [attacks.md](../../evals/reports/attacks.md) |
| Timeout: no write, follow-up message, late approval → 409 | tested with a fake clock | `tests/hitl/test_timeout.py` |

**Not yet measured:**
- precision and recall on τ² conversations;
- approved rate, override rate and time to decision with a real model and reviewer (T-402 code is
  ready).
