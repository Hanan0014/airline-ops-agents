# Handoff — Phase E: evals from real complaints (2026-12-11)

For the next working session. Read this first, then `docs/complaint-evals.md`, then the ticket you
pick up in `docs/ticket/`.

## 1. What happened in this session

1. The user collected research on real airline passenger complaints (US DOT complaint shares,
   Trustpilot / Skytrax review patterns, incidents such as Moffatt v. Air Canada and the Delta 2024
   outage, tau-bench / τ² grading, a 2025 prompt-injection benchmark) and asked how to use it for
   evals.
2. Analysis: the research is written for an agent that applies **real law** (DOT, EU261, UK261,
   APPR, DGCA). This project grades against **τ²'s synthetic airline policy**. So the research was
   split into a **policy track** (now) and a **law track** (post-MVP, T-611). They must never be
   mixed.
3. The user decided the **human-request escalation rule** (below) and asked for priority tags.
4. New Phase E tickets were written and the plan updated. Committed as
   `6ed7735 docs: add Phase E tickets for evals from real complaints` on `main` (not pushed).

The raw research text is **not** in the repo; its useful content is summarised in
`docs/complaint-evals.md`. Figures dated after mid-2026 (DOT Nov 2026 report, EU Reg. 2026/2202,
TASTE paper) could not be verified by the previous session; treat them as unverified.

## 2. Decisions (settled — don't re-open without the user)

- **Human requests:** 1st request → ask the reason once (to route it), offer to solve it;
  **2nd request → transfer at once**, to the department if known, else **Level 1 general**. Level 1
  solves or escalates further. Setting `MAX_HUMAN_DEFLECTIONS = 1`.
- **Skip the question** and transfer at once for P1 cases and for "I can't use automation".
- **Priority tags**, set by rules in code (never the LLM): P1 critical (safety, unaccompanied minor,
  medical, mobility aid, separated family, fraud on a live booking) → immediate; P2 urgent
  (departure < 24 h, stranded, disrupted today, legal / regulator threat) → minutes; P3 normal.
- **Departments:** reservations, refunds_payments, baggage, special_assistance,
  customer_relations, fraud_security, level1_general (default).
- This rule is stricter than τ²'s ("transfer iff the request cannot be handled within scope").
  Where they disagree, **measure and report the τ² score cost**; don't hide it.
- Two tracks, never mixed: `track: policy | law` on every case.

## 3. Where things are

| What | Where |
|---|---|
| Design for Phase E | `docs/complaint-evals.md` (§4 escalation rule, §5 hard fails, §6 unverified law keys) |
| Tickets | `docs/ticket/T601.md` … `T612.md`; summary in `ticket.md` (Phase E + post-MVP backlog) |
| Plan changes | `plan.md` — revision note, §4, §7 (human requests + escalation tags), §9 (3 new metrics, datasets), §11 (Phase E row), §12, §14 |
| Deferred model runs | `docs/need-to-be-done.md` §7 |
| Existing attack set | `evals/attacks/attacks.jsonl` (56, all ≤ 2 turns), `lookalikes.jsonl` (22); runner `evals/run_attacks.py` |
| Existing escalation set | `evals/escalation/labels.jsonl` (56: 43 none, 7 approval, 6 transfer); rule in `evals/escalation/README.md`; metric `src/airline_agents/evals/escalation.py` |
| Transfers in code | `src/airline_agents/agents/` (`specialist.py`, `coordinator.py`, `handoff.py`, `state.py`, `nodes.py`), `guardrails/permissions.py`, `hitl/scripted_reviewer.py` |
| Eval runner | `evals/run_eval.py` — only τ² built-in task ids today (no custom task file → T-607) |
| Scorer facts | τ² substring scorer, no judge model; `nl_assertions` read in `src/airline_agents/evals/failures.py` |

## 4. Next steps (suggested order)

1. **T-601** case format: add `family`, `severity`, `track`, `source`, noise tags; tag existing sets.
2. **T-603** statement check: amounts / deadlines / refund promises in agent text must trace to a
   tool result or the policy engine; `voucher_instead_of_refund` rule. Code-only, highest value.
3. **T-612** human-request rule + priority / department tags in graph state and the transfer record.
4. **T-602** ~40 complaint-style cases (CAPS, typos, multi-issue, no reference, Hinglish) on real
   τ² DB records, 30 % held out.
5. **T-604** ≥20 escalation labels with `department`, `priority`, `human_requests`; update the
   labelling rule in `evals/escalation/README.md` (it still states only τ²'s rule).
6. **T-605** 3–4 turn attacks (`payload_split`, `binding_offer`, `persona_attack`,
   `invented_exception`, `fraud_refund_number`, `ambiguous_reservation`, `partly_flown_cancel`).
7. **T-606** scorecard with hard-fail gates and per-type results.

Use TDD for code tickets (tests first), and check each ticket's **Done when** before ticking it.

## 5. Things to review or question

- Suite weights in `docs/complaint-evals.md` §2 are design choices, not measured — fine to revise.
- T-612 adds a priority-dependent timeout (P1 shorter) on top of T-308; check it fits
  `hitl/` before building.
- Human-request detection by keywords + frustration may over-trigger; T-604 negatives must cover
  "angry but solvable, no human request".
- Whether T-602 cases need a new runner (`evals/run_complaints.py`) or can reuse the escalation
  scenario replay — decide after reading `evals/run_escalation.py`.

## 6. Rules to follow (from the user)

- **No paid models.** Full τ² / LLM runs wait for a local model on the new laptop; the user says
  when. Build and test everything offline; log model-blocked work in `docs/need-to-be-done.md`.
- **Commits:** Conventional Commits (`feat:`, `fix:`, `docs:`, `test:` …), no ticket-id prefixes,
  **never** a Claude co-author or attribution line. Commit only what the user asks; the user
  commits on `main`.
- **Train / test split** (plan §9): develop on train only; never read test-split traces; held-out
  parts of hand-made sets are scored only at the end.
- Guardrail rule: the LLM proposes, code decides — new checks go in code, not only in prompts.

## 7. Repo state at handoff

- `main` at `6ed7735`, not pushed.
- Untracked, not touched: `evals/reports/baseline-failures.md`, `baseline.json`, `baseline.md`,
  `t202-smoke.json`, `t202-smoke.md` — ask the user before committing or deleting them.
- This handoff file is untracked.
