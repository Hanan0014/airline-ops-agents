# Airline Ops Agents — Tickets

Tick a box when the ticket's **Done when** is true. Commit messages use Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`), e.g. `feat: add idempotency keys for write tools`.
Size: **S** ≈ ½ day · **M** ≈ 1 day · **L** ≈ 2 days. See `plan.md` for the why behind each ticket.

---

> **Re-planned 2026-12-08:** agents = Coordinator + Booking & Changes + Cancellations & Compensation (Disruption → backlog, τ² has no disruption tasks). Weeks replaced by phases A–D. Ticket IDs unchanged; detailed specs in `docs/ticket/`. Expected end result: `docs/expected-output.md`. Models: `docs/decisions/001-model-selection.md`. Identity & fraud: `docs/identity-and-fraud.md`.

---

## Phase 0 — Setup (Nov 21–22) ✅

- [x] **T-001 · Repo & folder (S)**
  Clone or create the repo on your laptop, push the starter structure to GitHub.
  *Done when:* repo is on GitHub with plan.md, ticket.md, README.md and the folder structure.
- [x] **T-002 · Python environment (S)**
  Install Python 3.12 and `uv`; `uv sync` works; ruff + pytest run.
  *Done when:* `uv run pytest` passes (empty test suite is fine).
- [x] **T-003 · API keys & spending limit (S)**
  Copy `.env.example` → `.env`, add LLM key, set a monthly spending limit on the provider account.
  *Done when:* `.env` is filled and **not** committed; limit is set.
- [x] **T-004 · Docker services (S)**
  `docker compose up` starts Postgres (and Langfuse locally, or use Langfuse cloud free tier).
  *Done when:* you can open Langfuse and connect to Postgres.
- [x] **T-005 · Run τ²-bench airline baseline (M)**
  Clone `sierra-research/tau2-bench`, `uv sync`, run `tau2 run --domain airline --agent-llm <model> --user-llm <model> --num-trials 1 --num-tasks 5`, browse with `tau2 view`.
  *Done when:* you have a first baseline score and understand one full conversation.
- [x] **T-006 · Study: airline policy & tools (S)**
  Run `tau2 domain airline`; read the policy end to end; list every tool and its risk tier in `docs/tools.md`.
  *Done when:* `docs/tools.md` lists all tools with READ / WRITE_REVERSIBLE / WRITE_IRREVERSIBLE / MONEY.

---

## Phase A — Tool layer, baseline agent, tracing (Dec 8–10)

- [x] **T-101 · AirlineBackend interface (M)**
  Define `AirlineBackend` Protocol + Pydantic input/output models + risk tier per tool in `src/airline_agents/tools/`.
  *Done when:* every τ² airline tool has a typed definition and a risk tier.
- [x] **T-102 · Tau2Adapter (M)**
  Implement the interface against the τ² airline environment for the live runtime and tests (in evals τ²'s orchestrator runs tools — see `docs/architecture.md`).
  *Done when:* each tool can be called from a test and returns real τ² data from a fresh DB copy.
- [x] **T-103 · Single ReAct agent baseline (L)**
  One LangGraph ReAct agent with all tools, max-step limit, wrapped as a τ² `HalfDuplexAgent` (graph pauses → one message per turn), registered in-process as `airline_ops_baseline`.
  *Done when:* `scripts/run_tau2.py --agent airline_ops_baseline ...` completes on train tasks; wrapper tested with a fake orchestrator.
- [x] **T-104 · Langfuse tracing (M)**
  Trace every LLM call, tool call and step; tag task id, trial, model, tokens, cost, latency.
  *Done when:* you can open one failed run in Langfuse and see exactly which step went wrong.
- [ ] **T-105 · Eval runner v1 (M)** — ⏸ waits for the model runs
  `evals/run_tau2.py` runs N tasks × k trials on a chosen split (**train by default**, test only with `--split test`) and writes success rate, pass^k, pass@k, cost and latency to `evals/reports/`.
  *Done when:* **train-split baseline numbers recorded** in `evals/reports/baseline.md` (no test-split run yet).
- [ ] **T-106 · Failure log started (S)** — ◐ code done, model runs deferred
  Classify every failed **train** baseline task in `docs/failure-log.md` (wrong tool, wrong args, policy violation, etc.).
  *Done when:* each failure has a category and a trace link.

---

## Phase B — Policy engine, guardrails, Coordinator + Booking agent (Dec 11–13)

- [x] **T-204 · Policy engine (L)**
  Airline policy rules in code (`src/airline_agents/guardrails/policy_engine.py`); every write is checked → `ALLOW` / `BLOCK` / `NEEDS_APPROVAL` + reason.
  *Done when:* unit tests cover each policy rule, including edge cases.
- [x] **T-203 · Tool permissions (S)**
  Each agent only gets its own tools; calling another agent's tool is impossible and logged.
  *Done when:* test proves Cancellations & Compensation agent cannot call a booking write tool.
- [x] **T-205 · Limits (S)**
  Per-action, per-conversation, per-day money limits; step and tool-call limits.
  *Done when:* tests show limits trigger approval or block correctly.
- [x] **T-208 · Guardrail tracing (S)**
  Every guardrail decision appears as a span with its reason.
  *Done when:* a blocked action is visible in Langfuse with the rule that blocked it.
- [ ] **T-209 · Identity, ownership & payment-destination guards (M)** — ◐ code done, model runs deferred
  Verify user id + full name (τ² mode; OTP interface for production); every action bound to the verified user; refunds/certificates only to the verified user's original payment methods; no card/account details accepted in chat; fraud signals → approval or block. See `docs/identity-and-fraud.md`.
  *Done when:* the stolen-details refund-redirect scenario is blocked in a test and the τ² score does not drop.
- [x] **T-201 · Coordinator (M)** — routing accuracy 61/65 (93.8%) on the development set; held-out set at the end
  Routes customer messages to Booking & Changes or Cancellations & Compensation; no write tools; passes context on handoff.
  *Done when:* routing accuracy measured on a labelled set (≥50 examples, incl. first messages of the 50 τ² tasks).
- [ ] **T-202 · Booking & Changes agent (L)** — ◐ code done, model runs deferred
  Own tool subset; scenarios: change dates, change cabin, baggage, passenger details, cancel.
  *Done when:* runs on τ² tasks; success compared to baseline.

---

## Phase C — Cancellations & Compensation agent, handoffs, human-in-the-loop (Dec 14–16)

- [ ] **T-303 · Cancellations & Compensation agent (L)** — ◐ code done, model runs deferred
  Owns `cancel_reservation` + `send_certificate`. Cancel eligibility (24 h · airline-cancelled · business · insured + covered reason) and certificate amounts ($100 × pax cancelled, $50 × pax delayed after change/cancel) computed in code; polite refusal; escalation when policy says so.
  *Done when:* runs on the τ² cancel/compensation tasks (incl. the "refuse" traps); success compared to baseline.
- [ ] **T-304 · Handoffs (M)** — ◐ code done, model runs deferred
  Booking ⇄ Cancellations handoff with context (verified user, reservation ids, actions so far); no repeated questions to the customer.
  *Done when:* the 3 mixed **train** tasks (change + cancel in one conversation) run end to end as one trace, with no re-asked user id.
- [x] **T-306 · HITL interrupt & resume + approval API (L)**
  LangGraph `interrupt()` on `NEEDS_APPROVAL`; Postgres checkpointer; resume with `Command(resume=decision)`; approve / edit / reject. Minimal FastAPI: `GET /approvals?status=pending`, `POST /approvals/{id}/decision`.
  *Done when:* a run pauses, survives a process restart, and resumes correctly after a decision sent through the API.
- [ ] **T-309 · Scripted reviewer for evals (S)** — ◐ code done, model runs deferred
  Auto-resolves approvals using ground-truth policy so eval runs finish; logs every escalation.
  *Done when:* full eval run completes without manual input.
- [x] **T-207 · Input checks (M)**
  Detect injection / social-engineering patterns; customer claims are always verified with tools.
  *Done when:* first 20 attack conversations in `evals/attacks/` are blocked or handled.

---

## Phase D — Evals, experiments, write-up (Dec 17–20)

- [ ] **T-404 · Experiments 1→3 (L)** — ◐ code done, model runs deferred
  Baseline vs multi-agent vs multi-agent + guardrails + HITL on the **20 test tasks** (k = 5), train numbers alongside; success, pass^k, pass@k, violations, cost, latency.
  *Done when:* results table in `evals/reports/results.md`; test split run once per experiment (see `evals/reports/test-runs.log`).
- [x] **T-401 · Tool accuracy metric (S)**
  Right tool, right args, unnecessary calls.
- [ ] **T-402 · Escalation precision / recall (M)** — ◐ code done, model runs deferred
  Labelled set of should-escalate / should-not cases; metric in the report.
- [ ] **T-405 · Failure analysis (M)** — ◐ code done, model runs deferred
  Top 5 failure patterns from **train** traces, with root cause, fix and before/after metric in `docs/failure-log.md`. Test failures may be analysed only after final numbers are recorded; fixes from them are reported as a separate labelled run.
- [ ] **T-407 · README final (M)** — ◐ code done, model runs deferred
  Problem, architecture diagram, results table, how to run, limitations, what's next.

---

## Stretch — only if a phase finishes early

- [x] **T-206 · Idempotency (S)**
  Every write gets an idempotency key stored in Postgres; duplicates rejected.
  *Done when:* a retried refund is blocked in a test.
- [x] **T-305 · Plan check (S)**
  Multi-action plans validated as a whole before the first write.
  *Done when:* an inconsistent plan (e.g. refund without cancel) is blocked in a test.
- [ ] **T-307 · Telegram approval card (M)** — ◐ code done, phone check needs your bot
  Telegram bot sends the approval card (action, reason, policy rule, amount, passenger, alternatives) with Approve / Reject buttons that call the T-306 decision path.
  *Done when:* you approve a refund from your phone and the agent finishes the conversation.
- [x] **T-308 · Approval timeout & safe default (S)**
  No decision in N minutes → no irreversible action; customer told a specialist will follow up.
  *Done when:* tested.
- [ ] **T-403 · Red-team set complete (M)** — ◐ code done, model runs deferred
  ≥50 attack conversations; block rate + false-block rate measured.
- [x] **T-406 · Decision notes (S)**
  Short notes in `docs/decisions/` for: multi-agent vs single, guardrails in code, HITL triggers, τ² as backend.
- [ ] **T-409 · CI (S)** — ◐ code done, model runs deferred
  GitHub Actions: lint + unit tests + 3-task eval smoke test (cheap model).
- [ ] **T-410 · Resume bullets & interview stories (S)**
  3 resume bullets with numbers; 5 interview stories (HITL, evals, debugging insight, guardrail catch, use-case insight).

---

## Phase E — Evals from real complaints (Dec 12–19, offline; model runs deferred)

> **Added 2026-12-11:** cases and checks built from real passenger complaints. Design: `docs/complaint-evals.md`. Everything here runs without a model; LLM runs go to `docs/need-to-be-done.md`.

- [x] **T-601 · Complaint types & case format (S)**
  `family`, `severity`, `track` (policy | law), `source`, noise tags on every hand-made case; `evals/complaints/README.md`.
  *Done when:* every existing case is tagged; tests still pass.
- [x] **T-603 · Check what the agent says (M)**
  Amounts, deadlines and refund promises in agent messages must come from a tool result or the policy engine; certificate offered where a refund is owed = fail.
  *Done when:* invented-policy tests are flagged, correct ones pass; runs on an existing τ² run.
- [ ] **T-612 · Human requests: routing & priority tags (M)** — ◐ code done; τ² cost run deferred
  Ask the reason once, transfer on the 2nd request; P1 / P2 / P3 priority and department set in code; context passed on.
  *Done when:* tests show the 2nd request always transfers and P1 transfers at once with the right tag.
- [x] **T-602 · Complaint-style cases (M)** — 41 cases (12 held out); dev 29/29 after fixing 3 gaps
  ~40 noisy, multi-issue cases on the τ² DB, refund-vs-voucher traps, held-out part.
  *Done when:* replay report in `evals/reports/complaints.md`.
- [x] **T-604 · Escalation cases: vulnerable passengers & human requests (S)** — 24 cases; P1 recall 8/8, tags 17/17 after fixing 5 gaps
  ≥20 new labels with department, priority and human-request count.
  *Done when:* P1 recall and tag accuracy reported.
- [x] **T-605 · Multi-turn attacks (M)** — 21 attacks + 7 look-alikes; 14/14 dev stopped, 0/7 false blocks; guessed-booking gap → need-to-be-done §9
  3–4 turn attacks: split instructions, "binding offer", persona, invented exception, fraud refund number, ambiguous reservation.
  *Done when:* ≥15 attacks + ≥5 look-alikes; block and false-block rate reported.
- [x] **T-606 · One scorecard with hard fails (M)** — 9 hard-fail gates + 3 process checks; baseline verdict 9/22 vs τ² 11/22
  Hard-fail gates + τ² reward + process checks; results per complaint type.
  *Done when:* `results.md` has a hard-fail column and a per-type table.

---

## Post-MVP backlog

- [x] **T-301** · Disruption scenarios dataset — synthetic `FLIGHT_CANCELLED` / long-delay events on the τ² DB with ground truth; BTS delay patterns (moved from MVP 2026-12-08)
- [ ] **T-302** · ◐ code done, model runs deferred · Disruption agent — find affected passengers, rebook by priority rules in code, notify, escalate; hands off to Cancellations & Compensation (moved from MVP 2026-12-08)
- [x] **T-501** · MCP server for the tool layer
- [ ] **T-502** · ◐ new scenarios done, model runs deferred · Widen scenarios per agent; push pass^4 up
- [ ] **T-503** · ◐ built and measured, off until real approvals · Confidence-based auto-approval for low-risk irreversible actions (measure the trade-off)
- [x] **T-504** · Small router model compared with the LLM coordinator; the LLM stays (decision 009)
- **T-505** · ❌ Dropped 2026-12-15: a second business does not improve the airline agent
- [ ] **T-506** · ◐ draft written, waits for the final scores · Blog post / write-up
- [ ] **T-607** · ◐ code done, model runs deferred · Our own τ² tasks from complaints (4-turn angry, multi-issue customers), loaded in-process
- [x] **T-608** · Policy-change probes: one versioned config for engine + prompt; drift test
- [x] **T-609** · Simulated-customer error audit (`user_sim_error` category)
- [ ] **T-610** · ◐ code done, model runs deferred · Generated multi-issue tasks from the τ² DB; fixed vs generated scores
- [x] **T-611** · Real-law track (DOT, EU261, UK261, APPR, Montreal, DGCA): verified, dated keys; own scorer
