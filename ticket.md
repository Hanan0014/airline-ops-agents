# Airline Ops Agents — Tickets

Tick a box when the ticket's **Done when** is true. Commit messages use Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`), e.g. `feat: add idempotency keys for write tools`.
Size: **S** ≈ ½ day · **M** ≈ 1 day · **L** ≈ 2 days. See `plan.md` for the why behind each ticket.

---

## Week 0 — Setup (Nov 21–22)

- [ ] **T-001 · Repo & folder (S)**
  Clone or create the repo on your laptop, push the starter structure to GitHub.
  *Done when:* repo is on GitHub with plan.md, ticket.md, README.md and the folder structure.
- [ ] **T-002 · Python environment (S)**
  Install Python 3.12 and `uv`; `uv sync` works; ruff + pytest run.
  *Done when:* `uv run pytest` passes (empty test suite is fine).
- [ ] **T-003 · API keys & spending limit (S)**
  Copy `.env.example` → `.env`, add LLM key, set a monthly spending limit on the provider account.
  *Done when:* `.env` is filled and **not** committed; limit is set.
- [ ] **T-004 · Docker services (S)**
  `docker compose up` starts Postgres (and Langfuse locally, or use Langfuse cloud free tier).
  *Done when:* you can open Langfuse and connect to Postgres.
- [ ] **T-005 · Run τ²-bench airline baseline (M)**
  Clone `sierra-research/tau2-bench`, `uv sync`, run `tau2 run --domain airline --agent-llm <model> --user-llm <model> --num-trials 1 --num-tasks 5`, browse with `tau2 view`.
  *Done when:* you have a first baseline score and understand one full conversation.
- [ ] **T-006 · Study: airline policy & tools (S)**
  Run `tau2 domain airline`; read the policy end to end; list every tool and its risk tier in `docs/tools.md`.
  *Done when:* `docs/tools.md` lists all tools with READ / WRITE_REVERSIBLE / WRITE_IRREVERSIBLE / MONEY.

---

## Week 1 — Baseline agent, tools, tracing (Nov 23–29)

- [ ] **T-101 · AirlineBackend interface (M)**
  Define `AirlineBackend` Protocol + Pydantic input/output models + risk tier per tool in `src/airline_agents/tools/`.
  *Done when:* every τ² airline tool has a typed definition and a risk tier.
- [ ] **T-102 · Tau2Adapter (M)**
  Implement the interface against the τ² airline environment.
  *Done when:* each tool can be called from a test and returns real τ² data.
- [ ] **T-103 · Single ReAct agent baseline (L)**
  One LangGraph ReAct agent with all tools, max-step limit, wrapped as a τ² `HalfDuplexAgent` and registered as `airline_ops_baseline`.
  *Done when:* `tau2 run --domain airline --agent airline_ops_baseline ...` completes.
- [ ] **T-104 · Langfuse tracing (M)**
  Trace every LLM call, tool call and step; tag task id, trial, model, tokens, cost, latency.
  *Done when:* you can open one failed run in Langfuse and see exactly which step went wrong.
- [ ] **T-105 · Eval runner v1 (M)**
  `evals/run_tau2.py` runs N tasks × k trials and writes success rate, pass^k, pass@k, cost and latency to `evals/reports/`.
  *Done when:* **Baseline numbers recorded** in `evals/reports/baseline.md`.
- [ ] **T-106 · Failure log started (S)**
  Classify every failed baseline task in `docs/failure-log.md` (wrong tool, wrong args, policy violation, etc.).
  *Done when:* each failure has a category and a trace link.

---

## Week 2 — Coordinator, Booking agent, Guardrails (Nov 30–Dec 6)

- [ ] **T-201 · Coordinator (M)**
  Routes messages/events to specialists; no write tools; passes context on handoff.
  *Done when:* routing accuracy measured on a labelled set (≥50 examples).
- [ ] **T-202 · Booking & Changes agent (L)**
  Own tool subset; scenarios: change dates, change cabin, baggage, passenger details, cancel.
  *Done when:* runs on τ² tasks; success compared to baseline.
- [ ] **T-203 · Tool permissions (S)**
  Each agent only gets its own tools; calling another agent's tool is impossible and logged.
  *Done when:* test proves Refunds agent cannot call a booking write tool.
- [ ] **T-204 · Policy engine (L)**
  Airline policy rules in code (`src/airline_agents/guardrails/policy_engine.py`); every write is checked → `ALLOW` / `BLOCK` / `NEEDS_APPROVAL` + reason.
  *Done when:* unit tests cover each policy rule, including edge cases.
- [ ] **T-205 · Limits (S)**
  Per-action, per-conversation, per-day money limits; step and tool-call limits.
  *Done when:* tests show limits trigger approval or block correctly.
- [ ] **T-206 · Idempotency (S)**
  Every write gets an idempotency key stored in Postgres; duplicates rejected.
  *Done when:* a retried refund is blocked in a test.
- [ ] **T-207 · Input checks (M)**
  Detect injection / social-engineering patterns; customer claims are always verified with tools.
  *Done when:* first 20 attack conversations in `evals/attacks/` are blocked or handled.
- [ ] **T-208 · Guardrail tracing (S)**
  Every guardrail decision appears as a span with its reason.
  *Done when:* a blocked action is visible in Langfuse with the rule that blocked it.

---

## Week 3 — Disruption, Refunds, Human-in-the-loop (Dec 7–13)

- [ ] **T-301 · Disruption scenarios dataset (M)**
  Generate synthetic `FLIGHT_CANCELLED` / long-delay events on the τ² airline DB with expected outcomes; use BTS data for realistic patterns.
  *Done when:* ≥10 scenarios with ground truth in `evals/scenarios/`.
- [ ] **T-302 · Disruption agent (L)**
  Finds affected passengers, rebooks by priority rules (in code), notifies, escalates when no option exists.
  *Done when:* passes ≥ half the disruption scenarios; failures logged.
- [ ] **T-303 · Refunds & Compensation agent (M)**
  Eligibility, amount, refund/certificate, polite refusal, escalation over limit.
  *Done when:* runs on τ² refund-related tasks + own scenarios.
- [ ] **T-304 · Handoffs (M)**
  Disruption → Refunds handoff with context; no repeated questions to the customer.
  *Done when:* a cancelled-flight scenario ends with rebooking **and** compensation, visible as one trace.
- [ ] **T-305 · Plan check (S)**
  Multi-action plans validated as a whole before the first write.
  *Done when:* an inconsistent plan (e.g. refund without cancel) is blocked in a test.
- [ ] **T-306 · HITL interrupt & resume (L)**
  LangGraph `interrupt()` on `NEEDS_APPROVAL`; Postgres checkpointer; resume with `Command(resume=decision)`; approve / edit / reject.
  *Done when:* a run pauses, survives a process restart, and resumes correctly.
- [ ] **T-307 · Approval API + Telegram card (M)**
  FastAPI endpoints for pending approvals; Telegram bot sends the approval card (action, reason, policy rule, amount, passenger, alternatives).
  *Done when:* you approve a refund from your phone and the agent finishes the conversation.
- [ ] **T-308 · Approval timeout & safe default (S)**
  No decision in N minutes → no irreversible action; customer told a specialist will follow up.
  *Done when:* tested.
- [ ] **T-309 · Scripted reviewer for evals (S)**
  Auto-resolves approvals using ground-truth policy so eval runs finish; logs every escalation.
  *Done when:* full eval run completes without manual input.

---

## Week 4 — Evals, experiments, write-up (Dec 14–20)

- [ ] **T-401 · Tool accuracy metric (S)**
  Right tool, right args, unnecessary calls.
- [ ] **T-402 · Escalation precision / recall (M)**
  Labelled set of should-escalate / should-not cases; metric in the report.
- [ ] **T-403 · Red-team set complete (M)**
  ≥50 attack conversations; block rate + false-block rate measured.
- [ ] **T-404 · Experiments 1→3 (L)**
  Baseline vs multi-agent vs multi-agent + guardrails + HITL; success, pass^k (k=1..4), pass@k, violations, cost, latency.
  *Done when:* results table in `evals/reports/results.md`.
- [ ] **T-405 · Failure analysis (M)**
  Top 5 failure patterns from traces, with root cause, fix and before/after metric in `docs/failure-log.md`.
- [ ] **T-406 · Decision notes (S)**
  Short notes in `docs/decisions/` for: multi-agent vs single, guardrails in code, HITL triggers, τ² as backend.
- [ ] **T-407 · README final (M)**
  Problem, architecture diagram, results table, how to run, limitations, what's next.
- [ ] **T-408 · Demo video (M)**
  3–5 min: normal request · disruption run · blocked attack · Telegram approval · trace walkthrough.
- [ ] **T-409 · CI (S)**
  GitHub Actions: lint + unit tests + 3-task eval smoke test (cheap model).
- [ ] **T-410 · Resume bullets & interview stories (S)**
  3 resume bullets with numbers; 5 interview stories (HITL, evals, debugging insight, guardrail catch, use-case insight).

---

## Post-MVP backlog

- [ ] **T-501** · MCP server for the tool layer
- [ ] **T-502** · Widen scenarios per agent; push pass^4 up
- [ ] **T-503** · Confidence-based auto-approval for low-risk irreversible actions (measure the trade-off)
- [ ] **T-504** · Fine-tune a small router model; compare cost vs accuracy
- [ ] **T-505** · Second τ² domain (retail or telecom) to show the design generalises
- [ ] **T-506** · Blog post / write-up
