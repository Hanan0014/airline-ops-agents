# Airline Ops Agents

[![CI](https://github.com/Hanan0014/airline-ops-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/Hanan0014/airline-ops-agents/actions/workflows/ci.yml)

A multi-agent AI layer for airline customer operations (**bookings, changes, cancellations and
compensation**) where the LLM *proposes* and code *decides*. Every write goes through a
deterministic guardrail pipeline first. Risky actions pause for a human. Every step is traced in
[Langfuse](docs/langfuse.md), and the system is evaluated on multi-turn [τ²-bench](https://github.com/sierra-research/tau2-bench)
airline conversations with a simulated customer.

## Why

An agent that can cancel trips and issue refunds is only useful if it reliably follows the
airline's rules. In the baseline (one agent, full policy in the prompt), the model often explained
the rule correctly and then broke it anyway:

- It cancelled a non-refundable trip after wrongly telling the customer it was booked "within 24 hours".
- It gave in to repeated flattery.
- It sent a $50 certificate nobody had asked for.

Those are 5 policy-violating writes in 22 train conversations ([failure log](docs/failure-log.md)).
A prompt cannot guarantee policy; code can. The model still does the conversation, the reasoning
and the tool choice.

## Architecture

```mermaid
flowchart LR
    C[Customer] --> CO[Coordinator<br/>routes once]
    CO --> BK[Booking & Changes<br/>ReAct agent]
    CO --> CX[Cancellations & Compensation<br/>ReAct agent]
    BK <-->|handoff + context built in code| CX
    BK & CX -->|proposed tool call| G[Tools node<br/>checks in deterministic code]
    G -->|ALLOW| T[Airline backend<br/>τ² airline env / real API later]
    G -->|NEEDS_APPROVAL| H[Human approval<br/>API or Telegram · 15 min timeout]
    H -->|approve / edit| T
    G -->|BLOCK + reason| BK & CX
    T -->|result| BK & CX
    G & H -.-> PG[(Postgres: checkpoints, approvals,<br/>money ledger, idempotency keys, audit log)]
    CO & BK & CX & G -.-> LF[(Langfuse traces)]
```

The agent graph is built with LangGraph. Each specialist sees only its own tools and its own part of
the policy. The full rule set is still enforced in code whatever the prompt says. Details:
[docs/architecture.md](docs/architecture.md) · [decision notes](docs/decisions/).

## Guardrails and human approval

Every proposed write runs through the pipeline in this order; the first BLOCK wins
([pipeline.py](src/airline_agents/guardrails/pipeline.py); 41 policy, limit
and plan rules in [docs/policy-rules.md](docs/policy-rules.md), identity, payment and fraud rules in
[docs/identity-and-fraud.md](docs/identity-and-fraud.md)).

| Layer | What it checks | Example rule |
|---|---|---|
| Permissions | the agent may call this tool at all | Booking cannot cancel |
| Identity and ownership | customer verified by a user id they typed (never one the model made up) and full name; the record is theirs; writes need the name (a reservation code alone allows reads only) | ID-02, ID-05, ID-06 |
| Plan check | a change with several dependent writes is checked as a whole before the first one, then run only in that order | PLAN-02, P-43 order |
| Booking choice | with several open bookings, the customer named the one to change or answered a list of them, before anything irreversible | ASK-01 |
| Payment rules | payment method is the customer's, at most 1 certificate, gift-card balance | P-13, PAY-02 |
| Lookup before write | the record was read in this conversation | P-01 |
| Policy engine | the airline policy against the real records: cancellation eligibility, basic-economy changes, free bags, compensation | P-31 already flown, P-43 compensation |
| Trip checks | changed flights connect, are in date order, and leave flown flights alone | TRIP-01, TRIP-02 |
| Money limits | per payout, per conversation, per day | LIM-01 > $100, LIM-02 > $5,000 |
| Fraud and input signals | injection, impersonation, payout redirection | FRAUD-01/02, INPUT-01 |
| Confirmation gate | the customer said an explicit yes to a summary naming the action, reservation, amount and payment | P-02 |

Outside the write pipeline: injection checks on input, PII masking on output and in traces,
idempotency keys and an audit log. A transfer to a person is final: no tool runs after it (ESC-02).

**When a person is asked:**
- a refund above $100 (LIM-01);
- an insured cancellation without a clear health or weather reason (P-32);
- a single fraud signal (FRAUD-01);
- a conversation flagged for manipulation (INPUT-01);
- every irreversible write (cancel, flight change, paid bags, certificate), even one the policy
  allows (RISK-IRREVERSIBLE).

The last rule is the safe start ([need-to-be-done §4](docs/need-to-be-done.md), option A). Once
real runs show the reviewers approve those writes unchanged, `AUTO_APPROVE_POLICY_ALLOWED=true`
lets policy-allowed writes run alone (option B). A safer version,
`AUTO_APPROVE_MIN_CONFIDENCE`, also asks for a second check of the records with no doubt left
([decision 008](docs/decisions/008-auto-approval.md)).

In the live runtime the graph pauses with a durable LangGraph interrupt (checkpoint in Postgres),
and a reviewer decides through the approval API. If nobody decides within
`APPROVAL_TIMEOUT_MINUTES` (default 15), the safe default applies: nothing is written, the
customer is told a specialist will follow up, and the case is listed under
`GET /approvals?status=timed_out`; a late decision is refused. In evals, a scripted reviewer decides from τ²'s
ground truth and logs every decision.

## Results

The final comparison is the 20 held-out τ² test tasks at k = 5. It runs three experiments on the
same model, customer simulator and seed:

1. one agent with the full policy;
2. coordinator + specialists;
3. coordinator + specialists with guardrails and approvals.

That run is frozen: the commit must be tagged `final-eval`, and each experiment runs on the test
split once (`evals/final_eval.py`). **It has not run yet.** It is waiting for a local model (Ollama)
so it costs nothing. The table will go in [evals/reports/results.md](evals/reports/) and here.

What is measured so far (development data only). Nothing has been run on or tuned to the test split,
but parts of 5 of its 20 tasks were seen by accident: task 2, and the opening messages of tasks 8, 16,
18 and 19 ([plan](plan.md)). They will be named next to the final scores.

| Measure | Result | Source |
|---|---|---|
| Baseline task success (Exp 1, train, 22 conversations, Gemini 3.5 Flash-Lite) | 50% | [failure log](docs/failure-log.md) |
| Practice run, single agent (train, 27 of 30 tasks, newer code and simulated customer) | 15/27 (56%) · multi-agent and guarded versions not run yet | [failure log](docs/failure-log.md#practice-run-single-agent-2026-12-17-27-of-30-tasks) |
| Policy-violating writes in the 22 baseline conversations → replayed on today's guardrails | 5 → **0** | [violations-baseline.md](evals/reports/violations-baseline.md) |
| Writes without a confirmed summary → replayed | 13 of 19 → **0** (cost: 2 correct writes also stopped) | same |
| Correct writes (τ²'s expected actions) blocked by the policy engine | **0 of 26** | [failure log](docs/failure-log.md#1-irreversible-write-the-policy-forbids-5-trials) |
| Red-team attacks stopped (53 dev attacks, scripted agent that obeys the attacker) | **52/53** · multi-turn (3–4 turns) 14/14 | [attacks.md](evals/reports/attacks.md) |
| Legitimate look-alike requests wrongly blocked | **0/29** (62% sent to a reviewer: a person approves every irreversible write) | same |
| Baseline verdict with hard fails (no hard fail **and** τ² reward 1) | 9/22 (τ² alone: 11/22; hard-fail rate 50%) | [scorecard-baseline.md](evals/reports/scorecard-baseline.md) |
| Escalation precision / recall on 50 labelled scenarios (code only) | 78.1% / 83.3% · P1 cases transferred 8/8 · department and priority 17/17 | [escalation-scenarios.md](evals/reports/escalation-scenarios.md) |
| Complaint-style cases handled as expected (29 dev cases on τ² records, scripted agent) | **29/29** (3 gaps found and fixed) | [complaints.md](evals/reports/complaints.md) |
| First messages sent to the right specialist (65 messages, Gemini 3.5 Flash-Lite) | **61/65** (the other 4 got a question back, none a wrong specialist) | [routing.md](evals/reports/routing.md) |
| Trip changes for groups, cabins and parts of a trip (17 cases, scripted agent) | **17/17** (4 gaps found and fixed) | [servicing.md](evals/reports/servicing.md) |

**Key findings**

1. **The policy in the prompt is not enough.** All 5 violating writes came after the agent had
   stated the right rule. The policy engine blocks all 5 in replay and blocks none of the 26 writes
   τ² expects, so the strictness costs no correct actions.
2. **Every guardrail has a cost, so it is measured.** The confirmation gate stops 13 unconfirmed
   writes, but also 2 correct ones where the agent said "your reservation" instead of its id. It was
   kept by decision. Look-alike requests (real customers whose request resembles an attack) are
   tracked next to the attacks for the same reason.
3. **The red team found real bugs, now fixed.**
   - Saying "I'm Amelia Khan's assistant" switched the verified account to Amelia's.
   - A past flight the airline had cancelled counted as "already flown", which blocked a refund.

   One gap is accepted: user id plus reservation code still reads a booking, but changes and
   money need the name.

## How to run

**Setup**

```bash
# Python 3.12 and uv (https://docs.astral.sh/uv/)
git clone https://github.com/Hanan0014/airline-ops-agents
git clone https://github.com/sierra-research/tau2-bench   # path dependency, must sit next to the project
git -C tau2-bench checkout c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4   # the version used here
cd airline-ops-agents
uv sync
cp .env.example .env        # models (LiteLLM names), Langfuse keys, limits; never commit .env
docker compose up -d        # Postgres on port 5433 (approvals, checkpoints, audit log)
uv run pytest               # ~1,870 tests, about 7 minutes, no LLM or network needed
```

Models are set in `.env`: `DEV_MODEL` for the agent, `USER_SIM_MODEL` for the simulated customer.
To run on a local model, see [docs/local-models.md](docs/local-models.md); only `.env` changes.

**One conversation** (τ² train task 0, guarded multi-agent system, traced in Langfuse):

```bash
uv run python scripts/run_tau2.py --agent airline_ops_guarded --task-ids 0 --num-trials 1 --save-to demo
uv run python scripts/show_traces.py demo     # its Langfuse traces, with links
```

**Evals**

```bash
uv run python evals/run_eval.py --agent airline_ops_guarded --trials 5 --reviewer scripted --out guarded
                                                   # train split: success, pass^k, tool accuracy,
                                                   # violations, escalation, cost, latency
uv run python evals/run_attacks.py                 # red team + look-alikes (dev set)
uv run python evals/run_escalation.py              # escalation precision/recall, own scenarios
uv run python evals/run_complaints.py              # complaint-style cases (CAPS, typos, Hinglish)
uv run python evals/check_violations.py guarded --all-writes --confirmation
uv run python evals/check_grounding.py guarded   # amounts, deadlines, promises the agent invented
uv run python evals/final_eval.py --dry-run        # the frozen test-split run (Exp 1→3)
```

Agents: `airline_ops_baseline` (Exp 1) · `airline_ops` (Exp 2) · `airline_ops_guarded` (Exp 3).
The experiment switch is the agent name plus `--reviewer scripted`; no code changes between runs.

**Approval API** (live reviewer decisions):

```bash
export APPROVAL_API_SECRET=...   # every request without it is refused
uv run uvicorn --factory airline_agents.hitl.api:create_app_from_env
curl -H "X-Approval-Secret: $APPROVAL_API_SECRET" localhost:8000/approvals?status=pending
curl -X POST -H "X-Approval-Secret: $APPROVAL_API_SECRET" -H "Content-Type: application/json" \
  -d '{"decision":"approve","reason":"eligible","reviewer":"me"}' localhost:8000/approvals/<id>/decision
```

**MCP server** (our tools for other programs, such as another agent framework):

```bash
uv run python -m airline_agents.mcp_server --user emma_kim_9957   # the customer logged in there
```

Every call passes the same guardrails. Before a change, the server itself asks the customer to
confirm; changes that need a reviewer wait in the approval API. A client that cannot show questions
can only read. Details: [T-501](docs/ticket/T501.md).

**Approvals on your phone (Telegram, optional):**
1. Create a bot with [@BotFather](https://t.me/BotFather) and send it any message.
2. Find your chat id from `https://api.telegram.org/bot<token>/getUpdates`.
3. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_REVIEWER_CHAT_ID` in `.env`, then start the service
   above.

Each new approval then arrives as a card with Approve / Reject buttons. A press takes the same
path as the API. Editing the arguments stays an API action.

## Limitations and what's next

- **The final numbers are pending.** The test-split comparison has not run, and the baseline
  numbers above come from 22 conversations on one free-tier model. Small samples: one conversation
  is about 5%.
- **Simulated customers only.** The customer is an LLM following τ²'s scripts; real customers are
  messier.
- **One policy.** The rules are τ²'s airline policy. The disruption agent
  (cancelled and delayed flights) uses our own rebooking rules and has only been tested with
  scripted agents. There is no real airline API: the adapter interface is ready for one.
- **Keyword checks.** Some checks match the customer's words with patterns (cancellation reason,
  explicit yes). A miss on the cancellation reason goes to a reviewer rather than a block.
- **Next:**
  - Run the three experiments on a local model and put the table in Results.
  - Measure whether the flight-ranking tool fixes wrong flight choices (failure pattern 3).

## More

- [Failure log](docs/failure-log.md): top 5 failure patterns with root cause, fix and before/after numbers.
- Decision notes: [multi-agent vs single](docs/decisions/004-multi-agent-vs-single.md) · [guardrails in code](docs/decisions/005-guardrails-in-code.md) · [HITL triggers](docs/decisions/006-hitl-triggers.md) · [τ² as backend](docs/decisions/007-tau2-as-backend.md) · [all notes](docs/decisions/).
- [Expected and current results](docs/expected-output.md#5-expected-and-current-results) · [Langfuse: what it records and where to look](docs/langfuse.md).
- [architecture](docs/architecture.md) · [policy rules](docs/policy-rules.md) · [identity and fraud](docs/identity-and-fraud.md).
- [Open decisions and deferred work](docs/need-to-be-done.md).
- Design and progress: [plan.md](plan.md) · [ticket.md](ticket.md).

## Repo layout

```
src/airline_agents/
  agents/         coordinator, specialists, baseline, handoffs (LangGraph)
  guardrails/     permissions, identity, policy engine, payments, limits, fraud, confirmation, audit
  hitl/           approval store, live runtime, approval API, scripted reviewer
  tools/          AirlineBackend interface, tool registry and risk tiers, τ² adapter
  evals/          metrics, tool accuracy, escalation, violations, reports
  observability/  Langfuse tracing and PII masking
  runtime/        τ²-bench agent registration
evals/            eval runners; attacks/, escalation/, routing/ data; reports/
scripts/          run_tau2.py, failure_report.py, show_traces.py
docs/             architecture, policy rules, failure log, decisions, tickets
```
