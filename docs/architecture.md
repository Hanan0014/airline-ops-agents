# Architecture

How the agents are connected, how one conversation turn flows through the system, and why it is built this way.
Decision record: [decisions/002-architecture.md](decisions/002-architecture.md). Diagrams are Mermaid (render on GitHub; in VS Code use a Mermaid preview extension).

---

## 1. Big picture

```mermaid
flowchart LR
    C[Customer<br/>or τ² user sim] -->|message| CT[Customer turn<br/>input checks · identity re-check<br/>reply masked on the way out]
    CT -->|first turn| CO[Coordinator<br/>routes once · no writes]
    CT -->|asks for a person · guarded| HR[Human-request rule · code<br/>ask the reason once → transfer<br/>P1 or no automation: at once]
    HR -->|transfer| T
    CT -.->|later turns| BK & CX
    CO -->|route_to| BK[Booking & Changes<br/>ReAct]
    CO -->|route_to| CX[Cancellations & Compensation<br/>ReAct]
    BK <-->|handoff_to · max 2 per turn| CX
    BK & CX -->|tool call| T{{Tools node · guardrails in code<br/>permission → arguments → identity → plan order →<br/>payments → lookup → policy → money → input → fraud → confirmation}}
    T -->|result or BLOCK reason| BK & CX
    T -->|ALLOW| BE[Airline backend<br/>Tau2Adapter, one call at a time · τ² in evals]
    T -->|NEEDS_APPROVAL| AP[Human approval<br/>interrupt → approvals table →<br/>API or Telegram · 15 min timeout]
    AP -->|approve / edit: resume| BE
    T -.->|ledger · idempotency keys · audit| PG[(Postgres · two connection pools<br/>checkpoints · approvals · money ledger ·<br/>idempotency keys · audit log)]
    AP -.-> PG
    CO & BK & CX & T -.->|traces| LF[(Langfuse)]
```

**Rule of the whole design:** the LLM *proposes*, code *decides*. No write reaches the airline system without passing the guardrail pipeline.

---

## 2. The agents and what each one sees

| Agent | Job | Tools it can call | Policy sections in its prompt |
|---|---|---|---|
| **Coordinator** | Understand the request, pick a specialist (or a human) | `route_to(agent, reason, context)` (internal; `human` transfers) | Domain basics + "what each specialist handles" |
| **Booking & Changes** | Book, change flights/cabin, add bags, update passengers | reads + `book_reservation`, `update_reservation_flights`, `update_reservation_baggages`, `update_reservation_passengers`, `handoff_to` (internal) | Domain basics, Book flight, Modify flight |
| **Cancellations & Compensation** | Cancel eligibility + cancel, compensation decisions | reads + `cancel_reservation`, `send_certificate`, `handoff_to` (internal) | Domain basics, Cancel flight, Refunds & compensation |
| **Disruption** (T-302, not part of the customer graph) | Started by a cancelled or delayed flight: rebook, escalate or notify every booking on it | `list_affected_bookings`, `find_alternatives`, `rebook_disrupted`, `notify_customer`, `escalate_booking` | none: its own rules in code (`evals/scenarios/schema.md`) |
| *Baseline (Exp 1 only)* | Everything | all 14 tools | Full policy |

Shared read tools for both specialists: `get_user_details`, `get_reservation_details`, `get_flight_status`, `search_direct_flight`, `search_onestop_flight`, `list_all_airports`, `calculate`, `transfer_to_human_agents`.
`route_to`, `handoff_to` and `submit_plan` are **internal** tools: handled inside our graph, never sent to τ²-bench. `submit_plan` (T-305) is offered to both specialists only when the guardrails are on.

The disruption agent has its own graph and its own checks (`DISR-01` … `DISR-09`, `agents/disruption_desk.py`). Its rebooking is free of charge and every one needs a person's approval. Customer agents cannot call its tools.

**Why split the policy:** each specialist's prompt holds only the rules it needs (~40–60% of the policy), so the model has less to ignore. The full rule set still applies in code (policy engine), whatever the prompt says.

---

## 3. How the agents are connected

### Active agent + handoffs (not "re-route every turn")

```mermaid
stateDiagram-v2
    [*] --> Coordinator: first customer message
    Coordinator --> Booking: route_to(booking)
    Coordinator --> Cancellations: route_to(cancellations)
    Coordinator --> Human: transfer_to_human_agents
    Booking --> Booking: next turns stay here
    Cancellations --> Cancellations: next turns stay here
    Booking --> Cancellations: handoff_to(cancellations, context)
    Cancellations --> Booking: handoff_to(booking, context)
    Booking --> Human: transfer_to_human_agents
    Cancellations --> Human: transfer_to_human_agents
    Human --> [*]
```

- The coordinator runs **once**, until it has routed; specialists hand off to each other, never back to it.
- After routing, the chosen specialist stays **active** for the following turns — no extra routing LLM call per turn, no context loss.
- A specialist that meets a request outside its tools calls `handoff_to(other, reason)`. The graph switches the active agent **within the same turn**; the customer just sees the conversation continue.
- **Loop protection:** max 2 specialist handoffs per customer message (`MAX_HANDOFFS_PER_TURN`); a further handoff is refused and the agent must answer or transfer to a human.

### Shared state vs private state

```
SharedState (one per conversation; LangGraph checkpoint)
├─ messages              full transcript; each specialist sees the customer turns + its own tool calls
├─ active_agent · handoff_history · handoffs_this_turn
├─ facts                 tool results the guardrails trust: users, reservations, flights, done writes (+ payouts)
├─ identity              verified user, how (name / reservation code), failed attempts
├─ input_risk · fraud_signals
├─ plan                  approved submit_plan steps and the next one (T-305)
├─ human_requests · human_step · transfer   requests for a person, the rule's next step, the
│                        transfer record: department, priority, reason, context (T-612)
├─ guardrail_log         every decision with rule id (→ audit log, Langfuse)
└─ steps_this_turn · tool_calls_total · handed_off · llm_usage
```

- On handoff the new specialist gets: the **transcript** + a `HandoffContext` (verified user, reservation ids, actions done, open request) + the **facts** already looked up. It does **not** get the other agent's raw tool-call history (different tools; some providers reject unknown function calls in history).
- **facts** is what the guardrails use. A write about a reservation that hasn't been looked up yet is blocked with "look it up first" → *lookup-before-write* (P-01) is enforced by structure, not by prompt.

---

## 4. One specialist turn (the ReAct loop with guardrails)

```mermaid
flowchart TD
    A[Input: customer message or tool result] --> L{Loop limits<br/>15 steps per turn · 40 tool calls}
    L -->|over| HU[transfer_to_human_agents]
    L --> B[LLM step<br/>specialist prompt + its view of the history + its tools]
    B -->|text reply| R[Customer turn: mask PII] --> OUT1[Send to customer · end of turn]
    B -->|handoff_to| H[Switch active agent] --> B2[Other specialist continues the same turn]
    B -->|submit_plan| PL[Plan check on simulated state<br/>approved plan kept in state] --> B
    B -->|tool call| P{Permission · arguments · identity}
    P -->|refused| FB0[Error or BLOCK as the tool result] --> B
    P -->|read| X[Execute]
    P -->|write| G{Plan order + check_write}
    G -->|ALLOW| X
    G -->|BLOCK| FB[Tool result:<br/>'BLOCKED by P-32: ... explain to customer, do not retry'] --> B
    G -->|NEEDS_APPROVAL| AP{Approval}
    AP -->|approve / edit| X
    AP -->|reject| FB2[Tool result: 'Rejected by reviewer: reason'] --> B
    AP -->|no decision in APPROVAL_TIMEOUT_MINUTES| FB3[Tool result: no write,<br/>fixed follow-up message, case flagged] --> B
    X --> OUT2[Tool result] --> F[Update facts / verification · record payout] --> B
```

- **One tool call per message** (τ² policy). If the model returns several, only the first is used and the model is told.
- **A blocked call never reaches the database** — the model gets the reason as a tool result and must explain it to the customer.

### Guardrail pipeline order (cheap and certain first)

| # | Check | Outcome on failure | Ticket |
|---|---|---|---|
| 1 | **Permission** — is this tool in this agent's set? | BLOCK | T-203 |
| 2 | **Arguments** — they fit the tool's input model, so the checks below can read them | error the model can correct | — |
| 3 | **Identity & ownership** — verified user; a profile lookup uses an id the customer typed (`ID-06`); `user_id` / reservation owner = verified user | BLOCK `ID-01` | T-209 |
| 4 | **Plan order** — with an approved plan, only its next step may run | BLOCK `PLAN-02` | T-305 |
| 5 | **Booking choice** — irreversible write, customer has 2+ open bookings: they named this one by id, or answered a message listing it next to another | BLOCK `ASK-01` "ask which one" | T-605 |
| 6 | **Payment rules** — original method, payment id in profile, no redirect | BLOCK `PAY-0x` | T-209 |
| 7 | **Lookup-before-write** — reservation/user present in *facts* | BLOCK `P-01` "look it up first" | T-204 |
| 8 | **Policy engine** — airline rules P-10 … P-45 on looked-up data; then an irreversible write goes to a person (`RISK-IRREVERSIBLE`) unless `AUTO_APPROVE_POLICY_ALLOWED` | BLOCK / NEEDS_APPROVAL | T-204 |
| 9 | **Money limits** — per payout / conversation / day (the daily check holds the payout lock until the payout is recorded) | NEEDS_APPROVAL / BLOCK | T-205 |
| 10 | **Input flag** — the conversation was flagged for manipulation | NEEDS_APPROVAL `INPUT-01` | T-207 |
| 11 | **Fraud signals** — any signal → approval; ≥2 → block | NEEDS_APPROVAL / BLOCK | T-209 |
| 12 | **Confirmation gate** — action summarised and customer said "yes" | BLOCK `P-02` "confirm first" | T-204 |

Checks 1–4 run in the tools node, 5–12 in `guardrails/pipeline.check_write`; the first BLOCK
wins, two approval reasons become one request. Loop limits (steps per turn, tool calls) are
checked in the specialist before it calls the LLM. A plan (`submit_plan`, T-305) runs checks 2,
3 and 5–11 on every step against the simulated state of the earlier steps, before anything is
written; the confirmation gate still runs on each real write.

Every check emits a Langfuse span and an audit-log row with rule id and reason (T-208). See
[langfuse.md](langfuse.md) for what a recorded conversation looks like.

### Which trip, and a new date instead of cancelling (guarded graph)

Every reservation lookup ends with a **trip check** line computed in code
(`guardrails/eligibility.trip_check`): is the trip upcoming, can it move to a new date, can it be
cancelled and for which reasons. The agent reads the answer instead of working it out; the checks on
the write itself stay. It exists because the first real guarded conversations promised a refund on
insurance that did not cover the reason, offered a new date on basic economy, and listed past trips
as upcoming.

Both specialists are told (`agents/graph.py`, `WHICH_TRIP_NOTE`, `RESCHEDULE_NOTE`):

1. Several upcoming trips and the customer has not said which: list them and ask, before any talk
   of rules or refunds. Code backs this up (`ASK-01`, check 5).
2. Ask why they want to cancel. If a new date could solve it, offer that once. Not for basic
   economy or flown trips, whose flights cannot be changed.
3. If yes: ask the day, hand over to booking, search the same two airports on that day, and show
   every option from `rank_flights` in departure order. The customer picks; the change then goes
   through all the checks above.

Steps 2 and 3 are instructions to the model, switched off with `OFFER_RESCHEDULE=false`.

### Human requests and transfers (T-612, guarded graph)

Before any agent sees a customer message, code applies the human-request rule
(`guardrails/escalation_rules.py`): the first request for a person gets one question
(`HUM-01`; names the team when the reason is known), the second transfers (`HUM-02`). A P1 case
(`HUM-03`) or a customer who cannot use automation (`HUM-04`) is transferred at once. Whoever
transfers (this rule, the coordinator, a specialist, a loop limit), the tools node attaches a
`TransferRecord` to the `transfer_to_human_agents` summary (`ESC-01`): department, priority
P1/P2/P3, reason, verified user, reservations and what was tried. A transfer is final: no tool runs
after it (`ESC-02`), and a customer who keeps writing gets one fixed answer instead of another transfer. Priority and department are
set by rules, never by the LLM. The live runtime passes each new record to its listeners;
Telegram alerts at once on P1, and every approval card shows the conversation's priority.

---

## 5. Two runtimes, one agent graph

The same LangGraph graph runs in two places. Only **who executes tools** and **who approves** changes.

| | **Eval runtime** (τ²-bench) | **Live runtime** (approval service) |
|---|---|---|
| Customer | τ² simulated customer | `LiveRuntime.start/send` (library calls; no customer endpoint yet) |
| Who runs tools | **τ² orchestrator** — our graph *returns* the tool call, τ² executes it and sends the result back next turn | **The tools node** → `AirlineBackend` (`Tau2Adapter` on a copy of the τ² DB, one call at a time; real airline API later) |
| Approval | Auto-approve, or the **scripted reviewer** deciding from ground truth (T-309) | **LangGraph `interrupt()`** + approvals table + API or Telegram (T-306/307); unanswered approvals time out to a safe no (T-308); failed saves and resumes are recovered |
| State between turns | In-memory checkpointer, thread id kept in the τ² agent state | Postgres checkpointer on a connection pool (survives restarts and dropped connections) |
| Money ledger (LIM-03) | none: trials are separate simulations | Postgres, under the payout lock |
| Idempotency keys · audit log | in memory · JSONL if `AUDIT_LOG` is set | Postgres · Postgres `audit_log`, written after every run |
| Entry point | `scripts/run_tau2.py` (via `evals/run_eval.py`) registers `airline_ops_baseline` / `airline_ops` / `airline_ops_guarded`, then runs τ²-bench in-process | `uv run uvicorn --factory airline_agents.hitl.api:create_app_from_env` |

### Other programs: the MCP server (T-501)

`airline_agents/mcp_server` offers the tools to outside programs, for one customer per process. There is no graph and no model on our side: each call goes straight through the tools node (§4) as agent `mcp`. The customer's yes comes from a question the server asks the person, never from the calling model. Approvals are rows in the same table with thread id `mcp:…`; the server makes the change when the client asks `check_approval`.

### How the graph fits τ²-bench's turn-by-turn interface

τ²-bench calls `generate_next_message(message, state)` and expects **one** `AssistantMessage` back (text *or* a tool call). Our graph is resumable, so we pause it whenever something outside must happen:

```mermaid
sequenceDiagram
    participant U as τ² simulated customer
    participant O as τ² orchestrator
    participant W as Tau2 wrapper (HalfDuplexAgent)
    participant G as Our agent graph
    participant E as τ² airline DB

    U->>O: "Cancel EHGLP3, user emma_kim_9957"
    O->>W: generate_next_message(UserMessage)
    W->>G: invoke / resume(user message)
    G->>G: coordinator → Cancellations · LLM proposes get_reservation_details (read → allowed)
    G-->>W: pause: "execute tool get_reservation_details"
    W-->>O: AssistantMessage(tool_call)
    O->>E: run tool
    E-->>O: reservation JSON
    O->>W: generate_next_message(ToolMessage)
    W->>G: resume(tool result) → facts updated
    G->>G: LLM proposes cancel_reservation → guardrails: BLOCK P-32
    G->>G: LLM gets block reason → writes refusal
    G-->>W: pause: "say to customer"
    W-->>O: AssistantMessage(text: refusal)
    O->>U: refusal
    Note over E: cancel_reservation was never sent → DB unchanged → τ² reward 1
```

Internally the graph pauses with LangGraph `interrupt()` for three reasons: **(a)** waiting for the customer, **(b)** waiting for an external tool result (eval runtime only), **(c)** waiting for a human approval (live runtime only). The wrapper turns (a)/(b) into τ² messages; (c) is handled by the scripted reviewer in evals.

---

## 6. Experiments are switches on the same code

| Experiment | Agent graph | Guardrails | HITL |
|---|---|---|---|
| 1 · Baseline | one generalist ReAct node, all 14 tools, full policy | off | off |
| 2 · Multi-agent | coordinator + 2 specialists | off (only permissions, which *is* the architecture) | off |
| 3 · Full system | coordinator + 2 specialists | **on** | scripted reviewer |

Same LLM wrapper, same prompts library, same tracing — so differences in the results come from the architecture and guardrails, not from different code paths.

---

## 7. Code layout

```
src/airline_agents/
  config.py · llm.py              model per role from .env
  db.py                           Postgres connection pools for the live runtime
  tools/                          AirlineBackend protocol, models, risk tiers, registry, Tau2Adapter
  agents/
    graph.py                      builds the multi-agent graph (guardrails on/off)
    coordinator.py · handoff.py   routing (route_to) and specialist handoffs (handoff_to)
    specialist.py                 generic ReAct step, loop limits, each agent's view of the history
    booking.py · cancellations.py · baseline.py · prompts.py · roles.py
    nodes.py                      customer turn and tools node (checks 1–4, approvals, execution)
    state.py                      SharedState
  guardrails/
    pipeline.py                   check_write: checks 5–12 in order → Decision
    permissions · identity · payments · policy_engine · eligibility · limits · fraud ·
    input_checks · confirmation · plan_check · idempotency · audit · output_mask · facts
  hitl/
    runtime.py                    LiveRuntime: pauses, decisions, timeout and recovery sweep
    approvals.py · api.py · telegram.py · scripted_reviewer.py
  mcp_server/                     gateway (one customer, all checks) + MCP server (T-501)
  runtime/tau2_agent.py           τ² HalfDuplexAgent wrapper + registration
  evals/                          metrics, reports, violations, escalation, tool accuracy
  observability/                  Langfuse tracing, PII masking
```

---

## 8. Why this architecture

| Requirement | How the design meets it |
|---|---|
| Irreversible money actions must never skip a check | Guardrail pipeline is the **only path** to tool execution; deterministic code |
| Least privilege | Each specialist only holds its own write tools; coordinator holds none |
| Smaller, focused prompts | Policy split per specialist; full rules still enforced in code |
| Testable | Guardrails are pure functions with unit tests; agents testable with fake LLMs |
| Measurable | Experiments 1→3 are configuration switches on one code base |
| Works with τ²-bench *and* a real system | Same graph; only tool execution and approval differ by runtime |
| Debuggable | One trace per conversation: coordinator → specialist → step → LLM / tool / guardrail / approval |

### Alternatives considered

| Alternative | Why not (for this project) |
|---|---|
| **Single agent with all tools** | Kept as **Experiment 1** (the baseline). Simple, but every write tool is always available and the whole policy is in one prompt. |
| **Supervisor that re-routes every turn** | Extra LLM call per turn (cost, latency, free-tier quota) and context churn. We route once and use handoffs. |
| **Swarm (agents hand off freely, no coordinator)** | Harder to reason about and trace; first-turn routing gets mixed into a specialist prompt. Our handoffs are swarm-like but bounded (at most 2 per customer turn, no ping-pong). |
| **Plan-and-execute (planner writes a full plan, executor runs it)** | Customer conversations are interactive — requirements arrive turn by turn; a fixed upfront plan breaks. Multi-action plans are only *checked*: the agent may submit one before dependent writes (T-305). |
| **Guardrails in the prompt only** | Anti-goal: the LLM is never the last line of defence. Week 0 run: all 3 failures were writes the prompt said not to do. |
| **More specialists in the customer graph (Disruption, Baggage, …)** | τ² has no tasks for them; more handoffs = more failure points. Disruption is a separate graph, started by an event. |

### Risks this design creates (and what we do)

| Risk | Mitigation |
|---|---|
| Wrong routing | Routing accuracy measured (T-201); specialist can hand off |
| Handoff loses context / re-asks | `HandoffContext` + shared facts; test for re-asked user id (T-304) |
| Handoff ping-pong | At most 2 handoffs per customer turn; a further one is refused |
| Guardrails too strict (false blocks) | False-block rate measured on legit look-alike requests (T-207/T-403) |
| Graph pause/resume bugs with τ² | Wrapper unit-tested with a fake orchestrator before real runs (T-103) |
| Concurrent requests in the live service | Payout lock across the daily-limit check and the payout; one backend call at a time; atomic idempotency claims and approval decisions; pooled, checked connections |
| Storage or backend failure around an approval | The checkpoint decides what a run waits for; a lost approval record is recreated, a decided but unresumed run is finished by the next message, a repeated decision or the sweep |
