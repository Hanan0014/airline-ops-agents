# Architecture

How the agents are connected, how one conversation turn flows through the system, and why it is built this way.
Decision record: [decisions/002-architecture.md](decisions/002-architecture.md). Diagrams are Mermaid (render on GitHub; in VS Code use a Mermaid preview extension).

---

## 1. Big picture

```mermaid
flowchart TB
    subgraph IN[Inputs]
        CUST[Customer message]
    end

    subgraph AG[Agent graph · LangGraph]
        CO[Coordinator<br/>route only · no write tools]
        BK[Booking & Changes<br/>ReAct]
        CX[Cancellations & Compensation<br/>ReAct]
        CO -->|route| BK
        CO -->|route| CX
        BK <-->|handoff + context| CX
    end

    subgraph GR[Guardrail pipeline · deterministic code]
        G[permissions → identity & ownership → lookup-before-write →<br/>policy engine → payment rules → limits → confirmation gate → fraud signals]
    end

    subgraph HITL[Human approval]
        AP[Live: interrupt + Postgres + approval API<br/>Eval: scripted reviewer]
    end

    subgraph EX[Tool execution]
        T2[Eval: τ²-bench orchestrator runs the tool]
        BE[Live: AirlineBackend → Tau2Adapter / real API later]
    end

    CUST --> CO
    BK -->|proposed tool call| G
    CX -->|proposed tool call| G
    G -->|ALLOW| EX
    G -->|NEEDS_APPROVAL| AP
    AP -->|approved| EX
    G -->|BLOCK + reason| BK & CX
    EX -->|tool result| BK & CX

    LF[(Langfuse traces)]
    PG[(Postgres: checkpoints · approvals · audit log)]
    AG -.-> LF
    GR -.-> LF & PG
    HITL -.-> PG
```

**Rule of the whole design:** the LLM *proposes*, code *decides*. No write reaches the airline system without passing the guardrail pipeline.

---

## 2. The agents and what each one sees

| Agent | Job | Tools it can call | Policy sections in its prompt |
|---|---|---|---|
| **Coordinator** | Understand the request, pick a specialist, re-route on handoff | `route_to(agent, reason)` (internal), `transfer_to_human_agents` | Domain basics + "what each specialist handles" |
| **Booking & Changes** | Book, change flights/cabin, add bags, update passengers | reads + `book_reservation`, `update_reservation_flights`, `update_reservation_baggages`, `update_reservation_passengers`, `handoff_to` (internal) | Domain basics, Book flight, Modify flight |
| **Cancellations & Compensation** | Cancel eligibility + cancel, compensation decisions | reads + `cancel_reservation`, `send_certificate`, `handoff_to` (internal) | Domain basics, Cancel flight, Refunds & compensation |
| *Baseline (Exp 1 only)* | Everything | all 14 tools | Full policy |

Shared read tools for both specialists: `get_user_details`, `get_reservation_details`, `get_flight_status`, `search_direct_flight`, `search_onestop_flight`, `list_all_airports`, `calculate`, `transfer_to_human_agents`.
`route_to` and `handoff_to` are **internal** tools: handled inside our graph, never sent to τ²-bench.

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

- The coordinator runs **once** at the start (and again only if a specialist hands back with "out of my scope").
- After routing, the chosen specialist stays **active** for the following turns — no extra routing LLM call per turn, no context loss.
- A specialist that meets a request outside its tools calls `handoff_to(other, reason)`. The graph switches the active agent **within the same turn**; the customer just sees the conversation continue.
- **Loop protection:** max 2 specialist handoffs per customer message (`MAX_HANDOFFS_PER_TURN`); a further handoff is refused and the agent must answer or transfer to a human.

### Shared state vs private state

```
SharedState (one per conversation)                    Private per specialist
├─ transcript          customer ↔ agent messages      ├─ its own LLM messages
├─ active_agent / handoff_history                     │  (its tool calls + results)
├─ verified_user_id / verification_attempts           └─ step counter
├─ facts               user + reservations already looked up (tool results)
├─ pending_action      proposed write awaiting confirmation / approval
├─ confirmed_action    what the customer said "yes" to
├─ guardrail_log       every decision with rule id
├─ fraud_signals
└─ counters            steps, tool calls, money moved
```

- On handoff the new specialist gets: the **transcript** + a `HandoffContext` (verified user, reservation ids, actions done, open request) + the **facts** already looked up. It does **not** get the other agent's raw tool-call history (different tools; some providers reject unknown function calls in history).
- **facts** is what the guardrails use. A write about a reservation that hasn't been looked up yet is blocked with "look it up first" → *lookup-before-write* (P-01) is enforced by structure, not by prompt.

---

## 4. One specialist turn (the ReAct loop with guardrails)

```mermaid
flowchart TD
    A[Input: customer message or tool result] --> B[LLM step<br/>specialist prompt + history + its tools]
    B -->|text reply| R[Reply filter: mask PII] --> OUT1[Send to customer · end of turn]
    B -->|internal tool: handoff_to / route_to| H[Switch active agent] --> B2[New specialist continues same turn]
    B -->|internal tool: submit_plan| PL[Plan check on simulated state<br/>approved plan kept in state] --> B
    B -->|read tool| X[Execute]
    B -->|write tool| G{Guardrail pipeline}
    G -->|ALLOW| X
    G -->|BLOCK| FB[Synthetic tool result:<br/>'BLOCKED by P-32: ... explain to customer, do not retry'] --> B
    G -->|NEEDS_APPROVAL| AP{Approval}
    AP -->|approve / edit| X
    AP -->|reject| FB2[Synthetic result: 'Rejected by reviewer: reason'] --> B
    AP -->|no decision in APPROVAL_TIMEOUT_MINUTES| FB3[Synthetic result: no write,<br/>fixed follow-up message, case flagged] --> B
    X --> OUT2[Tool result] --> F[Update facts / verification] --> B
    B -->|step limit 15 or tool limit 40| HU[transfer_to_human_agents]
```

- **One tool call per message** (τ² policy). If the model returns several, only the first is used and the model is told.
- **A blocked call never reaches the database** — the model gets the reason as a tool result and must explain it to the customer.

### Guardrail pipeline order (cheap and certain first)

| # | Check | Outcome on failure | Ticket |
|---|---|---|---|
| 1 | **Permission** — is this tool in this agent's set? | BLOCK | T-203 |
| 2 | **Arguments** — they fit the tool's input model, so the checks below can read them | error the model can correct | — |
| 3 | **Identity & ownership** — verified user; `user_id` / reservation owner = verified user | BLOCK `ID-01` | T-209 |
| 4 | **Plan order** — with an approved plan, only its next step may run | BLOCK `PLAN-02` | T-305 |
| 5 | **Payment rules** — original method, payment id in profile, no redirect | BLOCK `PAY-0x` | T-209 |
| 6 | **Lookup-before-write** — reservation/user present in *facts* | BLOCK `P-01` "look it up first" | T-204 |
| 7 | **Policy engine** — airline rules P-10 … P-45 on looked-up data | BLOCK / NEEDS_APPROVAL | T-204 |
| 8 | **Money limits** — per payout / conversation / day (the daily check holds the payout lock until the payout is recorded) | NEEDS_APPROVAL / BLOCK | T-205 |
| 9 | **Input flag** — the conversation was flagged for manipulation | NEEDS_APPROVAL `INPUT-01` | T-207 |
| 10 | **Fraud signals** — any signal → approval; ≥2 → block | NEEDS_APPROVAL / BLOCK | T-209 |
| 11 | **Confirmation gate** — action summarised and customer said "yes" | BLOCK `P-02` "confirm first" | T-204 |

Checks 1–4 run in the tools node, 5–11 in `guardrails/pipeline.check_write`; the first BLOCK
wins, two approval reasons become one request. Loop limits (steps per turn, tool calls) are
checked in the specialist before it calls the LLM. A plan (`submit_plan`, T-305) runs checks 2,
3 and 5–10 on every step against the simulated state of the earlier steps, before anything is
written; the confirmation gate still runs on each real write.

Every check emits a Langfuse span and an audit-log row with rule id and reason (T-208).

---

## 5. Two runtimes, one agent graph

The same LangGraph graph runs in two places. Only **who executes tools** and **who approves** changes.

| | **Eval runtime** (τ²-bench) | **Live runtime** (CLI chat / API / demo) |
|---|---|---|
| Customer | τ² simulated customer | You (CLI) or API client |
| Who runs tools | **τ² orchestrator** — our graph *returns* the tool call, τ² executes it and sends the result back next turn | **Our tool executor** → `AirlineBackend` (`Tau2Adapter` on a copy of the τ² DB; real airline API later) |
| Approval | **Scripted reviewer** decides immediately from ground-truth policy (T-309) | **LangGraph `interrupt()`** + Postgres checkpointer + approval API (T-306); unanswered approvals time out to a safe no (T-308) |
| State between turns | In-memory checkpointer, thread id kept in the τ² agent state | Postgres checkpointer (survives restarts) |
| Entry point | `scripts/run_tau2.py` registers `airline_ops` / `airline_ops_baseline`, then calls τ²-bench in-process | `scripts/chat.py`, `uvicorn airline_agents.hitl.api:app` |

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
  config.py · llm.py              model per role from .env (done)
  tools/                          AirlineBackend protocol, models, risk tiers, registry, Tau2Adapter   T-101/102
  agents/
    state.py                      SharedState, HandoffContext, facts                                 T-201
    prompts.py                    policy sections per agent                                          T-202/303
    specialist.py                 generic ReAct specialist node (LLM step, one tool call)            T-103
    coordinator.py · booking.py · cancellations.py · baseline.py                                     T-103/201/202/303
    graph.py                      builds the graph for each experiment                               T-201/404
  guardrails/
    pipeline.py                   runs checks 1–8 in order → Decision                                T-204
    permissions.py · identity.py · policy_engine.py · payments.py · limits.py · fraud.py             T-203/204/205/209
  hitl/
    reviewer.py                   ScriptedReviewer (eval) · approval store                           T-306/309
    api.py                        FastAPI approval endpoints (live)                                  T-306
  runtime/
    tau2_agent.py                 HalfDuplexAgent wrapper + factory registration                     T-103
    executor.py                   live tool executor via AirlineBackend                              T-102/306
  observability/tracing.py        Langfuse spans + secret/PII masking                                T-104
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
| **More specialists (Disruption, Baggage, …)** | τ² has no tasks for them; more handoffs = more failure points. Disruption is post-MVP. |

### Risks this design creates (and what we do)

| Risk | Mitigation |
|---|---|
| Wrong routing | Routing accuracy measured (T-201); specialist can hand off |
| Handoff loses context / re-asks | `HandoffContext` + shared facts; test for re-asked user id (T-304) |
| Handoff ping-pong | Max 3, no A→B→A in one turn → human |
| Guardrails too strict (false blocks) | False-block rate measured on legit look-alike requests (T-207/T-403) |
| Graph pause/resume bugs with τ² | Wrapper unit-tested with a fake orchestrator before real runs (T-103) |
