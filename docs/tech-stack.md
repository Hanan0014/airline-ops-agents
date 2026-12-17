# Tech stack — what each piece is, how we use it, alternatives, and why we chose it

Versions as installed on 2026-12-09. Related: [architecture.md](architecture.md) · [decisions/001-model-selection.md](decisions/001-model-selection.md) · [decisions/002-architecture.md](decisions/002-architecture.md).

## Summary

| Layer | Choice | One-line reason |
|---|---|---|
| Agent pattern | **ReAct** (a pattern, not a library) | Reason → act → observe loop fits multi-turn tool use |
| Agent framework | **LangGraph** 1.2 | Explicit graph + built-in pause/resume (`interrupt`) + checkpoints for human approval |
| Messages & tool schemas | **langchain-core** 1.8 | Comes with LangGraph; standard message and tool-call types |
| LLM access | **LiteLLM** 1.82 + **langchain-litellm** 0.6 | One model string for Gemini / Ollama / any provider; same library τ²-bench uses |
| Models | **Gemini free tier**, **Gemma**; **Ollama** later | $0, tool calling works; local later |
| Benchmark | **τ²-bench** 2.0 (airline) | Multi-turn, simulated customer, scores the final database state, pass^k |
| Tracing | **Langfuse** 5.2 | Open source, free cloud tier, LangGraph integration, self-hostable |
| Data models | **Pydantic** 2.14 | Typed tool inputs/outputs, validates LLM arguments, generates JSON schemas |
| Database | **PostgreSQL 16** + **psycopg** 3.3 + **langgraph-checkpoint-postgres** 3.2 | Durable checkpoints, approvals, audit log, idempotency |
| Containers | **Docker Compose** | Postgres (and optional Ollama) with one command |
| Approval API | **FastAPI** 0.165 + **Uvicorn** 0.54 | Pydantic-native, async, auto API docs |
| Phone approvals (stretch) | **Telegram Bot API over httpx** | Free push to phone with Approve/Reject buttons |
| HTTP client | **httpx** 0.28 | Sync + async, timeouts |
| Config | **python-dotenv** 1.2 | `.env` → environment variables |
| Packaging | **uv** 0.13 | Fast installs, lockfile, Python version pinning |
| Lint / format | **ruff** 0.17 | One fast tool instead of flake8 + black + isort |
| Tests | **pytest** 9.2 | Standard, fixtures, `monkeypatch` |
| CI (stretch) | **GitHub Actions** | Free for the repo, runs lint + tests + small eval |

**Unused, to remove:** `langchain-anthropic`, `langchain-openai` (all model calls go through LiteLLM now).

---

## 1. ReAct — the agent pattern

**What it is:** a way of running an LLM agent, from the 2022 paper *ReAct: Synergizing Reasoning and Acting in Language Models*. The model **reasons** about what to do, **acts** (calls a tool), **observes** the result, and repeats until it can answer. It is a pattern, not a package.

**How we use it:** every specialist is a ReAct loop built with LangGraph: LLM step → (tool call → guardrails → execute → result) → LLM step … → reply. Limits: 15 steps per turn, 40 tool calls per conversation, one tool call per message (τ² policy).

```
customer: "add a bag to 4WQ150"
think: need the reservation  → act: get_reservation_details → observe: economy, gold, 1 bag
think: gold economy = 3 free → act: (propose) update_reservation_baggages → guardrail ALLOW → observe: ok
reply: "Done — 2 bags, no charge."
```

| Alternative | Why not as the core loop |
|---|---|
| Single LLM call (no loop) | Can't look things up before acting; τ² needs several tool calls per task |
| Plan-and-execute | Writes a whole plan first; customers reveal needs turn by turn |
| Reflexion / self-critique loops | Extra LLM calls per step; free-tier quota; guardrails already do the checking deterministically |
| Explicit THINK step (τ²'s `react_agent` example) | Doubles LLM calls; can be tried later as an experiment |

---

## 2. LangGraph — the agent framework

**What it is:** a library (from the LangChain team) for building agents as a **graph**: *nodes* are Python functions (LLM step, guardrail check, tool execution), *edges* decide what runs next, and a typed *state* object flows through. Key features: `interrupt()` pauses a run, a **checkpointer** saves state, `Command(resume=...)` continues it.

**How we use it:**
- One graph per experiment: coordinator node → specialist subgraphs; conditional edges for handoffs.
- The guardrail pipeline is an ordinary node, so it **always** runs between "model proposed a write" and "tool executes".
- `interrupt()` pauses the graph when it needs (a) the customer, (b) an external tool result in τ²-bench, (c) a human approval.
- Checkpointer: in-memory during evals, **Postgres** in the live runtime so an approval can wait through a restart.

```python
from langgraph.types import interrupt, Command


def approval_node(state):
    decision = interrupt({"action": state.pending_action, "rule": "P-32"})  # run pauses here
    return {"approval": decision}


graph.invoke(Command(resume={"decision": "approve"}), config={"configurable": {"thread_id": tid}})
```

| Alternative | What it is | Why not chosen |
|---|---|---|
| Plain Python loop | Hand-written while-loop over LLM calls | Would have to build pause/resume, checkpoints and state persistence ourselves |
| OpenAI Agents SDK | Agents, handoffs, guardrails, tracing | Strong handoff model, but guardrails are LLM-based by default, and it is centred on OpenAI models; HITL pause/resume less explicit |
| CrewAI | Role-based "crews" of agents | High-level and opinionated; less control over exactly when checks run |
| AutoGen / Microsoft Agent Framework | Conversational multi-agent framework | Agents talk to each other freely; harder to force a deterministic check before every write |
| PydanticAI | Typed agents built on Pydantic | Good typing; less built-in support for durable interrupt/resume graphs |
| LlamaIndex agents / smolagents | RAG-focused / minimal agent libraries | Not focused on durable multi-agent workflows with human approval |

**Why LangGraph:** the project's hardest requirements are *"a check must run before every write"* and *"pause for a human, survive a restart, resume"* — LangGraph's graph + `interrupt` + Postgres checkpointer cover both directly, and it is model-agnostic.

---

## 3. langchain-core — messages and tools

**What it is:** the shared base types of the LangChain ecosystem: `HumanMessage`, `AIMessage`, `ToolMessage`, tool definitions, `.bind_tools()`. LangGraph is built on it.

**How we use it:** message history in graph state; turning our Pydantic tool models into the JSON schemas the LLM sees; reading `msg.tool_calls`. We do **not** use LangChain's higher-level chains or agents.

**Alternative:** use provider-native message dicts everywhere. Not chosen — LangGraph already speaks these types, and converting back and forth would add bugs.

---

## 4. LiteLLM (+ langchain-litellm) — one way to call any model

**What it is:** a library that calls 100+ LLM providers through one OpenAI-style function, selected by a string like `gemini/gemini-3.5-flash-lite` or `ollama_chat/qwen3:14b`. `langchain-litellm` wraps it as a LangChain chat model (`ChatLiteLLM`) so LangGraph can use it.

**How we use it:** `airline_agents/config.py` reads the model per role from `.env`; `airline_agents/llm.py` builds `ChatLiteLLM`. τ²-bench uses LiteLLM too, so the agent and the simulated customer are configured the same way.

| Alternative | Why not |
|---|---|
| Provider SDKs (google-genai, anthropic, openai) | Code changes for every provider switch; cloud → local would mean rewriting calls |
| LangChain provider packages (`langchain-google-genai`, `langchain-anthropic`, …) | One package per provider; same switching problem |
| OpenRouter (hosted gateway) | One API for many models, but adds a third-party service and doesn't cover local Ollama the same way |
| Portkey / other gateways | Extra service to run; not needed for one developer |

**Why LiteLLM:** switching Gemini → local Ollama is an `.env` edit, and it matches τ²-bench. **Watch-out:** its error messages can include the API key in URLs → we mask secrets before logging/tracing (T-104).

---

## 5. Models — Gemini free tier, Gemma, Ollama later

Full reasoning in [decisions/001-model-selection.md](decisions/001-model-selection.md).

- **Agents:** `gemini-3.5-flash-lite` — free, tool calling works, versioned name so it doesn't silently change.
- **Simulated customer:** `gemini-3.1-flash-lite` since 2026-12-17, with its own free quota. Before that `gemma-4-31b-it`, which was overloaded.
- **Ollama** (new laptop): runs open models locally behind an HTTP API; LiteLLM talks to it with `ollama_chat/...`. Alternatives: llama.cpp (lower level), LM Studio (desktop app), vLLM (GPU server, heavier). Ollama is the simplest to install and LiteLLM supports it directly.

---

## 6. τ²-bench — the benchmark and environment

**What it is:** an open-source benchmark (Sierra Research, MIT) for customer-service agents. It provides the airline **database**, **policy**, **14 tools**, an **LLM-simulated customer**, **50 tasks** with answer keys, and a scorer that checks the **final database state** and required information. It runs our agent turn by turn and executes its tool calls.

**How we use it:** the eval environment for every experiment; train/test split for honest numbers; pass^k for reliability. Our agent is plugged in as a `HalfDuplexAgent`.

| Alternative | Why not |
|---|---|
| τ-bench (v1, the original) | τ²-bench is the maintained successor with fixes and more tooling |
| Own hand-written scenarios only | No independent scorer; easy to grade yourself generously |
| AirDialogue | Airline dialogues, but a dataset — no live tools/DB to change, no simulated user |
| Function-calling benchmarks (e.g. BFCL) | Mostly single-turn "did it call the right function"; not whole conversations with policy |
| General agent benchmarks (AgentBench, WebArena…) | Not customer-service policy compliance |

**Why τ²-bench:** it measures exactly the claim of this project — *does the agent follow policy across a whole conversation, every time (pass^k)?* — and is a recognised benchmark interviewers know.

---

## 7. Langfuse — tracing and observability

**What it is:** an open-source LLM observability platform. Every conversation becomes a **trace** made of nested **spans** (LLM calls, tool calls, custom steps) with inputs, outputs, tokens, cost and latency; you can tag, filter and score traces.

**How we use it:** one trace per conversation: `turn → coordinator → specialist → model call / tool / guardrail`, tagged with agent, task, trial and model, and with the rule ids when a check fired. Where to look, and what to do when the dashboard looks empty: [langfuse.md](langfuse.md). Guardrail decisions are spans with the rule id, so a blocked action is visible with its reason. Cloud free tier, Japan region; tracing is a no-op when keys are missing (tests and CI).

| Alternative | What it is | Why not chosen |
|---|---|---|
| LangSmith | LangChain's hosted tracing/evals | Tight LangGraph integration, but closed source and hosted only (self-hosting is enterprise) |
| Arize Phoenix | Open-source tracing + evals (OpenTelemetry-based) | Good option; Langfuse has a simpler hosted free tier and score/annotation UI |
| W&B Weave | Weights & Biases' LLM tracing | Tied to the W&B platform |
| OpenTelemetry + Jaeger/Grafana | Generic tracing stack | No LLM-specific views (prompts, tokens, cost); more setup |
| Plain logs | Print / logging module | Can't see the step tree or find the first bad step quickly |

**Why Langfuse:** open source *and* free hosted, works with LangGraph callbacks, and can be self-hosted later — useful to say in an interview about data control.

---

## 8. Pydantic — typed data and validation

**What it is:** Python data classes with **runtime validation** and **JSON-schema generation**.

**How we use it:** input/output models for all 14 tools (T-101); the LLM's tool arguments are validated before guardrails see them; `Decision`, `HandoffContext`, approval requests; API request/response bodies (FastAPI). τ²-bench's own data model is Pydantic too.

| Alternative | Why not |
|---|---|
| `dataclasses` / `TypedDict` | No validation of LLM-produced arguments |
| attrs, msgspec | Fine libraries, but FastAPI, LangChain and τ²-bench all speak Pydantic |

---

## 9. PostgreSQL + psycopg + langgraph-checkpoint-postgres — storage

**What it is:** PostgreSQL is a relational database; **psycopg 3** is the Python driver; **langgraph-checkpoint-postgres** stores LangGraph checkpoints in Postgres.

**How we use it:**
- **Checkpoints:** a paused conversation (waiting for approval) survives a process restart (T-306).
- **Approvals table:** pending / approved / rejected / timed out, reviewer, reason, time-to-decision.
- **Audit log:** every guardrail decision and fraud flag.
- **Idempotency keys** (stretch): `INSERT … ON CONFLICT DO NOTHING` makes duplicate writes impossible.
- **Daily money limits** across conversations.

Runs in Docker on host port **5433**.

| Alternative | Why not |
|---|---|
| SQLite (+ `SqliteSaver`) | Simplest, but single-writer; we want what production would use and concurrent access from API + agent |
| Redis | Great for fast state, weaker for audit queries and durable records |
| In-memory only | Loses paused approvals on restart — breaks the HITL requirement |

---

## 10. Docker Compose — local services

**What it is:** runs containers from a YAML file. **How we use it:** `docker compose up -d` starts Postgres; `--profile local-llm` adds Ollama. **Alternatives:** native installs (version drift, harder to reset), Podman (compatible, less common on dev laptops). **Why:** reproducible on the new laptop with one command.

---

## 11. FastAPI + Uvicorn — the approval API

**What it is:** FastAPI is a Python web framework built on Pydantic type hints; Uvicorn is the server that runs it.

**How we use it:** `GET /approvals?status=pending`, `POST /approvals/{id}/decision` → resumes the paused graph (T-306); automatic interactive docs at `/docs` for the demo.

| Alternative | Why not |
|---|---|
| Flask | No built-in validation or async; more glue |
| Django | Full web framework — far more than 3 endpoints need |
| Litestar | Similar to FastAPI; smaller community |

---

## 12. Telegram Bot API — approvals on the phone (stretch)

**What it is:** Telegram's HTTP API for bots. **How we use it:** `hitl/telegram.py` sends an approval card (action, reservation, amount, passengers, rule and reason, the agent's summary) with **Approve / Reject** buttons that call the same decision path as the API (T-307), and long-polls for presses (no public URL). **Alternatives:** Slack (needs a workspace/app approval), email (no buttons, slow), a small web page (no push notification). **Why:** free, instant push to a phone, good demo moment.

**Changed 2026-12-11:** planned with python-telegram-bot; built on plain httpx instead. The live runtime is synchronous and python-telegram-bot is async-only, so every send would have needed a bridge into its event loop. Four Bot API methods over httpx are simple, and tests fake them with `httpx.MockTransport`. The dependency was removed.

---

## 13. Small utilities

| Tool | What / how we use it | Alternatives | Why |
|---|---|---|---|
| **httpx** | HTTP client: Ollama health check, Telegram, connection checks | requests (sync only), aiohttp (async only) | Both sync and async, good timeouts |
| **python-dotenv** | Loads `.env` into environment variables | pydantic-settings (typed settings), plain env vars | Simple; can move to pydantic-settings if config grows |

---

## 14. Developer tooling

| Tool | What / how we use it | Alternatives | Why |
|---|---|---|---|
| **uv** | Installs deps, `uv.lock`, pins Python 3.12, `uv run …` | pip + venv, Poetry, conda | Much faster, one tool for Python version + deps + running |
| **ruff** | Lint + format (`ruff check`, `ruff format`) | flake8 + black + isort, pylint | One fast tool, one config |
| **pytest** | Unit tests (guardrails, config, split guard), fixtures, `monkeypatch` | unittest | Less boilerplate, the Python standard |
| **Git + GitHub** | Version control, Conventional Commits | GitLab, Bitbucket | Where reviewers look |
| **GitHub Actions** (stretch) | CI: lint, tests, 3-task eval smoke run | GitLab CI, CircleCI | Free, next to the code |

---

## 15. How they fit together in one turn

```
.env ─► python-dotenv ─► config.py ─► LiteLLM ─► Gemini / Ollama
                                         ▲
τ²-bench ─► HalfDuplexAgent wrapper ─► LangGraph graph (ReAct specialists, langchain-core messages)
                                         │ proposed tool call (Pydantic-validated)
                                         ▼
                              Guardrail pipeline (our code) ──► audit log (Postgres via psycopg)
                                         │ NEEDS_APPROVAL
                                         ▼
                              interrupt() + Postgres checkpointer ─► FastAPI / Telegram ─► human
Langfuse wraps every step ─────────────────────────────────────────► trace in the browser
uv · ruff · pytest · GitHub Actions keep it reproducible and tested
```
