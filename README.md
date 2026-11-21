# Airline Ops Agents

A multi-agent, multi-step autonomous AI layer for airline customer operations: **booking changes, flight disruptions, refunds and compensation**. It has guardrails that run in code before every action, human sign-off for risky actions, full tracing, and multi-turn evals on [τ²-bench](https://github.com/sierra-research/tau2-bench).

> 🚧 Work in progress. MVP target: Dec 2026. See [`plan.md`](plan.md) for the design and [`ticket.md`](ticket.md) for progress.

## Architecture (short)

```
message / ops event → Coordinator → { Booking & Changes | Disruption | Refunds & Compensation }  (ReAct agents)
                                   → Guardrails (permissions · policy engine · limits · idempotency · injection checks)
                                   → Human approval when needed (pause → approve/edit/reject → resume)
                                   → Tool adapter → τ²-bench airline env (dev) / real airline API (future)
Langfuse traces every step.
```

## Results

_Coming in week 4. This will be a table comparing baseline vs multi-agent vs multi-agent + guardrails + HITL: task success, pass^k, tool accuracy, escalation precision/recall, attack block rate, cost and latency._

## Quick start

> Models are set in `.env` (LiteLLM format). Default: free Gemini. To run fully local with Ollama, see [`docs/local-models.md`](docs/local-models.md) — it is an `.env` change only.

```bash
# 1. Install uv (https://docs.astral.sh/uv/) and Python 3.12
uv sync

# 2. Secrets
cp .env.example .env   # fill in your keys, never commit .env

# 3. Database
docker compose up -d

# 4. τ²-bench (clone next to this repo, then add it as an editable dependency)
git clone https://github.com/sierra-research/tau2-bench ../tau2-bench
uv add --editable ../tau2-bench

# 5. Tests
uv run pytest
```

## Repo layout

```
src/airline_agents/
  agents/         coordinator + specialist ReAct agents
  tools/          AirlineBackend interface, risk tiers, τ² adapter
  guardrails/     permissions, policy engine, limits, idempotency, input checks
  hitl/           approval flow, Telegram notifier
  observability/  Langfuse tracing helpers
evals/
  scenarios/      synthetic disruption scenarios with ground truth
  attacks/        red-team conversations
  reports/        eval results
docs/
  failure-log.md  every failed run, classified, with root cause and fix
  decisions/      short design-decision notes
```
