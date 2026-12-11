# 002 — Architecture: coordinator + two specialists with handoffs, guardrail pipeline outside the LLM

**Date:** 2026-12-09 · **Status:** accepted · Full design: [../architecture.md](../architecture.md)

## Context
- Agents take irreversible, money-moving actions (cancel, refund, certificate, booking charges).
- τ²-bench's tools don't enforce cancellation, modification or compensation rules; its orchestrator executes whatever tool call the agent returns.
- τ² airline: 50 tasks, 24 need no write; booking/changes dominate writes; 4 tasks mix booking and cancellation.
- Budget: free-tier LLM quota → every extra LLM call per turn costs eval capacity.

## Decision
1. **Coordinator routes once**, then the chosen specialist stays active; specialists **hand off** to each other with a `HandoffContext` (max 2 handoffs per customer turn, no ping-pong).
2. **Two specialists**: Booking & Changes; Cancellations & Compensation. Each holds only its own write tools and its policy sections.
3. **Guardrail pipeline in code** sits between a proposed tool call and its execution: permissions → identity/ownership → lookup-before-write → policy engine → payment rules → limits → confirmation gate → fraud signals. BLOCK feeds the reason back to the model; NEEDS_APPROVAL goes to HITL.
4. **One graph, two runtimes**: in evals τ²-bench executes tools and a scripted reviewer approves; live, our executor runs tools via `AirlineBackend` and humans approve via `interrupt()` + API.
5. **Experiments are configuration switches** on the same code (baseline graph / multi-agent / + guardrails + HITL).

## Consequences
- Blocked actions never reach the DB, in evals or live.
- Our agent must be registered in-process (τ²-bench has no plugin loading) → `scripts/run_tau2.py` registers it and calls τ²-bench directly.
- The τ² wrapper must turn graph pauses into one `AssistantMessage` per turn — the riskiest piece of glue; test it first with a fake orchestrator.
- Routing errors and handoff failures are new failure modes — measured, not assumed away.

## Alternatives
Single agent (kept as baseline) · supervisor re-routing every turn · free swarm · plan-and-execute · prompt-only guardrails · more specialists. Reasons in architecture.md §8.
