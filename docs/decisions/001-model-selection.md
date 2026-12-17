# 001 — Model selection

**Date:** 2026-12-08 · **Status:** accepted · **Revisit:** when the new laptop (local models) arrives, or if free-tier quotas change.

## Context

- Budget is **$0**: free tiers or local models only.
- τ²-bench needs models that do **reliable tool calling** over a long prompt (policy + 14 tools + multi-turn history).
- One τ² conversation ≈ 10–36 messages → 5–20 LLM calls for the agent **and** as many for the simulated customer.
- Gemini free-tier quotas are **per model per day** (e.g. `gemini-flash-latest` allowed only 20 requests/day on 2026-11-21).
- The experiments compare **architectures** (single agent vs multi-agent vs + guardrails), so the model must stay **fixed** across them.

## Roles and choices

| Role | Model | Why |
|---|---|---|
| **Agents** (baseline, coordinator, both specialists) | `gemini/gemini-3.5-flash-lite` | Free, tool calling verified (2026-12-08), larger daily quota than non-lite models. **Versioned name** — `*-latest` aliases silently move to new models (`gemini-flash-latest` jumped to 3.8), which would break comparability. A cheaper model also makes the guardrails' effect *more* visible. |
| **Simulated customer** (τ² user) | `gemini/gemma-4-31b-it` | Different quota pool from the agent, so both fit in a day. Open-weights family, so the same simulator can later run locally. **Never change it between experiments** — a different customer changes the score. |
| **Final eval runs** | same as agents | Architecture is the variable, not the model. Optional extra experiment if quota allows: re-run Exp 3 with `gemini/gemini-3.5-flash` (stronger, non-lite) to show the design holds on a better model. |
| **Grading judge** | none — `--communicate-scorer substring` | τ²'s default semantic judge needs an OpenAI key. Substring scoring is free and deterministic. |
| **Input checks** (prompt injection / fraud signals) | none — rules in code first | Deterministic, free, testable. Add a small classifier model only if the red-team set shows rules miss too much. |
| **Local (new laptop)** | e.g. `ollama_chat/qwen3:14b` agent + local or Gemini simulator | See `docs/local-models.md`. Re-run the baseline before comparing — never compare a Gemini run with a local run. |

All settings are `.env` only (`DEV_MODEL`, `USER_SIM_MODEL`, `EVAL_MODEL`, temperature 0) via `airline_agents/config.py`.

**Changed 2026-12-17:** Google's free `gemma-4-31b-it` was overloaded for over 12 hours, so the practice
runs use `gemini/gemini-3.1-flash-lite` as the simulated customer, for all three versions. The 22
earlier conversations used Gemma and are not mixed in.

## Availability check (2026-12-08, one tool-calling request each)

| Model | Result |
|---|---|
| gemini-flash-lite-latest | ✅ tool call, 4.8 s |
| gemini-3.5-flash-lite | ✅ tool call, 9.7 s |
| gemini-3.1-flash-lite | ✅ tool call, 54.6 s (slow) |
| gemini-3.5-flash | ✅ tool call, 2.4 s |
| gemini-3.6-flash | ✅ tool call, 2.8 s |
| gemini-flash-latest / gemini-3.7-flash | ❌ timeout |
| gemini-pro-latest | ❌ no free quota |
| gemma-4-31b-it | ✅ tool call, 5.5 s |
| gemma-4-26b-a4b-it | ❌ 503 overloaded |

Re-check any time with `uv run python scripts/check_connections.py`.

## Alternatives considered

- **Claude / OpenAI** — strongest tool use, but no free API tier.
- **gemini-flash-latest / pro** — too little (or no) free quota for multi-turn evals.
- **Local only (this machine)** — 15 GB RAM, no GPU: 7–8B models are slow and weak at tool calling, so scores would measure the model, not the design.
- **Groq / OpenRouter free models** — viable fallback via LiteLLM (`groq/…`, `openrouter/…`) if Gemini quotas tighten; not needed now.

## Consequences

- Absolute scores will be lower than frontier-model leaderboards; the README reports them as *relative* improvements with the model named.
- Daily quota limits eval size → run task subsets per day; full 50 × k=5 runs are spread over days (or done locally).
- Record model name + date in every report in `evals/reports/`.
