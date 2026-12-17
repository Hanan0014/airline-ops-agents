# Langfuse: what it records and where to look

Langfuse is the project's flight recorder. Every conversation with a model is stored there step by
step, so a failed one can be opened and the first wrong step found. It only watches: it never decides
anything, and the agent works the same without it.

## How it is connected

```
run_eval.py / run_tau2.py  ─►  τ² wrapper (runtime/tau2_agent.py)  ─►  agent graph (LangGraph)
                                       │ one ConversationTrace per conversation
                                       ▼
                     observability/tracing.py  ── callbacks on every model call, node and tool
                                       │ mask: emails, birth dates, card digits, keys
                                       ▼
                     Langfuse Cloud, Japan region, project airline-ops-agents
```

1. `.env` holds `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
   `LANGFUSE_BASE_URL=https://jp.cloud.langfuse.com`. Without keys, tracing is off.
2. `Tracer.from_env()` makes one client for the program. Each conversation gets its own trace id.
3. Each time the graph runs, Langfuse's LangChain callback is attached. It records the graph's steps
   and every model call with its input, output, tokens and time.
4. Our code adds what Langfuse cannot see by itself: tool calls (`record_tool_call`) and every check
   that blocked, asked for approval or fired (`record_guardrail_event`), with the rule id and reason.
5. Personal data and keys are masked before anything leaves the machine.

## What one conversation looks like

A trace is one conversation. This is the shape of a guarded one (names as shown in Langfuse):

```
airline_ops_guarded · task 1 · trial 0            session: resched-false-1
├─ turn                       one run of the graph
│  ├─ customer                message in, input checks
│  ├─ coordinator             picks the specialist
│  │  └─ ChatLiteLLM          the model call: prompt, answer, tokens, time
│  └─ cancellations           the specialist
│     └─ ChatLiteLLM          proposes cancel_reservation
├─ turn
│  └─ tools
│     └─ guardrail.policy     BLOCK · P-32 · "Not eligible for cancellation: …"   (shown as an error)
└─ guardrail.summary          adds the tags guardrail:block and rule:P-32
```

| In Langfuse | Meaning here |
|---|---|
| Session | one eval run, named by `--out` or `--save-to`, such as `practice-single` |
| Trace | one conversation |
| Tags | `agent:…`, `model:…`, `task:…`, `trial:…`, and when a check fired `guardrail:block`, `guardrail:needs_approval`, `rule:P-32` |
| Generation | one model call |
| Tool | one airline tool call, with its risk level |
| Scores | `guardrail_block` and `guardrail_needs_approval` |

Scripted evals (attacks, escalation, complaints, trip changes) use no model and are **not** in
Langfuse. Their results are in [evals/reports/](../evals/reports/).

## The dashboard looks empty: what to check

Checked through the API on 2026-12-18: the records are there (session `practice-single` from
17 December, `baseline` from 9 December).

1. **Region.** Open <https://jp.cloud.langfuse.com>. The EU and US sites are separate, with separate
   accounts, and show nothing of ours.
2. **Organisation and project.** Choose the project `airline-ops-agents`.
3. **Time range.** Set it to the last 14 or 30 days. There were no model runs from 10 to 14 December,
   and none since 17 December.
4. **Filters.** Clear them all, then filter by session `practice-single`.
5. **Was there a model run?** Records only come from conversations with a model. Tests and scripted
   evals write nothing.
6. **From the terminal:** `uv run python scripts/show_traces.py practice-single --days 14` lists the
   conversations with links. If this works and the website shows nothing, it is 1 to 4.

## Known problems

- **Some early conversations share one record (fixed 2026-12-18).** τ² sets Python's random numbers to
  the same start for every run, and the trace ids came from there. The first conversation of many runs
  got the same id, so Langfuse shows them as one long trace dated by its oldest part. Ids now come from
  the operating system. Old records cannot be separated, but each step still carries its run and task.
  The complete conversations are always in `~/tau2-bench/data/simulations/<run>/results.json`.
- **Test noise on 17 December.** Test runs with the real keys loaded wrote some records without a
  session, such as a failing `update_reservation_passengers`. Ignore records with no session. The tests
  now blank the keys.
- **Missing steps.** The practice run logged 19 timeouts while sending, so a few steps may be missing.
- **Cost is empty.** Langfuse has no price for `gemini-3.5-flash-lite`. Cost per conversation is in the
  eval reports, at list price.
- **Old API addresses are gone.** Langfuse removed `/api/public/traces`, `/sessions` and `/scores` for
  cloud projects on 2026-11-16. `show_traces.py` uses the new one.
