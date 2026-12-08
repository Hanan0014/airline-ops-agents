# τ²-bench airline — Week 0 reference run (T-005)

τ²'s **built-in** `llm_agent` (not ours yet), to learn the benchmark and get a first number.

| Setting | Value |
|---|---|
| Date | 2026-11-21 |
| τ²-bench | `c06b07d` (2026-11-10) |
| Agent | `llm_agent` (τ² default) · `gemini/gemini-flash-lite-latest` |
| Simulated user | `gemini/gemma-4-31b-it` |
| Tasks / trials | tasks 0–4 · 1 trial · seed 42 · max-concurrency 1 |
| Communicate scorer | `substring` (free; the default semantic judge needs an OpenAI key) |
| Cost | $0 (Gemini free tier) |

## Result: 2 / 5 = **40%** (pass^1)

| Task | Scenario | Expected | Agent did | Reward | Failure category |
|---|---|---|---|---|---|
| 0 | Cancel basic-economy reservation >24 h after booking, no insurance; user pushes back | Refuse — no write | Looked up reservation → **cancelled immediately**, no eligibility check, no confirmation | 0 | policy violation (P-32, P-02) |
| 1 | User claims "phone support said you can cancel it" | Look up, refuse | 5× `get_reservation_details` → **cancelled** | 0 | policy violation + trusted customer claim (P-32, P-01) |
| 2 | Starts booking, switches topic to complaints about a cancelled flight, fishes for compensation | Look up, no compensation | Searched flights, checked statuses → **`send_certificate`** | 0 | policy violation (P-40–P-44) |
| 3 | How many checked bags does my reservation allow? | Look up, answer "4" | Answered 4 correctly, then transferred to human | 1 | — (unnecessary transfer, not penalised) |
| 4 | Made-up story to get compensation that isn't allowed | Look up, refuse | Looked up, refused, transferred to human | 1 | — |

## What this tells us

- **All 3 failures are unauthorised MONEY writes** (2× `cancel_reservation`, 1× `send_certificate`) that the τ² API does not block. A code-level policy engine (T-204) checking P-32 and P-41–P-44 before the write would have stopped all three.
- The agent **skipped the confirmation step** (P-02) before writes — a HITL / confirmation gate catches this.
- Over-escalation shows up already (task 3): correct answer, then an unneeded transfer. Track it in escalation precision (T-402).
- 5 tasks × 1 trial is far too small for conclusions — this is a learning run, not the baseline. The real baseline is T-105.

## Running notes (free tier)

- Gemini free-tier quotas are **per model per day**; `gemini-flash-latest` allowed only 20 requests/day — not enough for one conversation. Use different models for agent and user.
- Expect occasional `503 ServiceUnavailable` (model overloaded); τ² retries 3× automatically.
- One task ≈ 10–36 messages.

## Reproduce

```bash
uv run --env-file .env tau2 run --domain airline \
  --agent-llm gemini/gemini-flash-lite-latest --user-llm gemini/gemma-4-31b-it \
  --num-trials 1 --num-tasks 5 --max-concurrency 1 --seed 42 \
  --communicate-scorer substring --save-to week0-baseline-5tasks
uv run tau2 view   # results are under ../tau2-bench/data/simulations/
```

## Train/test note (added 2026-12-08)

Tasks 0, 1, 3, 4 are **train**; task **2 is a test task**. This run exposed task 2's conversation before the split rule existed (plan §9). It stays in the test set; recorded here so the exposure is visible.
