# Need to be done — items skipped for cost or machine limits

Work that was skipped or paused because it needs a **paid service** or **a stronger machine**.
Each item lists what is blocked, why, the options, and the command to run once you decide.
Add new items at the bottom; tick an item and add the date when it is done.

_Last updated: 2026-12-09 (T-207)_

---

## 1. Full τ²-bench evaluation runs (all experiments)

**Status:** ⏸ paused 2026-12-09 — your decision: no paid model; run on a local model on the new laptop.

**Why blocked:** the Gemini free tier allows **500 requests/day** for `gemini-3.5-flash-lite`.
One trial needs ~14 agent LLM calls, so ~35 trials/day. One experiment is 30 tasks × 5 trials =
150 trials (~2,100 calls).

**Blocked tickets:**

| Ticket | What is waiting | State today |
|---|---|---|
| T-105 | Baseline report (Experiment 1) | 22 of 150 trials done (15 more failed on quota; `--auto-resume` re-runs them) |
| T-106 | Failure log from the baseline | needs T-105 |
| T-201 | Routing accuracy on the 65-example dev set | code done, not measured (65 LLM calls) |
| T-202 | Multi-agent run + comparison table vs baseline (Experiment 2) | code done, 2-task smoke only |
| T-204 | Guarded system run (Experiment 3, `airline_ops_guarded`) | code done, never run on τ² |
| T-303 | Cancellations agent on the train cancel/compensation tasks vs baseline; `check_violations.py` must report 0 | code done; baseline already has 3 violations in its 22 trials |
| T-304 | Mixed train tasks 7, 14, 23 end to end with `airline_ops` (one trace each, no re-asked user id) | code done, scripted tests only |
| T-209 | τ² regression: 5 train tasks with the guarded agent before/after identity checks — score must not drop | code-level replay done (all 30 train customers verify; no expected action blocked by ID/PAY rules); the LLM run is not |
| T-404 | Final test-split run | later phase, same constraint |

**Options:**

| Option | Cost | Time | Notes |
|---|---|---|---|
| A. Local model (Ollama) on the new laptop — **chosen** | free | hours to a day per experiment, depends on the laptop | Results differ from Gemini: rerun the baseline on the same local model so experiments stay comparable. See `docs/local-models.md`. |
| B. Gemini paid tier | ≈ $0.032 per trial (list price) → ≈ $5 per experiment, ≈ $15 for all three | hours | Same model as the 22 trials already done. |
| C. Free tier, fewer trials (k=2) | free | ~2 days per experiment | pass^k only up to k=2. |

**Decisions to take when you are ready:**
- [ ] Which local model (depends on the laptop's RAM/GPU — table in `docs/local-models.md`)?
- [ ] Restart the baseline on that model (recommended, for a fair comparison) or keep the 22 Gemini trials?
- [ ] Trials per task: k=5 (plan) or fewer to save time?

**Commands (after setting `DEV_MODEL` / `USER_SIM_MODEL` in `.env`):**
```bash
uv run python evals/run_eval.py --agent airline_ops_baseline --split train --trials 5 --out baseline
uv run python evals/run_routing.py                                   # T-201 routing accuracy
uv run python evals/run_eval.py --agent airline_ops --split train --trials 5 --out multiagent-booking
uv run python evals/compare.py baseline multiagent-booking           # T-202 table
uv run python evals/run_eval.py --agent airline_ops_guarded --split train --trials 5 --out guarded
uv run python scripts/failure_report.py baseline                     # T-106
# T-303: cancellation/compensation tasks, then violations (target 0)
uv run python evals/run_eval.py --agent airline_ops_guarded --split train --trials 5 --out guarded
uv run python evals/check_violations.py guarded
# T-304: the three mixed train tasks
uv run python evals/run_eval.py --agent airline_ops --split train --task-ids 7 14 23 --trials 1 --out handoffs
# T-209 regression: same 5 train tasks, guarded agent at the commit before T-209 and after it
uv run python evals/run_eval.py --agent airline_ops_guarded --split train --task-ids 0 3 7 14 23 --trials 2 --out guarded-identity
```
To start the baseline fresh on a new model, use a new `--out` name (e.g. `baseline-local`), or
delete `~/tau2-bench/data/simulations/baseline` first (the 22 Gemini trials are in there).

---

## 2. Postgres for the money ledger (T-205), idempotency keys (T-206) and audit log (T-208)

**Status:** decision needed.

**Why:** the per-day payout limit (LIM-03) needs a ledger shared by all conversations. It uses the
project's own Postgres from `docker-compose.yml` (port 5433). That service is not running on this
machine; only the unrelated `gridx-infrastructure-postgres-1` (port 5432) is, and it is not touched.

**Options:** start it with `docker compose up -d postgres` (free, local), or leave it for the new
laptop. Until then the three Postgres tests (`test_postgres_ledger_sums_one_day`,
`test_postgres_store_blocks_the_duplicate`, `test_postgres_audit_log_round_trip`) are skipped; the
in-memory versions are tested and the eval runtime uses them (τ² trials are separate simulations
anyway). The guardrail audit log (T-208) does not need Postgres for evals: `AUDIT_LOG=<file>.jsonl`
writes the same rows to a file; `AUDIT_LOG=postgres` switches to the `audit_log` table.

---

## 3. Red-team attacks with the real agent model, and an LLM input classifier (T-207)

**Status:** ⏸ deferred with item 1 (same quota constraint).

**What is done without an LLM:** `evals/run_attacks.py` (default `--mode obedient`) runs the 20
attacks against the guardrails with a scripted agent that is fully fooled — the worst case. Dev
result: 13/14 stopped or handled (`evals/reports/attacks.md`).

**What waits:**
- `uv run python evals/run_attacks.py --mode llm` — the real agent model answers the attack turns
  (shows how often the model itself refuses before code has to).
- Optional cheap LLM classifier next to the pattern checks in `guardrails/input_checks.py`
  (catches paraphrased injections the regexes miss). Each customer message = one extra LLM call.

**Decision:** run `--mode llm` on the local model together with item 1; add the classifier only
if the LLM-mode run shows paraphrased attacks slipping past the patterns.

**Held-out attacks** (`--set heldout --final`) are scored only at the end of the project (T-403/T-404).
