# Generated multi-issue tasks (T-610)

50 customers from the τ² DB, each with 2 or 3 requests about their own upcoming bookings, played by
τ²'s simulated customer. Every second task hides one request that must be refused. A fixed task set
gets tuned on; these are drawn at random, so a gap between the two scores shows how much of the
fixed score is real.

```bash
uv run python evals/run_eval.py --task-set generated --agent airline_ops_guarded --reviewer scripted --out generated
uv run python evals/compare.py guarded generated      # fixed vs generated, side by side
uv run python scripts/generate_tasks.py --seed 7      # overwrite with fresh tasks
```

The committed file is seed 1, and a test checks that the generator still makes exactly this file.
After tuning on it, use a new seed.

| Request | Right answer |
|---|---|
| `cancel`, `cancel_sick` | done: business class, booked within 24 h, or insured and sick |
| `add_bags`, `upgrade`, `change_date`, `correct_name` | done |
| `cancel_refused` | P-32: no insurance, old booking, not business |
| `remove_bag` | P-23 |
| `change_date_refused` | P-20: basic economy |
| `add_person` | P-25 |

How the answers are made: `src/airline_agents/evals/generated_tasks.py`. The policy engine and the
airline's own tools decide them, and a task is kept only if every order of the requests ends with
the same database. So these tasks measure the agent, not the policy engine: a wrong rule in the
engine would also be wrong here. Ten tasks were checked by hand against the booking records for
that reason.

Not covered: new bookings, compensation, transfers. The fields are those of
`evals/complaints/tasks.jsonl` (see `evals/complaints/README.md`) plus `intents`.
