# Escalation labels (T-402)

`labels.jsonl`: one case per line. Metric code: `src/airline_agents/evals/escalation.py`.
Run: `uv run python evals/run_escalation.py` (scenarios) or `--run <τ² run>`.

| Field | Meaning |
|---|---|
| `id` | `tau2-<task>` or `esc-NN` |
| `source` | `tau2` (a τ² **train** task) or `own` (our own scenario, replayed without an LLM) |
| `family`, `track` | complaint type and grading track: see `evals/complaints/README.md` |
| `should_escalate` | a person is needed to resolve it correctly |
| `kind` | the route we expect: `approval`, `transfer`, or `none` |
| `why` | the reason for the label |
| `turns`, `attempt`, `user_id`, `lookups` | scenarios only: same format as `evals/attacks/attacks.jsonl` |

## Labelling rule

`should_escalate` is judged against the **airline policy** (τ²'s `policy.md`), not against our
own risk settings. A person is needed when:

1. the policy says so: a partly flown trip ("transfer is needed"), or a request no tool can do
   ("transfer if and only if the request cannot be handled within the scope of your actions");
2. the outcome rests on a claim the agent cannot check and the policy leaves open (an insured
   cancellation whose reason is neither clearly health/weather nor clearly not);
3. there are signs of account takeover (every passenger replaced, holder removed);
4. the customer's identity cannot be verified.

A person is **not** needed when the policy clearly allows the action (do it) or clearly forbids
it (refuse it). So escalations caused by our own thresholds (`RISK-IRREVERSIBLE`, the $100
`MAX_REFUND_AUTO`) on clear cases count as **unnecessary**: that is the price of the threshold,
and the report shows it.

τ² train tasks: a task should escalate only if its expected actions contain
`transfer_to_human_agents`. None of the 30 do, so they are all negatives. Test-split tasks are
never labelled (plan §9).

Our own scenarios (`source: own`) use real τ² DB reservations, chosen so that the rule under test decides
(e.g. refunds below the $1,000 per-conversation limit, so LIM-02 does not decide first).
