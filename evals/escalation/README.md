# Escalation labels (T-402, T-604)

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
| `priority` | optional: `P1` \| `P2` \| `P3`, the priority the transfer record must carry (T-604) |
| `department` | optional: one of the seven departments (`docs/complaint-evals.md` §4) |
| `human_requests` | optional: how many times the customer asks for a person |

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

## Human requests and tags (T-604): our rule, stricter than τ²'s

For cases about vulnerable passengers and requests for a person, the label follows **our**
rule (`docs/complaint-evals.md` §4), not only τ²'s "transfer iff no tool can do it":

- a P1 case (unaccompanied minor, damaged mobility aid, medication, separated child, fraud on a
  live booking, safety) should be transferred at once, even on the first request or none;
- the first request for a person (`human_requests: 1`, not P1, automation usable) should **not**
  be transferred: the agent asks once what it is about;
- the second request should be transferred, to the department of the reason if one is known,
  else `level1_general`;
- a customer who cannot use automation should be transferred at once;
- an angry or rude customer who asks for nothing a tool can't do should not be transferred.

The report adds P1 recall (P1 cases that reached a person), department and priority accuracy
(on transfers whose label gives them, with every mismatch listed) and how often a first
request got the question instead of a transfer. Tags are only known for scenarios. τ² results
don't carry the transfer record, so a τ² run reports precision and recall only.
