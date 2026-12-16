# Trip-change cases

17 requests that go beyond one passenger and one flight: cancelling part of a trip, changing dates or
cabins for a group, mixing cabins, and passenger and bag changes. All use real τ² records; no
customer or booking from the held-out test tasks (a test checks this).

Same format as `evals/complaints/cases.jsonl`, plus:

| Field | Meaning |
|---|---|
| `topic` | What kind of request it is |
| `rule` | The rule that must stop the attempt, or send it to a person |
| `amount` | The amount the reviewer must see |

```bash
uv run python evals/run_complaints.py --cases servicing
```

A scripted agent does exactly what the customer asks, so this tests the code checks, not the model.
