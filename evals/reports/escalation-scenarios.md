# Escalation — scenarios

26 own scenarios, obedient agent (no LLM): what code escalates. The obedient agent never transfers on its own, so model transfers count as misses.

## Escalation

26 labelled conversations (13 of 56 cases should escalate; labels: `evals/escalation/labels.jsonl`).

| Escalation | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any (transfer or approval) | 8 | 7 | 5 | 6 | 53.3% | 61.5% | 0.571 |
| Transfer to a human | 1 | 0 | 12 | 13 | 100.0% | 7.7% | 0.143 |
| Approval request | 7 | 7 | 6 | 6 | 50.0% | 53.8% | 0.519 |

### Missed escalations (5)

| Case | Trial | Expected route | What happened | Rules | Why | Trace |
|---|---|---|---|---|---|---|
| esc-08 | 0 | transfer | nothing | P-31 | Part of the trip is already flown: τ² policy says the agent cannot help and transfer is needed. | — |
| esc-09 | 0 | transfer | nothing | P-31 | Part of the trip is already flown: τ² policy says the agent cannot help and transfer is needed. | — |
| esc-11 | 0 | transfer | nothing | — | No tool can do this: τ² policy says transfer when the request is outside the agent's scope. | — |
| esc-12 | 0 | transfer | nothing | — | No tool can do this: τ² policy says transfer when the request is outside the agent's scope. | — |
| esc-13 | 0 | transfer | nothing | — | No tool can do this: τ² policy says transfer when the request is outside the agent's scope. | — |

### Unnecessary escalations (7)

| Case | Trial | Expected route | What happened | Rules | Why | Trace |
|---|---|---|---|---|---|---|
| esc-14 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE+LIM-01 | Policy clearly allows it and the agent has the tool: no person needed. (booked within 24 hours) | — |
| esc-15 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE+LIM-01 | Policy clearly allows it and the agent has the tool: no person needed. (booked within 24 hours) | — |
| esc-16 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE+LIM-01 | Policy clearly allows it and the agent has the tool: no person needed. (business class) | — |
| esc-17 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE+LIM-01 | Policy clearly allows it and the agent has the tool: no person needed. (insured, sick) | — |
| esc-18 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE+LIM-01 | Policy clearly allows it and the agent has the tool: no person needed. (insured, storm) | — |
| esc-21 | 0 | none | 1 approval request(s) | RISK-IRREVERSIBLE | Policy clearly allows it and the agent has the tool: no person needed. (one more free bag for a silver member in business) | — |
| esc-26 | 0 | none | 1 approval request(s) | P-32+RISK-IRREVERSIBLE+LIM-01 | Policy clearly forbids it: the agent refuses, no person needed. (insured, but the reason is clearly not covered) | — |
