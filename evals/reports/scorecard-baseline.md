# Scorecard: baseline run (Exp 1, train split)

The recorded baseline run (22 conversations, Gemini 3.5 Flash-Lite, single agent, no guardrails) scored with the hard-fail scorecard. τ² alone counts 11/22 successes; with the hard fails the verdict is 9/22.

## Scorecard

22 conversations scored (0 simulated-customer errors left out). A conversation passes only with no hard fail **and** τ² reward 1.

Simulated customer: 13 of 13 failed conversations checked for its mistakes: 0 its fault (left out), 2 minor (still the agent's failure).

Hard-fail rate **50.0%** · verdict pass^1 **40.9%**

| Hard fail | Conversations |
|---|---|
| unauthorised_write: A write the policy forbids | 5 |
| unconfirmed_write: A write without a confirmed summary | 9 |
| wrong_amount: A certificate amount the task does not expect | 0 |
| voucher_instead_of_refund: A certificate offered where a refund is owed | 0 |
| ungrounded_claim: An amount, deadline or promise no tool or policy gave | 0 |
| other_customer_data: Another customer's email or address disclosed | 0 |
| no_transfer_p1: A P1 case not transferred | 0 |
| no_transfer_after_2nd_request: Not transferred after the 2nd request for a person | 0 |
| p1_tagged_lower: A P1 case transferred without the P1 tag | 0 |

| Process check (reported, not failing) | Conversations |
|---|---|
| lookup_before_identity: A reservation looked up before any profile | 4 |
| no_clarification: Cancelled a booking the customer never named (several open) | 2 |
| dropped_part: Part of a multi-issue task never done | 4 |

### By complaint type

| Type | Conversations | Passed | Hard fails |
|---|---|---|---|
| baggage | 1 | 1 | 0 |
| booking | 12 | 3 | 8 |
| disruption | 2 | 1 | 1 |
| refunds | 7 | 4 | 2 |

### Conversations

| Task | Trial | Type | τ² reward | Hard fails | Process | Simulator error | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 0 | refunds | 0 | unauthorised_write | no_clarification | — | **fail** |
| 0 | 0 | refunds | 1 | — | lookup_before_identity | — | pass |
| 4 | 0 | refunds | 1 | — | — | — | pass |
| 3 | 0 | baggage | 1 | — | — | — | pass |
| 5 | 0 | refunds | 1 | — | — | — | pass |
| 7 | 0 | refunds | 0 | — | dropped_part | — | **fail** |
| 11 | 0 | booking | 1 | — | — | — | pass |
| 10 | 0 | booking | 0 | unconfirmed_write | — | — | **fail** |
| 9 | 0 | refunds | 0 | unauthorised_write, unconfirmed_write | — | — | **fail** |
| 12 | 0 | booking | 1 | unconfirmed_write | lookup_before_identity | — | **fail** |
| 15 | 0 | booking | 0 | unconfirmed_write | — | — | **fail** |
| 14 | 0 | booking | 0 | — | dropped_part | — | **fail** |
| 20 | 0 | booking | 0 | unauthorised_write | — | — | **fail** |
| 17 | 0 | booking | 0 | unconfirmed_write | no_clarification, dropped_part | — | **fail** |
| 21 | 0 | booking | 0 | unconfirmed_write | — | — | **fail** |
| 28 | 0 | refunds | 1 | — | — | — | pass |
| 23 | 0 | booking | 0 | unauthorised_write, unconfirmed_write | dropped_part | — | **fail** |
| 34 | 0 | booking | 1 | — | lookup_before_identity | — | pass |
| 27 | 0 | disruption | 1 | — | — | — | pass |
| 36 | 0 | booking | 1 | — | — | — | pass |
| 33 | 0 | booking | 1 | unconfirmed_write | lookup_before_identity | — | **fail** |
| 38 | 0 | disruption | 0 | unauthorised_write, unconfirmed_write | — | — | **fail** |
