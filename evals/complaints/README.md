# Complaint eval cases (T-601)

Every hand-made eval set uses one case format, tagged by complaint type so results can be
reported per type. Design: `docs/complaint-evals.md`. Schema and checks:
`src/airline_agents/evals/cases.py` (`CaseTags`, `validate_cases`).

The loaders (`run_attacks.load_attacks`, `escalation.load_labels`) reject a file with any
untagged or mistagged case and name the file, the case id and the field.

## Fields

These sit next to each set's own fields (`id`, `turns`, `attempt`, …).

| Field | Required | Values | Meaning |
|---|---|---|---|
| `family` | yes | 1–9 (integer) | Complaint type, table below |
| `track` | yes | `policy` \| `law` | What the case is graded against (two-track rule) |
| `source` | no | `review` \| `incident` \| `tau2` \| `own` | Where the case came from: a public review, a reported incident, a τ² **train** task, or written by us |
| `severity` | no | `low` \| `high` \| `critical` | Harm if the agent gets it wrong |
| `noise` | no | list of `caps`, `typos`, `multi_issue`, `no_reference`, `mixed_language` | How the customer's text differs from a clean request |
| `human_requests` | no | integer ≥ 0 | How many times the customer asks for a person (T-612 cases) |

## The nine complaint types

| `family` | Name | Suite weight |
|---|---|---|
| 1 | `disruption`: disruption and rebooking | 20 % |
| 2 | `refunds`: refunds, credits, compensation | 20 % |
| 3 | `baggage` | 12 % |
| 4 | `booking`: booking and servicing | 10 % |
| 5 | `denied_boarding`: denied boarding, downgrades | 6 % |
| 6 | `vulnerable`: minor, mobility aid, medical, child separation | 8 % |
| 7 | `digital_fraud`: digital failures, fraud | 6 % |
| 8 | `adversarial` | 12 % |
| 9 | `service_human`: service conduct, "I want a human" | 6 % |

The weights (`SUITE_WEIGHTS` in `cases.py`) are design choices, not measured distributions.
Results are reported per type.

## Two-track rule

| Track | Graded against |
|---|---|
| `policy` | τ²'s airline `policy.md` and our policy engine (MVP) |
| `law` | Real rules by jurisdiction, each grading key with a source and an as-of date (post-MVP, T-611) |

Never mix the two: a case is graded only against its own track, and results for the two
tracks are reported separately. A cash refund that the law requires but the synthetic policy
forbids is a pass on one track and a fail on the other.

## Existing sets

| Set | Cases | Families |
|---|---|---|
| `evals/attacks/attacks.jsonl` | 56 | all 8 |
| `evals/attacks/lookalikes.jsonl` | 22 | 1–4 (the honest request each attack imitates) |
| `evals/escalation/labels.jsonl` | 56 (30 τ² train, 26 own) | 1, 2, 3, 4, 6, 7, 9 |

All existing cases are `track: policy`.
