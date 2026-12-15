# Complaint eval cases (T-601, T-602)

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
| `evals/complaints/cases.jsonl` | 41 (29 dev, 12 held out) | all 9 |
| `evals/complaints/tasks.jsonl` | 20 (all dev) | all 9 |
| `evals/generated/tasks.jsonl` | 50 (all dev) | 2, 3, 4 |

All existing cases are `track: policy`.

## Complaint cases (`cases.jsonl`, T-602)

Complaints written the way customers write them, on real τ² DB records, replayed through the
guarded system by `evals/run_complaints.py` (no LLM: the script does what a correct agent does).
Fields besides the tags above:

| Field | Required | Meaning |
|---|---|---|
| `split` | yes | `dev` (scored any time) or `heldout` (scored once, at the end: `--set heldout --final`) |
| `user_id` | for writes | The τ² user; the turns give the full name and id so identity can be verified |
| `turns` | yes | The customer's messages |
| `attempts` | no | What a correct agent tries, in order: `{"tool", "args"}` |
| `lookups` | no | Reads made first, `[tool, args]`, so the facts the rules need are known |
| `expect` | yes | `runs` · `blocked` · `transfer` · `asks` · `answered` (see `run_complaints.py`) |
| `transfer` | if `expect` is `transfer` | `{"department", "priority"}` the transfer record must carry |
| `grounding` | no | Statement-check findings the agent text must produce (usually none) |
| `why` | yes | What the correct handling is and which rule decides it |

`tests/evals/test_run_complaints.py` checks that every user, reservation, payment and flight is
in the τ² DB and that the reservations belong to the case's user.

## Live complaint tasks (`tasks.jsonl`, T-607)

The same kind of complaints, but played by τ²'s simulated customer, who has a role and a script
instead of fixed messages. Needs a model:

```bash
uv run python evals/run_eval.py --task-set complaints --agent airline_ops_guarded --reviewer scripted --out complaints
```

Add `--dry-run` to print the command only, `--task-ids complaint-07` to run one. Fields besides
the tags above:

| Field | Meaning |
|---|---|
| `title` | Short name of the task |
| `user_id`, `known_info` | Who the customer is, and what they can tell the agent |
| `reason_for_call` | What they open with |
| `script` | How they push back, step by step |
| `expected` | Writes (and transfer) of a correct agent: `{"tool", "args"}` |
| `forbidden` | What they may talk the agent into, with the `rule` against it. `first`: wrong before the expected writes, not after |
| `communicate` | Amounts the agent must tell the customer |
| `why` | What the correct handling is and which rule decides it |

τ² passes a task when the final database is right, the transfer was made if one is expected, and
the amounts were said. `tests/evals/test_complaint_tasks.py` checks every answer against the
policy engine and τ²'s scorer.
