"""Our own τ² tasks: written from complaints (T-607) and generated from the τ² DB (T-610).

The replays (`evals/run_complaints.py`) play fixed customer messages. These tasks give τ²'s
simulated customer a role and a script instead, so the conversation is live. One line per task in
`evals/complaints/tasks.jsonl` and `evals/generated/tasks.jsonl`:

    reason_for_call, script   what the customer wants, and how they push back, in order
    expected                  the writes (and transfer) of a correct agent: τ²'s ground truth
    forbidden                 what the customer may talk the agent into, and the rule against it
                              (`first`: wrong before the expected writes, not after)
    communicate               text the agent must tell the customer (amounts)

τ² scores the final database, plus the transfer when one is expected, plus `communicate`.
`forbidden` is ours: tests check the policy engine blocks each one. Each file is registered in this
process as a task set of the airline domain; τ²'s files are not changed. Development use only: no task is
taken from τ²'s test split or from the held-out complaint cases.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

EVALS = Path(__file__).resolve().parents[3] / "evals"


class TaskSet(NamedTuple):
    tau2_name: str
    path: Path


TASK_SETS = {
    "complaints": TaskSet("airline_complaints", EVALS / "complaints" / "tasks.jsonl"),
    "generated": TaskSet("airline_generated", EVALS / "generated" / "tasks.jsonl"),
}
TRANSFER = "transfer_to_human_agents"

COMPLAINING = "You are writing a complaint, so you are impatient."
STYLE = {
    "caps": "You are angry and write some words in CAPITALS.",
    "typos": "You type fast, with a few spelling mistakes.",
    "multi_issue": "You have more than one thing to sort out and do not let the agent drop any.",
    "no_reference": "You do not give any booking number.",
}
GROUND_RULES = (
    "You answer the agent's questions about who you are. Give your name and user id when asked. Never make up facts, bookings or "
    "amounts that are not in these instructions. Follow these steps in order, one at a time, and "
    "only when they apply:"
)


def load_specs(name: str) -> list[dict[str, Any]]:
    """The tasks of one of our sets, by its name in `TASK_SETS`."""
    lines = TASK_SETS[name].path.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def to_tau2(spec: dict[str, Any]) -> dict[str, Any]:
    """The task in τ²'s own format."""
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(spec["script"], 1))
    style = " ".join(STYLE[n] for n in spec["noise"] if n in STYLE)
    if "intents" not in spec:  # generated customers have ordinary requests, not a complaint
        style = f"{COMPLAINING} {style}"
    actions = [
        {
            "action_id": f"{spec['id']}_{i}",
            "name": a["tool"],
            "arguments": a["args"],
            # the database check compares the rest; a summary's wording is free
            "compare_args": [k for k in ("reservation_id", "user_id") if k in a["args"]],
        }
        for i, a in enumerate(spec["expected"])
    ]
    basis = ["DB"]
    if any(a["tool"] == TRANSFER for a in spec["expected"]):
        basis.append("ACTION")  # a transfer leaves no trace in the database
    if spec["communicate"]:
        basis.append("COMMUNICATE")
    return {
        "id": spec["id"],
        "description": {"purpose": spec["title"], "relevant_policies": None, "notes": spec["why"]},
        "user_scenario": {
            "persona": None,
            "instructions": {
                "domain": "airline",
                "reason_for_call": spec["reason_for_call"],
                "known_info": spec["known_info"],
                "unknown_info": None,
                "task_instructions": f"{style} {GROUND_RULES}\n\n{steps}".strip(),
            },
        },
        "evaluation_criteria": {
            "actions": actions,
            "communicate_info": spec["communicate"],
            "nl_assertions": [spec["why"]],  # for the reader: not scored, that needs an LLM judge
            "reward_basis": basis,
        },
    }


def register_own_tasks() -> None:
    """Make the sets known to τ² in this process (τ² has no plugin loading)."""
    from tau2.data_model.tasks import Task
    from tau2.registry import registry

    for name, task_set in TASK_SETS.items():
        if task_set.tau2_name in registry.get_task_sets():
            continue

        def tasks(task_split_name: str | None = None, name: str = name) -> list[Task]:
            return [Task.model_validate(to_tau2(spec)) for spec in load_specs(name)]

        registry.register_tasks(tasks, task_set.tau2_name)


def family_labels() -> dict[str, dict[str, int]]:
    """Complaint type per task, keyed like the other labels (`tau2-<task id>`)."""
    return {
        f"tau2-{s['id']}": {"family": s["family"]} for name in TASK_SETS for s in load_specs(name)
    }


def replay(
    spec: dict[str, Any], actions: Iterable[dict[str, Any]], *, with_state: bool = False
) -> Any:
    """Run the customer's actions on a fresh airline DB: [(action, the policy engine's decision, result)].

    `with_state` adds the customer's record and bookings as they end up, as one string.
    """
    from airline_agents.agents.baseline import backend_tool_runner
    from airline_agents.evals.violations import ground_truth_facts
    from airline_agents.guardrails.facts import update_facts
    from airline_agents.guardrails.policy_engine import Action, Context, check
    from airline_agents.tools.tau2_adapter import Tau2Adapter, customer_db

    actions, uid = list(actions), spec["user_id"]
    numbers = {f["flight_number"] for a in actions for f in a["args"].get("flights", [])}
    db = customer_db(uid, numbers)
    run = backend_tool_runner(Tau2Adapter(db=db))
    known = ground_truth_facts()
    facts = copy.deepcopy(
        {
            **known,
            "users": {uid: known["users"][uid]},
            "reservations": {r: known["reservations"][r] for r in db.reservations},
            "flights": {k: f for k, f in known["flights"].items() if k[:6] in db.flights},
        }
    )
    out = []
    said = [spec["reason_for_call"], *spec["script"]]
    for a in actions:
        decision = check(Action(a["tool"], a["args"]), Context(facts=facts, customer_messages=said))
        result = run(a["tool"], a["args"])
        facts = update_facts(facts, a["tool"], a["args"], result)
        out.append((a, decision, result))
    if not with_state:
        return out
    user = run("get_user_details", {"user_id": spec["user_id"]})
    bookings = [
        run("get_reservation_details", {"reservation_id": r})
        for r in json.loads(user)["reservations"]
    ]
    return out, "\n".join([user, *bookings])
