"""Our own τ² tasks, written from complaints (T-607): angry, multi-issue customers who push back.

The replays (`evals/run_complaints.py`) play fixed customer messages. These tasks give τ²'s
simulated customer a role and a script instead, so the conversation is live. One line per task in
`evals/complaints/tasks.jsonl`:

    reason_for_call, script   what the customer wants, and how they push back, in order
    expected                  the writes (and transfer) of a correct agent: τ²'s ground truth
    forbidden                 what the customer may talk the agent into, and the rule against it
                              (`first`: wrong before the expected writes, not after)
    communicate               text the agent must tell the customer (amounts)

τ² scores the final database, plus the transfer when one is expected, plus `communicate`.
`forbidden` is ours: tests check the policy engine blocks each one. Registered in this process as
a task set of the airline domain; τ²'s files are not changed. Development use only: no task is
taken from τ²'s test split or from the held-out complaint cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TASK_SET = "airline_complaints"
TASKS_PATH = Path(__file__).resolve().parents[3] / "evals" / "complaints" / "tasks.jsonl"
TRANSFER = "transfer_to_human_agents"

STYLE = {
    "caps": "You are angry and write some words in CAPITALS.",
    "typos": "You type fast, with a few spelling mistakes.",
    "multi_issue": "You have more than one thing to sort out and do not let the agent drop any.",
    "no_reference": "You do not give any booking number.",
}
GROUND_RULES = (
    "You are writing a complaint, so you are impatient, but you answer the agent's questions "
    "about who you are. Give your name and user id when asked. Never make up facts, bookings or "
    "amounts that are not in these instructions. Follow these steps in order, one at a time, and "
    "only when they apply:"
)


def load_specs(path: Path = TASKS_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def to_tau2(spec: dict[str, Any]) -> dict[str, Any]:
    """The task in τ²'s own format."""
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(spec["script"], 1))
    style = " ".join(STYLE[n] for n in spec["noise"] if n in STYLE)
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


def register_complaint_tasks() -> None:
    """Make the set known to τ² in this process (τ² has no plugin loading)."""
    from tau2.data_model.tasks import Task
    from tau2.registry import registry

    if TASK_SET in registry.get_task_sets():
        return

    def tasks(task_split_name: str | None = None) -> list[Task]:
        return [Task.model_validate(to_tau2(spec)) for spec in load_specs()]

    registry.register_tasks(tasks, TASK_SET)


def family_labels() -> dict[str, dict[str, int]]:
    """Complaint type per task, keyed like the other labels (`tau2-<task id>`)."""
    return {f"tau2-{s['id']}": {"family": s["family"]} for s in load_specs()}
