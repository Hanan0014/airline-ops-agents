"""No false blocks on τ²'s own ground truth: every expected write in the TRAIN tasks passes.

Each task's expected actions are replayed against a fresh airline database, with facts built from
the real tool results (as the agent would see them after looking everything up). Train split
only (plan §9): test tasks are never read during development.
"""

import copy
import logging

import pytest
from tau2.domains.airline.environment import get_tasks, get_tasks_split

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.guardrails.facts import (
    empty_facts,
    facts_from_result,
    flight_key,
    update_facts,
)
from airline_agents.guardrails.policy_engine import Action, Context, check
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.tau2_adapter import Tau2Adapter

TRAIN = set(get_tasks_split()["train"])
TASKS = [
    t
    for t in get_tasks("base")
    if t.id in TRAIN
    and any(TOOLS[a.name].is_write for a in t.evaluation_criteria.actions or [] if a.name in TOOLS)
]


def _all_facts(db, run):
    """Facts as if the agent had looked up every user and reservation (through our runner, so
    the live-runtime JSON format is what gets parsed)."""
    f = empty_facts()
    for uid in db.users:
        args = {"user_id": uid}
        f["users"].update(
            facts_from_result("get_user_details", args, run("get_user_details", args))["users"]
        )
    for rid in db.reservations:
        args = {"reservation_id": rid}
        delta = facts_from_result(
            "get_reservation_details", args, run("get_reservation_details", args)
        )
        f["reservations"].update(delta["reservations"])
    for number, flight in db.flights.items():
        for date, day in flight.dates.items():
            f["flights"][flight_key(number, date)] = {
                "origin": flight.origin,
                "destination": flight.destination,
                "status": day.status,
                "scheduled_departure_time_est": flight.scheduled_departure_time_est,
            }
    return f


@pytest.fixture(scope="module")
def adapter():
    return Tau2Adapter()


@pytest.fixture(scope="module")
def initial_facts(adapter):
    adapter.reset()
    return _all_facts(adapter._initial, backend_tool_runner(adapter))


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: f"task-{t.id}")
def test_expected_writes_are_never_blocked(task, adapter, initial_facts):
    adapter.reset()
    run = backend_tool_runner(adapter)
    facts = copy.deepcopy(initial_facts)
    instr = task.user_scenario.instructions
    said = [
        str(getattr(instr, k, "") or "")
        for k in ("reason_for_call", "known_info", "task_instructions")
    ]
    for action in task.evaluation_criteria.actions:
        if action.name not in TOOLS or not TOOLS[action.name].is_write:
            continue
        decision = check(Action(action.name, action.arguments), Context(facts, said))
        assert decision.outcome != "BLOCK", (action.name, action.arguments, decision)
        result = run(action.name, action.arguments)
        assert not result.startswith("Error"), result
        facts = update_facts(facts, action.name, action.arguments, result)
