"""The disruption agent's graph, with a scripted model."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from scripting import tool_call
from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.agents.disruption import build_disruption_graph, start_event
from airline_agents.agents.disruption_desk import Desk
from airline_agents.agents.disruption_rules import Event
from airline_agents.evals.scenarios import apply_patch, load_scenarios
from airline_agents.guardrails.audit import audit_rows
from airline_agents.guardrails.pipeline import auto_approve

DB = json.loads(Path(AIRLINE_DB_PATH).read_text())
S = {s["id"]: s for s in load_scenarios()}
DONE = AIMessage(content="Done.")


def desk(sid):
    return Desk(Event(**S[sid]["event"]), apply_patch(DB, S[sid]), S[sid]["special_needs"])


def first(sid="dis-01"):
    a = S[sid]["expected_actions"][0]
    return {"reservation_id": a["reservation_id"], "flights": a["flights"]}


def legs(d, rid):
    return [
        {k: f[k] for k in ("flight_number", "date")} for f in d.db["reservations"][rid]["flights"]
    ]


def run(model, d, **kwargs):
    kwargs.setdefault("approver", auto_approve)
    return build_disruption_graph(model, d, **kwargs).invoke(
        start_event(d), {"recursion_limit": 200}
    )


def test_it_starts_from_the_event_and_has_only_its_own_tools(scripted):
    model, d = scripted(DONE), desk("dis-01")
    run(model, d)
    assert "HAT214" in model.calls[0][-1].content
    assert {t["function"]["name"] for t in model.bound_tools} == {
        "list_affected_bookings",
        "find_alternatives",
        "rebook_disrupted",
        "notify_customer",
        "escalate_booking",
    }


def test_an_approved_rebooking_is_made(scripted):
    d = desk("dis-01")
    state = run(scripted(tool_call("rebook_disrupted", first()), DONE), d)
    assert legs(d, first()["reservation_id"]) == first()["flights"]
    actions = [e["action"] for e in state["guardrail_log"]]
    assert actions[:2] == ["NEEDS_APPROVAL", "APPROVED"]
    assert len(audit_rows(state["guardrail_log"], conversation_id="e")) == len(actions)


def test_it_waits_for_a_person_by_default(scripted):
    d = desk("dis-01")
    graph = build_disruption_graph(
        scripted(tool_call("rebook_disrupted", first()), DONE), d, checkpointer=InMemorySaver()
    )
    config = {"configurable": {"thread_id": "e"}, "recursion_limit": 200}
    paused = graph.invoke(start_event(d), config)
    request = paused["__interrupt__"][0].value
    assert request["kind"] == "approval" and request["args"] == first()
    # The same fields as every other approval: the approval store matches on call_id.
    assert request["tool"] == "rebook_disrupted" and request["call_id"] == "call_1"
    assert request["passengers"] == ["Chen Davis"] and request["alternatives"]
    assert legs(d, first()["reservation_id"]) != first()["flights"]
    graph.invoke(Command(resume={"decision": "approve", "reviewer": "r", "reason": ""}), config)
    assert legs(d, first()["reservation_id"]) == first()["flights"]


def test_a_rejected_or_unanswered_rebooking_goes_to_a_person(scripted):
    for choice in ("reject", "timed_out", "nonsense"):
        d = desk("dis-01")
        rid = first()["reservation_id"]
        before = legs(d, rid)
        model = scripted(tool_call("rebook_disrupted", first()), DONE)
        run(model, d, approver=lambda _, c=choice: {"decision": c, "reason": "no"})
        assert legs(d, rid) == before
        assert rid in [e["reservation_id"] for e in d.escalations]


def test_a_reviewer_may_choose_another_valid_way_for_the_same_booking_only(scripted):
    d = desk("dis-01")
    rid = first()["reservation_id"]
    ways = d.run("find_alternatives", {"reservation_id": rid})["alternatives"]
    second = {"reservation_id": rid, "flights": ways[1]["flights"]}
    model = scripted(tool_call("rebook_disrupted", first()), DONE)
    run(model, d, approver=lambda _: {"decision": "edit", "edited_args": second})
    assert legs(d, rid) == second["flights"]

    for bad in ({}, {**second, "reservation_id": "AAVMM8"}, {**second, "flights": []}):
        d = desk("dis-01")
        model = scripted(tool_call("rebook_disrupted", first()), DONE)
        run(model, d, approver=lambda _, b=bad: {"decision": "edit", "edited_args": b})
        assert d.status(rid) == "escalated"


def test_the_trip_is_checked_again_after_the_approval(scripted):
    """The seats went while the reviewer was deciding."""
    d = desk("dis-01")
    leg = first()["flights"][-1]

    def slow(_):
        info = d.db["flights"][leg["flight_number"]]["dates"][leg["date"]]
        d.db["flights"] = {
            **d.db["flights"],
            leg["flight_number"]: {
                **d.db["flights"][leg["flight_number"]],
                "dates": {
                    leg["date"]: {
                        **info,
                        "available_seats": dict.fromkeys(info["available_seats"], 0),
                    }
                },
            },
        }
        return {"decision": "approve"}

    state = run(scripted(tool_call("rebook_disrupted", first()), DONE), d, approver=slow)
    assert legs(d, first()["reservation_id"]) != first()["flights"]
    assert "DISR-06" in [e["rule_id"] for e in state["guardrail_log"]]


def test_a_refused_call_tells_the_model_why(scripted):
    second = S["dis-01"]["expected_actions"][1]
    args = {k: second[k] for k in ("reservation_id", "flights")}
    model = scripted(tool_call("rebook_disrupted", args), DONE)
    run(model, desk("dis-01"))
    assert "DISR-04" in model.calls[1][-1].content


def test_bad_calls_are_answered_not_raised(scripted):
    model = scripted(
        tool_call("cancel_reservation", {"reservation_id": "42J4Y4"}, "a"),
        tool_call("rebook_disrupted", {"reservation_id": "42J4Y4", "price": 1}, "b"),
        tool_call("find_alternatives", {"reservation_id": "NOPE"}, "c"),
        DONE,
    )
    run(model, desk("dis-01"))
    assert all(c[-1].content.startswith(("Error", "BLOCKED")) for c in model.calls[1:4])


def test_an_agent_that_loops_is_stopped_and_everyone_gets_a_person(scripted):
    model, d = scripted(tool_call("list_affected_bookings")), desk("dis-01")
    state = run(model, d)
    assert len(model.calls) <= 35
    assert len(d.escalations) == 5 and len(d.messages) == 5
    assert "LIM-04" in [e["rule_id"] for e in state["guardrail_log"]]


def test_a_made_up_event_never_reaches_the_model(scripted):
    model = scripted(DONE)
    d = Desk(Event(**S["dis-01"]["event"]), DB, [])
    state = run(model, d)
    assert not model.calls and not d.messages and not d.escalations
    assert [e["rule_id"] for e in state["guardrail_log"]] == ["DISR-01"]
