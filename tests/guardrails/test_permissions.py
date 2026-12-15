"""Guardrail layer 1 — tool permissions: an agent can only use its own tools (plan §6)."""

import logging
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from scripting import ScriptedModel, route_to, tool_call

from airline_agents.agents.baseline import start_input
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.guardrails.permissions import (
    AGENT_TOOLS,
    BASELINE,
    COORDINATOR,
    MCP,
    UNASSIGNED,
    check_permission,
)
from airline_agents.tools.registry import TOOLS

BOOKING_WRITES = [
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
]
CANCEL_WRITES = ["cancel_reservation", "send_certificate"]
FLIGHT_CHANGE = {
    "reservation_id": "AIXC49",
    "cabin": "economy",
    "flights": [{"flight_number": "HAT001", "date": "2024-05-20"}],
    "payment_id": "credit_card_1",
}


# ---------------------------------------------------------------- the table


@pytest.mark.parametrize("tool", BOOKING_WRITES)
def test_cancellations_agent_cannot_use_booking_write_tools(tool):
    verdict = check_permission("cancellations", tool)
    assert verdict.action == "BLOCK"
    assert "cancellations" in verdict.reason and tool in verdict.reason


@pytest.mark.parametrize("tool", CANCEL_WRITES)
def test_booking_agent_cannot_cancel_or_send_money(tool):
    assert check_permission("booking", tool).action == "BLOCK"


def test_own_tools_are_allowed():
    assert check_permission("booking", "update_reservation_flights").action == "ALLOW"
    assert check_permission("cancellations", "cancel_reservation").action == "ALLOW"
    assert check_permission(COORDINATOR, "transfer_to_human_agents").action == "ALLOW"


def test_unknown_agent_or_tool_is_blocked():
    assert check_permission("intruder", "get_user_details").action == "BLOCK"
    assert check_permission("booking", "drop_database").action == "BLOCK"


def test_every_tool_belongs_to_an_agent_or_is_explicitly_unassigned():
    specialists = {a: t for a, t in AGENT_TOOLS.items() if a not in (BASELINE, MCP)}
    covered = set().union(*specialists.values()) | UNASSIGNED
    assert covered == set(TOOLS)
    assert set().union(*AGENT_TOOLS.values()) <= set(TOOLS)


def test_coordinator_has_no_write_tools():
    assert not [t for t in AGENT_TOOLS[COORDINATOR] if TOOLS[t].is_write]


def test_each_write_tool_has_exactly_one_specialist_owner():
    for name, spec in TOOLS.items():
        if spec.is_write:
            owners = [a for a, t in AGENT_TOOLS.items() if name in t and a not in (BASELINE, MCP)]
            assert len(owners) == 1, (name, owners)


def test_baseline_single_agent_may_use_every_tool():
    assert AGENT_TOOLS[BASELINE] == frozenset(TOOLS)


# ---------------------------------------------------------------- enforced at execution time


def _cancellations_tries_a_flight_change(run_tool=None):
    """The cancellations LLM emits update_reservation_flights (it is not even bound to it)."""
    model = ScriptedModel(
        [
            route_to("cancellations"),
            tool_call("update_reservation_flights", FLIGHT_CHANGE, "bad1"),
            AIMessage(content="Sorry, I can't change flights."),
        ]
    )
    graph = build_multiagent_graph(
        model, policy="# policy", run_tool=run_tool, checkpointer=InMemorySaver()
    )
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke(start_input("Hi!"), config)
    out = graph.invoke(Command(resume="change my flight to HAT001"), config)
    return model, graph.get_state(config).values, out


def test_blocked_call_never_reaches_tau2():
    _model, state, out = _cancellations_tries_a_flight_change()
    [pause] = out["__interrupt__"]
    # no {"kind": "tool_call"} pause: the call was answered inside our graph
    assert pause.value == {"kind": "reply", "text": "Sorry, I can't change flights."}
    blocked = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert blocked[0].tool_call_id == "bad1"
    assert blocked[0].content.startswith("Error: Permission denied")


def test_blocked_call_never_runs_in_the_live_runtime():
    ran = []
    _cancellations_tries_a_flight_change(run_tool=lambda name, args: ran.append(name) or "{}")
    assert ran == []


def test_blocked_call_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="airline_agents.guardrails"):
        _cancellations_tries_a_flight_change()
    [record] = [r for r in caplog.records if "BLOCK" in r.getMessage()]
    assert "cancellations" in record.getMessage()
    assert "update_reservation_flights" in record.getMessage()


def test_blocked_call_is_recorded_in_state():
    _, state, _ = _cancellations_tries_a_flight_change()
    [event] = state["guardrail_log"]
    assert event["guardrail"] == "permission"
    assert event["action"] == "BLOCK"
    assert (event["agent"], event["tool"]) == ("cancellations", "update_reservation_flights")


def test_flight_search_is_booking_only_as_in_docs_tools_md():
    for tool in ("search_direct_flight", "search_onestop_flight", "list_all_airports"):
        assert check_permission("booking", tool).allowed
        assert not check_permission("cancellations", tool).allowed
