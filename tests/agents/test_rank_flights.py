"""rank_flights in the graph: offered to Booking & Changes in Experiments 2 and 3, answered by the
tools node without a call to τ² (failure pattern 3, τ² train task 15: the cheapest option)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from scripting import ScriptedModel, route_to, tool_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from test_pipeline import Live

from airline_agents.agents.baseline import backend_tool_runner, build_baseline_graph, start_input
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.tools.ranking import RANK_TOOL
from airline_agents.tools.tau2_adapter import Tau2Adapter

ROUTE = {"origin": "JFK", "destination": "SEA", "date": "2024-05-20"}
ASK = "Raj Sanchez, raj_sanchez_7340. What's the cheapest economy flight JFK to SEA on May 20?"


def searches_then_rank(order: str = "price") -> list[AIMessage]:
    return [
        route_to("booking"),
        tool_call("search_direct_flight", ROUTE, "s1"),
        tool_call("search_onestop_flight", ROUTE, "s2"),
        tool_call(RANK_TOOL, {**ROUTE, "cabin": "economy", "sort_by": order}, "r1"),
        AIMessage("The cheapest option is listed first."),
    ]


def rank_result(messages) -> dict:
    [message] = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "r1"]
    return json.loads(message.content)


def cheapest_by_hand() -> int:
    """The cheapest economy price over every direct and one-stop option, computed here."""
    run = backend_tool_runner(Tau2Adapter())
    direct = json.loads(run("search_direct_flight", ROUTE))
    onestop = json.loads(run("search_onestop_flight", ROUTE))
    prices = [f["prices"]["economy"] for f in direct if f["available_seats"]["economy"]]
    prices += [
        sum(f["prices"]["economy"] for f in pair)
        for pair in onestop
        if all(f["available_seats"]["economy"] for f in pair)
    ]
    return min(prices)


def test_the_booking_agent_ranks_real_search_results_in_the_guarded_graph():
    s = Live(searches_then_rank())
    assert s.say(ASK)["kind"] == "reply"
    data = rank_result(s.graph.get_state(s.config).values["messages"])
    assert data["searched"] == ["direct", "one-stop"]
    assert data["options"][0]["price_per_passenger"] == cheapest_by_hand()
    assert RANK_TOOL not in s.executed  # answered in the graph, not by the airline backend


def test_in_a_tau2_run_ranking_never_pauses_for_the_orchestrator():
    """Experiment 2: τ² executes the searches; rank_flights is answered inside the graph."""
    run = backend_tool_runner(Tau2Adapter())
    graph = build_multiagent_graph(
        ScriptedModel(searches_then_rank("duration")),
        policy="# policy",
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke(start_input("Hi!"), config)
    pause = graph.invoke(Command(resume=ASK), config)["__interrupt__"][0].value
    asked = []
    while pause["kind"] == "tool_call":
        asked.append(pause["name"])
        result = run(pause["name"], pause["args"])
        pause = graph.invoke(Command(resume=result), config)["__interrupt__"][0].value
    assert asked == ["search_direct_flight", "search_onestop_flight"]
    options = rank_result(graph.get_state(config).values["messages"])["options"]
    durations = [o["duration_minutes"] for o in options]
    assert durations == sorted(durations)


def test_only_the_booking_agent_is_offered_it():
    s = Live([route_to("booking"), AIMessage("Hello")])
    s.say("hi")
    booking_tools = s.model.call_tools[-1]
    assert RANK_TOOL in booking_tools
    baseline = ScriptedModel([AIMessage("hi")])
    build_baseline_graph(baseline, policy="# policy", checkpointer=InMemorySaver())
    assert RANK_TOOL not in [t["function"]["name"] for t in baseline.bound_tools]


def test_another_agent_calling_it_is_refused():
    s = Live(
        [
            route_to("cancellations"),
            tool_call(RANK_TOOL, {**ROUTE, "cabin": "economy"}, "r1"),
            AIMessage("ok"),
        ]
    )
    s.say("cancel something")
    [message] = [
        m
        for m in s.graph.get_state(s.config).values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "r1"
    ]
    assert "Permission denied" in message.content
