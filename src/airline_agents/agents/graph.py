"""Multi-agent graph (Experiments 2–3): Coordinator → Booking & Changes | Cancellations & Compensation.

    START → customer → [active agent]
              coordinator ─ route_to(booking|cancellations) ─→ specialist (same turn)
                          ─ route_to(human) → tools (transfer) → human → customer
                          ─ text (clarifying question) ─────────────────→ customer
              specialist  ─ tool call → tools → specialist ...
                          ─ text ───────────────→ customer

The coordinator runs until it has routed; after that the chosen specialist stays active for the
following turns (docs/architecture.md §3). Specialist-to-specialist `handoff_to` comes with
T-202/T-303; for now each specialist has its tool subset and the full policy.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph

from airline_agents.agents.baseline import system_prompt
from airline_agents.agents.coordinator import NAME as COORDINATOR
from airline_agents.agents.coordinator import make_coordinator_node
from airline_agents.agents.nodes import ToolRunner, customer_node, make_tools_node, wants_tool
from airline_agents.agents.roles import SPECIALISTS, tools_for
from airline_agents.agents.specialist import (
    DEFAULT_LIMITS,
    HANDED_OFF_TEXT,
    Limits,
    ToolCallingModel,
    make_specialist_node,
)
from airline_agents.agents.state import SharedState

ROLE_NOTES = {
    "booking": (
        "You are the Booking & Changes specialist: new bookings, flight/cabin changes, "
        "baggage and passenger updates. You cannot cancel reservations or send certificates."
    ),
    "cancellations": (
        "You are the Cancellations & Compensation specialist: cancellations, refunds and "
        "compensation for delayed or cancelled flights. You cannot book or change flights."
    ),
}


def specialist_prompt(agent: str, policy: str) -> str:
    return f"{ROLE_NOTES[agent]}\n\n{system_prompt(policy)}"


def human_node(state: SharedState) -> dict[str, Any]:
    return {"messages": [AIMessage(content=HANDED_OFF_TEXT, name="human")]}


def active_agent(state: SharedState) -> str:
    return state.get("active_agent") or COORDINATOR


def build_multiagent_graph(
    model: ToolCallingModel,
    *,
    policy: str,
    run_tool: ToolRunner | None = None,
    limits: Limits = DEFAULT_LIMITS,
    checkpointer: BaseCheckpointSaver | None = None,
):
    graph = StateGraph(SharedState)
    graph.add_node("customer", customer_node)
    graph.add_node(
        COORDINATOR,
        make_coordinator_node(model, limits),
        destinations=(*SPECIALISTS, "tools", "customer"),
    )
    for agent in SPECIALISTS:
        node = make_specialist_node(
            model, tools_for(agent), specialist_prompt(agent, policy), limits, name=agent
        )
        graph.add_node(agent, node)
        graph.add_conditional_edges(agent, wants_tool, ["tools", "customer"])
    graph.add_node("tools", make_tools_node(run_tool))
    graph.add_node("human", human_node)

    agents = [COORDINATOR, *SPECIALISTS, "human"]
    graph.add_edge(START, "customer")
    graph.add_conditional_edges("customer", active_agent, agents)
    graph.add_conditional_edges("tools", active_agent, agents)
    graph.add_edge("human", "customer")
    return graph.compile(checkpointer=checkpointer)
