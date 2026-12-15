"""Multi-agent graph (Experiments 2–3): Coordinator → Booking & Changes | Cancellations & Compensation.

    START → customer → [active agent]
              coordinator ─ route_to(booking|cancellations) ─→ specialist (same turn)
                          ─ route_to(human) → tools (transfer) → human → customer
                          ─ text (clarifying question) ─────────────────→ customer
              specialist  ─ tool call → tools → specialist ...
                          ─ text ───────────────→ customer

With guardrails, a customer message that asks for a person first goes to `human_request`
(T-612): ask the reason once, or transfer (2nd request, P1 case, cannot use automation).

The coordinator runs until it has routed; after that the chosen specialist stays active for the
following turns (docs/architecture.md §3). Each specialist has its own tools and only its own
policy sections (agents/prompts.py). A specialist listed in `stubbed` is not built yet: routing
to it transfers the customer to a human. A specialist that needs the other one calls
`handoff_to` (agents/handoff.py, T-304): the conversation moves in the same turn, with a context
built from the conversation state.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph

from airline_agents.agents.booking import NAME as BOOKING
from airline_agents.agents.booking import booking_prompt, make_booking_node
from airline_agents.agents.cancellations import cancellations_prompt, make_cancellations_node
from airline_agents.agents.coordinator import HUMAN_REQUEST_NOTE, make_coordinator_node
from airline_agents.agents.coordinator import NAME as COORDINATOR
from airline_agents.agents.nodes import (
    ToolRunner,
    after_specialist,
    human_request_node,
    make_customer_node,
    make_tools_node,
)
from airline_agents.agents.roles import SPECIALISTS
from airline_agents.agents.specialist import (
    DEFAULT_LIMITS,
    HANDED_OFF_TEXT,
    TRANSFER_TOOL,
    Limits,
    ToolCallingModel,
)
from airline_agents.agents.state import SharedState
from airline_agents.guardrails.idempotency import IdempotencyStore
from airline_agents.guardrails.limits import MoneyLedger, MoneyLimits
from airline_agents.guardrails.pipeline import Approver
from airline_agents.guardrails.plan_check import PLAN_TOOL, plan_schema
from airline_agents.tools.ranking import rank_schema

STUB_SUMMARY = "Routed to {agent}, which is not available yet: {reason} {context}"


IDENTITY_NOTE = (
    "Identity (checked in code): ask for the customer's user id and full name (first and last) "
    "before any personal lookup. A profile stays hidden until the name the customer gave "
    "matches it, and you can only act on that customer's own reservations. Never read back "
    "email, address, date of birth or card numbers. Refunds only go back to the original "
    "payment method; never accept new card or account details in chat."
)
PLAN_NOTE = (
    f"Multi-step changes (checked in code): when the request needs two or more changes that "
    f"depend on each other (for example cancel and book again, or change a flight and then "
    f"send compensation), call {PLAN_TOOL} with every write in order before you summarise to "
    f"the customer. If the plan is approved, summarise all of it, get one explicit yes, then "
    f"make exactly those calls in that order. A single change, or changes that do not depend "
    f"on each other, need no plan."
)
TRIP_CHECK_NOTE = (
    "Trip check (computed in code): every reservation you look up ends with a line saying whether "
    "the trip is upcoming, whether it can move to a new date and whether it can be cancelled. "
    "Follow that line; do not work these out yourself and do not tell the customer otherwise."
)
WHICH_TRIP_NOTE = (
    "Which trip (checked in code): when the customer wants to cancel or change a trip and has not "
    "said which one, do not guess. Once they are verified, look up every reservation on their "
    "profile. If the trip check says two or more are upcoming, show a short numbered list of those (reservation id, from, to, "
    "date) and ask which one they mean, before you discuss rules, prices or refunds. If only one "
    'is upcoming, name it and carry on. If the customer described the trip ("the Miami one") and '
    "one trip fits, show the list, say which one you understood and ask if that is right."
)
RESCHEDULE_NOTE = (
    "New date instead of cancelling:\n"
    "- Before cancelling, ask why the customer wants to cancel, unless they already said.\n"
    "- If a new date could solve it (an emergency, illness, a change of plans, a clash on that "
    "day), offer once to move the trip to another date instead. Do not offer it if they no longer "
    "need the trip or already said no, or if the trip check says no new date (basic economy, or "
    "flown). If they say no, continue with the "
    "cancellation and do not ask again.\n"
    "- If they say yes, ask which day they want, or how many days later, and work out the date. "
    "For a round trip, also ask which direction to move.\n"
    "- Flight changes belong to the booking specialist: the cancellations specialist then calls "
    "handoff_to with the reservation id, the direction, the new date, the cabin and the number of "
    "passengers.\n"
    "- The booking specialist searches direct and one-stop flights on that date between the same "
    "two airports, calls rank_flights with sort_by departure in the booked cabin, and shows the "
    "customer every option it returns: flight numbers, departure and arrival time, stops, price "
    "and the difference from what they paid. Nothing is left out or recommended. If there are no "
    "options, say so and ask for another day.\n"
    "- The customer picks the flight and the payment method; then confirm the change as usual."
)


def offer_reschedule() -> bool:
    """OFFER_RESCHEDULE: offer a new date before cancelling. On by default; off to compare, since
    the benchmark's policy does not mention such an offer."""
    return os.getenv("OFFER_RESCHEDULE", "true").strip().lower() not in ("0", "false", "no")


def guarded_note() -> str:
    """What both specialists are told in the guarded graph only."""
    notes = [IDENTITY_NOTE, PLAN_NOTE, TRIP_CHECK_NOTE, WHICH_TRIP_NOTE]
    if offer_reschedule():
        notes.append(RESCHEDULE_NOTE)
    return "\n\n".join(notes)


def specialist_prompt(agent: str, policy: str, note: str = "") -> str:
    if agent == BOOKING:
        return booking_prompt(policy, note)
    return cancellations_prompt(policy, note)


def make_stub_node(agent: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A not-yet-built specialist: hands the customer to a human with the routing context."""

    def stub(state: dict[str, Any]) -> dict[str, Any]:
        last = (state.get("handoff_history") or [{}])[-1]
        summary = STUB_SUMMARY.format(
            agent=agent, reason=last.get("reason", ""), context=last.get("context", "")
        ).strip()
        transfer = {"name": TRANSFER_TOOL, "args": {"summary": summary}, "id": f"stub_{agent}"}
        return {
            "messages": [AIMessage(content="", tool_calls=[transfer], name=agent)],
            "active_agent": "human",
            "handed_off": True,
        }

    return stub


def human_node(state: SharedState) -> dict[str, Any]:
    return {"messages": [AIMessage(content=HANDED_OFF_TEXT, name="human")]}


def active_agent(state: SharedState) -> str:
    return state.get("active_agent") or COORDINATOR


def after_customer(state: SharedState) -> str:
    """Guarded graph: the human-request rule first (T-612), then the active agent."""
    return "human_request" if state.get("human_step") else active_agent(state)


def build_multiagent_graph(
    model: ToolCallingModel,
    *,
    policy: str,
    run_tool: ToolRunner | None = None,
    limits: Limits = DEFAULT_LIMITS,
    checkpointer: BaseCheckpointSaver | None = None,
    stubbed: Collection[str] = (),
    guardrails: bool = False,
    approver: Approver | None = None,
    money_limits: MoneyLimits | None = None,
    ledger: MoneyLedger | None = None,
    idempotency: IdempotencyStore | None = None,
):
    graph = StateGraph(SharedState)
    graph.add_node("customer", make_customer_node(input_checks=guardrails))
    graph.add_node(
        COORDINATOR,
        make_coordinator_node(model, limits, HUMAN_REQUEST_NOTE if guardrails else ""),
        destinations=(*SPECIALISTS, "tools", "customer"),
    )
    note = guarded_note() if guardrails else ""
    internal = [plan_schema()] if guardrails else []
    for agent in SPECIALISTS:
        if agent in stubbed:
            graph.add_node(agent, make_stub_node(agent))
            graph.add_edge(agent, "tools")
            continue
        targets = [a for a in SPECIALISTS if a != agent and a not in stubbed]
        if agent == BOOKING:
            # rank_flights: Experiments 2 and 3 (failure pattern 3); answered by the tools node
            node = make_booking_node(
                model, policy, limits, note, targets, [*internal, rank_schema()]
            )
        else:
            node = make_cancellations_node(model, policy, limits, note, targets, internal)
        graph.add_node(agent, node)
        graph.add_conditional_edges(
            agent, after_specialist(agent), ["tools", "customer", *SPECIALISTS]
        )
    graph.add_node(
        "tools",
        make_tools_node(
            run_tool,
            guardrails=guardrails,
            approver=approver,
            money_limits=money_limits,
            ledger=ledger,
            idempotency=idempotency,
        ),
    )
    graph.add_node("human", human_node)

    agents = [COORDINATOR, *SPECIALISTS, "human"]
    graph.add_edge(START, "customer")
    if guardrails:
        graph.add_node("human_request", human_request_node, destinations=("customer", "tools"))
        graph.add_conditional_edges("customer", after_customer, [*agents, "human_request"])
    else:
        graph.add_conditional_edges("customer", active_agent, agents)
    graph.add_conditional_edges("tools", active_agent, agents)
    graph.add_edge("human", "customer")
    return graph.compile(checkpointer=checkpointer)
