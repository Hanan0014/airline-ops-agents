"""Coordinator: reads the customer's request and routes it to one specialist (plan §4.1).

It has no airline tools — only the internal `route_to(agent, reason, context)`, which is handled
inside our graph and never sent to τ². The decision is a validated `RouteDecision`, so every
routing choice is parseable, traceable and testable. If the request is unclear it asks one short
question instead of guessing. Routing to `human` becomes a `transfer_to_human_agents` call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from airline_agents.agents.specialist import (
    DEFAULT_LIMITS,
    LIMIT_SUMMARY,
    TRANSFER_TOOL,
    Limits,
    ToolCallingModel,
    agent_view,
    limit_event,
    usage_update,
)
from airline_agents.observability.tracing import record_guardrail_event

NAME = "coordinator"
ROUTE_TOOL = "route_to"
CLARIFY_TEXT = (
    "I can help with booking, changing or cancelling a flight, baggage, passenger details "
    "and compensation. What would you like to do?"
)

COORDINATOR_PROMPT = """\
You are the first point of contact for an airline's customer service. You do not perform any
actions yourself: you decide which specialist should handle the customer's request and call
`route_to` exactly once with that specialist.

Specialists:
- booking: book a new flight; change flights, dates or cabin of an existing reservation;
  add or change checked bags; update passenger details; questions about these.
- cancellations: cancel a reservation; refunds; delayed or cancelled flights and compensation
  (travel certificates); complaints about a disrupted trip.
- human: ONLY if the customer explicitly asks for a human agent, or the request is clearly
  outside both specialists (e.g. a lost-baggage claim, a legal complaint).

Rules:
- If the customer's goal is clear, call `route_to` right away. Put everything the specialist
  needs in `context`: user id, reservation ids, flight numbers, dates and what they want.
- If the goal is not clear yet (e.g. only a greeting), ask ONE short question; do not route.
- Never answer policy questions or promise anything yourself; the specialist will.
"""


HUMAN_REQUEST_NOTE = (
    "Requests for a human agent are handled in code before you see them (the customer is asked "
    "once what it is about, and transferred on a second request). So do not route to `human` "
    "because the customer asked for a person earlier; route to `human` only if the request is "
    "clearly outside both specialists."
)


class RouteDecision(BaseModel):
    """Arguments of `route_to`."""

    agent: Literal["booking", "cancellations", "human"] = Field(
        description="The specialist who should handle the request."
    )
    reason: str = Field(description="One short sentence: why this specialist.")
    context: str = Field(
        default="",
        description="Everything the specialist needs: user id, reservation ids, flights, dates, "
        "and what the customer wants.",
    )


ROUTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": ROUTE_TOOL,
        "description": "Send the conversation to the specialist who should handle it.",
        "parameters": {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": ["booking", "cancellations", "human"],
                    "description": RouteDecision.model_fields["agent"].description,
                },
                "reason": {
                    "type": "string",
                    "description": RouteDecision.model_fields["reason"].description,
                },
                "context": {
                    "type": "string",
                    "description": RouteDecision.model_fields["context"].description,
                },
            },
            "required": ["agent", "reason"],
        },
    },
}


def parse_route(reply: Any) -> RouteDecision | None:
    """The routing decision in a model reply, or None (text reply, other tool, bad arguments)."""
    for call in getattr(reply, "tool_calls", None) or []:
        if call["name"] == ROUTE_TOOL:
            try:
                return RouteDecision.model_validate(call["args"])
            except ValidationError:
                return None
    return None


def make_coordinator_node(
    model: ToolCallingModel, limits: Limits = DEFAULT_LIMITS, note: str = ""
) -> Callable[[dict[str, Any]], Command]:
    """`note` is appended to the prompt (the guarded graph adds `HUMAN_REQUEST_NOTE`, T-612)."""
    bound = model.bind_tools([ROUTE_SCHEMA])
    system = SystemMessage(content=f"{COORDINATOR_PROMPT}\n{note}" if note else COORDINATOR_PROMPT)

    def coordinator(
        state: dict[str, Any], config: RunnableConfig
    ) -> Command:  # dict: see specialist
        steps = state.get("steps_this_turn", 0)
        if steps >= limits.max_steps_per_turn:
            event = limit_event(limits, steps, 0, NAME)
            record_guardrail_event(config, event)
            return _to_human(
                RouteDecision(agent="human", reason=LIMIT_SUMMARY), extra={"guardrail_log": [event]}
            )

        reply = bound.invoke([system, *agent_view(state.get("messages", []), NAME)])
        usage = getattr(reply, "usage_metadata", None)
        decision = parse_route(reply)
        counted = {"steps_this_turn": steps + 1, **usage_update(reply)}

        if decision is None:
            asked = reply.text.strip() if not getattr(reply, "tool_calls", None) else ""
            message = AIMessage(content=asked or CLARIFY_TEXT, name=NAME, usage_metadata=usage)
            return Command(
                goto="customer",
                update={"messages": [message], "active_agent": NAME, **counted},
            )
        if decision.agent == "human":
            return _to_human(decision, usage=usage, extra=counted)
        return Command(
            goto=decision.agent,
            update={
                "active_agent": decision.agent,
                "handoff_history": [_handoff(decision)],
                **counted,
            },
        )

    return coordinator


def _handoff(decision: RouteDecision) -> dict[str, str]:
    return {
        "source": NAME,
        "target": decision.agent,
        "reason": decision.reason,
        "context": decision.context,
    }


def _to_human(
    decision: RouteDecision, usage: Any = None, extra: dict[str, Any] | None = None
) -> Command:
    summary = " ".join(part for part in (decision.reason, decision.context) if part)
    transfer = AIMessage(
        content="",
        name=NAME,
        tool_calls=[{"name": TRANSFER_TOOL, "args": {"summary": summary}, "id": "route_human"}],
        usage_metadata=usage,
    )
    return Command(
        goto="tools",
        update={
            "messages": [transfer],
            "active_agent": "human",
            "handed_off": True,
            "handoff_history": [_handoff(decision)],
            **(extra or {}),
        },
    )
