"""Disruption agent (T-302): a ReAct loop started by an ops event, not by a customer.

    START -> agent -> (tool call) -> tools -> agent ...
               \\-> (text, or the step limit) -> wrap_up -> END

A false event goes straight to the end. The tools and their checks are in `disruption_desk.py`.
Every rebooking waits for a person: `approver` if given, otherwise `interrupt()`. `wrap_up` is
code: bookings the agent left open go to a person, and every customer gets a message.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from airline_agents.agents.disruption_desk import Desk
from airline_agents.agents.nodes import REVIEW_ACTIONS, reviewer_decision
from airline_agents.agents.specialist import (
    AgentState,
    Limits,
    ToolCallingModel,
    make_specialist_node,
)
from airline_agents.guardrails.decision import Decision, block
from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.pipeline import Approver, approval_request
from airline_agents.observability.tracing import record_guardrail_event, record_tool_call
from airline_agents.tools.ops_tools import OPS_TOOLS

NAME = "disruption"

PROMPT = """\
You work in an airline's operations team. A flight was cancelled or delayed, and you look after
every booking on it. You do not talk to customers directly.

1. Call list_affected_bookings. Handle the bookings in that order, one at a time.
2. For each booking call find_alternatives. It says what the booking needs:
   - rebook: call rebook_disrupted with the flights of the first alternative, copied exactly.
     A person approves it. If they say no, call escalate_booking.
   - escalate: call escalate_booking with a short summary of what happened and what is needed.
   - notify: nothing is missed, the customer only has to know.
3. Then call notify_customer for that booking and go on with the next one.

Make one tool call at a time. If a call is BLOCKED, read the reason and do what it says.
When every booking is handled and every customer is told, reply with one short sentence.
"""


def start_event(desk: Desk) -> dict[str, Any]:
    e = desk.event
    what = "was cancelled" if e.type == "FLIGHT_CANCELLED" else f"is {e.delay_minutes} min late"
    return {
        "messages": [HumanMessage(content=f"Event: flight {e.flight_number} on {e.date} {what}.")]
    }


def default_limits(desk: Desk) -> Limits:
    """Four calls per booking do the job; the rest is room for refused calls."""
    steps = 5 * len(desk.queue) + 10
    return Limits(max_steps_per_turn=steps, max_tool_calls=steps)


def _review(
    desk: Desk, args: dict[str, Any], decision: Decision, call_id: str, approver: Approver | None
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    """Ask a person. Returns what to run (None: nothing), the events, and the refusal text."""
    rid, tool = args["reservation_id"], "rebook_disrupted"
    booking = desk.db["reservations"][rid]
    facts = {**empty_facts(), "reservations": {rid: booking}}
    request = {
        **approval_request(NAME, tool, args, decision, facts=facts, call_id=call_id),
        "current_flights": booking["flights"],
    }
    verdict = approver(request) if approver else interrupt(request)
    choice = reviewer_decision(verdict)
    event = {
        "guardrail": "approval",
        "action": REVIEW_ACTIONS[choice],
        "rule_id": decision.rule_id,
        "reason": str(verdict.get("reason", "")),
        "reviewer": str(verdict.get("reviewer", "")),
        "agent": NAME,
        "tool": tool,
    }
    if choice not in ("approve", "edit"):
        desk.decline(rid)
        return None, [event], f"Not approved. Call escalate_booking for {rid}."
    if choice == "edit":
        try:
            spec = OPS_TOOLS[tool]
            args = spec.input_model.model_validate(verdict.get("edited_args")).model_dump()
            same = args["reservation_id"] == rid
        except ValidationError:
            same = False
        if not same:
            desk.decline(rid)
            return None, [event], f"The reviewer's change is not usable. Escalate {rid}."
    # Checked again: seats may have gone while the person was deciding.
    again = desk.check(tool, args, by_reviewer=True)
    events = [event, again.as_event("policy", NAME, tool)]
    if again.blocked:
        if choice == "edit":
            desk.decline(rid)
        return None, events, f"BLOCKED by {again.rule_id}: {again.reason}"
    return args, events, ""


def build_disruption_graph(
    model: ToolCallingModel,
    desk: Desk,
    *,
    approver: Approver | None = None,
    limits: Limits | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    agent = make_specialist_node(
        model, list(OPS_TOOLS.values()), PROMPT, limits or default_limits(desk), name=NAME
    )

    def tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        call = state["messages"][-1].tool_calls[0]
        name, events = call["name"], []

        def answer(text: str) -> dict[str, Any]:
            for event in events:
                record_guardrail_event(config, event, call["args"])
            record_tool_call(config, name, call["args"], text, OPS_TOOLS)
            message = ToolMessage(content=text, tool_call_id=call["id"], name=name)
            return {"messages": [message], "guardrail_log": events}

        spec = OPS_TOOLS.get(name)
        if spec is None:
            return answer(f"Error: unknown tool {name}.")
        try:
            args = spec.input_model.model_validate(call["args"]).model_dump()
        except ValidationError as exc:
            fields = ", ".join(".".join(map(str, e["loc"])) or "input" for e in exc.errors())
            return answer(f"Error: wrong arguments: {fields}.")

        if spec.is_write:
            decision = desk.check(name, args)
            events.append(decision.as_event("policy", NAME, name))
            if decision.blocked:
                return answer(f"BLOCKED by {decision.rule_id}: {decision.reason}")
            if decision.outcome == "NEEDS_APPROVAL":
                approved, more, refusal = _review(desk, args, decision, call["id"], approver)
                events.extend(more)
                if approved is None:
                    return answer(refusal)
                args = approved
        try:
            return answer(json.dumps(desk.run(name, args)))
        except LookupError as exc:
            return answer(f"Error: {exc.args[0]}")

    def wrap_up(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        if not desk.event_is_real():
            decision = block("DISR-01", "The flight data does not show this event.")
        elif left := desk.close("not finished by the agent"):
            decision = block("DISR-09", f"Left open, given to a person: {', '.join(left)}.")
        else:
            return {}
        event = decision.as_event("policy", NAME, "escalate_booking")
        record_guardrail_event(config, event)
        return {"guardrail_log": [event]}

    def after_agent(state: AgentState) -> str:
        called = state["messages"][-1].tool_calls and not state.get("handed_off")
        return "tools" if called else "wrap_up"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("wrap_up", wrap_up)
    graph.add_conditional_edges(
        START, lambda _: "agent" if desk.event_is_real() else "wrap_up", ["agent", "wrap_up"]
    )
    graph.add_conditional_edges("agent", after_agent, ["tools", "wrap_up"])
    graph.add_edge("tools", "agent")
    graph.add_edge("wrap_up", END)
    return graph.compile(checkpointer=checkpointer)
