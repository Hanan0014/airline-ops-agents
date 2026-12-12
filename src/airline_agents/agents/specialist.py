"""Generic ReAct specialist step: one LLM call -> one tool call or one text reply.

Used by the baseline (all tools) and later by both specialists (their own tool subsets).
It also enforces the loop limits from plan §4: too many steps in one customer turn, or too many
tool calls in the conversation, hands the customer to a human instead of looping on.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages

from airline_agents.agents.handoff import HANDOFF_TOOL, handle_handoff, handoff_schema
from airline_agents.guardrails.facts import merge_facts
from airline_agents.guardrails.fraud import union_signals
from airline_agents.guardrails.identity import too_many_attempts_event, verification_failed
from airline_agents.guardrails.input_checks import max_risk
from airline_agents.guardrails.limits import LoopLimits
from airline_agents.observability.tracing import record_guardrail_event
from airline_agents.tools.registry import ToolSpec, openai_schema

TRANSFER_TOOL = "transfer_to_human_agents"
LIMIT_SUMMARY = (
    "Automatic transfer: the agent reached its step/tool-call limit before resolving the issue."
)
IDENTITY_SUMMARY = (
    "Automatic transfer: the customer's identity could not be verified after several attempts."
)
HANDED_OFF_TEXT = "I've transferred you to a human agent, who will continue helping you."
EMPTY_REPLY_TEXT = "Sorry, could you say that again?"


Limits = LoopLimits  # MAX_STEPS_PER_TURN / MAX_TOOL_CALLS, see guardrails/limits.py
DEFAULT_LIMITS = LoopLimits.from_env()


def add_usage(total: dict[str, int] | None, new: dict[str, int] | None) -> dict[str, int]:
    """Reducer: running input/output token totals of every LLM call in the conversation."""
    total = total or {}
    new = new or {}
    return {k: total.get(k, 0) + new.get(k, 0) for k in ("input_tokens", "output_tokens")}


def usage_update(message: Any) -> dict[str, Any]:
    """State update adding one LLM reply's tokens to `llm_usage` (empty if it reported none)."""
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return {}
    return {"llm_usage": {k: usage.get(k, 0) for k in ("input_tokens", "output_tokens")}}


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_usage: Annotated[dict[str, int], add_usage]  # includes calls that leave no message
    guardrail_log: Annotated[list[dict[str, str]], operator.add]  # every guardrail decision
    facts: Annotated[dict[str, Any], merge_facts]  # looked-up data the guardrails trust (P-01)
    input_risk: Annotated[str, max_risk]  # highest input-check risk so far (T-207)
    identity: dict[str, Any]  # verification state, see guardrails/identity (T-209)
    fraud_signals: Annotated[list[str], union_signals]  # see guardrails/fraud (T-209)
    steps_this_turn: int
    handoffs_this_turn: int  # specialist handoffs since the last customer message (T-304)
    tool_calls_total: int
    handed_off: bool
    plan: dict[str, Any] | None  # approved multi-step plan: {"steps", "next"} (T-305)
    human_requests: int  # requests for a person so far (T-612)
    human_step: str | None  # "ask" | "transfer": what the human-request rule says now (T-612)
    transfer_reason: str  # why the rule transfers, for the transfer record (T-612)
    transfer: dict[str, Any] | None  # the transfer record sent with the transfer (T-612)


class ToolCallingModel(Protocol):
    def bind_tools(self, tools: Sequence[dict[str, Any]], **kwargs: Any) -> Any: ...


def make_specialist_node(
    model: ToolCallingModel,
    tools: Sequence[ToolSpec],
    system_prompt: str,
    limits: Limits = DEFAULT_LIMITS,
    name: str | None = None,
    handoff_targets: Sequence[str] = (),
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A specialist step. With a `name` (multi-agent graph) it tags its messages, sees only its
    own tool calls (`agent_view`) and gets the latest handoff note addressed to it. With
    `handoff_targets` it may also call `handoff_to` (T-304), handled here, not by the tools node. `extra_schemas` are internal tools the tools node answers
    (`submit_plan` in the guarded graph, T-305)."""
    schemas = [openai_schema(spec) for spec in tools]
    if handoff_targets:
        schemas.append(handoff_schema(handoff_targets))
    schemas += extra_schemas
    bound = model.bind_tools(schemas)
    system = SystemMessage(content=system_prompt)

    # Annotated as a plain dict on purpose: LangGraph uses a node's type hint as its input
    # schema, and `AgentState` would hide multi-agent keys such as `handoff_history`.
    def specialist(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        if state.get("handed_off"):
            return {"messages": [AIMessage(content=HANDED_OFF_TEXT, name=name)]}

        if verification_failed(state.get("identity")):  # ID-03: stop and hand over
            transfer = {"name": TRANSFER_TOOL, "args": {"summary": IDENTITY_SUMMARY}, "id": "id03"}
            event = too_many_attempts_event()
            record_guardrail_event(config, event)
            return {
                "messages": [AIMessage(content="", tool_calls=[transfer], name=name)],
                "handed_off": True,
                "guardrail_log": [event],
            }

        steps = state.get("steps_this_turn", 0)
        calls = state.get("tool_calls_total", 0)
        if steps >= limits.max_steps_per_turn or calls >= limits.max_tool_calls:
            transfer = {"name": TRANSFER_TOOL, "args": {"summary": LIMIT_SUMMARY}, "id": "limit"}
            event = limit_event(limits, steps, calls, name)
            record_guardrail_event(config, event)
            return {
                "messages": [AIMessage(content="", tool_calls=[transfer], name=name)],
                "handed_off": True,
                "guardrail_log": [event],
            }

        messages = state.get("messages", [])
        if name is None:
            prompt = [system, *messages]
        else:
            prompt = [system, *_handoff_note(state, name), *agent_view(messages, name)]
        reply = _one_action(bound.invoke(prompt))
        reply.name = name
        counted = {
            "steps_this_turn": steps + 1,
            "tool_calls_total": calls + len(reply.tool_calls),
            **usage_update(reply),
        }
        if handoff_targets and reply.tool_calls and reply.tool_calls[0]["name"] == HANDOFF_TOOL:
            return {**handle_handoff(state, reply, name, handoff_targets), **counted}
        return {"messages": [reply], **counted}

    return specialist


def limit_event(limits: LoopLimits, steps: int, calls: int, agent: str | None) -> dict[str, str]:
    """Guardrail log entry for a loop-limit hand-off (LIM-04 steps, LIM-05 tool calls)."""
    if steps >= limits.max_steps_per_turn:
        rule, why = "LIM-04", f"{steps} steps in one turn (limit {limits.max_steps_per_turn})"
    else:
        rule, why = "LIM-05", f"{calls} tool calls (limit {limits.max_tool_calls})"
    return {
        "guardrail": "limits",
        "action": "BLOCK",
        "rule_id": rule,
        "reason": f"{why}; handed to a human agent.",
        "agent": agent or "baseline",
        "tool": TRANSFER_TOOL,
    }


def agent_view(messages: Sequence[AnyMessage], name: str) -> list[AnyMessage]:
    """The customer transcript plus this agent's own tool calls and their results.

    Other agents' tool calls are hidden: different tools, and some providers reject calls to
    functions that are not bound (docs/architecture.md §3).
    """
    foreign_ids: set[str] = set()
    view: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls and message.name != name:
            foreign_ids.update(call["id"] for call in message.tool_calls)
            continue
        if isinstance(message, ToolMessage) and message.tool_call_id in foreign_ids:
            continue
        view.append(message)
    return view


def _handoff_note(state: dict[str, Any], name: str) -> list[SystemMessage]:
    handoffs = [h for h in state.get("handoff_history", []) if h["target"] == name]
    if not handoffs:
        return []
    last = handoffs[-1]
    return [
        SystemMessage(
            content=(
                f"Handoff from {last['source']}: {last['reason']}. "
                f"Context: {last['context'] or 'none given'}. "
                "Continue the conversation; do not greet the customer again, and do not ask "
                "the customer again for anything listed here (user id, reservation ids, what "
                "was already done)."
            )
        )
    ]


def _one_action(reply: BaseMessage) -> AIMessage:
    """τ² (and our guardrails) take one action per message: a single tool call, or text.

    Token usage is kept so eval reports can count tokens per conversation.
    """
    usage = getattr(reply, "usage_metadata", None)
    tool_calls = getattr(reply, "tool_calls", None) or []
    if tool_calls:
        return AIMessage(content="", tool_calls=[tool_calls[0]], usage_metadata=usage)
    text = reply.text.strip()
    return AIMessage(content=text or EMPTY_REPLY_TEXT, usage_metadata=usage)
