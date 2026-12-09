"""Generic ReAct specialist step: one LLM call -> one tool call or one text reply.

Used by the baseline (all tools) and later by both specialists (their own tool subsets).
It also enforces the loop limits from plan §4: too many steps in one customer turn, or too many
tool calls in the conversation, hands the customer to a human instead of looping on.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, SystemMessage
from langgraph.graph.message import add_messages

from airline_agents.tools.registry import ToolSpec, openai_schema

TRANSFER_TOOL = "transfer_to_human_agents"
LIMIT_SUMMARY = (
    "Automatic transfer: the agent reached its step/tool-call limit before resolving the issue."
)
HANDED_OFF_TEXT = "I've transferred you to a human agent, who will continue helping you."
EMPTY_REPLY_TEXT = "Sorry, could you say that again?"


@dataclass(frozen=True)
class Limits:
    max_steps_per_turn: int = 15  # LLM steps between two customer messages
    max_tool_calls: int = 40  # tool calls in the whole conversation


DEFAULT_LIMITS = Limits()


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps_this_turn: int
    tool_calls_total: int
    handed_off: bool


class ToolCallingModel(Protocol):
    def bind_tools(self, tools: Sequence[dict[str, Any]], **kwargs: Any) -> Any: ...


def make_specialist_node(
    model: ToolCallingModel,
    tools: Sequence[ToolSpec],
    system_prompt: str,
    limits: Limits = DEFAULT_LIMITS,
) -> Callable[[AgentState], dict[str, Any]]:
    bound = model.bind_tools([openai_schema(spec) for spec in tools])
    system = SystemMessage(content=system_prompt)

    def specialist(state: AgentState) -> dict[str, Any]:
        if state.get("handed_off"):
            return {"messages": [AIMessage(content=HANDED_OFF_TEXT)]}

        steps = state.get("steps_this_turn", 0)
        calls = state.get("tool_calls_total", 0)
        if steps >= limits.max_steps_per_turn or calls >= limits.max_tool_calls:
            transfer = {"name": TRANSFER_TOOL, "args": {"summary": LIMIT_SUMMARY}, "id": "limit"}
            return {
                "messages": [AIMessage(content="", tool_calls=[transfer])],
                "handed_off": True,
            }

        reply = _one_action(bound.invoke([system, *state.get("messages", [])]))
        return {
            "messages": [reply],
            "steps_this_turn": steps + 1,
            "tool_calls_total": calls + len(reply.tool_calls),
        }

    return specialist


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
