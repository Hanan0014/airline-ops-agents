"""A scripted chat model so agent graphs can be tested without any LLM or network."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

Reply = AIMessage | Callable[[list[BaseMessage]], AIMessage]


class ScriptedModel:
    """Stands in for ChatLiteLLM: `bind_tools` records the tools, `invoke` plays the script.

    When the script runs out, the last entry repeats (handy for "loops forever" tests).
    """

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.calls: list[list[BaseMessage]] = []
        self.call_tools: list[list[str]] = []  # tool names bound for each call, in call order
        self.bound_tools: list[dict[str, Any]] | None = None

    def bind_tools(self, tools: list[dict[str, Any]], **_: Any) -> _Bound:
        self.bound_tools = tools
        return _Bound(self, [t["function"]["name"] for t in tools])

    def invoke(self, messages: list[BaseMessage], *_: Any, **__: Any) -> AIMessage:
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return reply(messages) if callable(reply) else reply


def tool_call(name: str, args: dict[str, Any] | None = None, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])


class _Bound:
    """What `bind_tools` returns: remembers its tools so tests can tell which agent called."""

    def __init__(self, model: ScriptedModel, tool_names: list[str]) -> None:
        self.model = model
        self.tool_names = tool_names

    def invoke(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> AIMessage:
        self.model.call_tools.append(self.tool_names)
        return self.model.invoke(messages, *args, **kwargs)


def route_to(
    agent: str, reason: str = "r", context: str = "", call_id: str = "route_1"
) -> AIMessage:
    return tool_call("route_to", {"agent": agent, "reason": reason, "context": context}, call_id)
