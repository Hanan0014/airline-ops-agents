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
        self.bound_tools: list[dict[str, Any]] | None = None

    def bind_tools(self, tools: list[dict[str, Any]], **_: Any) -> ScriptedModel:
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[BaseMessage], *_: Any, **__: Any) -> AIMessage:
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return reply(messages) if callable(reply) else reply


def tool_call(name: str, args: dict[str, Any] | None = None, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])
