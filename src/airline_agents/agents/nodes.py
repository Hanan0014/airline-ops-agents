"""Graph nodes shared by every agent graph: the customer pause and tool execution.

- `customer` pauses with {"kind": "reply", "text"} and resumes with the customer's next message.
- `tools` pauses with {"kind": "tool_call", "id", "name", "args"} and resumes with the result
  (eval runtime: τ² executes tools), or runs the tool itself when given `run_tool` (live runtime).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from airline_agents.agents.specialist import AgentState
from airline_agents.observability.tracing import record_tool_call

ToolRunner = Callable[[str, dict[str, Any]], str]


def customer_node(state: AgentState) -> dict[str, Any]:
    said = state["messages"][-1]
    text = interrupt({"kind": "reply", "text": said.content})
    return {"messages": [HumanMessage(content=text)], "steps_this_turn": 0}


def make_tools_node(
    run_tool: ToolRunner | None,
) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    def tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        call = state["messages"][-1].tool_calls[0]
        if run_tool is not None:
            result = run_tool(call["name"], call["args"])
        else:
            result = interrupt(
                {"kind": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]}
            )
        record_tool_call(config, call["name"], call["args"], result)
        return {"messages": [ToolMessage(content=result, tool_call_id=call["id"])]}

    return tools


def wants_tool(state: AgentState) -> str:
    """After an agent step: run its tool call, or give the turn back to the customer."""
    return "tools" if state["messages"][-1].tool_calls else "customer"
