"""Graph nodes shared by every agent graph: the customer pause and tool execution.

- `customer` pauses with {"kind": "reply", "text"} and resumes with the customer's next message.
- `tools` pauses with {"kind": "tool_call", "id", "name", "args"} and resumes with the result
  (eval runtime: τ² executes tools), or runs the tool itself when given `run_tool` (live runtime).
  Before either, the permission guardrail checks that the calling agent owns the tool; a blocked
  call is answered with an error inside the graph — it never reaches τ² or the backend.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from airline_agents.agents.specialist import AgentState
from airline_agents.guardrails.permissions import BASELINE, check_permission, log_block
from airline_agents.observability.tracing import record_guardrail_event, record_tool_call

ToolRunner = Callable[[str, dict[str, Any]], str]


def customer_node(state: AgentState) -> dict[str, Any]:
    said = state["messages"][-1]
    text = interrupt({"kind": "reply", "text": said.content})
    return {"messages": [HumanMessage(content=text)], "steps_this_turn": 0}


def make_tools_node(
    run_tool: ToolRunner | None,
) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    def tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        message = state["messages"][-1]
        call = message.tool_calls[0]
        verdict = check_permission(message.name or BASELINE, call["name"])
        if not verdict.allowed:
            log_block(verdict)
            record_guardrail_event(config, verdict.as_event(), call["args"])
            return {
                "messages": [
                    ToolMessage(
                        content=f"Error: Permission denied. {verdict.reason}",
                        tool_call_id=call["id"],
                    )
                ],
                "guardrail_log": [verdict.as_event()],
            }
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
