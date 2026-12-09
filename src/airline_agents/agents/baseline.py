"""Baseline (Experiment 1): one ReAct specialist with all 14 tools and the full policy.

    START -> customer -> specialist -> (tool call?) -> tools -> specialist ...
                 ^                  \\-> (text) -----------------> customer

The graph pauses with `interrupt()` whenever something outside it must happen:
- `customer` pauses with {"kind": "reply", "text"} and resumes with the customer's next message;
- `tools` pauses with {"kind": "tool_call", "id", "name", "args"} and resumes with the result,
  unless a `run_tool` function is given (live runtime), in which case it runs the tool itself.
In τ² evals the orchestrator executes tools, so `run_tool` is left out (docs/architecture.md §5).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt
from pydantic_core import to_jsonable_python

from airline_agents.agents.specialist import (
    DEFAULT_LIMITS,
    AgentState,
    Limits,
    ToolCallingModel,
    make_specialist_node,
)
from airline_agents.observability.tracing import record_tool_call
from airline_agents.tools.backend import AirlineBackend, call_tool
from airline_agents.tools.errors import ToolError
from airline_agents.tools.registry import TOOLS

ToolRunner = Callable[[str, dict[str, Any]], str]

AGENT_INSTRUCTIONS = """\
You are a customer service agent for an airline. Help the customer by following the policy
below exactly; never make up information, procedures or policies.

How to work:
- Each message is EITHER one tool call OR one message to the customer, never both.
- First verify the customer's identity: get their user id and look up their profile.
- Always look up the user, reservation or flight with a tool before changing anything.
- Before any action that changes a booking or moves money, state exactly what you will do
  (including amounts and payment method) and wait for the customer to explicitly confirm "yes".
- If a request is not allowed by the policy, say so and explain why; do not do it.
- Transfer to a human agent only if the customer asks for one, or the request cannot be
  handled with your tools under the policy.
"""


def system_prompt(policy: str) -> str:
    return f"<instructions>\n{AGENT_INSTRUCTIONS}</instructions>\n<policy>\n{policy}\n</policy>"


def start_input(greeting: str) -> dict[str, Any]:
    """Initial graph input: the greeting the customer has already seen."""
    return {
        "messages": [AIMessage(content=greeting)],
        "steps_this_turn": 0,
        "tool_calls_total": 0,
        "handed_off": False,
    }


def build_baseline_graph(
    model: ToolCallingModel,
    *,
    policy: str,
    run_tool: ToolRunner | None = None,
    limits: Limits = DEFAULT_LIMITS,
    checkpointer: BaseCheckpointSaver | None = None,
):
    specialist = make_specialist_node(model, list(TOOLS.values()), system_prompt(policy), limits)

    def customer(state: AgentState) -> dict[str, Any]:
        said = state["messages"][-1]
        text = interrupt({"kind": "reply", "text": said.content})
        return {"messages": [HumanMessage(content=text)], "steps_this_turn": 0}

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

    def after_specialist(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else "customer"

    graph = StateGraph(AgentState)
    graph.add_node("customer", customer)
    graph.add_node("specialist", specialist)
    graph.add_node("tools", tools)
    graph.add_edge(START, "customer")
    graph.add_edge("customer", "specialist")
    graph.add_conditional_edges("specialist", after_specialist, ["tools", "customer"])
    graph.add_edge("tools", "specialist")
    return graph.compile(checkpointer=checkpointer)


def backend_tool_runner(backend: AirlineBackend) -> ToolRunner:
    """Live runtime: run tools on our backend; errors come back as text the model can read."""

    def run(name: str, args: dict[str, Any]) -> str:
        try:
            result = call_tool(backend, name, args)
        except ToolError as exc:
            return f"Error: {exc.message}"
        return result if isinstance(result, str) else json.dumps(to_jsonable_python(result))

    return run
