"""Run our LangGraph agent inside τ²-bench as a turn-based (HalfDuplex) agent.

τ² calls `generate_next_message(message, state)` and wants ONE AssistantMessage back: text for
the customer, or a tool call that τ²'s orchestrator executes. Our graph pauses (`interrupt()`)
exactly at those two points, so each call resumes the graph with the customer's message or the
tool result and returns where it paused next (docs/architecture.md §5).

τ² has no plugin loading: `register()` must run in the same process as the τ² CLI
(scripts/run_tau2.py does this).
"""

from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
)
from tau2.environment.tool import Tool
from tau2.registry import registry

from airline_agents.agents.baseline import build_baseline_graph, start_input
from airline_agents.agents.specialist import DEFAULT_LIMITS, Limits, ToolCallingModel
from airline_agents.config import ModelConfig, Role, get_model_config, is_local
from airline_agents.llm import build_chat_model
from airline_agents.tools.registry import TOOLS

BASELINE_AGENT_NAME = "airline_ops_baseline"
DEFAULT_GREETING = "Hi! How can I help you today?"


class GraphAgentState(BaseModel):
    """What τ² carries between turns: just our graph's thread id (the graph keeps the rest)."""

    thread_id: str


class Tau2GraphAgent(HalfDuplexAgent[GraphAgentState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        model: ToolCallingModel,
        limits: Limits = DEFAULT_LIMITS,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        tau2_names = {tool.name for tool in tools}
        if tau2_names != set(TOOLS):
            raise ValueError(
                "τ² tools do not match our tool registry: "
                f"missing {sorted(set(TOOLS) - tau2_names)}, extra {sorted(tau2_names - set(TOOLS))}"
            )
        # The model sees our registry's schemas (tested to match τ²'s), not τ²'s Tool objects.
        self.graph = build_baseline_graph(
            model, policy=domain_policy, limits=limits, checkpointer=InMemorySaver()
        )

    def get_init_state(self, message_history: list[Message] | None = None) -> GraphAgentState:
        history = message_history or []
        if len(history) > 1:
            raise NotImplementedError("Resuming a τ² conversation mid-way is not supported.")
        greeting = history[0].content if history and history[0].content else DEFAULT_GREETING
        state = GraphAgentState(thread_id=uuid4().hex)
        self.graph.invoke(start_input(greeting), _config(state))  # runs to the first pause
        return state

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: GraphAgentState
    ) -> tuple[AssistantMessage, GraphAgentState]:
        out = self.graph.invoke(Command(resume=_resume_value(message)), _config(state))
        [pause] = out["__interrupt__"]
        return _to_tau2(pause.value), state


def _config(state: GraphAgentState) -> dict[str, Any]:
    return {"configurable": {"thread_id": state.thread_id}}


def _resume_value(message: ValidAgentInputMessage) -> str:
    if isinstance(message, MultiToolMessage):  # we send one call at a time, so one result
        [message] = message.tool_messages
    return message.content or ""


def _to_tau2(pause: dict[str, Any]) -> AssistantMessage:
    if pause["kind"] == "tool_call":
        call = ToolCall(
            id=pause["id"], name=pause["name"], arguments=pause["args"], requestor="assistant"
        )
        return AssistantMessage(role="assistant", content=None, tool_calls=[call])
    return AssistantMessage.text(content=pause["text"])


# ---------------------------------------------------------------- factory & registration


def model_config_from_tau2(llm: str, llm_args: dict[str, Any] | None) -> ModelConfig:
    """Rebuild our ModelConfig from τ²'s --agent-llm / --agent-llm-args."""
    args = dict(llm_args or {})
    temperature = float(args.pop("temperature", 0.0))
    api_base = args.pop("api_base", None)
    if is_local(llm):
        return ModelConfig(
            model=llm,
            temperature=temperature,
            timeout_s=float(os.getenv("LOCAL_LLM_TIMEOUT_S", "600")),
            max_retries=1,
            api_base=api_base,
            extra=args,
        )
    return ModelConfig(model=llm, temperature=temperature, api_base=api_base, extra=args)


def create_baseline_agent(tools: list[Tool], domain_policy: str, **kwargs: Any) -> Tau2GraphAgent:
    llm = kwargs.get("llm")
    cfg = (
        model_config_from_tau2(llm, kwargs.get("llm_args")) if llm else get_model_config(Role.AGENT)
    )
    return Tau2GraphAgent(tools=tools, domain_policy=domain_policy, model=build_chat_model(cfg))


def register() -> None:
    """Make `--agent airline_ops_baseline` available to τ² (safe to call more than once)."""
    if registry.get_agent_factory(BASELINE_AGENT_NAME) is None:
        registry.register_agent_factory(create_baseline_agent, BASELINE_AGENT_NAME)
