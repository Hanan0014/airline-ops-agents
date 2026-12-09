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
from collections.abc import Callable
from dataclasses import replace
from functools import partial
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
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.agents.specialist import DEFAULT_LIMITS, Limits, ToolCallingModel
from airline_agents.config import ModelConfig, Role, get_model_config, is_local
from airline_agents.guardrails.audit import AuditLog, audit_log_from_env, audit_rows
from airline_agents.guardrails.idempotency import InMemoryIdempotencyStore
from airline_agents.guardrails.pipeline import auto_approve
from airline_agents.hitl.scripted_reviewer import (
    ScriptedReviewer,
    escalation_log_from_env,
    scripted_reviewer_enabled,
)
from airline_agents.llm import build_chat_model
from airline_agents.observability.tracing import (
    ConversationTrace,
    TraceInfo,
    Tracer,
    get_tracer,
    trial_for_seed,
)
from airline_agents.tools.registry import TOOLS

BASELINE_AGENT_NAME = "airline_ops_baseline"
MULTIAGENT_AGENT_NAME = "airline_ops"
# Experiment 2: coordinator + both specialists (Cancellations was a stub until T-303).
multiagent_graph = build_multiagent_graph
# Experiment 3: the same graph with the guardrail pipeline on. Approvals are auto-approved (and
# traced as such) unless the run asks for the scripted reviewer (T-309, `--reviewer scripted`).
GUARDED_AGENT_NAME = "airline_ops_guarded"
guarded_graph = partial(
    build_multiagent_graph,
    guardrails=True,
    approver=auto_approve,
    idempotency=InMemoryIdempotencyStore(),  # keys are per conversation (thread id)
)
GraphBuilder = Callable[..., Any]  # (model, *, policy, limits, checkpointer) -> compiled graph
DEFAULT_GREETING = "Hi! How can I help you today?"
# Set by scripts/run_tau2.py so traces carry the run name and the trial number.
RUN_NAME_ENV = "AIRLINE_OPS_RUN"
RUN_SEED_ENV = "AIRLINE_OPS_RUN_SEED"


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
        tracer: Tracer | None = None,
        trace_info: TraceInfo | None = None,
        run_seed: int | None = None,
        build_graph: GraphBuilder = build_baseline_graph,
        audit: AuditLog | None = None,
        reviewer: ScriptedReviewer | None = None,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.audit = audit
        self.reviewer = reviewer  # eval only: told the trial so its log joins τ²'s results
        self.tracer = tracer or Tracer(None)
        self.trace_info = trace_info or TraceInfo(agent=BASELINE_AGENT_NAME, model="unknown")
        self.run_seed = run_seed
        self.seed: int | None = None
        self._traces: dict[str, ConversationTrace] = {}
        self._reported: dict[str, dict[str, int]] = {}  # thread -> tokens already reported
        self._audited: dict[str, int] = {}  # thread -> guardrail_log entries already audited
        tau2_names = {tool.name for tool in tools}
        if tau2_names != set(TOOLS):
            raise ValueError(
                "τ² tools do not match our tool registry: "
                f"missing {sorted(set(TOOLS) - tau2_names)}, extra {sorted(tau2_names - set(TOOLS))}"
            )
        # The model sees our registry's schemas (tested to match τ²'s), not τ²'s Tool objects.
        self.graph = build_graph(
            model, policy=domain_policy, limits=limits, checkpointer=InMemorySaver()
        )

    def get_init_state(self, message_history: list[Message] | None = None) -> GraphAgentState:
        history = message_history or []
        if len(history) > 1:
            raise NotImplementedError("Resuming a τ² conversation mid-way is not supported.")
        greeting = history[0].content if history and history[0].content else DEFAULT_GREETING
        state = GraphAgentState(thread_id=uuid4().hex)
        trial = (
            trial_for_seed(self.run_seed, self.seed)
            if self.run_seed is not None and self.seed is not None
            else None
        )
        info = replace(self.trace_info, seed=self.seed, trial=trial)
        if self.reviewer is not None:
            self.reviewer.trial = trial
        self._traces[state.thread_id] = self.tracer.conversation(info)
        self._invoke(start_input(greeting), state)  # runs to the first pause
        return state

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: GraphAgentState
    ) -> tuple[AssistantMessage, GraphAgentState]:
        out = self._invoke(Command(resume=_resume_value(message)), state)
        [pause] = out["__interrupt__"]
        reply = _to_tau2(pause.value)
        reply.usage, reply.cost = self._last_llm_usage(state)
        return reply, state

    def set_seed(self, seed: int) -> None:
        """τ² calls this with the per-trial seed before the conversation starts."""
        self.seed = seed

    def stop(self, message=None, state=None) -> None:
        self.tracer.flush()

    @property
    def trace_ids(self) -> set[str]:
        return {t.trace_id for t in self._traces.values() if t.trace_id}

    def _last_llm_usage(self, state: GraphAgentState) -> tuple[dict[str, int] | None, float | None]:
        """Tokens (and list-price cost) of the LLM calls made since the previous message.

        Usually one specialist step; in the multi-agent graph also the coordinator's routing
        call, which leaves no message of its own. Fixed texts (hand-off, limits) report none.
        """
        total = self.graph.get_state(_config(state)).values.get("llm_usage") or {}
        before = self._reported.get(state.thread_id, {})
        self._reported[state.thread_id] = dict(total)
        prompt = total.get("input_tokens", 0) - before.get("input_tokens", 0)
        completion = total.get("output_tokens", 0) - before.get("output_tokens", 0)
        if not (prompt or completion):
            return None, None
        return {"prompt_tokens": prompt, "completion_tokens": completion}, _list_price(
            self.trace_info.model, prompt, completion
        )

    def _invoke(self, payload: Any, state: GraphAgentState) -> dict[str, Any]:
        trace = self._traces[state.thread_id]
        with trace.turn() as extra:
            out = self.graph.invoke(payload, {**_config(state), **extra})
        self._report_guardrails(state, trace)
        return out

    def _report_guardrails(self, state: GraphAgentState, trace: ConversationTrace) -> None:
        """New guardrail decisions of this turn → audit rows + trace score/tags (T-208).

        Read from the checkpointed log after the turn, so a node re-run on resume is not
        counted twice.
        """
        log = self.graph.get_state(_config(state)).values.get("guardrail_log") or []
        seen = self._audited.get(state.thread_id, 0)
        new = log[seen:]
        self._audited[state.thread_id] = len(log)
        if not new:
            return
        if self.audit is not None:
            self.audit.write(
                audit_rows(new, conversation_id=state.thread_id, trace_id=trace.trace_id)
            )
        trace.report_guardrails(new)


def _list_price(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """LiteLLM's list price in USD (free-tier calls cost nothing; this shows the paid price)."""
    import litellm

    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
    except Exception:  # noqa: BLE001 - unknown model / price: report no cost rather than fail
        return None
    return prompt_cost + completion_cost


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
    return _create_agent(tools, domain_policy, BASELINE_AGENT_NAME, build_baseline_graph, kwargs)


def create_multiagent_agent(tools: list[Tool], domain_policy: str, **kwargs: Any) -> Tau2GraphAgent:
    return _create_agent(tools, domain_policy, MULTIAGENT_AGENT_NAME, multiagent_graph, kwargs)


def create_guarded_agent(tools: list[Tool], domain_policy: str, **kwargs: Any) -> Tau2GraphAgent:
    return _create_agent(tools, domain_policy, GUARDED_AGENT_NAME, guarded_graph, kwargs)


def _create_agent(
    tools: list[Tool],
    domain_policy: str,
    name: str,
    build_graph: GraphBuilder,
    kwargs: dict[str, Any],
) -> Tau2GraphAgent:
    llm = kwargs.get("llm")
    cfg = (
        model_config_from_tau2(llm, kwargs.get("llm_args")) if llm else get_model_config(Role.AGENT)
    )
    task = kwargs.get("task")
    run_seed = os.getenv(RUN_SEED_ENV)
    approver = approver_for(name, task)
    if approver is not None:
        build_graph = partial(build_graph, approver=approver)
    return Tau2GraphAgent(
        tools=tools,
        domain_policy=domain_policy,
        model=build_chat_model(cfg),
        tracer=get_tracer(),
        trace_info=TraceInfo(
            agent=name,
            model=cfg.model,
            task_id=str(task.id) if task is not None else None,
            run=os.getenv(RUN_NAME_ENV) or None,
        ),
        run_seed=int(run_seed) if run_seed else None,
        build_graph=build_graph,
        audit=audit_log_from_env(),
        reviewer=approver,
    )


def approver_for(name: str, task: Any) -> ScriptedReviewer | None:
    """The scripted reviewer for this task when the eval run asked for it (guarded system only);
    None keeps the graph's own approver."""
    if name != GUARDED_AGENT_NAME or not scripted_reviewer_enabled():
        return None
    if task is None:
        raise ValueError("The scripted reviewer needs the τ² task (its ground truth).")
    return ScriptedReviewer.from_task(task, log=escalation_log_from_env())


def register() -> None:
    """Make our agents available to τ²: `--agent airline_ops_baseline` (Experiment 1),
    `airline_ops` (2: multi-agent) and `airline_ops_guarded` (3: multi-agent + guardrails).

    Safe to call more than once.
    """
    for name, factory in (
        (BASELINE_AGENT_NAME, create_baseline_agent),
        (MULTIAGENT_AGENT_NAME, create_multiagent_agent),
        (GUARDED_AGENT_NAME, create_guarded_agent),
    ):
        if registry.get_agent_factory(name) is None:
            registry.register_agent_factory(factory, name)
