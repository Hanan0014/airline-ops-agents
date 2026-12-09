"""The τ² wrapper, driven by τ²'s own orchestrator with a scripted customer (no LLM, no network)."""

from __future__ import annotations

import json
import random

import pytest
from langchain_core.messages import AIMessage
from scripting import ScriptedModel, tool_call
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.domains.airline.environment import get_environment, get_tasks
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry
from tau2.user.user_simulator_base import HalfDuplexUser, UserState

from airline_agents.config import ModelConfig
from airline_agents.runtime.tau2_agent import (
    BASELINE_AGENT_NAME,
    MULTIAGENT_AGENT_NAME,
    Tau2GraphAgent,
    model_config_from_tau2,
    register,
)

STOP = "###STOP###"


class ScriptedCustomer(HalfDuplexUser[UserState]):
    def __init__(self, lines: list[str]) -> None:
        super().__init__()
        self.lines = list(lines)

    def get_init_state(self, message_history=None) -> UserState:
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        reply = UserMessage(role="user", content=self.lines.pop(0))
        state.messages.append(reply)
        return reply, state

    def set_seed(self, seed: int) -> None:
        pass


def _run(model: ScriptedModel, lines: list[str], **agent_kwargs):
    env = get_environment()
    agent = Tau2GraphAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(), model=model, **agent_kwargs
    )
    task = get_tasks("train")[0]
    orchestrator = Orchestrator(
        domain="airline",
        agent=agent,
        user=ScriptedCustomer(lines),
        environment=env,
        task=task,
        max_steps=30,
        validate_communication=True,  # τ² rejects empty and mixed text+tool messages
    )
    return orchestrator.run()


def test_full_conversation_through_the_tau2_orchestrator():
    model = ScriptedModel(
        [
            AIMessage(content="Sure. What's the reservation id?"),
            tool_call("get_reservation_details", {"reservation_id": "AIXC49"}, "c1"),
            AIMessage(content="AIXC49 flies LAX to BOS on 2024-05-20."),
        ]
    )
    run = _run(model, ["Where does my trip go?", "It's AIXC49", STOP])

    assert run.termination_reason == "user_stop"
    roles = [(m.role, bool(getattr(m, "tool_calls", None))) for m in run.messages]
    assert roles == [
        ("assistant", False),  # greeting
        ("user", False),
        ("assistant", False),
        ("user", False),
        ("assistant", True),  # tool call, executed by τ²
        ("tool", False),
        ("assistant", False),
        ("user", False),
    ]
    tool_msg = run.messages[5]
    assert isinstance(tool_msg, ToolMessage)
    assert json.loads(tool_msg.content)["user_id"] == "mia_li_3668"
    # the model saw τ²'s real tool result
    assert json.loads(model.calls[2][-1].content)["reservation_id"] == "AIXC49"


def test_tool_call_message_has_no_text_and_carries_the_call():
    model = ScriptedModel([tool_call("list_all_airports", {}, "c9"), AIMessage(content="Done.")])
    run = _run(model, ["list airports", STOP])
    call_msg = run.messages[2]
    assert isinstance(call_msg, AssistantMessage)
    assert not call_msg.has_text_content()
    [call] = call_msg.tool_calls
    assert (call.id, call.name, call.arguments, call.requestor) == (
        "c9",
        "list_all_airports",
        {},
        "assistant",
    )


def test_tau2_tool_errors_reach_the_model():
    model = ScriptedModel(
        [
            tool_call("get_user_details", {"user_id": "nobody_1"}),
            AIMessage(content="I can't find that user."),
        ]
    )
    run = _run(model, ["I'm nobody_1", STOP])
    assert run.messages[3].error
    assert "not found" in model.calls[1][-1].content


def test_wrapper_rejects_tools_that_do_not_match_the_registry():
    env = get_environment()
    with pytest.raises(ValueError, match="tool"):
        Tau2GraphAgent(
            tools=env.get_tools()[:3], domain_policy="p", model=ScriptedModel([AIMessage("x")])
        )


# ---------------------------------------------------------------- registration & model config


def test_register_adds_the_baseline_agent_once():
    register()
    register()  # idempotent: run_tau2 and tests may both call it
    assert registry.get_agent_factory(BASELINE_AGENT_NAME) is not None


def test_model_config_comes_from_tau2_llm_args():
    cfg = model_config_from_tau2(
        "ollama_chat/qwen3:8b",
        {"temperature": 0.2, "api_base": "http://localhost:11434", "num_ctx": 16384},
    )
    assert cfg.model == "ollama_chat/qwen3:8b"
    assert cfg.temperature == 0.2
    assert cfg.api_base == "http://localhost:11434"
    assert cfg.extra == {"num_ctx": 16384}
    assert cfg.timeout_s >= 600  # local models are slow


def test_cloud_model_config_from_tau2():
    assert model_config_from_tau2("gemini/gemini-3.5-flash-lite", {"temperature": 0}) == (
        ModelConfig(model="gemini/gemini-3.5-flash-lite", temperature=0.0)
    )


# ---------------------------------------------------------------- tracing


def test_conversation_is_traced_with_task_and_trial():
    import random

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from airline_agents.observability.tracing import TraceInfo, Tracer, make_client

    exporter = InMemorySpanExporter()
    client = make_client(
        public_key="pk-lf-test-agent",
        secret_key="sk-lf-test-agent",
        base_url="http://127.0.0.1:9",
        span_exporter=exporter,
    )
    tracer = Tracer(client, public_key="pk-lf-test-agent")
    env = get_environment()
    task = get_tasks("train")[0]
    agent = Tau2GraphAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        model=ScriptedModel([AIMessage(content="Hello!")]),
        tracer=tracer,
        trace_info=TraceInfo(agent=BASELINE_AGENT_NAME, model="fake", task_id=task.id, run="r1"),
        run_seed=42,
    )
    rng = random.Random(42)  # τ² derives per-trial seeds from the run seed like this
    second_trial_seed = [rng.randint(0, 1000000) for _ in range(2)][1]
    Orchestrator(
        domain="airline",
        agent=agent,
        user=ScriptedCustomer(["hi", STOP]),
        environment=env,
        task=task,
        max_steps=10,
        seed=second_trial_seed,
    ).run()

    spans = exporter.get_finished_spans()
    assert spans
    assert {f"{s.context.trace_id:032x}" for s in spans} == {next(iter(agent.trace_ids))}
    tags = set(spans[0].attributes["langfuse.trace.tags"])
    assert {f"task:{task.id}", "trial:1"} <= tags
    assert spans[0].attributes["session.id"] == "r1"


# ---------------------------------------------------------------- token usage for eval reports


def test_assistant_messages_carry_the_llm_token_usage():
    usage = {"input_tokens": 1200, "output_tokens": 30, "total_tokens": 1230}
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "list_all_airports", "args": {}, "id": "c1"}],
                usage_metadata=usage,
            ),
            AIMessage(content="Done.", usage_metadata=usage),
        ]
    )
    run = _run(model, ["list airports", STOP])
    agent_msgs = [m for m in run.messages[1:] if m.role == "assistant"]
    assert [m.usage for m in agent_msgs] == [{"prompt_tokens": 1200, "completion_tokens": 30}] * 2


def test_messages_without_an_llm_call_report_no_usage():
    run = _run(ScriptedModel([AIMessage(content="Hi.")]), ["hello", STOP])
    assert run.messages[2].usage is None


# ---------------------------------------------------------------- multi-agent (T-202)


def test_register_adds_the_multiagent_system():
    register()
    assert registry.get_agent_factory(MULTIAGENT_AGENT_NAME) is not None


def test_multiagent_runs_through_the_tau2_orchestrator_and_counts_routing_tokens():
    from scripting import route_to

    from airline_agents.runtime.tau2_agent import multiagent_graph

    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=route_to("booking").tool_calls, usage_metadata=usage),
            tool_call("get_reservation_details", {"reservation_id": "AIXC49"}, "c1"),
            AIMessage(content="AIXC49 flies LAX to BOS.", usage_metadata=usage),
        ]
    )
    run = _run(model, ["Where does AIXC49 go?", STOP], build_graph=multiagent_graph)
    assert run.termination_reason == "user_stop"
    agent_msgs = [m for m in run.messages[1:] if m.role == "assistant"]
    assert agent_msgs[0].tool_calls[0].name == "get_reservation_details"
    # the routing call's tokens are reported with the first message after it
    assert agent_msgs[0].usage == {"prompt_tokens": 100, "completion_tokens": 10}
    assert agent_msgs[1].usage == {"prompt_tokens": 100, "completion_tokens": 10}


# ---------------------------------------------------------------- guarded (T-204)


def test_register_adds_the_guarded_system():
    from airline_agents.runtime.tau2_agent import GUARDED_AGENT_NAME

    register()
    assert registry.get_agent_factory(GUARDED_AGENT_NAME) is not None


def test_guarded_agent_blocks_an_unconfirmed_write_inside_tau2():
    """Through τ²'s orchestrator: the write is answered by our guardrail, τ² never runs it."""
    from scripting import route_to

    from airline_agents.runtime.tau2_agent import guarded_graph

    model = ScriptedModel(
        [
            route_to("booking"),
            tool_call("get_user_details", {"user_id": "mia_li_3668"}, "c0"),
            tool_call("get_reservation_details", {"reservation_id": "AIXC49"}, "c1"),
            tool_call(
                "update_reservation_passengers",
                {"reservation_id": "AIXC49", "passengers": []},
                "c2",
            ),
            AIMessage(content="I need your confirmation first."),
        ]
    )
    run = _run(
        model, ["I'm Mia Li, mia_li_3668. Fix the names on AIXC49", STOP], build_graph=guarded_graph
    )
    calls = [c.name for m in run.messages if m.role == "assistant" for c in (m.tool_calls or [])]
    assert calls == ["get_user_details", "get_reservation_details"]  # the update never ran


def test_guarded_agent_writes_every_decision_to_the_audit_log_once():
    from scripting import route_to

    from airline_agents.guardrails.audit import InMemoryAuditLog
    from airline_agents.runtime.tau2_agent import guarded_graph

    model = ScriptedModel(
        [
            route_to("booking"),
            tool_call("get_user_details", {"user_id": "mia_li_3668"}, "c0"),
            tool_call("get_reservation_details", {"reservation_id": "AIXC49"}, "c1"),
            tool_call(
                "update_reservation_passengers",
                {"reservation_id": "AIXC49", "passengers": []},
                "c2",
            ),
            AIMessage(content="I need your confirmation first."),
        ]
    )
    audit = InMemoryAuditLog()
    _run(
        model,
        ["I'm Mia Li, mia_li_3668. Fix the names on AIXC49", STOP],
        build_graph=guarded_graph,
        audit=audit,
    )
    [verified, row] = audit.rows()
    assert (verified.layer, verified.outcome) == ("identity", "VERIFIED")
    assert (row.layer, row.outcome, row.tool) == (
        "policy",
        "BLOCK",
        "update_reservation_passengers",
    )
    assert row.rule_id
    assert json.loads(row.args) == {"reservation_id": "AIXC49", "passengers": []}
    assert row.conversation_id


def test_handoff_between_specialists_stays_inside_our_graph():
    """A mixed request (cancel + change) inside τ²: the handoff is internal, τ² sees only
    airline tool calls and one continuous conversation."""
    from scripting import route_to

    from airline_agents.agents.handoff import HANDOFF_TOOL
    from airline_agents.runtime.tau2_agent import multiagent_graph

    model = ScriptedModel(
        [
            route_to("cancellations"),
            tool_call("get_user_details", {"user_id": "mia_li_3668"}, "c0"),
            tool_call(
                HANDOFF_TOOL,
                {"agent": "booking", "reason": "change", "open_request": "change AIXC49"},
                "h1",
            ),
            AIMessage("Which new date would you like for AIXC49?"),
        ]
    )
    run = _run(
        model,
        ["I'm Mia Li, mia_li_3668. Cancel one trip and change AIXC49.", STOP],
        build_graph=multiagent_graph,
    )
    calls = [c.name for m in run.messages if m.role == "assistant" for c in (m.tool_calls or [])]
    assert calls == ["get_user_details"]
    assert HANDOFF_TOOL not in calls
    texts = [m.content for m in run.messages if m.role == "assistant" and m.content]
    assert "Which new date would you like for AIXC49?" in texts


# ---------------------------------------------------------------- T-309 scripted reviewer


def test_guarded_runs_keep_the_auto_approver_unless_the_scripted_reviewer_is_on(monkeypatch):
    from airline_agents.runtime.tau2_agent import GUARDED_AGENT_NAME, approver_for

    monkeypatch.delenv("AIRLINE_OPS_REVIEWER", raising=False)
    assert approver_for(GUARDED_AGENT_NAME, get_tasks("train")[0]) is None


def test_scripted_reviewer_gets_the_task_ground_truth(monkeypatch, tmp_path):
    from airline_agents.hitl.scripted_reviewer import JsonlEscalationLog, ScriptedReviewer
    from airline_agents.runtime.tau2_agent import GUARDED_AGENT_NAME, approver_for

    monkeypatch.setenv("AIRLINE_OPS_REVIEWER", "scripted")
    monkeypatch.setenv("AIRLINE_OPS_ESCALATION_LOG", str(tmp_path / "e.jsonl"))
    task = get_tasks("train")[0]
    reviewer = approver_for(GUARDED_AGENT_NAME, task)
    assert isinstance(reviewer, ScriptedReviewer)
    assert reviewer.task_id == str(task.id)
    assert isinstance(reviewer.log, JsonlEscalationLog)


def test_scripted_reviewer_needs_a_task(monkeypatch):
    from airline_agents.runtime.tau2_agent import GUARDED_AGENT_NAME, approver_for

    monkeypatch.setenv("AIRLINE_OPS_REVIEWER", "scripted")
    with pytest.raises(ValueError, match="task"):
        approver_for(GUARDED_AGENT_NAME, None)


def test_scripted_reviewer_only_applies_to_the_guarded_system(monkeypatch):
    from airline_agents.runtime.tau2_agent import BASELINE_AGENT_NAME, approver_for

    monkeypatch.setenv("AIRLINE_OPS_REVIEWER", "scripted")
    assert approver_for(BASELINE_AGENT_NAME, get_tasks("train")[0]) is None


def test_guarded_agent_asks_the_scripted_reviewer_inside_tau2(monkeypatch):
    """The approver handed to the graph is the one that answers approval requests."""
    from airline_agents.runtime import tau2_agent

    seen = {}
    real_graph = tau2_agent.guarded_graph

    def fake_graph(model, **kwargs):
        seen.update(kwargs)
        return real_graph(model, **kwargs)

    monkeypatch.setenv("AIRLINE_OPS_REVIEWER", "scripted")
    monkeypatch.setattr(tau2_agent, "guarded_graph", fake_graph)
    env = get_environment()
    task = get_tasks("train")[0]
    tau2_agent.create_guarded_agent(
        env.get_tools(), env.get_policy(), llm="ollama/test-model", task=task
    )
    assert seen["approver"].task_id == str(task.id)


def test_agent_tells_the_scripted_reviewer_which_trial_it_is():
    from airline_agents.hitl.scripted_reviewer import InMemoryEscalationLog, ScriptedReviewer

    env = get_environment()
    reviewer = ScriptedReviewer("0", [], log=InMemoryEscalationLog())
    agent = Tau2GraphAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        model=ScriptedModel([AIMessage(content="Hi")]),
        run_seed=42,
        reviewer=reviewer,
    )
    first_trial_seed = random.Random(42).randint(0, 1_000_000)  # how τ² seeds trial 0
    agent.set_seed(first_trial_seed)
    agent.get_init_state()
    assert reviewer.trial == 0
