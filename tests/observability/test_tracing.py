"""Langfuse tracing, checked offline: spans go to an in-memory exporter, never to the network."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from airline_agents.agents.baseline import build_baseline_graph, start_input
from airline_agents.observability.tracing import TraceInfo, Tracer, make_client, trial_for_seed

PUBLIC_KEY = "pk-lf-test-tracing"


class FakeToolModel(GenericFakeChatModel):
    """A real LangChain chat model (so LLM callbacks fire) that plays scripted replies."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeToolModel:
        return self


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture(scope="module")
def tracer(exporter) -> Tracer:
    client = make_client(
        public_key=PUBLIC_KEY,
        secret_key="sk-lf-test-tracing",
        base_url="http://127.0.0.1:9",  # never contacted: spans go to the in-memory exporter
        span_exporter=exporter,
    )
    return Tracer(client, public_key=PUBLIC_KEY)


INFO = TraceInfo(
    agent="airline_ops_baseline",
    model="gemini/gemini-3.5-flash-lite",
    task_id="7",
    trial=1,
    seed=123,
    run="t104-test",
)


def _converse(tracer: Tracer, replies: list[AIMessage], customer: list[str], tool_result: str):
    """Run the baseline graph turn by turn, one traced turn per customer message."""
    model = FakeToolModel(messages=iter(replies))
    graph = build_baseline_graph(
        model, policy="policy", run_tool=lambda *_: tool_result, checkpointer=InMemorySaver()
    )
    conversation = tracer.conversation(INFO)
    config = {"configurable": {"thread_id": conversation.trace_id or "t"}}
    with conversation.turn() as extra:
        graph.invoke(start_input("Hi!"), {**config, **extra})
    for text in customer:
        with conversation.turn() as extra:
            graph.invoke(Command(resume=text), {**config, **extra})
    tracer.flush()
    return conversation


def _spans(exporter: InMemorySpanExporter, trace_id: str) -> list:
    return [s for s in exporter.get_finished_spans() if f"{s.context.trace_id:032x}" == trace_id]


def _attr(span, key: str) -> Any:
    value = span.attributes.get(key)
    try:
        return json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return value


# ---------------------------------------------------------------- on / off


def test_tracing_is_a_no_op_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    off = Tracer.from_env(env_file=None)
    assert not off.enabled
    conversation = off.conversation(INFO)
    assert conversation.trace_id is None
    with conversation.turn() as extra:
        assert extra == {}
    off.flush()


def test_tracing_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-x")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert not Tracer.from_env(env_file=None).enabled


# ---------------------------------------------------------------- one trace per conversation


def test_all_turns_of_a_conversation_share_one_trace(tracer, exporter):
    conv = _converse(
        tracer,
        [AIMessage(content="What's your user id?"), AIMessage(content="Thanks!")],
        ["I need help", "mia_li_3668"],
        tool_result="",
    )
    spans = _spans(exporter, conv.trace_id)
    turns = [s for s in spans if s.name == "turn"]
    assert len(turns) == 3  # greeting + two customer messages
    generations = [s for s in spans if _attr(s, "langfuse.observation.type") == "generation"]
    assert len(generations) == 2


def test_trace_is_filterable_by_run_task_and_trial(tracer, exporter):
    conv = _converse(tracer, [AIMessage(content="Hello")], ["hi"], tool_result="")
    span = _spans(exporter, conv.trace_id)[0]
    assert span.attributes["session.id"] == "t104-test"
    assert span.attributes["langfuse.trace.name"] == "airline_ops_baseline · task 7 · trial 1"
    tags = set(span.attributes["langfuse.trace.tags"])
    assert {
        "task:7",
        "trial:1",
        "agent:airline_ops_baseline",
        "model:gemini/gemini-3.5-flash-lite",
    } <= tags
    assert _attr(span, "langfuse.trace.metadata.task_id") == "7"
    assert _attr(span, "langfuse.trace.metadata.seed") == "123"


# ---------------------------------------------------------------- tool spans


def _tool_spans(exporter, conv):
    return [
        s
        for s in _spans(exporter, conv.trace_id)
        if _attr(s, "langfuse.observation.type") == "tool"
    ]


def test_each_tool_call_is_a_span_with_input_output_and_risk_tier(tracer, exporter):
    call = {"name": "cancel_reservation", "args": {"reservation_id": "AIXC49"}, "id": "c1"}
    conv = _converse(
        tracer,
        [AIMessage(content="", tool_calls=[call]), AIMessage(content="Cancelled.")],
        ["cancel AIXC49"],
        tool_result='{"reservation_id": "AIXC49", "status": "cancelled"}',
    )
    [span] = _tool_spans(exporter, conv)
    assert span.name == "cancel_reservation"
    assert _attr(span, "langfuse.observation.input") == {"reservation_id": "AIXC49"}
    assert _attr(span, "langfuse.observation.output")["status"] == "cancelled"
    assert _attr(span, "langfuse.observation.metadata.risk_tier") == "MONEY"
    assert _attr(span, "langfuse.observation.metadata.irreversible") is True


def test_failed_tool_call_is_marked_as_an_error(tracer, exporter):
    call = {"name": "get_user_details", "args": {"user_id": "nobody_1"}, "id": "c1"}
    conv = _converse(
        tracer,
        [AIMessage(content="", tool_calls=[call]), AIMessage(content="Not found.")],
        ["I'm nobody_1"],
        tool_result="Error: User nobody_1 not found",
    )
    [span] = _tool_spans(exporter, conv)
    assert span.attributes["langfuse.observation.level"] == "ERROR"
    assert "not found" in span.attributes["langfuse.observation.status_message"]


# ---------------------------------------------------------------- masking


def test_pii_and_secrets_never_reach_the_exporter(tracer, exporter):
    call = {"name": "get_user_details", "args": {"user_id": "mia_li_3668"}, "id": "c1"}
    result = json.dumps(
        {"user_id": "mia_li_3668", "email": "mia.li@example.com", "dob": "1990-04-05"}
    )
    conv = _converse(
        tracer,
        [AIMessage(content="", tool_calls=[call]), AIMessage(content="Card 4111 1111 1111 1234?")],
        ["my key=AIzaSyA1b2C3d4E5f6G7h8I9j0KLMnop is broken"],
        tool_result=result,
    )
    exported = " ".join(
        str(v) for s in _spans(exporter, conv.trace_id) for v in s.attributes.values()
    )
    for leaked in ("mia.li@example.com", "1990-04-05", "4111 1111 1111 1234", "AIzaSyA1b2"):
        assert leaked not in exported, leaked
    assert "mia_li_3668" in exported  # ids stay, so traces remain debuggable


# ---------------------------------------------------------------- trial number from τ²'s seed


def test_trial_for_seed_reproduces_tau2_seed_list():
    rng = random.Random(42)
    seeds = [rng.randint(0, 1000000) for _ in range(4)]
    assert [trial_for_seed(42, s) for s in seeds] == [0, 1, 2, 3]
    assert trial_for_seed(42, -1) is None


# ---------------------------------------------------------------- guardrail events (T-203)


def test_blocked_tool_call_is_a_guardrail_span(tracer, exporter):
    from airline_agents.agents.graph import build_multiagent_graph

    route = {"name": "route_to", "args": {"agent": "cancellations", "reason": "r"}, "id": "r1"}
    bad = {
        "name": "update_reservation_flights",
        "args": {"reservation_id": "AIXC49", "cabin": "economy", "flights": [], "payment_id": "x"},
        "id": "bad1",
    }
    model = FakeToolModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[route]),
                AIMessage(content="", tool_calls=[bad]),
                AIMessage(content="I can't do that."),
            ]
        )
    )
    graph = build_multiagent_graph(model, policy="p", checkpointer=InMemorySaver())
    conversation = tracer.conversation(INFO)
    config = {"configurable": {"thread_id": conversation.trace_id or "g"}}
    with conversation.turn() as extra:
        graph.invoke(start_input("Hi!"), {**config, **extra})
    with conversation.turn() as extra:
        graph.invoke(Command(resume="change my flight"), {**config, **extra})
    tracer.flush()

    [span] = [
        s for s in _spans(exporter, conversation.trace_id) if s.name == "guardrail.permission"
    ]
    assert span.attributes["langfuse.observation.level"] == "ERROR"
    assert _attr(span, "langfuse.observation.metadata.outcome") == "BLOCK"
    assert _attr(span, "langfuse.observation.metadata.agent") == "cancellations"
    assert _attr(span, "langfuse.observation.metadata.tool") == "update_reservation_flights"
    # the blocked call is not reported as an executed tool
    assert not [s for s in _spans(exporter, conversation.trace_id) if s.name == bad["name"]]


# ---------------------------------------------------------------- guardrail tracing (T-208)


def _guardrail_spans(exporter, trace_id: str, name: str) -> list:
    return [s for s in _spans(exporter, trace_id) if s.name == name]


def test_guardrail_span_has_layer_outcome_rule_reason_and_masked_args(tracer, exporter):
    from airline_agents.observability.tracing import record_guardrail_event

    conversation = tracer.conversation(INFO)
    event = {
        "guardrail": "policy",
        "action": "NEEDS_APPROVAL",
        "rule_id": "LIM-01",
        "reason": "refund over $100",
        "agent": "cancellations",
        "tool": "send_certificate",
    }
    args = {"user_id": "mia_li_3668", "amount": 150, "email": "mia.li@example.com"}
    with conversation.turn() as extra:
        record_guardrail_event({**extra}, event, args)
    tracer.flush()

    [span] = _guardrail_spans(exporter, conversation.trace_id, "guardrail.policy")
    meta = "langfuse.observation.metadata."
    assert _attr(span, meta + "layer") == "policy"
    assert _attr(span, meta + "outcome") == "NEEDS_APPROVAL"
    assert _attr(span, meta + "rule_id") == "LIM-01"
    assert _attr(span, meta + "reason") == "refund over $100"
    assert _attr(span, meta + "tool") == "send_certificate"
    assert span.attributes.get("langfuse.observation.level") != "ERROR"  # only BLOCK is an error
    raw = json.dumps(dict(span.attributes))
    assert "mia.li@example.com" not in raw
    assert _attr(span, "langfuse.observation.input")["args"]["user_id"] == "mia_li_3668"


def test_loop_limit_hand_off_is_a_guardrail_span(tracer, exporter):
    from airline_agents.agents.specialist import Limits

    model = FakeToolModel(messages=iter([]))
    graph = build_baseline_graph(
        model,
        policy="policy",
        run_tool=lambda *_: "ok",
        checkpointer=InMemorySaver(),
        limits=Limits(max_steps_per_turn=0, max_tool_calls=40),
    )
    conversation = tracer.conversation(INFO)
    config = {"configurable": {"thread_id": conversation.trace_id or "lim"}}
    with conversation.turn() as extra:
        graph.invoke(start_input("Hi!"), {**config, **extra})  # greeting, then the customer
    with conversation.turn() as extra:
        graph.invoke(Command(resume="change my flight"), {**config, **extra})
    tracer.flush()

    [span] = _guardrail_spans(exporter, conversation.trace_id, "guardrail.limits")
    assert _attr(span, "langfuse.observation.metadata.rule_id") == "LIM-04"
    assert span.attributes["langfuse.observation.level"] == "ERROR"


BLOCKED = {
    "guardrail": "policy",
    "action": "BLOCK",
    "rule_id": "P-20",
    "reason": "Basic economy flights cannot be modified.",
    "agent": "booking",
    "tool": "update_reservation_flights",
}


def test_blocked_conversation_gets_a_score_and_filterable_tags(tracer, exporter, monkeypatch):
    scores: list[dict[str, Any]] = []
    monkeypatch.setattr(tracer.client, "create_score", lambda **kw: scores.append(kw))
    conversation = tracer.conversation(INFO)
    approval = {**BLOCKED, "action": "NEEDS_APPROVAL", "rule_id": "RISK-IRREVERSIBLE+LIM-01"}
    allow = {**BLOCKED, "action": "ALLOW", "rule_id": ""}

    conversation.report_guardrails([allow, BLOCKED, approval])
    tracer.flush()

    assert {(s["name"], s["value"]) for s in scores} == {
        ("guardrail_block", 1),
        ("guardrail_needs_approval", 1),
    }
    assert all(s["trace_id"] == conversation.trace_id for s in scores)
    block = next(s for s in scores if s["name"] == "guardrail_block")
    assert block["data_type"] == "BOOLEAN"
    assert "P-20" in block["comment"]

    [span] = _guardrail_spans(exporter, conversation.trace_id, "guardrail.summary")
    tags = set(span.attributes["langfuse.trace.tags"])
    assert {"guardrail:block", "guardrail:needs_approval", "rule:P-20"} <= tags
    assert {"rule:RISK-IRREVERSIBLE", "rule:LIM-01"} <= tags
    assert f"task:{INFO.task_id}" in tags  # the run's own tags are kept


def test_conversation_scored_once_per_kind(tracer, exporter, monkeypatch):
    scores: list[dict[str, Any]] = []
    monkeypatch.setattr(tracer.client, "create_score", lambda **kw: scores.append(kw))
    conversation = tracer.conversation(INFO)
    conversation.report_guardrails([BLOCKED])
    conversation.report_guardrails([{**BLOCKED, "rule_id": "P-41"}])
    assert [s["name"] for s in scores] == ["guardrail_block"]


def test_allowed_only_conversation_is_not_scored(tracer, exporter, monkeypatch):
    scores: list[dict[str, Any]] = []
    monkeypatch.setattr(tracer.client, "create_score", lambda **kw: scores.append(kw))
    conversation = tracer.conversation(INFO)
    conversation.report_guardrails([{**BLOCKED, "action": "ALLOW", "rule_id": ""}])
    tracer.flush()
    assert scores == []
    assert not _guardrail_spans(exporter, conversation.trace_id, "guardrail.summary")


def test_reporting_without_a_tracer_is_a_no_op():
    off = Tracer(None).conversation(INFO)
    off.report_guardrails([BLOCKED])  # no client: nothing to do, no error


# ---------------------------------------------------------------- ids


def test_runs_with_the_same_random_seed_get_different_ids(tracer, exporter):
    """τ² seeds Python's `random` for every run, and OpenTelemetry's default ids come from it: the
    first conversation of every run got the same trace id, so Langfuse showed them as one."""
    conversations = []
    for _ in range(2):
        random.seed(42)
        conversations.append(_converse(tracer, [AIMessage(content="Hello!")], ["hi"], ""))
    first, second = (c.trace_id for c in conversations)
    assert first != second
    span_ids = [{s.context.span_id for s in _spans(exporter, t)} for t in (first, second)]
    assert span_ids[0] and not span_ids[0] & span_ids[1]


def test_the_suite_cannot_reach_langfuse():
    """Keys in the shell or in .env must not send the tests' conversations to the real project."""
    assert not Tracer.from_env().enabled
