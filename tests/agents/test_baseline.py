"""Baseline graph: one ReAct specialist with all 14 tools, pausing for the customer and tools."""

import json

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from scripting import tool_call

from airline_agents.agents.baseline import (
    backend_tool_runner,
    build_baseline_graph,
    start_input,
    system_prompt,
)
from airline_agents.agents.specialist import (
    EMPTY_REPLY_TEXT,
    HANDED_OFF_TEXT,
    TRANSFER_TOOL,
    Limits,
)
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.tau2_adapter import Tau2Adapter

POLICY = "# Airline policy\nNever cancel basic economy without insurance."


class Session:
    """Drives a compiled graph the way a runtime does: start, then resume with each input."""

    def __init__(self, model, **kwargs):
        self.graph = build_baseline_graph(
            model, policy=POLICY, checkpointer=InMemorySaver(), **kwargs
        )
        self.config = {"configurable": {"thread_id": "t1"}}
        self.pending = self._run(start_input("Hi! How can I help you today?"))

    def _run(self, payload):
        out = self.graph.invoke(payload, self.config)
        [pause] = out["__interrupt__"]
        return pause.value

    @property
    def state(self) -> dict:
        return self.graph.get_state(self.config).values

    def send(self, value: str) -> dict:
        self.pending = self._run(Command(resume=value))
        return self.pending


# ---------------------------------------------------------------- prompt & tools


def test_system_prompt_contains_policy_and_agent_rules():
    prompt = system_prompt(POLICY)
    assert POLICY in prompt
    for rule in ("verify", "look up", "confirm"):
        assert rule in prompt.lower()


def test_model_gets_all_tools_and_the_system_prompt(scripted):
    model = scripted(AIMessage(content="Sure, what's your user id?"))
    s = Session(model)
    s.send("I want to cancel a trip")
    assert {t["function"]["name"] for t in model.bound_tools} == set(TOOLS)
    first = model.calls[0][0]
    assert isinstance(first, SystemMessage)
    assert POLICY in first.content


# ---------------------------------------------------------------- pausing


def test_greeting_is_the_first_pause():
    s = Session(ScriptedModelNeverCalled())
    assert s.pending == {"kind": "reply", "text": "Hi! How can I help you today?"}


def test_text_reply_pauses_for_the_customer(scripted):
    s = Session(scripted(AIMessage(content="Sure, what's your user id?")))
    assert s.send("I want to cancel a trip") == {
        "kind": "reply",
        "text": "Sure, what's your user id?",
    }


def test_tool_call_pauses_for_an_external_executor(scripted):
    model = scripted(
        tool_call("get_user_details", {"user_id": "mia_li_3668"}, "c7"),
        AIMessage(content="Found you, Mia."),
    )
    s = Session(model)
    assert s.send("I'm mia_li_3668") == {
        "kind": "tool_call",
        "id": "c7",
        "name": "get_user_details",
        "args": {"user_id": "mia_li_3668"},
    }
    assert s.send('{"user_id": "mia_li_3668"}') == {"kind": "reply", "text": "Found you, Mia."}
    result = model.calls[1][-1]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "c7"
    assert result.content == '{"user_id": "mia_li_3668"}'


def test_live_runtime_runs_tools_itself(scripted):
    ran = []
    model = scripted(tool_call("calculate", {"expression": "1 + 1"}), AIMessage(content="It's 2."))
    s = Session(model, run_tool=lambda name, args: ran.append((name, args)) or "2.0")
    assert s.send("what is 1 + 1?") == {"kind": "reply", "text": "It's 2."}
    assert ran == [("calculate", {"expression": "1 + 1"})]


# ---------------------------------------------------------------- one action per message


def test_only_the_first_tool_call_is_kept_and_text_is_dropped(scripted):
    both = AIMessage(
        content="Let me check.",
        tool_calls=[
            {"name": "get_user_details", "args": {"user_id": "a"}, "id": "c1"},
            {"name": "get_reservation_details", "args": {"reservation_id": "B"}, "id": "c2"},
        ],
    )
    s = Session(scripted(both))
    pause = s.send("hello")
    assert pause["kind"] == "tool_call"
    assert pause["id"] == "c1"


def test_empty_model_reply_becomes_a_safe_question(scripted):
    s = Session(scripted(AIMessage(content="")))
    assert s.send("hello") == {"kind": "reply", "text": EMPTY_REPLY_TEXT}


def test_list_content_from_the_model_is_flattened_to_text(scripted):
    s = Session(scripted(AIMessage(content=[{"type": "text", "text": "Hello there."}])))
    assert s.send("hi") == {"kind": "reply", "text": "Hello there."}


# ---------------------------------------------------------------- limits (plan §4)


def test_step_limit_stops_the_loop_and_transfers(scripted):
    model = scripted(tool_call("list_all_airports"))  # would loop forever
    ran = []
    s = Session(
        model,
        run_tool=lambda name, args: ran.append((name, args)) or "[]",
        limits=Limits(max_steps_per_turn=3),
    )
    assert s.send("hello") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert len(model.calls) == 3
    name, args = ran[-1]
    assert name == TRANSFER_TOOL
    assert "limit" in args["summary"].lower()


def test_step_limit_in_eval_mode_returns_the_transfer_call(scripted):
    model = scripted(tool_call("list_all_airports"))
    s = Session(model, limits=Limits(max_steps_per_turn=2))
    s.send("hello")  # step 1 -> tool call
    pause = s.send("[]")  # step 2 -> tool call
    assert pause["name"] == "list_all_airports"
    pause = s.send("[]")  # limit hit -> transfer, for τ² to execute
    assert pause["kind"] == "tool_call"
    assert pause["name"] == TRANSFER_TOOL
    assert len(model.calls) == 2


def test_limit_handoffs_are_logged_as_guardrail_events(scripted):
    steps = Session(
        scripted(tool_call("list_all_airports")),
        run_tool=lambda *_: "[]",
        limits=Limits(max_steps_per_turn=2),
    )
    steps.send("hello")
    [event] = steps.state["guardrail_log"]
    assert (event["guardrail"], event["action"], event["rule_id"]) == ("limits", "BLOCK", "LIM-04")

    calls = Session(
        scripted(tool_call("list_all_airports")),
        run_tool=lambda *_: "[]",
        limits=Limits(max_tool_calls=1),
    )
    calls.send("hello")
    assert [e["rule_id"] for e in calls.state["guardrail_log"]] == ["LIM-05"]


def test_step_limit_resets_each_customer_turn(scripted):
    model = scripted(
        tool_call("list_all_airports", call_id="a"),
        AIMessage(content="Which airport?"),
        tool_call("list_all_airports", call_id="b"),
        AIMessage(content="Done."),
    )
    s = Session(model, run_tool=lambda *_: "[]", limits=Limits(max_steps_per_turn=2))
    assert s.send("hi") == {"kind": "reply", "text": "Which airport?"}
    assert s.send("JFK") == {"kind": "reply", "text": "Done."}


def test_tool_call_limit_counts_the_whole_conversation(scripted):
    model = scripted(
        tool_call("list_all_airports", call_id="a"),
        AIMessage(content="Anything else?"),
        tool_call("list_all_airports", call_id="b"),
    )
    ran = []
    s = Session(
        model,
        run_tool=lambda name, args: ran.append(name) or "[]",
        limits=Limits(max_tool_calls=2),
    )
    assert s.send("hi") == {"kind": "reply", "text": "Anything else?"}
    assert s.send("one more") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert ran == ["list_all_airports", "list_all_airports", TRANSFER_TOOL]
    assert len(model.calls) == 3


def test_after_the_handoff_the_agent_stops_calling_the_model(scripted):
    model = scripted(tool_call("list_all_airports"))
    s = Session(model, limits=Limits(max_steps_per_turn=1))
    s.send("hi")  # 1 model step -> tool call
    assert s.send("[]")["name"] == TRANSFER_TOOL
    assert s.send("Transfer successful") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert s.send("hello?") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert len(model.calls) == 1


# ---------------------------------------------------------------- live tool runner


def test_backend_tool_runner_returns_json():
    run = backend_tool_runner(Tau2Adapter())
    data = json.loads(run("get_reservation_details", {"reservation_id": "AIXC49"}))
    assert data["user_id"] == "mia_li_3668"


def test_backend_tool_runner_turns_errors_into_text():
    run = backend_tool_runner(Tau2Adapter())
    assert run("get_user_details", {"user_id": "nobody_1"}) == "Error: User nobody_1 not found"


class ScriptedModelNeverCalled:
    def bind_tools(self, *_, **__):
        return self

    def invoke(self, *_):
        raise AssertionError("model must not be called")


def test_usage_metadata_survives_the_one_action_rule(scripted):
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    model = scripted(AIMessage(content="Hi.", usage_metadata=usage))
    s = Session(model)
    s.send("hello")
    last = s.graph.get_state(s.config).values["messages"][-1]
    assert last.usage_metadata == usage
