"""Multi-agent graph: the coordinator routes once, the chosen specialist stays active."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from scripting import ScriptedModel, route_to, tool_call

from airline_agents.agents.baseline import start_input
from airline_agents.agents.coordinator import CLARIFY_TEXT, ROUTE_TOOL, RouteDecision
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.agents.handoff import HANDOFF_TOOL
from airline_agents.agents.roles import AGENT_TOOLS
from airline_agents.agents.specialist import HANDED_OFF_TEXT, TRANSFER_TOOL, agent_view
from airline_agents.tools.ranking import RANK_TOOL

POLICY = "# Airline policy"


class Session:
    def __init__(self, model, **kwargs):
        self.graph = build_multiagent_graph(
            model, policy=POLICY, checkpointer=InMemorySaver(), **kwargs
        )
        self.config = {"configurable": {"thread_id": "t1"}}
        self.pending = self._run(start_input("Hi! How can I help you today?"))

    def _run(self, payload):
        [pause] = self.graph.invoke(payload, self.config)["__interrupt__"]
        return pause.value

    def send(self, value: str) -> dict:
        self.pending = self._run(Command(resume=value))
        return self.pending

    @property
    def state(self) -> dict:
        return self.graph.get_state(self.config).values


# ---------------------------------------------------------------- routing


def test_coordinator_routes_to_booking_in_the_same_turn():
    model = ScriptedModel(
        [
            route_to("booking", "change flight", "user mia_li_3668 wants to move AIXC49"),
            AIMessage(content="Sure, let me look up AIXC49."),
        ]
    )
    s = Session(model)
    assert s.send("I want to change my flight AIXC49") == {
        "kind": "reply",
        "text": "Sure, let me look up AIXC49.",
    }
    assert model.call_tools[0] == [ROUTE_TOOL]  # coordinator: routing only, no airline tools
    # + rank_flights, an internal read the tools node answers (failure pattern 3)
    assert set(model.call_tools[1]) == {*AGENT_TOOLS["booking"], HANDOFF_TOOL, RANK_TOOL}
    assert s.state["active_agent"] == "booking"
    [handoff] = s.state["handoff_history"]
    assert handoff == {
        "source": "coordinator",
        "target": "booking",
        "reason": "change flight",
        "context": "user mia_li_3668 wants to move AIXC49",
    }


def test_specialist_receives_the_handoff_context():
    model = ScriptedModel(
        [route_to("booking", "change", "reservation AIXC49"), AIMessage(content="ok")]
    )
    Session(model).send("change AIXC49")
    specialist_input = model.calls[1]
    notes = [m.content for m in specialist_input if isinstance(m, SystemMessage)]
    assert any("reservation AIXC49" in note and "coordinator" in note for note in notes)


def test_next_turns_stay_with_the_active_specialist():
    model = ScriptedModel(
        [
            route_to("cancellations", "cancel"),
            AIMessage(content="What's your user id?"),
            AIMessage(content="Thanks."),
        ]
    )
    s = Session(model)
    s.send("cancel my trip")
    assert s.send("mia_li_3668") == {"kind": "reply", "text": "Thanks."}
    assert len(model.calls) == 3  # no second routing call
    assert set(model.call_tools[2]) == {*AGENT_TOOLS["cancellations"], HANDOFF_TOOL}


def test_specialist_tool_calls_go_through_tools_and_back():
    model = ScriptedModel(
        [
            route_to("booking"),
            tool_call("get_reservation_details", {"reservation_id": "AIXC49"}, "c1"),
            AIMessage(content="Found it."),
        ]
    )
    s = Session(model)
    assert s.send("change AIXC49")["name"] == "get_reservation_details"
    assert s.send('{"reservation_id": "AIXC49"}') == {"kind": "reply", "text": "Found it."}
    assert isinstance(model.calls[2][-1], ToolMessage)


def test_route_to_human_transfers_and_stops():
    model = ScriptedModel([route_to("human", "wants a person", "angry about lost bag")])
    s = Session(model)
    pause = s.send("I want to speak to a human")
    assert pause["kind"] == "tool_call"
    assert pause["name"] == TRANSFER_TOOL
    assert "lost bag" in pause["args"]["summary"]
    assert s.send("Transfer successful") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert s.state["active_agent"] == "human"
    assert len(model.calls) == 1


def test_coordinator_can_ask_a_clarifying_question_and_route_later():
    model = ScriptedModel(
        [
            AIMessage(content="Do you want to book, change or cancel?"),
            route_to("booking"),
            AIMessage(content="Booking it is."),
        ]
    )
    s = Session(model)
    assert s.send("hello") == {"kind": "reply", "text": "Do you want to book, change or cancel?"}
    assert s.state["active_agent"] == "coordinator"
    assert s.send("book a flight") == {"kind": "reply", "text": "Booking it is."}


def test_invalid_route_becomes_a_clarifying_question():
    model = ScriptedModel([route_to("pilot")])
    s = Session(model)
    assert s.send("hello") == {"kind": "reply", "text": CLARIFY_TEXT}
    assert s.state["active_agent"] == "coordinator"


def test_a_coordinator_tool_call_other_than_route_to_is_ignored():
    model = ScriptedModel([tool_call("cancel_reservation", {"reservation_id": "X"})])
    s = Session(model)
    assert s.send("cancel X") == {"kind": "reply", "text": CLARIFY_TEXT}


def test_route_decision_validates_the_target():
    assert RouteDecision(agent="booking", reason="r").context == ""


# ---------------------------------------------------------------- who said what


def test_messages_are_tagged_with_the_agent_that_wrote_them():
    model = ScriptedModel(
        [AIMessage(content="How can I help?"), route_to("booking"), AIMessage(content="ok")]
    )
    s = Session(model)
    s.send("hi")
    s.send("book")
    names = [m.name for m in s.state["messages"] if isinstance(m, AIMessage)][1:]
    assert names == ["coordinator", "booking"]


def test_agent_view_hides_other_agents_tool_calls():
    other_call = AIMessage(
        content="",
        name="cancellations",
        tool_calls=[{"name": "cancel_reservation", "args": {}, "id": "x1"}],
    )
    own_call = AIMessage(
        content="",
        name="booking",
        tool_calls=[{"name": "get_user_details", "args": {}, "id": "b1"}],
    )
    messages = [
        HumanMessage(content="hi"),
        AIMessage(content="Hello", name="coordinator"),
        other_call,
        ToolMessage(content="cancelled", tool_call_id="x1"),
        AIMessage(content="Done cancelling.", name="cancellations"),
        own_call,
        ToolMessage(content="{}", tool_call_id="b1"),
    ]
    view = agent_view(messages, "booking")
    assert other_call not in view
    assert all(getattr(m, "tool_call_id", None) != "x1" for m in view)
    assert own_call in view
    assert any(m.content == "Done cancelling." for m in view)  # transcript text stays


# ---------------------------------------------------------------- T-202: booking agent, stub


def test_booking_specialist_gets_booking_policy_only():
    from tau2.domains.airline.environment import get_environment

    policy = get_environment().get_policy()
    model = ScriptedModel([route_to("booking"), AIMessage(content="Sure.")])
    graph = build_multiagent_graph(model, policy=policy, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke(start_input("Hi!"), config)
    graph.invoke(Command(resume="change my flight"), config)
    system = model.calls[1][0].content
    assert "## Modify flight" in system and "## Cancel flight" not in system
    assert "Booking & Changes" in system


def test_stubbed_cancellations_transfers_to_a_human():
    model = ScriptedModel([route_to("cancellations", "cancel", "AIXC49")])
    s = Session(model, stubbed=("cancellations",))
    pending = s.send("cancel AIXC49")
    assert pending["kind"] == "tool_call" and pending["name"] == TRANSFER_TOOL
    assert s.send("Transfer successful") == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert len(model.calls) == 1  # only the coordinator called the model
    assert s.state["handed_off"]


def test_llm_usage_adds_up_across_coordinator_and_specialist():
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=route_to("booking").tool_calls, usage_metadata=usage),
            AIMessage(content="Sure.", usage_metadata=usage),
        ]
    )
    s = Session(model)
    s.send("change my flight")
    assert s.state["llm_usage"] == {"input_tokens": 200, "output_tokens": 20}
