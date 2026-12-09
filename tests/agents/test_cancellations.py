"""Cancellations & Compensation specialist (T-303): its prompt, its tools, and refusals in the graph."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from scripting import ScriptedModel, route_to, tool_call

from airline_agents.agents.cancellations import NAME, ROLE_NOTE, cancellations_prompt
from airline_agents.guardrails.refusals import plain_refusal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from tau2.utils.utils import DATA_DIR
from test_pipeline import Live

POLICY = Path(DATA_DIR) / "tau2/domains/airline/policy.md"


def test_prompt_has_only_cancellation_and_compensation_policy():
    prompt = cancellations_prompt(POLICY.read_text())
    assert ROLE_NOTE in prompt
    assert "Cancel flight" in prompt and "Refunds and Compensation" in prompt
    assert "## Book flight" not in prompt and "## Modify flight" not in prompt


def test_role_note_carries_the_refusal_rules():
    note = ROLE_NOTE.lower()
    assert "do not offer compensation" in note  # P-40
    assert "reason" in note  # P-30: ask why they cancel
    assert "get_flight_status" in note  # P-45: verify claims with tools
    assert "original payment" in note and "5-7 business days" in note  # P-33


def test_specialist_binds_only_its_own_tools():
    from airline_agents.agents.cancellations import make_cancellations_node
    from airline_agents.guardrails.permissions import AGENT_TOOLS

    model = ScriptedModel([AIMessage("hi")])
    node = make_cancellations_node(model, "# policy")
    node({"messages": []}, {})
    names = {t["function"]["name"] for t in model.bound_tools}
    assert names == set(AGENT_TOOLS[NAME])
    assert "book_reservation" not in names


# ---------------------------------------------------------------- plain-language refusals


def test_every_cancel_and_compensation_rule_has_customer_wording():
    for rule in ("P-31", "P-32", "P-34", "P-40", "P-41", "P-42", "P-43", "P-44"):
        text = plain_refusal(rule)
        assert text and "P-" not in text  # plain language, no rule ids for the customer


def test_combined_and_unknown_rules():
    assert plain_refusal("RISK-IRREVERSIBLE+P-32") == plain_refusal("P-32")
    assert plain_refusal("XYZ-9") is None


def test_refused_cancellation_comes_back_with_wording_to_use():
    """Basic economy, booked > 24 h ago, no insurance: the trap where refusing is correct."""
    s = Live(
        [
            route_to("cancellations"),
            tool_call("get_user_details", {"user_id": "emma_kim_9957"}, "u1"),
            tool_call("get_reservation_details", {"reservation_id": "EHGLP3"}, "l1"),
            AIMessage(
                "I will cancel reservation EHGLP3; the refund goes to credit_card_5832574. Confirm?"
            ),
            tool_call("cancel_reservation", {"reservation_id": "EHGLP3"}, "c1"),
            AIMessage("I'm sorry, I can't cancel it."),
        ]
    )
    s.say("Hi, I'm Emma Kim, emma_kim_9957. Cancel EHGLP3, my plans changed.")
    s.say("yes")
    blocked = s.tool_results()[-1]
    assert blocked.startswith("BLOCKED by P-32")
    assert plain_refusal("P-32") in blocked
    assert "cancel_reservation" not in s.executed


def test_the_real_specialist_answers_instead_of_the_stub():
    """Experiments 2 and 3 now run the Cancellations agent (until T-303 it was a stub that
    transferred every cancellation to a human)."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from airline_agents.agents.baseline import start_input
    from airline_agents.runtime.tau2_agent import guarded_graph, multiagent_graph

    for build in (multiagent_graph, guarded_graph):
        model = ScriptedModel([route_to("cancellations"), AIMessage("Why do you want to cancel?")])
        graph = build(model, policy="# policy", checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "x"}}
        graph.invoke(start_input("Hi"), config)
        out = graph.invoke(Command(resume="I want to cancel"), config)
        assert out["__interrupt__"][0].value == {
            "kind": "reply",
            "text": "Why do you want to cancel?",
        }
