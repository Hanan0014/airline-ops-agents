"""ID-06: a profile lookup must use a user id the customer typed.

First real guarded run: asked only to "cancel my flight", the model looked up `sara_doe_496` (the
example in the tool's description), got "not found" and transferred the customer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from airline_agents.guardrails.identity import check_lookup_id

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from scripting import route_to, tool_call
from test_pipeline import Live


@pytest.mark.parametrize(
    "said", ["my id is emma_kim_9957", "EMMA_KIM_9957", "emma kim 9957", "it's emma-kim-9957."]
)
def test_an_id_the_customer_gave_is_fine(said):
    assert not check_lookup_id({"user_id": "emma_kim_9957"}, ["Hi", said]).blocked


@pytest.mark.parametrize("said", [[], ["cancel my flight"], ["I'm Emma Kim"], ["emma_kim_99"]])
def test_an_id_the_customer_never_gave_is_blocked(said):
    decision = check_lookup_id({"user_id": "emma_kim_9957"}, said)
    assert decision.blocked and decision.rule_id == "ID-06"
    assert "emma_kim_9957" not in decision.reason


def test_an_invented_id_never_reaches_the_airline_and_is_not_a_failed_attempt():
    s = Live(
        [
            route_to("cancellations"),
            tool_call("get_user_details", {"user_id": "sara_doe_496"}, "u1"),
            AIMessage("What is your user id and full name?"),
        ]
    )
    assert "user id" in s.say("I need to cancel my flight.")["text"]
    assert s.executed == []
    assert s.tool_results()[-1].startswith("BLOCKED by ID-06")
    assert not (s.state.get("identity") or {}).get("failed_attempts")
