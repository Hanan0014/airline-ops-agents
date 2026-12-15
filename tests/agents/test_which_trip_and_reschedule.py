"""Guarded graph: ask which trip first, then offer a new date before cancelling.

Real τ² airline data, scripted LLM. Isabella Smith has two open trips: H47EEF (DFW → ATL,
2024-05-19, economy) and WTRJNL (DTW → DEN, 2024-05-22, basic economy)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from scripting import route_to, tool_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from test_pipeline import Live

from airline_agents.agents.graph import RESCHEDULE_NOTE, WHICH_TRIP_NOTE

UID = "isabella_smith_2582"
HELLO = f"I'm Isabella Smith, {UID}. I want cancel trip."
WHICH = (
    "You have 2 upcoming trips:\n1. H47EEF: DFW to ATL, May 19\n2. WTRJNL: DTW to DEN, May 22\n"
    "Which one would you like to cancel, and why?"
)
ROUTE = {"origin": "DFW", "destination": "ATL", "date": "2024-05-22"}


def prompts(guardrails=True):
    """The system prompt each specialist gets."""
    found = {}
    for agent in ("booking", "cancellations"):
        s = Live([route_to(agent), AIMessage("Hello")], guardrails=guardrails)
        s.say("hi")
        found[agent] = s.model.calls[-1][0].content
    return found


def test_both_specialists_are_told_to_ask_which_trip_first():
    for prompt in prompts().values():
        assert WHICH_TRIP_NOTE in prompt
        assert RESCHEDULE_NOTE in prompt


def test_the_comparison_run_without_guardrails_is_unchanged():
    for prompt in prompts(guardrails=False).values():
        assert WHICH_TRIP_NOTE not in prompt and RESCHEDULE_NOTE not in prompt


def test_the_reschedule_offer_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("OFFER_RESCHEDULE", "false")
    for prompt in prompts().values():
        assert WHICH_TRIP_NOTE in prompt
        assert RESCHEDULE_NOTE not in prompt


def looked_up():
    return [
        route_to("cancellations"),
        tool_call("get_user_details", {"user_id": UID}, "u1"),
        tool_call("get_reservation_details", {"reservation_id": "H47EEF"}, "l1"),
        tool_call("get_reservation_details", {"reservation_id": "WTRJNL"}, "l2"),
    ]


def test_a_guessed_trip_gets_the_question_not_a_refusal_about_the_wrong_trip():
    """WTRJNL cannot be cancelled (P-32), but the customer never said they meant it."""
    s = Live(
        [
            *looked_up(),
            tool_call("cancel_reservation", {"reservation_id": "WTRJNL"}, "c1"),
            AIMessage(WHICH),
        ]
    )
    assert s.say(HELLO)["text"] == WHICH
    assert s.tool_results()[-1].startswith("BLOCKED by ASK-01")


def test_cancel_becomes_a_new_date_on_the_same_route():
    summary = {}

    def options(messages):
        """The agent shows what rank_flights returned."""
        ranked = json.loads(messages[-1].content)
        summary["options"] = ranked["options"]
        return AIMessage("\n".join(" + ".join(o["flights"]) for o in ranked["options"]))

    def confirm(_):
        o = summary["options"][0]
        return AIMessage(
            f"I will change H47EEF to flight {' + '.join(o['flights'])} on May 22 at "
            f"${o['total_price']}, the difference of ${abs(o['total_price'] - 182)} on your "
            "credit card. Confirm?"
        )

    def change(_):
        flights = [
            {"flight_number": leg["flight_number"], "date": leg["date"]}
            for leg in summary["options"][0]["segments"]
        ]
        args = {
            "reservation_id": "H47EEF",
            "cabin": "economy",
            "flights": flights,
            "payment_id": "credit_card_2854352",
        }
        return tool_call("update_reservation_flights", args, "w1")

    handoff = {
        "agent": "booking",
        "reason": "wants a new date",
        "open_request": "Reschedule H47EEF (DFW to ATL, economy, 1 passenger) to 2024-05-22",
    }
    s = Live(
        [
            *looked_up(),
            AIMessage(WHICH),
            AIMessage("Would you like to move it to another date instead of cancelling?"),
            AIMessage("Which day would you like?"),
            tool_call("handoff_to", handoff, "h1"),
            tool_call("search_direct_flight", ROUTE, "s1"),
            tool_call("search_onestop_flight", ROUTE, "s2"),
            tool_call(
                "rank_flights",
                {**ROUTE, "cabin": "economy", "sort_by": "departure", "passengers": 1},
                "r1",
            ),
            options,
            confirm,
            change,
            AIMessage("Done."),
        ],
        approver=lambda _: {"decision": "approve", "reviewer": "test", "reason": "ok"},
    )
    assert s.say(HELLO)["text"] == WHICH
    s.say("The Atlanta one, I have an emergency that day.")
    s.say("Yes please")
    s.say("May 22")
    s.say("The first one")
    assert s.say("Yes")["text"] == "Done."

    assert len(summary["options"]) > 1
    for option in summary["options"]:
        assert option["segments"][0]["origin"] == "DFW"
        assert option["segments"][-1]["destination"] == "ATL"
    assert "cancel_reservation" not in s.executed
    trip = s.state["facts"]["reservations"]["H47EEF"]
    assert trip["status"] != "cancelled"
    assert {f["date"] for f in trip["flights"]} == {"2024-05-22"}


@pytest.mark.parametrize(
    "must_say",
    ["once", "basic economy", "flown", "handoff_to", "sort_by departure", "every option"],
)
def test_the_reschedule_note_covers_the_limits(must_say):
    assert must_say in RESCHEDULE_NOTE
