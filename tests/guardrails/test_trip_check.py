"""The line code adds to a looked-up reservation: upcoming, changeable, cancellable.

From the first real guarded conversation (train task 47): the agent promised a refund on insurance
that does not cover a birthday, offered a new date on basic economy, and listed a trip from five
days ago as upcoming."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage

from airline_agents.guardrails.eligibility import trip_check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from scripting import route_to, tool_call
from test_pipeline import Live

UID = "sophia_silva_7557"


def trip(**changes):
    return {
        "reservation_id": "ABC123",
        "cabin": "economy",
        "insurance": "no",
        "status": None,
        "created_at": "2024-05-10T10:00:00",
        "flights": [{"flight_number": "HAT1", "date": "2024-05-24"}],
        **changes,
    }


def test_a_past_trip_is_not_upcoming():
    text = trip_check(trip(flights=[{"flight_number": "HAT1", "date": "2024-05-10"}]))
    assert "NOT upcoming: already flown" in text
    assert "leave it out" in text
    assert "New date: no" in text and "Cancel: no" in text


def test_a_partly_flown_trip():
    flights = [
        {"flight_number": "HAT1", "date": "2024-05-10"},
        {"flight_number": "HAT2", "date": "2024-05-24"},
    ]
    text = trip_check(trip(flights=flights))
    assert "partly flown" in text
    assert "New date: no" in text and "Cancel: no" in text and "transfer" in text


def test_a_cancelled_trip():
    text = trip_check(trip(status="cancelled"))
    assert "NOT upcoming: already cancelled" in text


def test_basic_economy_gets_no_new_date():
    text = trip_check(trip(cabin="basic_economy"))
    assert "Upcoming" in text
    assert "New date: no" in text and "do not offer" in text
    assert "New date: possible" in trip_check(trip())


def test_insurance_only_covers_health_or_weather():
    text = trip_check(trip(insurance="yes"))
    assert "health or weather" in text
    assert "do not promise a refund" in text


def test_when_any_reason_is_enough():
    assert "Cancel: yes, for any reason" in trip_check(trip(cabin="business"))
    assert "Cancel: yes, for any reason" in trip_check(trip(created_at="2024-05-15T10:00:00"))


def test_no_ground_to_cancel():
    text = trip_check(trip())
    assert "Cancel: no" in text and "get_flight_status" in text


def looked_up(guardrails=True, said=f"I'm Sophia Silva, {UID}. Cancel my flight."):
    replies = [route_to("cancellations"), tool_call("get_user_details", {"user_id": UID}, "u1")]
    for i, rid in enumerate(("H8Q05L", "WUNA5K")):
        replies.append(tool_call("get_reservation_details", {"reservation_id": rid}, f"l{i}"))
    s = Live([*replies, AIMessage("Which one?")], guardrails=guardrails)
    s.say(said)
    return s


def test_the_agent_reads_it_on_every_lookup_and_facts_stay_clean():
    s = looked_up()
    insured, past = s.tool_results()[-2:]
    assert "New date: no" in insured and "health or weather" in insured
    assert "NOT upcoming" in past
    assert s.state["facts"]["reservations"]["H8Q05L"]["cabin"] == "basic_economy"


def test_only_the_guarded_graph_adds_it():
    assert not any("Trip check" in r for r in looked_up(guardrails=False).tool_results())


def test_nothing_is_added_to_a_withheld_reservation():
    s = looked_up(said=f"I'm John Smith, {UID}. Cancel my flight.")
    assert not any("Trip check" in r for r in s.tool_results())
