"""rank_flights: sort the flight options already searched, by price, travel time or departure
(failure pattern 3: the agent compared a dozen options in its head and picked the wrong one)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from airline_agents.tools.ranking import RANK_TOOL, rank_flights, rank_schema

ROUTE = {"origin": "JFK", "destination": "SEA", "date": "2024-05-20"}


def flight(number, dep, arr, price, seats=5, *, origin="JFK", dest="SEA", date="2024-05-20"):
    return {
        "flight_number": number,
        "origin": origin,
        "destination": dest,
        "status": "available",
        "scheduled_departure_time_est": dep,
        "scheduled_arrival_time_est": arr,
        "date": date,
        "available_seats": {"basic_economy": seats, "economy": seats, "business": seats},
        "prices": {"basic_economy": price - 50, "economy": price, "business": price + 300},
    }


DIRECT = [
    flight("HAT001", "06:00:00", "12:00:00", 300),  # 6 h, $300
    flight("HAT002", "09:00:00", "14:00:00", 180),  # 5 h, $180
]
ONESTOP = [
    [  # 7 h, $150 + $20 = $170: cheapest
        flight("HAT010", "07:00:00", "09:30:00", 150, dest="ATL"),
        flight("HAT011", "11:00:00", "14:00:00", 20, origin="ATL"),
    ],
    [  # overnight: 07:00 → 03:00+1 = 20 h
        flight("HAT020", "07:00:00", "09:30:00", 60, dest="ATL"),
        flight("HAT021", "22:00:00", "03:00:00+1", 60, origin="ATL"),
    ],
]


def searched(direct=DIRECT, onestop=ONESTOP, route=ROUTE) -> list:
    return [
        HumanMessage("Cheapest economy flight JFK to Seattle on May 20 please."),
        AIMessage("", tool_calls=[{"name": "search_direct_flight", "args": route, "id": "s1"}]),
        ToolMessage(json.dumps(direct), tool_call_id="s1"),
        AIMessage("", tool_calls=[{"name": "search_onestop_flight", "args": route, "id": "s2"}]),
        ToolMessage(json.dumps(onestop), tool_call_id="s2"),
    ]


def ranked(messages, **args) -> list[dict]:
    result = rank_flights(messages, {**ROUTE, "cabin": "economy", **args})
    assert not result.startswith("Error"), result
    return json.loads(result)["options"]


def test_cheapest_first_counts_both_legs_of_a_one_stop():
    options = ranked(searched(), sort_by="price")
    assert [o["flights"] for o in options] == [
        ["HAT020", "HAT021"],  # $120
        ["HAT010", "HAT011"],  # $170
        ["HAT002"],  # $180
        ["HAT001"],  # $300
    ]
    assert options[0]["price_per_passenger"] == 120
    assert options[0]["rank"] == 1


def test_fastest_first_counts_overnight_arrivals():
    options = ranked(searched(), sort_by="duration")
    assert [o["flights"] for o in options][:2] == [["HAT002"], ["HAT001"]]
    assert options[0]["duration_minutes"] == 300
    assert options[-1]["flights"] == ["HAT020", "HAT021"]
    assert options[-1]["duration_minutes"] == 20 * 60


def test_earliest_departure_first():
    options = ranked(searched(), sort_by="departure")
    assert options[0]["flights"] == ["HAT001"]  # 06:00


def test_the_cabin_sets_the_price():
    """Business: HAT002 $480, HAT001 $600, HAT020+021 $720, HAT010+011 $770."""
    options = ranked(searched(), sort_by="price", cabin="business")
    assert [o["price_per_passenger"] for o in options] == [480, 600, 720, 770]
    assert options[0]["flights"] == ["HAT002"]


def test_total_for_all_passengers_and_sold_out_options_left_out():
    direct = [flight("HAT001", "06:00:00", "12:00:00", 300, seats=3), DIRECT[1]]
    onestop = [[ONESTOP[0][0], {**ONESTOP[0][1], "available_seats": {"economy": 1}}]]
    options = ranked(searched(direct, onestop), sort_by="price", passengers=3)
    assert [o["flights"] for o in options] == [["HAT002"], ["HAT001"]]  # 1 seat left: out
    assert options[0]["total_price"] == 540
    assert options[0]["seats_left"] == 5


def test_without_a_search_for_that_route_and_date_it_asks_for_one():
    other = {**ROUTE, "date": "2024-05-21"}
    result = rank_flights(searched(route=other), {**ROUTE, "cabin": "economy"})
    assert result.startswith("Error")
    assert "search_direct_flight" in result and "search_onestop_flight" in result


def test_the_latest_search_for_the_route_wins():
    messages = searched()
    newer = [flight("HAT099", "08:00:00", "13:00:00", 99)]
    messages += [
        AIMessage("", tool_calls=[{"name": "search_direct_flight", "args": ROUTE, "id": "s3"}]),
        ToolMessage(json.dumps(newer), tool_call_id="s3"),
    ]
    options = ranked(messages, sort_by="price")
    flights = [o["flights"] for o in options]
    assert ["HAT099"] in flights and ["HAT001"] not in flights
    assert ["HAT020", "HAT021"] in flights  # the one-stop search still counts


def test_only_direct_searched_is_said():
    messages = searched()[:3]
    data = json.loads(rank_flights(messages, {**ROUTE, "cabin": "economy"}))
    assert data["searched"] == ["direct"]
    assert "one-stop" in data["note"]


@pytest.mark.parametrize(
    ("field", "value"), [("cabin", "first"), ("sort_by", "comfort"), ("passengers", 0)]
)
def test_bad_arguments_are_an_error(field, value):
    args = {**ROUTE, "cabin": "economy", "sort_by": "price", field: value}
    assert rank_flights(searched(), args).startswith("Error")


def test_the_schema_offers_the_three_orders():
    schema = rank_schema()["function"]
    assert schema["name"] == RANK_TOOL == "rank_flights"
    props = schema["parameters"]["properties"]
    assert props["sort_by"]["enum"] == ["price", "duration", "departure"]
    assert set(schema["parameters"]["required"]) == {"origin", "destination", "date", "cabin"}


def test_it_is_offered_to_the_booking_agent():
    from airline_agents.agents.booking import NAME
    from airline_agents.tools.ranking import RANKING_AGENT

    assert RANKING_AGENT == NAME
