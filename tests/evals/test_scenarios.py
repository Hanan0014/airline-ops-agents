"""Disruption scenarios: the expected outcome is checked again here, by a separate brute force."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.agents.disruption_rules import Event, in_priority_order, plan
from airline_agents.evals.scenarios import apply_patch, generate, load_scenarios

DB = json.loads(Path(AIRLINE_DB_PATH).read_text())
SCENARIOS = load_scenarios()
every = pytest.mark.parametrize("s", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
HOUR = timedelta(hours=1)


def at(date, clock):
    time, _, days = clock.partition("+")
    return datetime.fromisoformat(f"{date}T{time}") + timedelta(days=int(days or 0))


def leaves(leg):
    flight = DB["flights"][leg["flight_number"]]
    return at(leg["date"], flight["scheduled_departure_time_est"])


def lands(leg):
    flight = DB["flights"][leg["flight_number"]]
    return at(leg["date"], flight["scheduled_arrival_time_est"])


def place(leg, end):
    return DB["flights"][leg["flight_number"]][end]


# ---------------------------------------------------------------- the set


def test_twelve_scenarios_of_three_types():
    assert Counter(s["type"] for s in SCENARIOS) == {
        "cancelled_flight": 4,
        "missed_connection": 4,
        "no_alternative": 4,
    }
    flights = {(s["event"]["flight_number"], s["event"]["date"]) for s in SCENARIOS}
    assert len(flights) == 12


def test_the_types_are_what_they_say():
    for s in SCENARIOS:
        actions = Counter(a["action"] for a in s["expected_actions"])
        if s["type"] == "cancelled_flight":
            assert 10 <= s["passengers"] <= 30 and actions["rebook"]
        elif s["type"] == "missed_connection":
            assert s["event"]["delay_minutes"] and actions["rebook"]
        else:
            assert set(actions) == {"escalate"} and len(s["expected_actions"]) >= 2


def test_the_priority_order_decides_who_gets_the_last_seats_in_some():
    """Otherwise an agent that ignores the priority rules would pass every scenario."""
    matters = mixed = 0
    for s in SCENARIOS:
        event, db = Event(**s["event"]), apply_patch(DB, s)
        order = s["priority_order"]
        first = plan(event, db, s["special_needs"], order=order)
        last = plan(event, db, s["special_needs"], order=order[::-1])
        matters += {a["reservation_id"]: a for a in first} != {a["reservation_id"]: a for a in last}
        mixed += {"rebook", "escalate"} <= {a["action"] for a in first}
    assert matters >= 3 and mixed >= 1


def test_the_committed_files_are_what_the_generator_makes():
    assert generate(DB, seed=1) == SCENARIOS


# ---------------------------------------------------------------- one scenario, checked by hand-rule


@every
def test_the_patch_fits_the_airline_database(s):
    patched = FlightDB.model_validate(apply_patch(DB, s))
    e = s["event"]
    status = patched.flights[e["flight_number"]].dates[e["date"]].status
    assert status == ("cancelled" if e["type"] == "FLIGHT_CANCELLED" else "delayed")
    assert DB["flights"][e["flight_number"]]["dates"][e["date"]]["status"] == "available"


@every
def test_every_booking_on_the_flight_is_listed_once(s):
    e = s["event"]
    on_it = {
        r["reservation_id"]
        for r in DB["reservations"].values()
        if any(
            f["flight_number"] == e["flight_number"] and f["date"] == e["date"]
            for f in r["flights"]
        )
    }
    assert set(s["affected_reservations"]) == on_it
    assert sorted(s["priority_order"]) == sorted(on_it)
    assert [a["reservation_id"] for a in s["expected_actions"]] == s["priority_order"]
    assert s["passengers"] == sum(len(DB["reservations"][r]["passengers"]) for r in on_it)
    assert set(s["special_needs"]) <= on_it


def brute_force(s, flights, seats, booking):
    """The best new way to the end of this direction, trying every one and two flight path."""
    e, legs, people = s["event"], booking["flights"], len(booking["passengers"])
    i = next(
        n
        for n, f in enumerate(legs)
        if (f["flight_number"], f["date"]) == (e["flight_number"], e["date"])
    )
    stops = [f["destination"] for f in legs]
    turn = stops.index(booking["destination"])
    end = turn if i <= turn else len(legs) - 1
    cancelled = e["type"] == "FLIGHT_CANCELLED"
    if cancelled:
        start, ready, keep = legs[i]["origin"], leaves(legs[i]), i
    else:
        late = lands(legs[i]) + timedelta(minutes=e["delay_minutes"])
        if i == end or late <= leaves(legs[i + 1]):
            return "notify", None
        start, ready, keep = legs[i]["destination"], late + HOUR, i + 1
    deadline = lands(legs[end]) + 24 * HOUR
    if end + 1 < len(legs):
        deadline = min(deadline, leaves(legs[end + 1]) - HOUR)
    held = {(f["flight_number"], f["date"]) for f in legs[keep : end + 1]}
    days = sorted({(ready + timedelta(days=n)).date().isoformat() for n in range(4)})
    usable = []
    for number, flight in flights.items():
        for day in days:
            key = (number, day)
            if key == (e["flight_number"], e["date"]) or day not in flight["dates"]:
                continue
            if flight["dates"][day]["status"] != "available":
                continue
            if key in held or seats[key][booking["cabin"]] >= people:
                leg = {"flight_number": number, "date": day}
                if leaves(leg) >= ready and lands(leg) <= deadline:
                    usable.append(leg)
    target = legs[end]["destination"]
    ways = [[a] for a in usable if (place(a, "origin"), place(a, "destination")) == (start, target)]
    firsts = [a for a in usable if place(a, "origin") == start]
    seconds = [b for b in usable if place(b, "destination") == target]
    ways += [
        [a, b]
        for a, b in itertools.product(firsts, seconds)
        if place(a, "destination") == place(b, "origin") and leaves(b) - lands(a) >= HOUR
    ]
    if not ways:
        return "escalate", None
    best = min(ways, key=lambda w: (lands(w[-1]), len(w)))
    return "rebook", (lands(best[-1]), len(best), keep, end, held, start, target, ready)


@every
def test_the_expected_outcome_is_the_best_one_left_for_each_in_turn(s):
    flights = apply_patch(DB, s)["flights"]
    seats = {
        (n, day): dict(info["available_seats"])
        for n, flight in flights.items()
        for day, info in flight["dates"].items()
        if info["status"] == "available"
    }
    for a in s["expected_actions"]:
        booking = DB["reservations"][a["reservation_id"]]
        action, best = brute_force(s, flights, seats, booking)
        assert a["action"] == action, a
        if action != "rebook":
            assert "flights" not in a
            continue
        arrival, stops, keep, end, held, start, target, ready = best
        old, new = booking["flights"], a["flights"]
        tail = len(old) - end - 1
        middle = new[keep : len(new) - tail]
        simple = [{"flight_number": f["flight_number"], "date": f["date"]} for f in old]
        assert new[:keep] == simple[:keep] and new[len(new) - tail :] == simple[end + 1 :]
        assert place(middle[0], "origin") == start and place(middle[-1], "destination") == target
        assert leaves(middle[0]) >= ready
        assert (lands(middle[-1]), len(middle)) == (arrival, stops)
        assert a["cabin"] == booking["cabin"]
        for leg in middle:
            key = (leg["flight_number"], leg["date"])
            if key not in held:
                seats[key][booking["cabin"]] -= len(booking["passengers"])
                assert seats[key][booking["cabin"]] >= 0


# ---------------------------------------------------------------- the priority rules


def person(rid, gap=None, tier="regular", created="2024-05-01T00:00:00"):
    return {"reservation_id": rid, "connection_minutes": gap, "tier": tier, "created_at": created}


def ids(people, special=()):
    return [p["reservation_id"] for p in in_priority_order(people, special)]


def test_tight_connection_then_special_needs_then_tier_then_first_booked():
    people = [
        person("LATE", created="2024-05-09T00:00:00"),
        person("EARLY"),
        person("SILVER", tier="silver"),
        person("GOLD", tier="gold", gap=500),
        person("CHAIR"),
        person("TIGHT", gap=60),
    ]
    assert ids(people, ["CHAIR"]) == ["TIGHT", "CHAIR", "GOLD", "SILVER", "EARLY", "LATE"]


def test_a_tight_gold_member_goes_before_a_tight_regular_one():
    assert ids([person("R", gap=30), person("G", gap=120, tier="gold")]) == ["G", "R"]
    assert ids([person("R", gap=30), person("G", gap=121, tier="gold")]) == ["R", "G"]
