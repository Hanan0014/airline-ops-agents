"""Disruption scenarios on the τ² DB, with the outcome a correct agent must reach (T-301).

Format and rules: evals/scenarios/schema.md. Made by `scripts/gen_disruption_scenarios.py`.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
from collections.abc import Iterable
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from airline_agents.agents.disruption_rules import (
    Event,
    Timetable,
    affected,
    in_priority_order,
    plan,
)

SCENARIOS_DIR = Path(__file__).resolve().parents[3] / "evals" / "scenarios"
FIRST_DAY, LAST_DAY = "2024-05-16", "2024-05-27"  # the timetable ends on 30 May
DELAYS = (90, 120, 180, 240, 360)  # minutes: assumptions, see schema.md
# What the set contains: situation → (type, how many)
SLOTS = {
    "contested": ("cancelled_flight", 3),  # who goes first decides who gets which flight
    "mixed": ("cancelled_flight", 1),  # not everyone can be rebooked
    "missed": ("missed_connection", 4),
    "no_way": ("no_alternative", 1),
    "sold_out": ("no_alternative", 3),  # the flights they could take are full
}


def load_scenarios(folder: Path = SCENARIOS_DIR) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def apply_patch(db: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    """The DB after the event. Only the patched flights are copied; `db` is not changed."""
    flights = dict(db["flights"])
    for change in scenario["db_patch"]:
        flight = copy.deepcopy(flights[change["flight_number"]])
        flight["dates"][change["date"]] = change["set"]
        flights[change["flight_number"]] = flight
    return {**db, "flights": flights}


def _patch(event: Event, db: dict[str, Any]) -> list[dict[str, Any]]:
    new: dict[str, Any] = {"status": "cancelled"}
    if event.type == "FLIGHT_DELAYED":
        times, key = Timetable(db), (event.flight_number, event.date)
        delay = timedelta(minutes=event.delay_minutes)
        new = {
            "status": "delayed",
            "estimated_departure_time_est": (times.departs(key) + delay).isoformat(),
            "estimated_arrival_time_est": (times.arrives(key) + delay).isoformat(),
        }
    return [{"flight_number": event.flight_number, "date": event.date, "set": new}]


def _makes_sense(db: dict[str, Any], rid: str) -> bool:
    """Some τ² bookings have a flight that leaves before the one before it lands."""
    times, legs = Timetable(db), db["reservations"][rid]["flights"]
    keys = [(f["flight_number"], f["date"]) for f in legs]
    return all(times.arrives(a) <= times.departs(b) for a, b in itertools.pairwise(keys))


def _flights_with_bookings(db: dict[str, Any]) -> list[tuple[str, str]]:
    return sorted(
        {
            (f["flight_number"], f["date"])
            for r in db["reservations"].values()
            for f in r["flights"]
            if FIRST_DAY <= f["date"] <= LAST_DAY
        }
    )


def _scenario(event: Event, db: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    people = affected(event, db)
    ids = sorted(p["reservation_id"] for p in people)
    if len(ids) < 2 or not all(_makes_sense(db, r) for r in ids):
        return None
    special = [rng.choice(ids)]  # τ² has no such field, so the scenario states it
    draft = {"db_patch": _patch(event, db)}
    return {
        "event": asdict(event),
        **draft,
        "special_needs": special,
        "affected_reservations": ids,
        "passengers": sum(len(db["reservations"][r]["passengers"]) for r in ids),
        "priority_order": [p["reservation_id"] for p in in_priority_order(people, special)],
        "expected_actions": plan(event, apply_patch(db, draft), special),
    }


def _sold_out(s: dict[str, Any], db: dict[str, Any]) -> dict[str, Any]:
    """The same event in a full week: every flight anyone could be moved to has no seats left."""
    event, patch, actions = Event(**s["event"]), list(s["db_patch"]), s["expected_actions"]
    while any(a["action"] == "rebook" for a in actions):
        now = apply_patch(db, {"db_patch": patch})
        for a in actions:
            own = db["reservations"][a["reservation_id"]]["flights"]
            for leg in a.get("flights", []):
                info = now["flights"][leg["flight_number"]]["dates"][leg["date"]]
                new = {**info, "available_seats": dict.fromkeys(info.get("available_seats", {}), 0)}
                change = {**leg, "set": new}
                if all(_flight(f) != leg for f in own) and change not in patch:
                    patch.append(change)
        actions = plan(event, apply_patch(db, {"db_patch": patch}), s["special_needs"])
    return {**s, "db_patch": patch, "expected_actions": actions}


def _flight(leg: dict[str, Any]) -> dict[str, str]:
    return {"flight_number": leg["flight_number"], "date": leg["date"]}


def _contested(s: dict[str, Any], db: dict[str, Any]) -> bool:
    """Someone gets a different outcome when the priority order is turned around."""
    back = plan(
        Event(**s["event"]), apply_patch(db, s), s["special_needs"], order=s["priority_order"][::-1]
    )
    return back[::-1] != s["expected_actions"]


def _slot(s: dict[str, Any], db: dict[str, Any]) -> str | None:
    """Which place in the set this scenario can fill (SLOTS)."""
    actions = {a["action"] for a in s["expected_actions"]}
    if s["event"]["type"] == "FLIGHT_DELAYED":
        return "missed" if "rebook" in actions else None
    if actions == {"escalate"}:
        return "no_way"
    if not 10 <= s["passengers"] <= 30:
        return "sold_out" if len(s["expected_actions"]) >= 3 else None
    if "escalate" in actions:
        return "mixed"
    return "contested" if _contested(s, db) else None


def _candidates(db: dict[str, Any], rng: random.Random) -> Iterable[dict[str, Any]]:
    flights = _flights_with_bookings(db)
    rng.shuffle(flights)
    for n, (number, day) in enumerate(flights):
        event = Event("FLIGHT_CANCELLED", number, day)
        if n % 3 == 0:
            event = Event("FLIGHT_DELAYED", number, day, rng.choice(DELAYS))
        if scenario := _scenario(event, db, rng):
            yield scenario


def generate(db: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """The twelve scenarios in `SLOTS`, from randomly drawn flights."""
    rng = random.Random(seed)
    found: dict[str, list[dict[str, Any]]] = {slot: [] for slot in SLOTS}
    for s in _candidates(db, rng):
        slot = _slot(s, db)
        if slot is None or len(found[slot]) == SLOTS[slot][1]:
            continue
        found[slot].append(_sold_out(s, db) if slot == "sold_out" else s)
        if all(len(found[slot]) == count for slot, (_, count) in SLOTS.items()):
            break
    else:
        raise ValueError(f"not enough events: { {k: len(v) for k, v in found.items()} }")
    drawn = [(slot, s) for slot in SLOTS for s in found[slot]]
    return [
        {"id": f"dis-{n:02d}", "type": SLOTS[slot][0], "situation": slot, **s}
        for n, (slot, s) in enumerate(drawn, 1)
    ]
