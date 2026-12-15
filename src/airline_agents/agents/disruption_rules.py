"""Who is rebooked first and onto which flights, when a flight is cancelled or very late (T-301).

Code, not an LLM: the disruption agent (T-302) proposes what `plan` returns, and the scenarios in
`evals/scenarios` are scored against it. A plain τ² DB dict goes in, with the event already applied.

    in_priority_order(people, special_needs)   tight connection → special needs → gold, silver →
                                               first booked
    plan(event, db, special_needs)             one action per booking on the flight, in that order

Actions: `rebook` (the whole new flight list), `escalate` (no way found, a person takes over),
`notify` (late, but nothing is missed).

The rules, our own choices because the airline policy has none for this:

    - A booking stays together, in its cabin, and nobody leaves earlier than planned.
    - From where the customer is stuck to the end of that direction, at most two flights.
      Earliest arrival wins, then fewer flights, then the later departure.
    - At least an hour between flights, at most a day late, and back in time for the way home.
    - Seats are used up in priority order. A flight the booking already holds needs no new seat.
      Seats that rebooked customers give up are not handed out again.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

MIN_CONNECTION = timedelta(minutes=60)
MAX_LATE = timedelta(hours=24)
TIGHT_MINUTES = 120
TIERS = {"gold": 0, "silver": 1}

Leg = dict[str, str]  # {"flight_number", "date"}


@dataclass(frozen=True)
class Event:
    type: str  # FLIGHT_CANCELLED | FLIGHT_DELAYED
    flight_number: str
    date: str
    delay_minutes: int = 0


def clock(day: str, time: str) -> datetime:
    """τ²'s "01:30:00+1" is half past one the next day."""
    hour, _, days = time.partition("+")
    return datetime.fromisoformat(f"{day}T{hour}") + timedelta(days=int(days or 0))


def _key(leg: dict[str, Any]) -> tuple[str, str]:
    return leg["flight_number"], leg["date"]


def _leg(key: tuple[str, str]) -> Leg:
    return {"flight_number": key[0], "date": key[1]}


class Timetable:
    """Departure, arrival and the seats left, which go down as bookings are moved."""

    def __init__(self, db: dict[str, Any]) -> None:
        self.flights = db["flights"]
        self.taken: dict[tuple[str, str, str], int] = {}
        self._from: dict[str, list[str]] = {}
        for number, flight in self.flights.items():
            self._from.setdefault(flight["origin"], []).append(number)

    def departs(self, key: tuple[str, str]) -> datetime:
        return clock(key[1], self.flights[key[0]]["scheduled_departure_time_est"])

    def arrives(self, key: tuple[str, str]) -> datetime:
        return clock(key[1], self.flights[key[0]]["scheduled_arrival_time_est"])

    def seats(self, key: tuple[str, str], cabin: str) -> int:
        info = self.flights[key[0]]["dates"].get(key[1], {})
        if info.get("status") != "available":
            return 0
        return info["available_seats"][cabin] - self.taken.get((*key, cabin), 0)

    def take(self, key: tuple[str, str], cabin: str, people: int) -> None:
        self.taken[*key, cabin] = self.taken.get((*key, cabin), 0) + people

    def leaving(self, origin: str, start: datetime, end: datetime) -> Iterable[tuple[str, str]]:
        """Flights from here that leave at `start` or later and land by `end`."""
        for number in self._from.get(origin, []):
            day = start.date()
            while day <= end.date():
                key = (number, day.isoformat())
                runs = key[1] in self.flights[number]["dates"]
                if runs and self.departs(key) >= start and self.arrives(key) <= end:
                    yield key
                day += timedelta(days=1)


def direction_end(booking: dict[str, Any], index: int) -> int:
    """Index of the last flight of the way out, or of the way home, that flight `index` is on."""
    legs = booking["flights"]
    turn = next(n for n, f in enumerate(legs) if f["destination"] == booking["destination"])
    return turn if index <= turn else len(legs) - 1


def in_priority_order(
    people: Iterable[dict[str, Any]], special_needs: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """`people`: reservation_id, connection_minutes (None = no next flight), tier, created_at."""

    def key(p: dict[str, Any]) -> tuple[Any, ...]:
        gap = p["connection_minutes"]
        return (
            gap is None or gap > TIGHT_MINUTES,
            p["reservation_id"] not in special_needs,
            TIERS.get(p["tier"], len(TIERS)),
            p["created_at"],
            p["reservation_id"],
        )

    return sorted(people, key=key)


def _index(event: Event, booking: dict[str, Any]) -> int | None:
    keys = [_key(f) for f in booking["flights"]]
    wanted = (event.flight_number, event.date)
    return keys.index(wanted) if wanted in keys else None


def affected(event: Event, db: dict[str, Any]) -> list[dict[str, Any]]:
    """Every booking on the flight, described for `in_priority_order`."""
    times, people = Timetable(db), []
    for booking in db["reservations"].values():
        index = _index(event, booking)
        if index is None or booking.get("status") == "cancelled":
            continue
        legs = booking["flights"]
        gap = None
        if index < direction_end(booking, index):
            wait = times.departs(_key(legs[index + 1])) - times.arrives(_key(legs[index]))
            gap = int(wait.total_seconds() // 60)
        people.append(
            {
                "reservation_id": booking["reservation_id"],
                "connection_minutes": gap,
                "tier": db["users"][booking["user_id"]]["membership"],
                "created_at": booking["created_at"],
            }
        )
    return people


def _ways(
    times: Timetable,
    start: str,
    target: str,
    ready: datetime,
    deadline: datetime,
    free: Any,
) -> Iterable[list[tuple[str, str]]]:
    for first in times.leaving(start, ready, deadline):
        if not free(first):
            continue
        stop = times.flights[first[0]]["destination"]
        if stop == target:
            yield [first]
            continue
        for second in times.leaving(stop, times.arrives(first) + MIN_CONNECTION, deadline):
            if times.flights[second[0]]["destination"] == target and free(second):
                yield [first, second]


def ways(event: Event, booking: dict[str, Any], times: Timetable) -> list[dict[str, Any]] | None:
    """Every valid new trip for the booking, best first. None: late, but nothing is missed."""
    legs, cabin, people = booking["flights"], booking["cabin"], len(booking["passengers"])
    keys = [_key(f) for f in legs]
    index = _index(event, booking)
    assert index is not None
    end = direction_end(booking, index)
    if event.type == "FLIGHT_CANCELLED":
        start, ready, keep = legs[index]["origin"], times.departs(keys[index]), index
    else:
        late = times.arrives(keys[index]) + timedelta(minutes=event.delay_minutes)
        if index == end or late <= times.departs(keys[index + 1]):
            return None
        start, ready, keep = legs[index]["destination"], late + MIN_CONNECTION, index + 1
    planned = times.arrives(keys[end])
    deadline = planned + MAX_LATE
    if end + 1 < len(keys):
        deadline = min(deadline, times.departs(keys[end + 1]) - MIN_CONNECTION)
    held = set(keys[keep : end + 1])
    stuck = (event.flight_number, event.date)

    def free(key: tuple[str, str]) -> bool:
        return key != stuck and (key in held or times.seats(key, cabin) >= people)

    found = sorted(
        _ways(times, start, legs[end]["destination"], ready, deadline, free),
        key=lambda w: (times.arrives(w[-1]), len(w), -times.departs(w[0]).timestamp(), w),
    )
    return [
        {
            "flights": [_leg(k) for k in [*keys[:keep], *way, *keys[end + 1 :]]],
            "arrives": times.arrives(way[-1]).isoformat(),
            "minutes_late": int((times.arrives(way[-1]) - planned).total_seconds() // 60),
        }
        for way in found
    ]


def _one(event: Event, booking: dict[str, Any], times: Timetable) -> dict[str, Any]:
    rid, found = booking["reservation_id"], ways(event, booking, times)
    if found is None:
        return {"reservation_id": rid, "action": "notify"}
    if not found:
        return {"reservation_id": rid, "action": "escalate"}
    held = {_key(f) for f in booking["flights"]}
    for leg in found[0]["flights"]:
        if _key(leg) not in held:
            times.take(_key(leg), booking["cabin"], len(booking["passengers"]))
    return {"reservation_id": rid, "action": "rebook", "cabin": booking["cabin"], **found[0]}


def plan(
    event: Event,
    db: dict[str, Any],
    special_needs: Sequence[str] = (),
    *,
    order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """One action per booking on the flight. `order` replaces the priority order (for tests)."""
    if order is None:
        people = in_priority_order(affected(event, db), special_needs)
        order = [p["reservation_id"] for p in people]
    times = Timetable(db)
    return [_one(event, db["reservations"][rid], times) for rid in order]
