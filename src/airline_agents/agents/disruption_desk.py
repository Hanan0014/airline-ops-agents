"""One disruption being worked on: its bookings, the ops tools and their checks (T-302).

The agent proposes, this code decides. Before every write:

    DISR-01  the DB does not show this cancellation, or this delay
    DISR-02  the booking is not on the flight
    DISR-03  already handled, or already told
    DISR-04  a booking with a higher priority still has to be rebooked
    DISR-05  the trip still works: nothing to rebook
    DISR-06  not the best new trip (a reviewer may choose another valid one)
    DISR-07  a reviewer said no: only a person goes on
    DISR-08  the customer would be told something that has not happened yet
    DISR-09  (at the end) bookings the agent left open were given to a person

A rebooking that passes still needs a person, every time (RISK-IRREVERSIBLE). Messages to
customers are written here from the booking, not by the model, so they cannot promise anything
untrue. They are only stored in `messages`: nothing is sent.

The desk works on its own copy of the DB and lives in memory. A live version needs a real
booking system behind it.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any

from airline_agents.agents.disruption_rules import (
    Event,
    Timetable,
    affected,
    clock,
    in_priority_order,
    ways,
)
from airline_agents.guardrails.decision import ALLOW, Decision, block

SHOWN = 3  # alternatives offered per booking


def _legs(flights: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"flight_number": f["flight_number"], "date": f["date"]} for f in flights]


class Desk:
    def __init__(self, event: Event, db: dict[str, Any], special_needs: list[str]) -> None:
        self.event = event
        self.db = {**db, "flights": dict(db["flights"]), "reservations": dict(db["reservations"])}
        self.queue = in_priority_order(affected(event, db), special_needs)
        self.special_needs = list(special_needs)
        self.escalations: list[dict[str, str]] = []
        self.messages: list[dict[str, str]] = []
        self._status = {p["reservation_id"]: "open" for p in self.queue}
        self._declined: set[str] = set()

    # ---------------------------------------------------------------- what is known

    def event_is_real(self) -> bool:
        e = self.event
        info = self.db["flights"].get(e.flight_number, {}).get("dates", {}).get(e.date, {})
        if e.type == "FLIGHT_CANCELLED":
            return info.get("status") == "cancelled"
        if e.type != "FLIGHT_DELAYED" or info.get("status") != "delayed":
            return False
        planned = clock(e.date, self.db["flights"][e.flight_number]["scheduled_departure_time_est"])
        late = datetime.fromisoformat(info["estimated_departure_time_est"]) - planned
        return late.total_seconds() == e.delay_minutes * 60

    def status(self, rid: str) -> str:
        """open | rebooked | escalated | notified"""
        return self._status[rid]

    def alternatives(self, rid: str) -> list[dict[str, Any]] | None:
        return ways(self.event, self.db["reservations"][rid], Timetable(self.db))

    def needs(self, rid: str) -> str:
        found = self.alternatives(rid)
        return "notify" if found is None else "rebook" if found else "escalate"

    def decline(self, rid: str) -> None:
        """A reviewer said no, or nobody answered."""
        self._declined.add(rid)

    def _told(self, rid: str) -> bool:
        return any(m["reservation_id"] == rid for m in self.messages)

    # ---------------------------------------------------------------- checks

    def check(self, tool: str, args: dict[str, Any], *, by_reviewer: bool = False) -> Decision:
        """The checks above, for a write whose arguments have the right form."""
        rid = args["reservation_id"]
        if not self.event_is_real():
            return block("DISR-01", "The flight data does not show this event.")
        if rid not in self._status:
            return block("DISR-02", f"Booking {rid} is not on flight {self.event.flight_number}.")
        if tool == "notify_customer":
            return self._check_message(rid)
        if self._status[rid] != "open":
            return block("DISR-03", f"Booking {rid} is already {self._status[rid]}.")
        if tool == "escalate_booking":
            return ALLOW
        return self._check_rebooking(rid, args["flights"], by_reviewer)

    def _check_message(self, rid: str) -> Decision:
        if self._told(rid):
            return block("DISR-03", f"The customer of {rid} already has the message.")
        if self._status[rid] == "open" and self.needs(rid) != "notify":
            return block("DISR-08", f"Rebook or escalate {rid} first, then tell the customer.")
        return ALLOW

    def _check_rebooking(self, rid: str, flights: list[dict[str, Any]], chosen: bool) -> Decision:
        if rid in self._declined:
            return block("DISR-07", f"A reviewer declined a rebooking of {rid}: escalate it.")
        for person in self.queue:
            first = person["reservation_id"]
            if first == rid:
                break
            if self._status[first] == "open" and self.needs(first) == "rebook":
                return block("DISR-04", f"Booking {first} has a higher priority: handle it first.")
        found = self.alternatives(rid)
        if found is None:
            return block("DISR-05", f"Booking {rid} misses nothing: only notify the customer.")
        valid = [a["flights"] for a in (found if chosen else found[:1])]
        if _legs(flights) not in valid:
            return block(
                "DISR-06",
                "This is not the best new trip: propose the first one from find_alternatives."
                if found and not chosen
                else "This trip is not possible under the rebooking rules.",
            )
        return Decision(
            "NEEDS_APPROVAL", "RISK-IRREVERSIBLE", "A person approves every airline rebooking."
        )

    # ---------------------------------------------------------------- tools

    def run(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a tool. Writes must have passed `check`, and rebookings a person, before this."""
        return getattr(self, f"_{tool}")(**args)

    def _list_affected_bookings(self) -> dict[str, Any]:
        rows = []
        for person in self.queue:
            rid = person["reservation_id"]
            rows.append(
                {
                    **person,
                    "special_needs": rid in self.special_needs,
                    "passengers": len(self.db["reservations"][rid]["passengers"]),
                    "status": self._status[rid],
                    "customer_told": self._told(rid),
                }
            )
        return {"bookings": rows}

    def _find_alternatives(self, reservation_id: str) -> dict[str, Any]:
        if reservation_id not in self._status:
            raise LookupError(f"Booking {reservation_id} is not on this flight.")
        if self._status[reservation_id] != "open":
            raise LookupError(
                f"Booking {reservation_id} is already {self._status[reservation_id]}."
            )
        found = self.alternatives(reservation_id)
        return {"needs": self.needs(reservation_id), "alternatives": (found or [])[:SHOWN]}

    def _rebook_disrupted(
        self, reservation_id: str, flights: list[dict[str, Any]]
    ) -> dict[str, Any]:
        booking = copy.deepcopy(self.db["reservations"][reservation_id])
        old = {(f["flight_number"], f["date"]): f for f in booking["flights"]}
        new = []
        for leg in _legs(flights):
            key = (leg["flight_number"], leg["date"])
            if key in old:
                new.append(old[key])
                continue
            self._take_seats(key, booking["cabin"], len(booking["passengers"]))
            ends = {k: self.db["flights"][key[0]][k] for k in ("origin", "destination")}
            new.append({**ends, **leg, "price": 0})
        # The fare already paid moves to the new flights, so the booking's total stays the same.
        # A change the customer makes later is priced from that total.
        added = [f for f in new if (f["flight_number"], f["date"]) not in old] or new[-1:]
        added[0]["price"] += sum(f["price"] for f in booking["flights"]) - sum(
            f["price"] for f in new
        )
        booking["flights"] = new
        self.db["reservations"][reservation_id] = booking
        self._status[reservation_id] = "rebooked"
        return {"reservation_id": reservation_id, "status": "rebooked", "charged": 0}

    def _take_seats(self, key: tuple[str, str], cabin: str, people: int) -> None:
        flight = copy.deepcopy(self.db["flights"][key[0]])
        flight["dates"][key[1]]["available_seats"][cabin] -= people
        self.db["flights"][key[0]] = flight

    def _escalate_booking(self, reservation_id: str, summary: str) -> dict[str, Any]:
        self.escalations.append({"reservation_id": reservation_id, "summary": summary})
        self._status[reservation_id] = "escalated"
        return {"reservation_id": reservation_id, "status": "escalated"}

    def _notify_customer(self, reservation_id: str) -> dict[str, Any]:
        booking = self.db["reservations"][reservation_id]
        self.messages.append(
            {
                "reservation_id": reservation_id,
                "user_id": booking["user_id"],
                "text": self._message(booking),
            }
        )
        if self._status[reservation_id] == "open":
            self._status[reservation_id] = "notified"
        return {"reservation_id": reservation_id, "customer_told": True}

    def _message(self, booking: dict[str, Any]) -> str:
        e, rid = self.event, booking["reservation_id"]
        what = (
            "has been cancelled"
            if e.type == "FLIGHT_CANCELLED"
            else f"is delayed by about {e.delay_minutes} minutes"
        )
        start = f"Your flight {e.flight_number} on {e.date} {what}."
        if self._status[rid] == "rebooked":
            times = Timetable(self.db)
            trip = "; ".join(
                f"{f['flight_number']} {f['origin']} to {f['destination']}, "
                f"{times.departs((f['flight_number'], f['date'])):%d %B %H:%M}"
                for f in booking["flights"]
            )
            return (
                f"{start} We moved booking {rid} to new flights at no extra cost. Your trip is "
                f"now: {trip}. Times are EST. If this does not suit you, please contact us."
            )
        if self._status[rid] == "escalated":
            return f"{start} A colleague is looking into booking {rid} and will contact you."
        return f"{start} The rest of booking {rid} is not affected."

    # ---------------------------------------------------------------- the end

    def close(self, reason: str) -> list[str]:
        """Nobody is left behind: what is still open goes to a person, and everyone is told.
        Returns the bookings given to a person here."""
        left: list[str] = []
        if not self.event_is_real():
            return left
        for person in self.queue:
            rid = person["reservation_id"]
            if self._status[rid] == "open" and self.needs(rid) != "notify":
                summary = f"{self.event.flight_number} on {self.event.date}: {reason}."
                self._escalate_booking(rid, summary)
                left.append(rid)
            if not self._told(rid):
                self._notify_customer(rid)
        return left
