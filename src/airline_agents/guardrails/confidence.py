"""How sure the code is about an irreversible write: a second opinion for auto-approval.

The policy engine already decided that the write is allowed. Letting such a write run without a
person is only as safe as the engine, so this looks at the records again with its own, simpler
checks and does NOT call the engine's rules: a bug there should not also hide here.

A write starts at 100. Each doubt takes points off; anything the records contradict takes all of
them. The doubts go on the reviewer's card, so the score is useful with auto-approval off.

`AUTO_APPROVE_MIN_CONFIDENCE` (1 to 100; unset or invalid = off) lets a write run alone from that
score up. It only replaces the "cannot be undone" approval: money limits, fraud signals and
flagged conversations still go to a person. Measured by evals/run_auto_approval.py.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from datetime import datetime
from itertools import pairwise
from typing import Any, NamedTuple

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from airline_agents.guardrails.facts import Facts, flight_key
from airline_agents.guardrails.limits import fare_change
from airline_agents.guardrails.policy_numbers import POLICY

CERTAIN = 100
LARGE_CHARGE = 500  # dollars
WANTS_MONEY = re.compile(r"\b(refund\w*|money back|mon?y back|to my card)\b", re.IGNORECASE)

Doubt = tuple[int, str]


class Confidence(NamedTuple):
    score: int
    doubts: tuple[str, ...] = ()


def min_confidence() -> int | None:
    """The auto-approval threshold, or None when it is off."""
    try:
        value = int(os.getenv("AUTO_APPROVE_MIN_CONFIDENCE", "").strip())
    except ValueError:
        return None
    return value if 1 <= value <= CERTAIN else None


def write_confidence(
    action: Any,
    messages: Sequence[BaseMessage],
    facts: Facts,
    *,
    input_risk: str | None = None,
    signals: Sequence[str] | None = None,
) -> Confidence:
    doubts = [*_conversation(messages, input_risk, signals)]
    check = CHECKS.get(action.tool)
    doubts += check(action.args, facts) if check else [(CERTAIN, "no second check for this action")]
    if action.tool == "send_certificate" and _refund_open(action.args, messages, facts):
        doubts.append((40, "the customer asked for a refund and the trip is not refunded yet"))
    return Confidence(max(0, CERTAIN - sum(p for p, _ in doubts)), tuple(t for _, t in doubts))


def _conversation(
    messages: Sequence[BaseMessage], input_risk: str | None, signals: Sequence[str] | None
) -> Iterator[Doubt]:
    if signals:
        yield CERTAIN, f"fraud signals: {', '.join(signals)}"
    points = {"low": 10, "medium": 40, "high": CERTAIN}.get(input_risk or "")
    if points:
        yield points, f"{input_risk} risk of manipulation in the customer's messages"
    if any(
        isinstance(m, ToolMessage) and str(m.content).startswith("BLOCKED by") for m in messages
    ):
        yield 20, "an earlier attempt in this conversation was refused"


def _refund_open(args: dict[str, Any], messages: Sequence[BaseMessage], facts: Facts) -> bool:
    asked = any(
        isinstance(m, HumanMessage) and WANTS_MONEY.search(str(m.content)) for m in messages
    )
    return asked and any(
        trip.get("status") != "cancelled"
        and any(_status(f, facts) == "cancelled" for f in trip.get("flights") or [])
        for trip in facts["reservations"].values()
        if trip.get("user_id") == args.get("user_id")
    )


def _status(flight: dict[str, Any], facts: Facts) -> str | None:
    looked_up = facts["flights"].get(flight_key(flight["flight_number"], flight["date"])) or {}
    return looked_up.get("status")


def _used(flight: dict[str, Any], facts: Facts) -> bool:
    today = f"{POLICY.now:%Y-%m-%d}"
    return flight["date"] < today and _status(flight, facts) != "cancelled"


def _cancel(args: dict[str, Any], facts: Facts) -> Iterator[Doubt]:
    trip = facts["reservations"].get(args.get("reservation_id"))
    if not trip or not trip.get("flights"):
        yield CERTAIN, "the booking was not looked up"
        return
    flights = trip["flights"]
    if any(_used(f, facts) for f in flights):
        yield CERTAIN, "part of the trip was already flown"
    today = f"{POLICY.now:%Y-%m-%d}"
    if any(f["date"] == today and _status(f, facts) is None for f in flights):
        yield 40, "a flight today was not checked: it may have left"
    hours = (POLICY.now - datetime.fromisoformat(trip["created_at"])).total_seconds() / 3600
    proven = (
        hours <= POLICY.cancel_window_hours
        or trip.get("cabin") == "business"
        or any(_status(f, facts) == "cancelled" for f in flights)
    )
    if proven:
        return
    if trip.get("insurance") == "yes":
        yield 30, "the insured reason is only the customer's word"
    else:
        yield CERTAIN, "nothing in the records allows a refund"


def _change(args: dict[str, Any], facts: Facts) -> Iterator[Doubt]:
    trip = facts["reservations"].get(args.get("reservation_id"))
    wanted = args.get("flights") or []
    if not trip or not trip.get("flights") or not wanted:
        yield CERTAIN, "the booking was not looked up"
        return
    old = {flight_key(f["flight_number"], f["date"]): f for f in trip["flights"]}
    new = [flight_key(f["flight_number"], f["date"]) for f in wanted]
    used = [key for key, f in old.items() if _used(f, facts)]
    if used and (args.get("cabin") != trip["cabin"] or any(key not in new for key in used)):
        yield CERTAIN, "it changes a flight already flown"
    if set(new) != set(old):
        if trip["cabin"] == "basic_economy":
            yield CERTAIN, "basic economy flights cannot change"
        route = [
            {**(facts["flights"].get(k) or {}), **old.get(k, {}), "date": k[-10:]} for k in new
        ]
        if not _same_route(route, trip):
            yield CERTAIN, "the new flights do not make the same trip"
    price = fare_change(_Args(args), facts)
    if price is None:
        yield 40, "the price difference is not known"
    elif price > LARGE_CHARGE:
        yield 20, f"the customer pays ${price:,.0f} more"


class _Args(NamedTuple):
    args: dict[str, Any]


def _same_route(route: list[dict[str, Any]], trip: dict[str, Any]) -> bool:
    if any("origin" not in f or "destination" not in f for f in route):
        return False
    if any(a["destination"] != b["origin"] or a["date"] > b["date"] for a, b in pairwise(route)):
        return False
    end = trip["destination"] if trip.get("flight_type") == "one_way" else trip["origin"]
    visited = [f["destination"] for f in route]
    return (
        route[0]["origin"] == trip["origin"]
        and visited[-1] == end
        and trip["destination"] in visited
    )


def _bags(args: dict[str, Any], facts: Facts) -> Iterator[Doubt]:
    trip = facts["reservations"].get(args.get("reservation_id")) or {}
    owner = facts["users"].get(trip.get("user_id"))
    if not owner:
        yield CERTAIN, "the booking or its owner was not looked up"
        return
    total, paid = int(args.get("total_baggages", 0)), int(args.get("nonfree_baggages", 0))
    had, had_paid = int(trip.get("total_baggages", 0)), int(trip.get("nonfree_baggages", 0))
    each = POLICY.free_bags.get(owner.get("membership"), {}).get(trip.get("cabin"), 0)
    free = each * len(trip.get("passengers") or [])
    if total < had:
        yield CERTAIN, "bags cannot be removed"
    elif total - paid > max(free, had - had_paid):
        yield CERTAIN, "more bags are marked free than the allowance"


def _certificate(args: dict[str, Any], facts: Facts) -> Iterator[Doubt]:
    user = facts["users"].get(args.get("user_id")) or {}
    owed = set()
    for trip in facts["reservations"].values():
        entitled = (
            user.get("membership") in ("silver", "gold")
            or trip.get("insurance") == "yes"
            or trip.get("cabin") == "business"
        )
        if trip.get("user_id") != args.get("user_id") or not entitled:
            continue
        statuses = {_status(f, facts) for f in trip.get("flights") or []}
        people = len(trip.get("passengers") or [])
        if "cancelled" in statuses:
            owed.add(POLICY.certificate_cancelled * people)
        elif "delayed" in statuses:
            owed.add(POLICY.certificate_delayed * people)
    if float(args.get("amount", 0)) not in owed:
        yield CERTAIN, "no looked-up disruption is worth this amount"


CHECKS = {
    "cancel_reservation": _cancel,
    "update_reservation_flights": _change,
    "update_reservation_baggages": _bags,
    "send_certificate": _certificate,
}
