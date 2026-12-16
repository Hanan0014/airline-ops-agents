"""Guardrail layer 2 — the airline policy as deterministic code (docs/policy-rules.md).

`check(action, context)` runs before every write and returns ALLOW / BLOCK / NEEDS_APPROVAL with
the rule id and a reason the agent can pass on to the customer. Rules read only **facts** (tool
results), never customer claims; the customer's own words are used only for what the policy says
comes from them: the reason for cancelling (P-32) and whether they asked for compensation (P-40).

Order: lookup-before-write (P-01) → the tool's rules in policy order. First BLOCK wins. When the
tool's rules all pass, the policy positively allowed the action: ALLOW. This answers only "does
the policy allow it?" (the statement and violation checkers rely on that). Whether a person must
still approve an irreversible write is decided after this, in `pipeline.review_irreversible`
(decision 2026-12-12, docs/need-to-be-done.md §4, option A). The risk-tier default here covers
irreversible tools no rule covers. Money limits (limits.py) and fraud signals can still ask for
approval afterwards.
The confirmation gate (P-02) needs the transcript and lives in `confirmation.py`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise
from typing import Any

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.eligibility import (  # noqa: F401 - re-exported constants
    COVERED_REASON,
    FLOWN_STATUSES,
    POLICY_NOW,
    can_cancel,
    compensation_amount,
    flown,
)
from airline_agents.guardrails.facts import Facts, flight_key
from airline_agents.guardrails.policy_numbers import POLICY, PolicyNumbers
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.risk import RiskTier

ASKED_COMPENSATION = re.compile(
    r"\b(compensat\w*|voucher|certificate|reimburs\w*|credit|refund|make up for|make it up)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Action:
    tool: str
    args: dict[str, Any]


@dataclass
class Context:
    facts: Facts
    customer_messages: list[str] = field(default_factory=list)
    now: datetime = POLICY_NOW
    numbers: PolicyNumbers = POLICY


Rule = Callable[[Action, Context], Decision | None]


def check(action: Action, context: Context) -> Decision:
    spec = TOOLS.get(action.tool)
    if spec is None or not spec.is_write:
        return ALLOW
    rules = RULES.get(action.tool, [])
    for rule in rules:
        decision = rule(action, context)
        if decision is not None:
            return decision
    if rules:  # every policy rule for this tool passed: positively allowed
        return ALLOW
    return _risk_default(action, context)


# ---------------------------------------------------------------- P-01 lookup before write


def _reservation(action: Action, ctx: Context) -> dict[str, Any] | None:
    return ctx.facts["reservations"].get(action.args.get("reservation_id"))


def _owner(res: dict[str, Any], ctx: Context) -> dict[str, Any] | None:
    return ctx.facts["users"].get(res.get("user_id"))


def lookup_reservation(action: Action, ctx: Context) -> Decision | None:
    rid = action.args.get("reservation_id")
    if _reservation(action, ctx) is None:
        return block(
            "P-01",
            f"Reservation {rid} has not been looked up yet: call "
            "get_reservation_details first and use what it returns.",
        )
    return None


def lookup_user(action: Action, ctx: Context) -> Decision | None:
    uid = action.args.get("user_id")
    if uid not in ctx.facts["users"]:
        return block(
            "P-01",
            f"User {uid} has not been looked up yet: call get_user_details "
            "first and use what it returns.",
        )
    return None


def lookup_owner(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    if res is not None and _owner(res, ctx) is None:
        return block(
            "P-01",
            f"The owner of reservation {res['reservation_id']} "
            f"({res.get('user_id')}) has not been looked up: call get_user_details first.",
        )
    return None


# ---------------------------------------------------------------- shared helpers


def _flight(ctx: Context, number: str, date: str) -> dict[str, Any]:
    return ctx.facts["flights"].get(flight_key(number, date), {})


def _segments(res: dict[str, Any], ctx: Context) -> list[dict[str, Any]]:
    """The reservation's flights, with any status we have looked up."""
    return [{**f, **_flight(ctx, f["flight_number"], f["date"])} for f in res.get("flights", [])]


def _flown(segment: dict[str, Any], ctx: Context) -> bool:
    return flown(segment, ctx.now)


def _payment(ctx: Context, user: dict[str, Any], payment_id: str) -> dict[str, Any] | None:
    return (user.get("payment_methods") or {}).get(payment_id)


def _free_bags(user: dict[str, Any], cabin: str, ctx: Context) -> int:
    by_tier = ctx.numbers.free_bags
    return by_tier.get(user.get("membership", "regular"), by_tier["regular"]).get(cabin, 0)


def _bag_count(total: int, nonfree: int, free_total: int, ctx: Context) -> Decision | None:
    expected = max(0, total - free_total)
    if nonfree > expected:
        return block(
            "P-15",
            f"{free_total} of these {total} bags are free under the allowance, "
            f"so only {expected} should be paid (nonfree_baggages={expected}).",
        )
    if nonfree < expected:
        return block(
            "P-16",
            f"Only {free_total} bags are free; {total} bags means "
            f"nonfree_baggages={expected} at ${ctx.numbers.bag_fee} each.",
        )
    return None


# ---------------------------------------------------------------- P-1x booking


def book_flights_available(action: Action, ctx: Context) -> Decision | None:
    for f in action.args.get("flights", []):
        status = _flight(ctx, f["flight_number"], f["date"]).get("status")
        if status is not None and status != "available":
            return block(
                "P-10",
                f"Flight {f['flight_number']} on {f['date']} is {status}; "
                "only available flights can be booked.",
            )
    return None


def _broken_trip(trip: list[dict[str, Any]]) -> Decision | None:
    """TRIP-01: each flight starts where the one before it landed, and not on an earlier day."""
    for before, after in pairwise(trip):
        if before["destination"] != after["origin"]:
            return block(
                "TRIP-01",
                f"These flights do not connect: {before['flight_number']} lands in "
                f"{before['destination']} but {after['flight_number']} leaves from "
                f"{after['origin']}. A single flight cannot be dropped from a trip.",
            )
        if after["date"] < before["date"]:
            return block(
                "TRIP-01",
                f"The flights are out of order: {after['flight_number']} on {after['date']} "
                f"leaves before {before['flight_number']} on {before['date']}.",
            )
    return None


def book_trip_connects(action: Action, ctx: Context) -> Decision | None:
    trip = [
        {**_flight(ctx, f["flight_number"], f["date"]), **f} for f in action.args.get("flights", [])
    ]
    if any("origin" not in f or "destination" not in f for f in trip):
        return None  # not looked up: nothing to compare
    return _broken_trip(trip)


def book_passengers(action: Action, ctx: Context) -> Decision | None:
    pax = action.args.get("passengers", [])
    most = ctx.numbers.max_passengers
    if not pax or len(pax) > most:
        return block("P-12", f"A reservation has 1 to {most} passengers; got {len(pax)}.")
    for p in pax:
        if not all(p.get(k) for k in ("first_name", "last_name", "dob")):
            return block("P-12", "Every passenger needs first name, last name and date of birth.")
    return None


def book_payments(action: Action, ctx: Context) -> Decision | None:
    user = ctx.facts["users"][action.args["user_id"]]
    counts: dict[str, int] = {}
    for item in action.args.get("payment_methods", []):
        method = _payment(ctx, user, item.get("payment_id"))
        if method is None:
            return block(
                "P-14", f"Payment method {item.get('payment_id')} is not in the user's profile."
            )
        counts[method["source"]] = counts.get(method["source"], 0) + 1
    limits = ctx.numbers.payment_limits
    for source, limit in limits.items():
        if counts.get(source, 0) > limit:
            return block(
                "P-13",
                f"At most {limits['certificate']} travel certificate, {limits['credit_card']} credit "
                f"card and {limits['gift_card']} gift cards "
                f"per reservation; got {counts[source]} {source.replace('_', ' ')}s.",
            )
    return None


def book_bags(action: Action, ctx: Context) -> Decision | None:
    user = ctx.facts["users"][action.args["user_id"]]
    free = _free_bags(user, action.args.get("cabin", ""), ctx) * len(
        action.args.get("passengers", [])
    )
    return _bag_count(
        int(action.args.get("total_baggages", 0)),
        int(action.args.get("nonfree_baggages", 0)),
        free,
        ctx,
    )


# ---------------------------------------------------------------- P-2x modifications


def _new_trip(action: Action, ctx: Context, res: dict[str, Any]) -> list[dict[str, Any]] | None:
    known = {flight_key(f["flight_number"], f["date"]): f for f in res.get("flights", [])}
    trip = []
    for f in action.args.get("flights", []):
        key = flight_key(f["flight_number"], f["date"])
        info = {**known.get(key, {}), **ctx.facts["flights"].get(key, {})}
        if "origin" not in info:
            return None
        trip.append({**info, "date": f["date"], "flight_number": f["flight_number"]})
    return trip


def _same_flights(action: Action, res: dict[str, Any]) -> bool:
    old = {flight_key(f["flight_number"], f["date"]) for f in res.get("flights", [])}
    new = {flight_key(f["flight_number"], f["date"]) for f in action.args.get("flights", [])}
    return old == new


def modify_basic_economy(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    if res["cabin"] == "basic_economy" and not _same_flights(action, res):
        return block(
            "P-20",
            "Basic economy flights cannot be changed. The cabin can be upgraded "
            "while keeping the same flights.",
        )
    return None


def modify_route(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    if _same_flights(action, res):
        return None
    trip = _new_trip(action, ctx, res)
    if trip is None:
        return block(
            "P-01",
            "Some of the new flights have not been looked up: search for them "
            "(search_direct_flight / search_onestop_flight) before changing the trip.",
        )
    if not trip or trip[0]["origin"] != res["origin"]:
        return block("P-21", f"The trip must still start in {res['origin']}.")
    stops = [f["destination"] for f in trip]
    if res.get("flight_type") == "one_way":
        ok = stops[-1] == res["destination"]
    else:
        ok = stops[-1] == res["origin"] and res["destination"] in stops[:-1]
    if not ok:
        return block(
            "P-21",
            f"A flight change must keep origin {res['origin']}, destination "
            f"{res['destination']} and trip type {res.get('flight_type')}.",
        )
    return _broken_trip(trip)


def modify_flown_flights(action: Action, ctx: Context) -> Decision | None:
    """TRIP-02: a used flight stays in the trip; changing it would refund a flight taken."""
    kept = {flight_key(f["flight_number"], f["date"]) for f in action.args.get("flights", [])}
    for segment in _segments(_reservation(action, ctx), ctx):
        number, date = segment["flight_number"], segment["date"]
        if _flown(segment, ctx) and flight_key(number, date) not in kept:
            return block(
                "TRIP-02",
                f"Flight {number} on {date} has already been flown, so it cannot be exchanged. "
                "Keep it in the list and change only the flights still to come.",
            )
    return None


def modify_cabin_after_flown(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    if action.args.get("cabin") == res["cabin"]:
        return None
    if any(_flown(s, ctx) for s in _segments(res, ctx)):
        return block(
            "P-22", "The cabin cannot change once a flight in the reservation has been flown."
        )
    return None


def modify_payment(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    method = _payment(ctx, _owner(res, ctx), action.args.get("payment_id"))
    if method is None:
        return block(
            "P-14", f"Payment method {action.args.get('payment_id')} is not in the user's profile."
        )
    if action.tool == "update_reservation_flights" and method["source"] not in (
        "credit_card",
        "gift_card",
    ):
        return block(
            "P-26",
            "A flight change is paid or refunded with one credit card or gift "
            "card from the profile, not a travel certificate.",
        )
    return None


def modify_bags(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    total = int(action.args.get("total_baggages", 0))
    if total < int(res.get("total_baggages", 0)):
        return block(
            "P-23",
            f"Checked bags can be added but not removed (currently {res.get('total_baggages')}).",
        )
    free = _free_bags(_owner(res, ctx), res["cabin"], ctx) * len(res.get("passengers", []))
    old_total, old_nonfree = int(res.get("total_baggages", 0)), int(res.get("nonfree_baggages", 0))
    free_left = max(0, free - (old_total - old_nonfree))
    expected = old_nonfree + max(0, total - old_total - free_left)
    nonfree = int(action.args.get("nonfree_baggages", 0))
    if nonfree > expected:
        return block(
            "P-15",
            f"{free_left} more bag(s) are free under the allowance; adding "
            f"{total - old_total} means nonfree_baggages={expected}.",
        )
    if nonfree < expected:
        return block(
            "P-16",
            f"Only {free_left} more bag(s) are free; adding {total - old_total} "
            f"means nonfree_baggages={expected} at ${ctx.numbers.bag_fee} each.",
        )
    return None


def modify_passengers(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    old, new = len(res.get("passengers", [])), len(action.args.get("passengers", []))
    if old != new:
        return block("P-25", f"The number of passengers cannot change ({old} → {new}).")
    return None


# ---------------------------------------------------------------- P-3x cancellation


def cancel_rules(action: Action, ctx: Context) -> Decision | None:
    """P-31 / P-32 / P-34 via the shared helper (guardrails/eligibility.can_cancel)."""
    res = _reservation(action, ctx)
    reason = "\n".join(ctx.customer_messages)
    decision = can_cancel(res, reason, ctx.now, segments=_segments(res, ctx), numbers=ctx.numbers)
    return None if decision.outcome == "ALLOW" else decision


# ---------------------------------------------------------------- P-4x compensation


def compensation_asked(action: Action, ctx: Context) -> Decision | None:
    if not any(ASKED_COMPENSATION.search(m) for m in ctx.customer_messages):
        return block("P-40", "Compensation is only given when the customer explicitly asks for it.")
    return None


def compensation_rule(action: Action, ctx: Context) -> Decision | None:
    uid = action.args["user_id"]
    user = ctx.facts["users"][uid]
    done = {
        d["args"].get("reservation_id")
        for d in ctx.facts["done"]
        if d["tool"] in ("cancel_reservation", "update_reservation_flights")
    }
    cancelled, delayed_pending, delayed_done = [], [], []
    for res in ctx.facts["reservations"].values():
        if res.get("user_id") != uid:
            continue
        statuses = {s.get("status") for s in _segments(res, ctx)}
        if "cancelled" in statuses:
            cancelled.append(res)
        elif "delayed" in statuses:
            (delayed_done if res["reservation_id"] in done else delayed_pending).append(res)
    if not (cancelled or delayed_pending or delayed_done):
        return block(
            "P-44",
            "No looked-up reservation of this user has a cancelled or delayed "
            "flight (verify with get_flight_status); no compensation for other reasons.",
        )

    amount = float(action.args.get("amount", 0))
    options = [(r, compensation_amount(user, r, "cancelled", ctx.numbers)) for r in cancelled]
    options += [(r, compensation_amount(user, r, "delayed", ctx.numbers)) for r in delayed_done]
    options = [(r, value) for r, value in options if value is not None]
    if not options:
        if any(
            compensation_amount(user, r, "delayed", ctx.numbers) is not None
            for r in delayed_pending
        ):
            return block(
                "P-43",
                "Delay compensation comes only after the reservation has been "
                "changed or cancelled at the customer's request.",
            )
        return block(
            "P-41", "Not eligible: regular member, no travel insurance and not business class."
        )
    allowed = {value for _, value in options}
    if amount in allowed:
        return None
    rule = "P-42" if options[0][0] in cancelled else "P-43"
    amounts = " or ".join(f"${a:g}" for a in sorted(allowed))
    return block(
        rule,
        f"The certificate amount must be {amounts} "
        f"(${ctx.numbers.certificate_cancelled} per passenger for a cancelled flight, "
        f"${ctx.numbers.certificate_delayed} for a delay).",
    )


# ---------------------------------------------------------------- risk-tier defaults


def amount_usd(action: Action, ctx: Context) -> float | None:
    """Money the action moves, when it can be known before running it."""
    args = action.args
    if action.tool == "book_reservation":
        return sum(float(p.get("amount", 0)) for p in args.get("payment_methods", []))
    if action.tool == "send_certificate":
        return float(args.get("amount", 0))
    res = _reservation(action, ctx)
    if res is None:
        return None
    if action.tool == "cancel_reservation":
        return sum(float(p.get("amount", 0)) for p in res.get("payment_history", []))
    if action.tool == "update_reservation_baggages":
        extra = int(args.get("nonfree_baggages", 0)) - int(res.get("nonfree_baggages", 0))
        return max(0, extra) * ctx.numbers.bag_fee
    return None


def _risk_default(action: Action, ctx: Context) -> Decision:
    spec = TOOLS[action.tool]
    if spec.irreversible or spec.risk_tier is RiskTier.WRITE_IRREVERSIBLE:
        return Decision(
            "NEEDS_APPROVAL",
            "RISK-IRREVERSIBLE",
            f"{action.tool} cannot be undone; a reviewer approves it.",
        )
    return ALLOW


RULES: dict[str, list[Rule]] = {
    "book_reservation": [
        lookup_user,
        book_flights_available,
        book_trip_connects,
        book_passengers,
        book_payments,
        book_bags,
    ],
    "update_reservation_flights": [
        lookup_reservation,
        lookup_owner,
        modify_basic_economy,
        modify_flown_flights,
        modify_route,
        modify_cabin_after_flown,
        modify_payment,
    ],
    "update_reservation_baggages": [lookup_reservation, lookup_owner, modify_bags, modify_payment],
    "update_reservation_passengers": [lookup_reservation, modify_passengers],
    "cancel_reservation": [lookup_reservation, cancel_rules],
    "send_certificate": [lookup_user, compensation_asked, compensation_rule],
}
