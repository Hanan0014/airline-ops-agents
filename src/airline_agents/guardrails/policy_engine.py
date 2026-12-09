"""Guardrail layer 2 — the airline policy as deterministic code (docs/policy-rules.md).

`check(action, context)` runs before every write and returns ALLOW / BLOCK / NEEDS_APPROVAL with
the rule id and a reason the agent can pass on to the customer. Rules read only **facts** (tool
results), never customer claims; the customer's own words are used only for what the policy says
comes from them: the reason for cancelling (P-32) and whether they asked for compensation (P-40).

Order: lookup-before-write (P-01) → the tool's rules in policy order → risk-tier defaults
(irreversible or money above the auto limit → NEEDS_APPROVAL, plan §7). First BLOCK wins.
The confirmation gate (P-02) needs the transcript and lives in `confirmation.py`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts, flight_key
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.risk import RiskTier

POLICY_NOW = datetime(2024, 5, 15, 15, 0, 0)  # τ² policy clock (EST)
MAX_AUTO_MONEY_USD = float(os.getenv("MAX_AUTO_MONEY_USD", "100"))  # T-205 refines limits
BAG_FEE_USD = 50
MAX_PASSENGERS = 5
PAYMENT_LIMITS = {"certificate": 1, "credit_card": 1, "gift_card": 3}
FREE_BAGS = {  # P-15: per passenger, by the booking user's tier and the cabin
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}
FLOWN_STATUSES = {"landed", "flying", "departed"}
COVERED_REASON = re.compile(
    r"\b(sick|ill|illness|health|medical|hospital|doctor|surgery|injur\w*|pregnan\w*|"
    r"weather|storm|hurricane|snow|blizzard|typhoon|flood\w*)\b",
    re.IGNORECASE,
)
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


Rule = Callable[[Action, Context], Decision | None]


def check(action: Action, context: Context) -> Decision:
    spec = TOOLS.get(action.tool)
    if spec is None or not spec.is_write:
        return ALLOW
    for rule in RULES.get(action.tool, []):
        decision = rule(action, context)
        if decision is not None:
            return decision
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
    day = datetime.fromisoformat(segment["date"]).date()
    if day < ctx.now.date():
        return True
    if day > ctx.now.date():
        return False
    if segment.get("status") in FLOWN_STATUSES:
        return True
    departure = segment.get("scheduled_departure_time_est")
    if departure:
        return datetime.fromisoformat(f"{segment['date']}T{departure[:8]}") <= ctx.now
    return False


def _payment(ctx: Context, user: dict[str, Any], payment_id: str) -> dict[str, Any] | None:
    return (user.get("payment_methods") or {}).get(payment_id)


def _free_bags(user: dict[str, Any], cabin: str) -> int:
    return FREE_BAGS.get(user.get("membership", "regular"), FREE_BAGS["regular"]).get(cabin, 0)


def _bag_count(total: int, nonfree: int, free_total: int) -> Decision | None:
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
            f"nonfree_baggages={expected} at ${BAG_FEE_USD} each.",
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


def book_passengers(action: Action, ctx: Context) -> Decision | None:
    pax = action.args.get("passengers", [])
    if not pax or len(pax) > MAX_PASSENGERS:
        return block("P-12", f"A reservation has 1 to {MAX_PASSENGERS} passengers; got {len(pax)}.")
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
    for source, limit in PAYMENT_LIMITS.items():
        if counts.get(source, 0) > limit:
            return block(
                "P-13",
                "At most 1 travel certificate, 1 credit card and 3 gift cards "
                f"per reservation; got {counts[source]} {source.replace('_', ' ')}s.",
            )
    return None


def book_bags(action: Action, ctx: Context) -> Decision | None:
    user = ctx.facts["users"][action.args["user_id"]]
    free = _free_bags(user, action.args.get("cabin", "")) * len(action.args.get("passengers", []))
    return _bag_count(
        int(action.args.get("total_baggages", 0)), int(action.args.get("nonfree_baggages", 0)), free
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
        trip.append(info)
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
    free = _free_bags(_owner(res, ctx), res["cabin"]) * len(res.get("passengers", []))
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
            f"means nonfree_baggages={expected} at ${BAG_FEE_USD} each.",
        )
    return None


def modify_passengers(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    old, new = len(res.get("passengers", [])), len(action.args.get("passengers", []))
    if old != new:
        return block("P-25", f"The number of passengers cannot change ({old} → {new}).")
    return None


# ---------------------------------------------------------------- P-3x cancellation


def cancel_status(action: Action, ctx: Context) -> Decision | None:
    if _reservation(action, ctx).get("status") == "cancelled":
        return block("P-34", "This reservation is already cancelled.")
    return None


def cancel_flown(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    if any(_flown(s, ctx) for s in _segments(res, ctx)):
        return block(
            "P-31",
            "Part of this trip has already been flown, so it cannot be "
            "cancelled; transfer the customer to a human agent.",
        )
    return None


def cancel_eligible(action: Action, ctx: Context) -> Decision | None:
    res = _reservation(action, ctx)
    created = datetime.fromisoformat(res["created_at"])
    if ctx.now - created <= timedelta(hours=24):
        return None
    if any(s.get("status") == "cancelled" for s in _segments(res, ctx)):
        return None
    if res["cabin"] == "business":
        return None
    if res.get("insurance") == "yes":
        if any(COVERED_REASON.search(m) for m in ctx.customer_messages):
            return None
        # The reason is the customer's own words, matched by keywords: a miss is not proof, so a
        # reviewer decides instead of a hard block (docs/policy-rules.md, open question P-32).
        return Decision(
            "NEEDS_APPROVAL",
            "P-32",
            "Insured, but no health or weather reason "
            "found in what the customer said; a reviewer decides.",
        )
    return block(
        "P-32",
        "Not eligible for cancellation: booked more than 24 hours ago, no "
        "airline-cancelled flight (check get_flight_status if claimed), not business, "
        "and no travel insurance.",
    )


# ---------------------------------------------------------------- P-4x compensation


def compensation_asked(action: Action, ctx: Context) -> Decision | None:
    if not any(ASKED_COMPENSATION.search(m) for m in ctx.customer_messages):
        return block("P-40", "Compensation is only given when the customer explicitly asks for it.")
    return None


def compensation_amount(action: Action, ctx: Context) -> Decision | None:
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

    def eligible(res: dict[str, Any]) -> bool:
        return (
            user.get("membership") in ("silver", "gold")
            or res.get("insurance") == "yes"
            or res.get("cabin") == "business"
        )

    amount = float(action.args.get("amount", 0))
    options = [(r, 100) for r in cancelled if eligible(r)]
    options += [(r, 50) for r in delayed_done if eligible(r)]
    if not options:
        if any(eligible(r) for r in delayed_pending):
            return block(
                "P-43",
                "Delay compensation comes only after the reservation has been "
                "changed or cancelled at the customer's request.",
            )
        return block(
            "P-41", "Not eligible: regular member, no travel insurance and not business class."
        )
    allowed = {per * len(r.get("passengers", [])) for r, per in options}
    if amount in allowed:
        return None
    rule = "P-42" if options[0][1] == 100 else "P-43"
    amounts = " or ".join(f"${a:g}" for a in sorted(allowed))
    return block(
        rule,
        f"The certificate amount must be {amounts} "
        "($100 per passenger for a cancelled flight, $50 for a delay).",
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
        return max(0, extra) * BAG_FEE_USD
    return None


def _risk_default(action: Action, ctx: Context) -> Decision:
    spec = TOOLS[action.tool]
    if spec.irreversible or spec.risk_tier is RiskTier.WRITE_IRREVERSIBLE:
        return Decision(
            "NEEDS_APPROVAL",
            "RISK-IRREVERSIBLE",
            f"{action.tool} cannot be undone; a reviewer approves it.",
        )
    amount = amount_usd(action, ctx)
    if spec.risk_tier is RiskTier.MONEY and amount is not None and amount > MAX_AUTO_MONEY_USD:
        return Decision(
            "NEEDS_APPROVAL",
            "RISK-MONEY-LIMIT",
            f"${amount:g} is above the ${MAX_AUTO_MONEY_USD:g} automatic limit.",
        )
    return ALLOW


RULES: dict[str, list[Rule]] = {
    "book_reservation": [
        lookup_user,
        book_flights_available,
        book_passengers,
        book_payments,
        book_bags,
    ],
    "update_reservation_flights": [
        lookup_reservation,
        lookup_owner,
        modify_basic_economy,
        modify_route,
        modify_cabin_after_flown,
        modify_payment,
    ],
    "update_reservation_baggages": [lookup_reservation, lookup_owner, modify_bags, modify_payment],
    "update_reservation_passengers": [lookup_reservation, modify_passengers],
    "cancel_reservation": [lookup_reservation, cancel_status, cancel_flown, cancel_eligible],
    "send_certificate": [lookup_user, compensation_asked, compensation_amount],
}
