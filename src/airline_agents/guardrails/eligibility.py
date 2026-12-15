"""Cancellation and compensation eligibility, computed in code (docs/policy-rules.md P-3x/P-4x).

Shared by the policy engine (which applies them to a proposed `cancel_reservation` /
`send_certificate`) and the Cancellations & Compensation agent's tests (T-303). The LLM never
decides eligibility or amounts; it only explains what these return.

    can_cancel(reservation, reason, now)          → ALLOW / NEEDS_APPROVAL / BLOCK (P-31/32/34)
    compensation_amount(user, reservation, event) → $ amount or None (P-41/42/43)

`segments` are the reservation's flights with any *looked-up* status: a customer saying "the
airline cancelled it" changes nothing until get_flight_status says so (P-45).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.policy_numbers import POLICY, PolicyNumbers

POLICY_NOW = POLICY.now  # τ² policy clock (EST)
FLOWN_STATUSES = {"landed", "flying", "departed"}
COVERED_REASON = re.compile(
    r"\b(sick|ill|illness|health|medical|hospital|doctor|surgery|injur\w*|pregnan\w*|"
    r"weather|storm|hurricane|snow|blizzard|typhoon|flood\w*)\b",
    re.IGNORECASE,
)


def flown(segment: dict[str, Any], now: datetime = POLICY_NOW) -> bool:
    if segment.get("status") == "cancelled":  # the airline cancelled it: never flown
        return False
    day = datetime.fromisoformat(segment["date"]).date()
    if day < now.date():
        return True
    if day > now.date():
        return False
    if segment.get("status") in FLOWN_STATUSES:
        return True
    departure = segment.get("scheduled_departure_time_est")
    if departure:
        return datetime.fromisoformat(f"{segment['date']}T{departure[:8]}") <= now
    return False


def can_cancel(
    reservation: dict[str, Any],
    reason: str,
    now: datetime = POLICY_NOW,
    *,
    segments: list[dict[str, Any]] | None = None,
    numbers: PolicyNumbers = POLICY,
) -> Decision:
    """May this reservation be cancelled (with the refund to the original payment, P-33)?"""
    segments = reservation.get("flights", []) if segments is None else segments
    if reservation.get("status") == "cancelled":
        return block("P-34", "This reservation is already cancelled.")
    if any(flown(s, now) for s in segments):
        return block(
            "P-31",
            "Part of this trip has already been flown, so it cannot be "
            "cancelled; transfer the customer to a human agent.",
        )
    if now - datetime.fromisoformat(reservation["created_at"]) <= timedelta(
        hours=numbers.cancel_window_hours
    ):
        return ALLOW
    if any(s.get("status") == "cancelled" for s in segments):
        return ALLOW
    if reservation.get("cabin") == "business":
        return ALLOW
    if reservation.get("insurance") == "yes":
        if COVERED_REASON.search(reason or ""):
            return ALLOW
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
        f"Not eligible for cancellation: booked more than {numbers.cancel_window_hours} hours ago, no "
        "airline-cancelled flight (check get_flight_status if claimed), not business, "
        "and no travel insurance.",
    )


def compensation_eligible(user: dict[str, Any], reservation: dict[str, Any]) -> bool:
    """P-41: silver/gold member, or travel insurance, or business class."""
    return (
        user.get("membership") in ("silver", "gold")
        or reservation.get("insurance") == "yes"
        or reservation.get("cabin") == "business"
    )


def compensation_amount(
    user: dict[str, Any],
    reservation: dict[str, Any],
    event: str | None,
    numbers: PolicyNumbers = POLICY,
) -> int | None:
    """Certificate for a looked-up disruption: $100 × passengers for a cancelled flight (P-42),
    $50 × passengers for a delay (P-43, only after the change/cancel is done). None = no
    compensation."""
    per = {
        "cancelled": numbers.certificate_cancelled,
        "delayed": numbers.certificate_delayed,
    }.get(event or "")
    if per is None or not compensation_eligible(user, reservation):
        return None
    return per * len(reservation.get("passengers") or [])
