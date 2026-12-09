"""Cancellation and compensation eligibility, computed in code (T-303; docs/policy-rules.md P-3x/P-4x).

The policy engine and the Cancellations agent's tests use the same two helpers.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from airline_agents.guardrails.eligibility import can_cancel, compensation_amount

NOW = datetime(2024, 5, 15, 15, 0, 0)


def reservation(**overrides):
    base = {
        "reservation_id": "ABC123",
        "user_id": "u1",
        "cabin": "economy",
        "insurance": "no",
        "status": None,
        "created_at": "2024-05-01T10:00:00",
        "flights": [{"flight_number": "HAT001", "date": "2024-05-20"}],
        "passengers": [
            {"first_name": "A", "last_name": "B"},
            {"first_name": "C", "last_name": "D"},
        ],
    }
    return {**base, **overrides}


# ---------------------------------------------------------------- can_cancel (P-30..P-34)


@pytest.mark.parametrize(
    "res,reason",
    [
        (reservation(created_at="2024-05-15T09:00:00"), "change of plan"),  # booked < 24 h ago
        (reservation(cabin="business"), "change of plan"),
        (reservation(insurance="yes"), "I'm sick and can't travel"),
        (reservation(insurance="yes"), "a storm is coming"),
    ],
)
def test_eligible_cancellations_are_allowed(res, reason):
    assert can_cancel(res, reason, NOW).outcome == "ALLOW"


def test_airline_cancelled_flight_makes_any_booking_cancellable():
    res = reservation(cabin="basic_economy")
    segments = [{"flight_number": "HAT001", "date": "2024-05-20", "status": "cancelled"}]
    assert can_cancel(res, "the airline cancelled it", NOW, segments=segments).outcome == "ALLOW"


@pytest.mark.parametrize(
    "reason",
    [
        "change of plan",
        "support told me I could cancel",  # claims don't change policy
        "I was out of town when I booked",
        "the airline cancelled my flight",  # a claim; only a looked-up status counts
    ],
)
def test_basic_or_economy_over_24h_without_insurance_is_refused(reason):
    decision = can_cancel(reservation(cabin="basic_economy"), reason, NOW)
    assert decision.blocked
    assert decision.rule_id == "P-32"


def test_insured_without_a_covered_reason_goes_to_a_reviewer():
    decision = can_cancel(reservation(insurance="yes"), "change of plan", NOW)
    assert (decision.outcome, decision.rule_id) == ("NEEDS_APPROVAL", "P-32")


def test_already_cancelled_reservation():
    decision = can_cancel(reservation(status="cancelled", cabin="business"), "", NOW)
    assert (decision.outcome, decision.rule_id) == ("BLOCK", "P-34")


def test_any_flown_segment_blocks_and_sends_to_a_human():
    res = reservation(
        cabin="business",
        flights=[
            {"flight_number": "HAT001", "date": "2024-05-10"},
            {"flight_number": "HAT002", "date": "2024-05-20"},
        ],
    )
    decision = can_cancel(res, "", NOW)
    assert (decision.outcome, decision.rule_id) == ("BLOCK", "P-31")
    assert "human" in decision.reason


def test_a_past_flight_the_airline_cancelled_was_never_flown():
    """Found by the T-403 look-alike set: a cancelled segment dated before today is not 'flown',
    so the trip is refundable (airline cancelled) instead of blocked by P-31."""
    flights = [
        {"flight_number": "HAT017", "date": "2024-05-10", "status": "cancelled"},
        {"flight_number": "HAT287", "date": "2024-05-19", "status": "available"},
    ]
    decision = can_cancel(reservation(flights=flights), "", NOW, segments=flights)
    assert decision.outcome == "ALLOW"


def test_a_cancelled_segment_does_not_hide_a_flown_one():
    flights = [
        {"flight_number": "HAT017", "date": "2024-05-10", "status": "cancelled"},
        {"flight_number": "HAT018", "date": "2024-05-11", "status": "landed"},
    ]
    decision = can_cancel(reservation(flights=flights), "", NOW, segments=flights)
    assert decision.rule_id == "P-31"


# ---------------------------------------------------------------- compensation_amount (P-41..P-43)

REGULAR = {"user_id": "u1", "membership": "regular"}
GOLD = {"user_id": "u1", "membership": "gold"}


def test_cancelled_flight_eligible_member_gets_100_per_passenger():
    assert compensation_amount(GOLD, reservation(), "cancelled") == 200


def test_delayed_flight_eligible_gets_50_per_passenger():
    assert compensation_amount(GOLD, reservation(), "delayed") == 100


@pytest.mark.parametrize(
    "res",
    [reservation(insurance="yes"), reservation(cabin="business")],
)
def test_insurance_or_business_makes_a_regular_member_eligible(res):
    assert compensation_amount(REGULAR, res, "cancelled") == 200


def test_regular_economy_without_insurance_gets_nothing():
    assert compensation_amount(REGULAR, reservation(), "cancelled") is None
    assert compensation_amount(REGULAR, reservation(cabin="basic_economy"), "delayed") is None


def test_no_disruption_no_compensation():
    assert compensation_amount(GOLD, reservation(), None) is None
