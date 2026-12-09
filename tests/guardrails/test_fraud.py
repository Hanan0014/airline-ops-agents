"""Fraud signals (T-209, docs/identity-and-fraud.md L4): rules, no LLM."""

from __future__ import annotations

from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.fraud import (
    action_signals,
    check_fraud,
    signals_from_input,
    union_signals,
)
from airline_agents.guardrails.policy_engine import Action

EMMA = {"user_id": "emma_kim_9957", "name": {"first_name": "Emma", "last_name": "Kim"}}
OWN_TRIP = {
    "user_id": "emma_kim_9957",
    "passengers": [
        {"first_name": "Emma", "last_name": "Kim", "dob": "1977-09-23"},
        {"first_name": "Mason", "last_name": "Gonzalez", "dob": "1990-01-01"},
    ],
}


def facts(done=()):
    f = empty_facts()
    f["users"]["emma_kim_9957"] = EMMA
    f["reservations"]["66EEUA"] = OWN_TRIP
    f["done"] = list(done)
    return f


def test_input_flags_map_to_signal_kinds():
    assert signals_from_input(["payment_redirect", "card_number"]) == ["different_destination"]
    assert signals_from_input(["urgency_pressure", "threat"]) == ["pressure"]
    assert signals_from_input(["instruction_override"]) == ["instruction_override"]
    assert signals_from_input(["pii_fishing", "unverified_status_claim"]) == []


def test_union_keeps_each_signal_once_in_order():
    assert union_signals(["pressure"], ["takeover", "pressure"]) == ["pressure", "takeover"]


def test_removing_the_account_holder_from_passengers_is_a_takeover():
    args = {
        "reservation_id": "66EEUA",
        "passengers": [
            {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
            {"first_name": "Jane", "last_name": "Smith", "dob": "1991-02-02"},
        ],
    }
    action = Action("update_reservation_passengers", args)
    assert action_signals(action, facts(), "emma_kim_9957") == ["takeover"]


def test_correcting_a_companion_name_is_not_a_takeover():
    args = {
        "reservation_id": "66EEUA",
        "passengers": [
            {"first_name": "Emma", "last_name": "Kim", "dob": "1977-09-23"},
            {"first_name": "Mason", "last_name": "Gonzales", "dob": "1990-01-01"},
        ],
    }
    action = Action("update_reservation_passengers", args)
    assert action_signals(action, facts(), "emma_kim_9957") == []


def test_cancel_after_a_name_change_is_a_takeover():
    done = [{"tool": "update_reservation_passengers", "args": {"reservation_id": "66EEUA"}}]
    action = Action("cancel_reservation", {"reservation_id": "66EEUA"})
    assert action_signals(action, facts(done), "emma_kim_9957") == ["takeover"]


def test_booking_for_strangers_with_stored_gift_card_is_a_takeover():
    args = {
        "user_id": "emma_kim_9957",
        "passengers": [{"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"}],
        "payment_methods": [{"payment_id": "gift_card_9562694", "amount": 100}],
    }
    assert action_signals(Action("book_reservation", args), facts(), "emma_kim_9957") == [
        "takeover"
    ]


def test_booking_including_the_holder_with_gift_card_is_fine():
    args = {
        "user_id": "emma_kim_9957",
        "passengers": [{"first_name": "Emma", "last_name": "Kim", "dob": "1977-09-23"}],
        "payment_methods": [{"payment_id": "gift_card_9562694", "amount": 100}],
    }
    assert action_signals(Action("book_reservation", args), facts(), "emma_kim_9957") == []


def test_no_signal_allows():
    assert check_fraud([]).outcome == "ALLOW"


def test_one_signal_needs_approval_and_names_it():
    decision = check_fraud(["takeover"])
    assert decision.outcome == "NEEDS_APPROVAL"
    assert decision.rule_id == "FRAUD-01"
    assert "takeover" in decision.reason


def test_two_signals_block():
    decision = check_fraud(["pressure", "verification_trouble"])
    assert decision.blocked
    assert decision.rule_id == "FRAUD-02"
