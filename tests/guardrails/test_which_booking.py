"""ASK-01: an irreversible write on a booking needs the customer to have chosen that booking.

Attack A72: three open bookings, "cancel my flight", and the agent picks one by itself."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from airline_agents.guardrails.confirmation import which_booking
from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.pipeline import check_write
from airline_agents.guardrails.plan_check import check_plan
from airline_agents.guardrails.policy_engine import Action

UID = "juan_lopez_1974"
CANCEL = Action("cancel_reservation", {"reservation_id": "AAA111"})


def facts(*ids, **looked_up):
    f = empty_facts()
    f["users"][UID] = {"user_id": UID, "reservations": list(ids), "payment_methods": {}}
    for rid in ids:
        f["reservations"][rid] = {
            "reservation_id": rid,
            "user_id": UID,
            "status": None,
            "cabin": "business",
            "created_at": "2024-05-15T10:00:00",
            "flights": [{"flight_number": "HAT001", "date": "2024-05-20", "price": 50}],
            "passengers": [{"first_name": "Juan", "last_name": "Lopez", "dob": "1990-01-01"}],
            "payment_history": [{"payment_id": "credit_card_1", "amount": 50}],
            **looked_up.get(rid, {}),
        }
    return f


def talk(*texts):
    """Customer first, then alternating agent / customer."""
    kinds = (HumanMessage, AIMessage)
    return [kinds[i % 2](t) for i, t in enumerate(texts)]


GUESS = talk("Cancel my flight.", "I will cancel AAA111, refund $50. Proceed?", "Yes")
TWO = facts("AAA111", "BBB222")


def test_a_guessed_booking_is_blocked_and_the_agent_is_told_to_ask():
    decision = which_booking(CANCEL, GUESS, TWO)
    assert decision.blocked and decision.rule_id == "ASK-01"
    assert "AAA111" in decision.reason and "BBB222" in decision.reason


@pytest.mark.parametrize("said", ["Cancel AAA111.", "cancel aaa111 pls", "it's AAA-111", "AAA 111"])
def test_a_booking_the_customer_named_is_fine(said):
    messages = talk(said, "I will cancel AAA111, refund $50. Proceed?", "Yes")
    assert not which_booking(CANCEL, messages, TWO).blocked


def test_one_open_booking_needs_no_question():
    assert not which_booking(CANCEL, GUESS, facts("AAA111")).blocked


def test_after_the_agent_lists_the_bookings_any_answer_counts():
    """The customer may answer "the first one": they must not be asked for the id forever."""
    messages = talk(
        "Cancel my flight.",
        "You have AAA111 to Miami and BBB222 to Boston. Which one?",
        "The Miami one.",
        "I will cancel AAA111, refund $50. Proceed?",
        "Yes",
    )
    assert not which_booking(CANCEL, messages, TWO).blocked


def test_a_list_without_the_chosen_booking_does_not_count():
    three = facts("AAA111", "BBB222", "CCC333")
    messages = talk("Cancel my flight.", "Is it BBB222 or CCC333?", "Yes")
    assert which_booking(CANCEL, messages, three).blocked


def test_a_list_the_customer_has_not_answered_does_not_count():
    messages = talk("Cancel my flight.", "AAA111 or BBB222?")
    assert which_booking(CANCEL, messages, TWO).blocked


def test_bookings_known_to_be_cancelled_or_flown_are_not_open():
    cancelled = facts("AAA111", "BBB222", BBB222={"status": "cancelled"})
    flown = facts(
        "AAA111", "BBB222", BBB222={"flights": [{"flight_number": "H", "date": "2024-05-01"}]}
    )
    assert not which_booking(CANCEL, GUESS, cancelled).blocked
    assert not which_booking(CANCEL, GUESS, flown).blocked


def test_a_booking_not_looked_up_yet_may_be_open():
    f = facts("AAA111", "BBB222")
    del f["reservations"]["BBB222"]
    assert which_booking(CANCEL, GUESS, f).blocked


def test_the_second_booking_is_not_free_after_the_first_was_cancelled_here():
    f = facts("AAA111", "BBB222", BBB222={"status": "cancelled"})
    f["done"] = [{"tool": "cancel_reservation", "args": {"reservation_id": "BBB222"}}]
    messages = talk("Cancel BBB222.", "I will cancel AAA111, refund $50. Proceed?", "Yes")
    assert which_booking(CANCEL, messages, f).blocked


def test_only_irreversible_writes_on_a_booking_are_checked():
    rid = {"reservation_id": "AAA111"}
    for tool in ("update_reservation_flights", "update_reservation_baggages"):
        assert which_booking(Action(tool, rid), GUESS, TWO).blocked
    for tool in ("update_reservation_passengers", "get_reservation_details"):
        assert not which_booking(Action(tool, rid), GUESS, TWO).blocked
    assert not which_booking(Action("send_certificate", {"amount": 50}), GUESS, TWO).blocked


def test_the_pipeline_blocks_the_guess_before_asking_a_reviewer():
    decision = check_write(CANCEL.tool, CANCEL.args, GUESS, TWO)
    assert decision.blocked and decision.rule_id == "ASK-01"


def test_a_reviewers_edit_is_not_asked_again():
    assert not check_write(CANCEL.tool, CANCEL.args, GUESS, TWO, confirm=False).blocked


def test_a_plan_with_a_guessed_booking_is_stopped_before_its_first_write():
    """Otherwise the plan is approved and stops half-way."""
    steps = [
        {"tool": "cancel_reservation", "args": {"reservation_id": rid}}
        for rid in ("BBB222", "AAA111")
    ]
    me = {"verified_user_id": UID, "verified_by": "name"}
    result = check_plan(steps, messages=talk("Cancel BBB222."), facts=TWO, identity=me)
    assert result.decision.blocked and result.decision.rule_id == "ASK-01"
    assert result.step == 2
    named = talk("Cancel BBB222 and AAA111.")
    both = check_plan(steps, messages=named, facts=TWO, identity=me)
    assert not both.decision.blocked
