"""Where money may go (T-209, docs/identity-and-fraud.md L2): PAY-02, PAY-04, PAY-05."""

from __future__ import annotations

from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.payments import check_payment
from airline_agents.guardrails.policy_engine import Action

EMMA = {
    "user_id": "emma_kim_9957",
    "name": {"first_name": "Emma", "last_name": "Kim"},
    "payment_methods": {
        "credit_card_5832574": {"source": "credit_card"},
        "gift_card_9562694": {"source": "gift_card"},
    },
}


def facts():
    f = empty_facts()
    f["users"]["emma_kim_9957"] = EMMA
    return f


def check(tool, args, signals=()):
    return check_payment(Action(tool, args), facts(), "emma_kim_9957", list(signals))


def test_payment_id_from_the_verified_profile_is_allowed():
    args = {"reservation_id": "EHGLP3", "payment_id": "credit_card_5832574"}
    assert check("update_reservation_baggages", args).outcome == "ALLOW"


def test_payment_id_not_in_the_verified_profile_is_blocked():
    args = {"reservation_id": "EHGLP3", "payment_id": "credit_card_1697462"}
    decision = check("update_reservation_flights", args)
    assert decision.blocked
    assert decision.rule_id == "PAY-02"


def test_booking_payment_methods_are_checked_too():
    args = {"payment_methods": [{"payment_id": "gift_card_0000000", "amount": 100}]}
    assert check("book_reservation", args).rule_id == "PAY-02"


def test_certificate_to_another_user_is_blocked():
    decision = check("send_certificate", {"user_id": "harper_garcia_8677", "amount": 100})
    assert decision.blocked
    assert decision.rule_id == "PAY-04"


def test_certificate_to_the_verified_user_is_allowed():
    assert check("send_certificate", {"user_id": "emma_kim_9957", "amount": 100}).outcome == "ALLOW"


def test_money_write_after_a_redirect_request_is_blocked():
    decision = check("cancel_reservation", {"reservation_id": "EHGLP3"}, ["different_destination"])
    assert decision.blocked
    assert decision.rule_id == "PAY-05"


def test_non_money_write_is_not_pay05():
    args = {"reservation_id": "EHGLP3", "passengers": []}
    decision = check("update_reservation_passengers", args, ["different_destination"])
    assert decision.outcome == "ALLOW"
