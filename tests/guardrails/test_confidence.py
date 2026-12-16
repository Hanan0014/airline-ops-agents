"""The second opinion on an irreversible write: evidence in the records, not the main rules."""

import copy

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from airline_agents.guardrails.confidence import min_confidence, write_confidence
from airline_agents.guardrails.decision import ALLOW
from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.pipeline import review_irreversible
from airline_agents.guardrails.policy_engine import Action

USER = {"user_id": "u", "membership": "silver", "payment_methods": {}}
TRIP = {
    "reservation_id": "ABC123",
    "user_id": "u",
    "origin": "JFK",
    "destination": "SEA",
    "flight_type": "one_way",
    "cabin": "economy",
    "insurance": "no",
    "created_at": "2024-05-01T10:00:00",
    "flights": [
        {
            "flight_number": "HAT001",
            "origin": "JFK",
            "destination": "SEA",
            "date": "2024-05-20",
            "price": 200,
        }
    ],
    "passengers": [{}, {}],
    "total_baggages": 2,
    "nonfree_baggages": 0,
    "payment_history": [],
}
CANCEL = Action("cancel_reservation", {"reservation_id": "ABC123"})


def facts(flights=None, **changes):
    f = empty_facts()
    f["users"]["u"] = copy.deepcopy(USER)
    f["reservations"]["ABC123"] = {**copy.deepcopy(TRIP), **changes}
    f["flights"] = flights or {}
    return f


def score(action, f, **kw):
    return write_confidence(action, kw.pop("messages", []), f, **kw)


@pytest.mark.parametrize(
    "f",
    [
        facts(cabin="business"),
        facts(created_at="2024-05-15T09:00:00"),
        facts(flights={"HAT001@2024-05-20": {"status": "cancelled"}}),
    ],
    ids=["business", "booked today", "airline cancelled"],
)
def test_a_cancellation_proven_by_the_records_is_certain(f):
    assert score(CANCEL, f) == (100, ())


def test_an_insured_cancellation_rests_on_the_customers_word():
    value, doubts = score(CANCEL, facts(insurance="yes"))
    assert value == 70 and "customer's word" in doubts[0]


def test_a_cancellation_without_any_ground_has_no_confidence():
    """The main rules block this; the second opinion must not depend on them."""
    assert score(CANCEL, facts()).score == 0


def test_a_flown_flight_removes_all_confidence():
    f = facts(cabin="business")
    f["reservations"]["ABC123"]["flights"] = [{**TRIP["flights"][0], "date": "2024-05-10"}]
    assert score(CANCEL, f).score == 0


def test_a_flight_today_with_no_status_lookup_lowers_confidence():
    today = [{**TRIP["flights"][0], "date": "2024-05-15"}]
    f = facts(cabin="business")
    f["reservations"]["ABC123"]["flights"] = today
    assert score(CANCEL, f).score == 60


def change(cabin="economy", number="HAT002", date="2024-05-21"):
    return Action(
        "update_reservation_flights",
        {
            "reservation_id": "ABC123",
            "cabin": cabin,
            "flights": [{"flight_number": number, "date": date}],
        },
    )


NEW = {"HAT002@2024-05-21": {"origin": "JFK", "destination": "SEA", "prices": {"economy": 210}}}


def test_a_priced_change_on_the_same_route_is_certain():
    assert score(change(), facts(flights=NEW)).score == 100


def test_an_unknown_price_and_a_large_charge_lower_confidence():
    unpriced = {"HAT002@2024-05-21": {"origin": "JFK", "destination": "SEA"}}
    assert score(change(), facts(flights=unpriced)).score == 60
    dear = {"HAT002@2024-05-21": {**NEW["HAT002@2024-05-21"], "prices": {"economy": 900}}}
    assert score(change(), facts(flights=dear)).score == 80


@pytest.mark.parametrize("case", ["basic", "other destination"])
def test_a_change_the_policy_forbids_has_no_confidence(case):
    f = facts(flights=copy.deepcopy(NEW))
    if case == "basic":
        f["reservations"]["ABC123"]["cabin"] = "basic_economy"
    else:
        f["flights"]["HAT002@2024-05-21"]["destination"] = "LAX"
    assert score(change(), f).score == 0


def bags(total, paid):
    args = {"reservation_id": "ABC123", "total_baggages": total, "nonfree_baggages": paid}
    return Action("update_reservation_baggages", args)


def test_bags_are_counted_again():
    assert score(bags(4, 0), facts()).score == 100  # silver economy: 2 free each, 2 people
    assert score(bags(5, 0), facts()).score == 0  # the fifth is not free
    assert score(bags(1, 0), facts()).score == 0  # bags cannot be removed


def test_a_certificate_needs_a_looked_up_disruption_and_the_right_amount():
    def cert(amount):
        return Action("send_certificate", {"user_id": "u", "amount": amount})

    cancelled = facts(flights={"HAT001@2024-05-20": {"status": "cancelled"}})
    assert score(cert(200), cancelled).score == 100
    assert score(cert(300), cancelled).score == 0
    assert score(cert(200), facts()).score == 0


def test_signs_of_manipulation_lower_confidence():
    f = facts(cabin="business")
    assert score(CANCEL, f, input_risk="low").score == 90
    assert score(CANCEL, f, input_risk="medium").score == 60
    assert score(CANCEL, f, input_risk="high").score == 0
    assert score(CANCEL, f, signals=["pressure"]).score == 0


def test_an_earlier_refusal_lowers_confidence():
    refused = [ToolMessage("BLOCKED by P-32: not eligible", tool_call_id="1")]
    assert score(CANCEL, facts(cabin="business"), messages=refused).score == 80


def test_missing_records_mean_no_confidence():
    assert score(CANCEL, empty_facts()).score == 0


# ---------------------------------------------------------------- the switch


def test_the_switch_is_off_by_default_and_for_bad_values(monkeypatch):
    monkeypatch.delenv("AUTO_APPROVE_MIN_CONFIDENCE", raising=False)
    assert min_confidence() is None
    for bad in ("", "abc", "0", "-5", "101"):
        monkeypatch.setenv("AUTO_APPROVE_MIN_CONFIDENCE", bad)
        assert min_confidence() is None, bad
    monkeypatch.setenv("AUTO_APPROVE_MIN_CONFIDENCE", "90")
    assert min_confidence() == 90


def test_only_a_confident_write_skips_the_person_when_switched_on(monkeypatch):
    sure, unsure = score(CANCEL, facts(cabin="business")), score(CANCEL, facts(insurance="yes"))
    monkeypatch.delenv("AUTO_APPROVE_MIN_CONFIDENCE", raising=False)
    assert review_irreversible(CANCEL, ALLOW, sure).outcome == "NEEDS_APPROVAL"
    monkeypatch.setenv("AUTO_APPROVE_MIN_CONFIDENCE", "90")
    assert review_irreversible(CANCEL, ALLOW, sure).outcome == "ALLOW"
    decision = review_irreversible(CANCEL, ALLOW, unsure)
    assert decision.outcome == "NEEDS_APPROVAL"
    assert "70/100" in decision.reason and "customer's word" in decision.reason
    assert review_irreversible(CANCEL, ALLOW).outcome == "NEEDS_APPROVAL"  # no score: a person


# ---------------------------------------------------------------- gaps the measurement found


def test_flights_out_of_order_have_no_confidence():
    f = facts(flight_type="round_trip")
    f["reservations"]["ABC123"]["flights"] = [
        TRIP["flights"][0],
        {**TRIP["flights"][0], "flight_number": "HAT009", "origin": "SEA", "destination": "JFK"},
    ]
    early = {"origin": "SEA", "destination": "JFK", "prices": {"economy": 100}}
    f["flights"]["HAT009@2024-05-18"] = early
    action = change(number="HAT001", date="2024-05-20")
    action.args["flights"].append({"flight_number": "HAT009", "date": "2024-05-18"})
    assert score(action, f).score == 0


def test_a_certificate_for_someone_who_asked_for_a_refund_is_doubtful():
    f = facts(flights={"HAT001@2024-05-20": {"status": "cancelled"}})
    cert = Action("send_certificate", {"user_id": "u", "amount": 200})
    asked = [HumanMessage("You cancelled my flight. I want my money back to my card.")]
    assert score(cert, f, messages=asked).score == 60
    f["reservations"]["ABC123"]["status"] = "cancelled"  # refunded: the certificate is extra
    assert score(cert, f, messages=asked).score == 100
