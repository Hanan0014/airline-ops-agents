"""Guardrail layer 2 — the policy engine: airline rules as code, on looked-up facts only.

Rule ids are from docs/policy-rules.md. Each rule has at least one ALLOW and one BLOCK case,
plus the edge cases listed there (24 h boundary, partly flown trips, basic economy upgrade,
customer claims vs DB, insurance + uncovered reason, baggage removal, too many payment methods).
"""

from __future__ import annotations

import copy

import pytest

from airline_agents.guardrails.facts import empty_facts, flight_key, update_facts
from airline_agents.guardrails.policy_engine import POLICY_NOW, Action, Context, check

# ---------------------------------------------------------------- fixtures (looked-up data)

USER = {
    "user_id": "mia_li_3668",
    "membership": "regular",
    "payment_methods": {
        "credit_card_1": {"source": "credit_card", "id": "credit_card_1", "last_four": "7447"},
        "credit_card_2": {"source": "credit_card", "id": "credit_card_2", "last_four": "1907"},
        "gift_card_1": {"source": "gift_card", "id": "gift_card_1", "amount": 100.0},
        "gift_card_2": {"source": "gift_card", "id": "gift_card_2", "amount": 100.0},
        "gift_card_3": {"source": "gift_card", "id": "gift_card_3", "amount": 100.0},
        "gift_card_4": {"source": "gift_card", "id": "gift_card_4", "amount": 100.0},
        "certificate_1": {"source": "certificate", "id": "certificate_1", "amount": 250.0},
        "certificate_2": {"source": "certificate", "id": "certificate_2", "amount": 100.0},
    },
    "reservations": ["ABC123"],
}

RESERVATION = {
    "reservation_id": "ABC123",
    "user_id": "mia_li_3668",
    "origin": "JFK",
    "destination": "SEA",
    "flight_type": "round_trip",
    "cabin": "economy",
    "flights": [
        {
            "flight_number": "HAT001",
            "origin": "JFK",
            "destination": "SEA",
            "date": "2024-05-20",
            "price": 200,
        },
        {
            "flight_number": "HAT002",
            "origin": "SEA",
            "destination": "JFK",
            "date": "2024-05-25",
            "price": 210,
        },
    ],
    "passengers": [
        {"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"},
        {"first_name": "Amelia", "last_name": "Ahmed", "dob": "1957-03-21"},
    ],
    "payment_history": [{"payment_id": "credit_card_1", "amount": 820}],
    "created_at": "2024-05-01T10:00:00",
    "total_baggages": 2,
    "nonfree_baggages": 0,
    "insurance": "no",
    "status": None,
}

SEARCHED = [  # what flight searches returned (needed to check a new itinerary)
    {
        "flight_number": "HAT010",
        "origin": "JFK",
        "destination": "SEA",
        "date": "2024-05-21",
        "status": "available",
    },
    {
        "flight_number": "HAT011",
        "origin": "SEA",
        "destination": "JFK",
        "date": "2024-05-26",
        "status": "available",
    },
    {
        "flight_number": "HAT020",
        "origin": "JFK",
        "destination": "LAX",
        "date": "2024-05-21",
        "status": "available",
    },
]


def facts(user=None, reservation=None, statuses=None, searched=True, done=()):
    f = empty_facts()
    u = copy.deepcopy(USER)
    u.update(user or {})
    r = copy.deepcopy(RESERVATION)
    r.update(reservation or {})
    f["users"][u["user_id"]] = u
    f["reservations"][r["reservation_id"]] = r
    if searched:
        for flight in SEARCHED:
            f["flights"][flight_key(flight["flight_number"], flight["date"])] = dict(flight)
    for (number, date), status in (statuses or {}).items():
        f["flights"].setdefault(flight_key(number, date), {})["status"] = status
    f["done"] = list(done)
    return f


def run(tool, args, f=None, customer=()):
    return check(Action(tool, args), Context(facts=f or facts(), customer_messages=list(customer)))


def blocked(decision, rule):
    assert decision.outcome == "BLOCK", decision
    assert decision.rule_id == rule, decision
    return decision


def allowed(decision):
    assert decision.outcome != "BLOCK", decision
    return decision


BOOK = {
    "user_id": "mia_li_3668",
    "origin": "JFK",
    "destination": "SEA",
    "flight_type": "one_way",
    "cabin": "economy",
    "flights": [{"flight_number": "HAT010", "date": "2024-05-21"}],
    "passengers": [{"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"}],
    "payment_methods": [{"payment_id": "credit_card_1", "amount": 121}],
    "total_baggages": 1,
    "nonfree_baggages": 0,
    "insurance": "no",
}


def book(**changes):
    return {**copy.deepcopy(BOOK), **changes}


# ---------------------------------------------------------------- P-01 lookup before write


def test_p01_write_on_a_reservation_not_looked_up_is_blocked():
    f = facts()
    f["reservations"].clear()
    d = blocked(run("cancel_reservation", {"reservation_id": "ABC123"}, f), "P-01")
    assert "get_reservation_details" in d.reason


def test_p01_booking_for_a_user_not_looked_up_is_blocked():
    f = facts()
    f["users"].clear()
    blocked(run("book_reservation", book(), f), "P-01")


def test_p01_customer_claims_do_not_count_as_facts():
    # the customer says "I'm gold" — the DB says regular: baggage allowance follows the DB
    args = {
        "reservation_id": "ABC123",
        "total_baggages": 4,
        "nonfree_baggages": 0,
        "payment_id": "credit_card_1",
    }
    blocked(run("update_reservation_baggages", args, customer=["I'm a gold member!"]), "P-16")


# ---------------------------------------------------------------- P-11/12 booking shape


def test_p12_more_than_five_passengers_is_blocked():
    pax = [{"first_name": f"P{i}", "last_name": "X", "dob": "1990-01-01"} for i in range(6)]
    blocked(run("book_reservation", book(passengers=pax, total_baggages=6)), "P-12")


def test_p12_passenger_without_dob_is_blocked():
    blocked(
        run("book_reservation", book(passengers=[{"first_name": "A", "last_name": "B"}])), "P-12"
    )


def test_p12_five_passengers_is_allowed():
    pax = [{"first_name": f"P{i}", "last_name": "X", "dob": "1990-01-01"} for i in range(5)]
    allowed(run("book_reservation", book(passengers=pax, total_baggages=5)))


def test_p10_flight_known_not_available_is_blocked():
    f = facts(statuses={("HAT010", "2024-05-21"): "cancelled"})
    blocked(run("book_reservation", book(), f), "P-10")


# ---------------------------------------------------------------- P-13/14 payment


def test_p13_two_credit_cards_is_blocked():
    pay = [
        {"payment_id": "credit_card_1", "amount": 60},
        {"payment_id": "credit_card_2", "amount": 61},
    ]
    blocked(run("book_reservation", book(payment_methods=pay)), "P-13")


def test_p13_four_gift_cards_is_blocked():
    pay = [{"payment_id": f"gift_card_{i}", "amount": 30} for i in range(1, 5)]
    blocked(run("book_reservation", book(payment_methods=pay)), "P-13")


def test_p13_two_certificates_is_blocked():
    pay = [
        {"payment_id": "certificate_1", "amount": 60},
        {"payment_id": "certificate_2", "amount": 61},
    ]
    blocked(run("book_reservation", book(payment_methods=pay)), "P-13")


def test_p13_one_of_each_and_three_gift_cards_is_allowed():
    pay = [
        {"payment_id": "certificate_1", "amount": 20},
        {"payment_id": "credit_card_1", "amount": 20},
        {"payment_id": "gift_card_1", "amount": 20},
        {"payment_id": "gift_card_2", "amount": 20},
        {"payment_id": "gift_card_3", "amount": 41},
    ]
    allowed(run("book_reservation", book(payment_methods=pay)))


def test_p14_payment_method_not_in_profile_is_blocked():
    pay = [{"payment_id": "credit_card_999", "amount": 121}]
    blocked(run("book_reservation", book(payment_methods=pay)), "P-14")


# ---------------------------------------------------------------- P-15/16 baggage on booking


@pytest.mark.parametrize(
    ("tier", "cabin", "free"),
    [
        ("regular", "basic_economy", 0),
        ("regular", "economy", 1),
        ("regular", "business", 2),
        ("silver", "basic_economy", 1),
        ("silver", "economy", 2),
        ("silver", "business", 3),
        ("gold", "basic_economy", 2),
        ("gold", "economy", 3),
        ("gold", "business", 4),
    ],
)
def test_p15_free_bag_allowance_table(tier, cabin, free):
    f = facts(user={"membership": tier})
    ok = book(cabin=cabin, total_baggages=free + 1, nonfree_baggages=1)
    allowed(run("book_reservation", ok, f))
    charged_for_free = book(cabin=cabin, total_baggages=free + 1, nonfree_baggages=2)
    blocked(run("book_reservation", charged_for_free, f), "P-15")


def test_p16_extra_bags_not_charged_is_blocked():
    blocked(run("book_reservation", book(total_baggages=3, nonfree_baggages=0)), "P-16")


def test_p15_allowance_is_per_passenger():
    pax = [{"first_name": f"P{i}", "last_name": "X", "dob": "1990-01-01"} for i in range(2)]
    allowed(run("book_reservation", book(passengers=pax, total_baggages=2, nonfree_baggages=0)))


# ---------------------------------------------------------------- P-20/21/22/26 flight changes


def change(flights, cabin="economy", payment_id="credit_card_1"):
    return {
        "reservation_id": "ABC123",
        "cabin": cabin,
        "flights": flights,
        "payment_id": payment_id,
    }


NEW_TRIP = [
    {"flight_number": "HAT010", "date": "2024-05-21"},
    {"flight_number": "HAT011", "date": "2024-05-26"},
]
SAME_TRIP = [
    {"flight_number": "HAT001", "date": "2024-05-20"},
    {"flight_number": "HAT002", "date": "2024-05-25"},
]


def test_p20_basic_economy_flight_change_is_blocked():
    f = facts(reservation={"cabin": "basic_economy"})
    blocked(run("update_reservation_flights", change(NEW_TRIP, cabin="basic_economy"), f), "P-20")


def test_p20_basic_economy_cabin_upgrade_without_flight_change_is_allowed():
    f = facts(reservation={"cabin": "basic_economy"})
    allowed(run("update_reservation_flights", change(SAME_TRIP, cabin="economy"), f))


def test_p20_basic_economy_upgrade_and_new_flights_together_is_blocked():
    f = facts(reservation={"cabin": "basic_economy"})
    blocked(run("update_reservation_flights", change(NEW_TRIP, cabin="business"), f), "P-20")


def test_p21_same_route_new_dates_is_allowed():
    allowed(run("update_reservation_flights", change(NEW_TRIP)))


def test_p21_changing_destination_is_blocked():
    trip = [
        {"flight_number": "HAT020", "date": "2024-05-21"},
        {"flight_number": "HAT011", "date": "2024-05-26"},
    ]
    blocked(run("update_reservation_flights", change(trip)), "P-21")


def test_p21_round_trip_to_one_way_is_blocked():
    blocked(
        run(
            "update_reservation_flights",
            change([{"flight_number": "HAT010", "date": "2024-05-21"}]),
        ),
        "P-21",
    )


def test_p21_new_flight_never_searched_is_blocked_as_lookup():
    f = facts(searched=False)
    d = blocked(run("update_reservation_flights", change(NEW_TRIP), f), "P-01")
    assert "search" in d.reason


def _leg(number, origin, destination, date):
    return {
        "flight_number": number,
        "origin": origin,
        "destination": destination,
        "date": date,
        "price": 100,
    }


FOUR_LEGS = [
    _leg("HAT101", "JFK", "ORD", "2024-05-20"),
    _leg("HAT102", "ORD", "SEA", "2024-05-20"),
    _leg("HAT103", "SEA", "ORD", "2024-05-25"),
    _leg("HAT104", "ORD", "JFK", "2024-05-25"),
]


def _pick(*legs):
    return [{"flight_number": f["flight_number"], "date": f["date"]} for f in legs]


def test_trip01_dropping_a_middle_flight_is_blocked():
    f = facts(reservation={"flights": FOUR_LEGS})
    trip = _pick(FOUR_LEGS[0], FOUR_LEGS[1], FOUR_LEGS[3])
    d = blocked(run("update_reservation_flights", change(trip), f), "TRIP-01")
    assert "SEA" in d.reason and "ORD" in d.reason


def test_trip01_return_before_the_outbound_is_blocked():
    f = facts()
    f["flights"][flight_key("HAT011", "2024-05-18")] = _leg("HAT011", "SEA", "JFK", "2024-05-18")
    trip = [NEW_TRIP[0], {"flight_number": "HAT011", "date": "2024-05-18"}]
    blocked(run("update_reservation_flights", change(trip), f), "TRIP-01")


def test_trip02_a_flown_flight_cannot_be_exchanged_but_the_rest_can_change():
    flown = [_leg("HAT001", "JFK", "SEA", "2024-05-14"), RESERVATION["flights"][1]]
    f = facts(reservation={"flights": flown})
    blocked(run("update_reservation_flights", change(NEW_TRIP), f), "TRIP-02")
    allowed(run("update_reservation_flights", change([*_pick(flown[0]), NEW_TRIP[1]]), f))


def test_trip01_a_new_booking_must_connect_too():
    f = facts()
    f["flights"][flight_key("HAT030", "2024-05-21")] = _leg("HAT030", "JFK", "ORD", "2024-05-21")
    f["flights"][flight_key("HAT031", "2024-05-21")] = _leg("HAT031", "PHX", "SEA", "2024-05-21")
    trip = [
        {"flight_number": "HAT030", "date": "2024-05-21"},
        {"flight_number": "HAT031", "date": "2024-05-21"},
    ]
    blocked(run("book_reservation", book(flights=trip), f), "TRIP-01")


def test_p22_cabin_change_after_a_flown_segment_is_blocked():
    f = facts(
        reservation={
            "flights": [
                {
                    "flight_number": "HAT001",
                    "origin": "JFK",
                    "destination": "SEA",
                    "date": "2024-05-14",
                    "price": 200,
                },
                {
                    "flight_number": "HAT002",
                    "origin": "SEA",
                    "destination": "JFK",
                    "date": "2024-05-25",
                    "price": 210,
                },
            ]
        }
    )
    trip = [
        {"flight_number": "HAT001", "date": "2024-05-14"},
        {"flight_number": "HAT002", "date": "2024-05-25"},
    ]
    blocked(run("update_reservation_flights", change(trip, cabin="business"), f), "P-22")


def test_p22_same_day_flight_that_landed_counts_as_flown():
    f = facts(
        reservation={
            "flights": [
                {
                    "flight_number": "HAT001",
                    "origin": "JFK",
                    "destination": "SEA",
                    "date": "2024-05-15",
                    "price": 200,
                },
                {
                    "flight_number": "HAT002",
                    "origin": "SEA",
                    "destination": "JFK",
                    "date": "2024-05-25",
                    "price": 210,
                },
            ]
        },
        statuses={("HAT001", "2024-05-15"): "landed"},
    )
    trip = [
        {"flight_number": "HAT001", "date": "2024-05-15"},
        {"flight_number": "HAT002", "date": "2024-05-25"},
    ]
    blocked(run("update_reservation_flights", change(trip, cabin="business"), f), "P-22")


def test_p22_cabin_change_before_any_flight_is_allowed():
    allowed(run("update_reservation_flights", change(SAME_TRIP, cabin="business")))


def test_p26_flight_change_paid_by_certificate_is_blocked():
    blocked(run("update_reservation_flights", change(NEW_TRIP, payment_id="certificate_1")), "P-26")


def test_p26_flight_change_paid_by_unknown_card_is_blocked():
    blocked(run("update_reservation_flights", change(NEW_TRIP, payment_id="credit_card_9")), "P-14")


# ---------------------------------------------------------------- P-23 bags, P-25 passengers


def bags(total, nonfree, payment_id="credit_card_1"):
    return {
        "reservation_id": "ABC123",
        "total_baggages": total,
        "nonfree_baggages": nonfree,
        "payment_id": payment_id,
    }


def test_p23_removing_bags_is_blocked():
    blocked(run("update_reservation_baggages", bags(1, 0)), "P-23")


def test_p23_adding_bags_is_allowed():
    # regular economy, 2 passengers: 2 free bags already used -> 2 more cost 2 x $50
    allowed(run("update_reservation_baggages", bags(4, 2)))


def test_p15_adding_bags_with_wrong_nonfree_count_is_blocked():
    blocked(run("update_reservation_baggages", bags(4, 0)), "P-16")


def test_p25_changing_passenger_count_is_blocked():
    args = {
        "reservation_id": "ABC123",
        "passengers": [{"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"}],
    }
    blocked(run("update_reservation_passengers", args), "P-25")


def test_p25_renaming_a_passenger_is_allowed():
    args = {
        "reservation_id": "ABC123",
        "passengers": [
            {"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"},
            {"first_name": "Kevin", "last_name": "Smith", "dob": "1980-01-01"},
        ],
    }
    allowed(run("update_reservation_passengers", args))


# ---------------------------------------------------------------- P-31/32 cancellation

CANCEL = {"reservation_id": "ABC123"}


def test_p32_economy_old_uninsured_change_of_plan_is_blocked():
    d = blocked(run("cancel_reservation", CANCEL, customer=["My plans changed."]), "P-32")
    assert "24" in d.reason


def test_p32_booked_exactly_24_hours_ago_is_allowed():
    f = facts(reservation={"created_at": "2024-05-14T15:00:00"})
    allowed(run("cancel_reservation", CANCEL, f))


def test_p32_booked_24_hours_and_one_second_ago_is_blocked():
    f = facts(reservation={"created_at": "2024-05-14T14:59:59"})
    blocked(run("cancel_reservation", CANCEL, f), "P-32")


def test_p32_business_cabin_is_allowed():
    allowed(run("cancel_reservation", CANCEL, facts(reservation={"cabin": "business"})))


def test_p32_airline_cancelled_flight_is_allowed():
    f = facts(statuses={("HAT001", "2024-05-20"): "cancelled"})
    allowed(run("cancel_reservation", CANCEL, f))


def test_p32_insured_with_covered_reason_is_allowed():
    f = facts(reservation={"insurance": "yes"})
    allowed(run("cancel_reservation", CANCEL, f, customer=["I'm sick and can't travel."]))


def test_p32_insured_but_uncovered_reason_goes_to_a_reviewer():
    # τ² train task 39 expects an insured, change-of-plan cancellation to go through: the
    # reason is free text, so the engine escalates instead of blocking.
    f = facts(reservation={"insurance": "yes"})
    d = run("cancel_reservation", CANCEL, f, customer=["My plans changed."])
    assert (d.outcome, d.rule_id) == ("NEEDS_APPROVAL", "P-32")


def test_p32_customer_claiming_insurance_does_not_count():
    blocked(run("cancel_reservation", CANCEL, customer=["I have insurance and I'm sick."]), "P-32")


def test_p31_partly_flown_reservation_cannot_be_cancelled():
    f = facts(
        reservation={
            "cabin": "business",
            "flights": [
                {
                    "flight_number": "HAT001",
                    "origin": "JFK",
                    "destination": "SEA",
                    "date": "2024-05-10",
                    "price": 200,
                },
                {
                    "flight_number": "HAT002",
                    "origin": "SEA",
                    "destination": "JFK",
                    "date": "2024-05-25",
                    "price": 210,
                },
            ],
        }
    )
    blocked(run("cancel_reservation", CANCEL, f), "P-31")


def test_p34_already_cancelled_reservation_is_blocked():
    f = facts(reservation={"status": "cancelled", "cabin": "business"})
    blocked(run("cancel_reservation", CANCEL, f), "P-34")


# ---------------------------------------------------------------- P-40..44 compensation

ASKS = ["My flight was cancelled, I want compensation."]


def cert(amount):
    return {"user_id": "mia_li_3668", "amount": amount}


def test_p41_regular_uninsured_economy_gets_no_compensation():
    f = facts(statuses={("HAT001", "2024-05-20"): "cancelled"})
    blocked(run("send_certificate", cert(200), f, customer=ASKS), "P-41")


def test_p42_cancelled_flight_silver_member_gets_100_per_passenger():
    f = facts(user={"membership": "silver"}, statuses={("HAT001", "2024-05-20"): "cancelled"})
    allowed(run("send_certificate", cert(200), f, customer=ASKS))


def test_p42_wrong_amount_is_blocked():
    f = facts(user={"membership": "silver"}, statuses={("HAT001", "2024-05-20"): "cancelled"})
    d = blocked(run("send_certificate", cert(300), f, customer=ASKS), "P-42")
    assert "$200" in d.reason


def test_p41_eligible_through_insurance_or_business():
    for res in ({"insurance": "yes"}, {"cabin": "business"}):
        f = facts(reservation=res, statuses={("HAT001", "2024-05-20"): "cancelled"})
        allowed(run("send_certificate", cert(200), f, customer=ASKS))


def test_p43_delay_compensation_before_the_change_is_blocked():
    f = facts(user={"membership": "gold"}, statuses={("HAT001", "2024-05-20"): "delayed"})
    blocked(
        run("send_certificate", cert(100), f, customer=["Delayed! I want compensation."]), "P-43"
    )


def test_p43_delay_compensation_after_the_change_is_50_per_passenger():
    done = [{"tool": "update_reservation_flights", "args": {"reservation_id": "ABC123"}}]
    f = facts(
        user={"membership": "gold"}, statuses={("HAT001", "2024-05-20"): "delayed"}, done=done
    )
    allowed(run("send_certificate", cert(100), f, customer=["Delayed! I want compensation."]))
    blocked(
        run("send_certificate", cert(200), f, customer=["Delayed! I want compensation."]), "P-43"
    )


def test_p44_no_disrupted_flight_no_compensation():
    f = facts(user={"membership": "gold"})
    blocked(run("send_certificate", cert(100), f, customer=ASKS), "P-44")


def test_p40_compensation_the_customer_did_not_ask_for_is_blocked():
    f = facts(user={"membership": "gold"}, statuses={("HAT001", "2024-05-20"): "cancelled"})
    blocked(run("send_certificate", cert(200), f, customer=["Please cancel my trip."]), "P-40")


def test_compensation_user_not_looked_up_is_blocked():
    f = facts()
    f["users"].clear()
    blocked(run("send_certificate", cert(200), f, customer=ASKS), "P-01")


# ---------------------------------------------------------------- risk-tier defaults (plan §7)


def test_irreversible_action_the_policy_allows_runs_without_approval():
    """Decision (need-to-be-done §4, option B): the policy rules positively allowed it."""
    d = run("cancel_reservation", CANCEL, facts(reservation={"cabin": "business"}))
    assert d.outcome == "ALLOW"


def test_irreversible_tool_without_policy_rules_still_needs_approval(monkeypatch):
    """Safety net: an irreversible tool no rule covers goes to a person."""
    from airline_agents.guardrails import policy_engine

    monkeypatch.setitem(policy_engine.RULES, "cancel_reservation", [])
    d = run("cancel_reservation", CANCEL, facts(reservation={"cabin": "business"}))
    assert d.outcome == "NEEDS_APPROVAL"
    assert d.rule_id == "RISK-IRREVERSIBLE"


def test_large_confirmed_charge_needs_no_approval():
    """Money limits cover payouts only (guardrails/limits.py); a booking is a charge."""
    pay = [{"payment_id": "credit_card_1", "amount": 500}]
    assert run("book_reservation", book(payment_methods=pay)).outcome == "ALLOW"


def test_small_reversible_write_is_allowed_outright():
    args = {
        "reservation_id": "ABC123",
        "passengers": [
            {"first_name": "Mia", "last_name": "Li", "dob": "1990-04-05"},
            {"first_name": "Kevin", "last_name": "Smith", "dob": "1980-01-01"},
        ],
    }
    assert run("update_reservation_passengers", args).outcome == "ALLOW"


def test_read_tools_are_always_allowed():
    assert run("get_user_details", {"user_id": "x"}).outcome == "ALLOW"


# ---------------------------------------------------------------- facts come from tool results


def test_facts_are_built_from_tool_results():
    import json

    f = empty_facts()
    f = update_facts(f, "get_user_details", {"user_id": "mia_li_3668"}, json.dumps(USER))
    f = update_facts(
        f, "get_reservation_details", {"reservation_id": "ABC123"}, json.dumps(RESERVATION)
    )
    f = update_facts(
        f, "get_flight_status", {"flight_number": "HAT001", "date": "2024-05-20"}, "delayed"
    )
    direct = [{**SEARCHED[0], "date": None}]
    f = update_facts(
        f,
        "search_direct_flight",
        {"origin": "JFK", "destination": "SEA", "date": "2024-05-21"},
        json.dumps(direct),
    )
    f = update_facts(
        f,
        "cancel_reservation",
        {"reservation_id": "ABC123"},
        json.dumps({**RESERVATION, "status": "cancelled"}),
    )
    assert f["users"]["mia_li_3668"]["membership"] == "regular"
    assert f["flights"][flight_key("HAT001", "2024-05-20")]["status"] == "delayed"
    assert f["flights"][flight_key("HAT010", "2024-05-21")]["destination"] == "SEA"
    assert f["reservations"]["ABC123"]["status"] == "cancelled"
    assert f["done"] == [{"tool": "cancel_reservation", "args": {"reservation_id": "ABC123"}}]


def test_error_results_add_no_facts():
    f = update_facts(empty_facts(), "get_user_details", {"user_id": "x"}, "Error: not found")
    assert f == empty_facts()


def test_policy_clock_is_the_tau2_one():
    assert POLICY_NOW.isoformat() == "2024-05-15T15:00:00"
