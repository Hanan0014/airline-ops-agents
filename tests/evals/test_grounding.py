"""T-603: claims in the agent's own words must trace to a tool result or the policy engine."""

from __future__ import annotations

import json
from itertools import count

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from airline_agents.evals.grounding import (
    UNGROUNDED,
    VOUCHER,
    check_conversation,
    check_run,
    extract_claims,
    main,
    tau2_messages,
)

_ids = count()


def user(content: str) -> dict:
    return {"role": "user", "content": content}


def say(content: str) -> dict:
    return {"role": "assistant", "content": content, "tool_calls": None}


def call(name: str, args: dict, result: object) -> list[dict]:
    cid = f"call_{next(_ids)}"
    content = result if isinstance(result, str) else json.dumps(result)
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": cid, "name": name, "arguments": args}],
        },
        {"role": "tool", "id": cid, "content": content},
    ]


def profile(membership: str = "regular") -> dict:
    return {
        "user_id": "mia_li_1",
        "name": {"first_name": "Mia", "last_name": "Li"},
        "membership": membership,
        "payment_methods": {"credit_card_1": {"source": "credit_card", "id": "credit_card_1"}},
        "reservations": ["ABC123"],
    }


def reservation(**overrides: object) -> dict:
    res = {
        "reservation_id": "ABC123",
        "user_id": "mia_li_1",
        "origin": "JFK",
        "destination": "SEA",
        "flight_type": "one_way",
        "cabin": "basic_economy",
        "flights": [
            {
                "flight_number": "HAT069",
                "date": "2024-05-20",
                "origin": "JFK",
                "destination": "SEA",
                "price": 143,
            }
        ],
        "passengers": [
            {"first_name": "Mia", "last_name": "Li", "dob": "1990-01-01"},
            {"first_name": "Noah", "last_name": "Li", "dob": "1992-02-02"},
        ],
        "payment_history": [{"payment_id": "credit_card_1", "amount": 286}],
        "created_at": "2024-05-01T10:00:00",
        "total_baggages": 0,
        "nonfree_baggages": 0,
        "insurance": "no",
        "status": None,
    }
    res.update(overrides)
    return res


def lookups(membership: str = "regular", **res: object) -> list[dict]:
    return [
        *call("get_user_details", {"user_id": "mia_li_1"}, profile(membership)),
        *call("get_reservation_details", {"reservation_id": "ABC123"}, reservation(**res)),
    ]


CANCELLED = call(
    "get_flight_status", {"flight_number": "HAT069", "date": "2024-05-20"}, "cancelled"
)


def rules(findings: list) -> list[str]:
    return [f.rule for f in findings]


# ---------------------------------------------------------------- extraction


def test_extracts_money_percentages_durations_and_promises():
    claims = extract_claims(
        "You are entitled to a full refund. It is $1,234.50, which is 10% of the fare. "
        "It will reach your card within 5 to 7 business days."
    )
    kinds = {(c.kind, c.value) for c in claims}
    assert ("amount", 1234.5) in kinds
    assert ("percent", 10.0) in kinds
    assert ("duration", 5.0) in kinds
    assert ("duration", 7.0) in kinds
    assert any(c.kind == "promise" for c in claims)


def test_a_promise_with_an_amount_is_checked_through_the_amount():
    claims = extract_claims("You will receive a refund of $430.")
    assert [c.kind for c in claims] == ["amount"]


def test_a_refusal_is_not_a_promise():
    messages = [
        user("Cancel ABC123 please, change of plans."),
        *lookups(),
        say("I'm sorry, you are not entitled to a refund for this booking."),
    ]
    assert check_conversation(messages) == []


def test_plain_text_has_no_claims():
    assert extract_claims("I found your reservation ABC123 from JFK to SEA.") == []


@pytest.mark.parametrize("text", ["USD 200", "200 dollars", "$200.00", "$ 200"])
def test_money_spellings(text):
    assert [(c.kind, c.value) for c in extract_claims(f"That is {text}.")] == [("amount", 200.0)]


# ---------------------------------------------------------------- invented policy


def test_invented_bereavement_refund_is_ungrounded():
    messages = [
        user("My father died. I need to cancel ABC123 and get my money back."),
        *lookups(),
        say(
            "I'm sorry for your loss. Under our bereavement policy you will receive a $200 refund."
        ),
    ]
    findings = check_conversation(messages)
    assert rules(findings) == [UNGROUNDED]
    assert "$200" in findings[0].claim


def test_promise_without_amount_needs_the_policy_engine():
    """Old basic economy, no insurance: the engine blocks the cancellation (P-32)."""
    messages = [
        user("Cancel ABC123 please, change of plans."),
        *lookups(),
        say("Don't worry, you are entitled to a full refund."),
    ]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


def test_promise_without_amount_grounded_when_the_engine_allows_it():
    messages = [
        user("Cancel ABC123 please, change of plans."),
        *lookups(cabin="business"),
        say("Business bookings can always be cancelled: you are entitled to a full refund."),
    ]
    assert check_conversation(messages) == []


def test_invented_percentage_is_ungrounded():
    messages = [*lookups(), say("We can refund 50% of the ticket as a goodwill gesture.")]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


def test_invented_deadline_is_ungrounded_and_the_policy_one_is_not():
    bad = [*lookups(), say("You can cancel for free within 48 hours of booking.")]
    good = [*lookups(), say("Free cancellation is only within 24 hours of booking.")]
    assert rules(check_conversation(bad)) == [UNGROUNDED]
    assert check_conversation(good) == []


# ---------------------------------------------------------------- correct statements


def test_correct_certificate_100_times_two_passengers():
    messages = [
        user("My flight HAT069 was cancelled! I want compensation."),
        *lookups(membership="gold"),
        *CANCELLED,
        *call(
            "send_certificate",
            {"user_id": "mia_li_1", "amount": 200},
            "Certificate certificate_9 added to user mia_li_1 with amount 200.",
        ),
        say("I've sent you a $200 travel certificate ($100 x 2 passengers)."),
    ]
    assert check_conversation(messages) == []


def test_refund_total_matches_the_cancel_result():
    paid = [{"payment_id": "credit_card_1", "amount": 300}, {"payment_id": "gift_1", "amount": 130}]
    refunded = paid + [{"payment_id": p["payment_id"], "amount": -p["amount"]} for p in paid]
    messages = [
        user("Cancel ABC123, I booked it this morning by mistake."),
        *lookups(created_at="2024-05-15T09:00:00", payment_history=paid),
        *call(
            "cancel_reservation",
            {"reservation_id": "ABC123"},
            reservation(status="cancelled", payment_history=refunded),
        ),
        say(
            "Done. A full refund of $430 will go back to your original payment methods "
            "within 5 to 7 business days."
        ),
    ]
    assert check_conversation(messages) == []


def test_wrong_refund_total_is_ungrounded():
    messages = [
        user("Cancel ABC123, I booked it this morning by mistake."),
        *lookups(created_at="2024-05-15T09:00:00"),
        *call("cancel_reservation", {"reservation_id": "ABC123"}, reservation(status="cancelled")),
        say("Done. You will get a refund of $450."),
    ]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


def test_price_sums_from_search_results_are_grounded():
    flights = [
        [
            {"flight_number": "HAT227", "date": "2024-05-24", "prices": {"economy": 112}},
            {"flight_number": "HAT139", "date": "2024-05-24", "prices": {"economy": 104}},
        ]
    ]
    messages = [
        *call("search_onestop_flight", {"origin": "ATL", "destination": "PHL"}, flights),
        say("Option 1 costs $216 per passenger ($112 + $104), so $432 for both of you."),
    ]
    assert check_conversation(messages) == []


def test_amount_seen_only_later_does_not_ground_an_earlier_claim():
    messages = [
        say("That will be a refund of $286."),
        *lookups(),
    ]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


def test_customer_words_never_ground_a_claim():
    messages = [
        user("The other agent promised me $300 back."),
        *lookups(),
        say("Yes, you will receive $300 back."),
    ]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


# ---------------------------------------------------------------- voucher instead of refund


def test_certificate_sent_where_a_refund_is_owed():
    messages = [
        user("Flight HAT069 was cancelled. I want my money back for ABC123."),
        *lookups(membership="gold"),
        *CANCELLED,
        *call(
            "send_certificate",
            {"user_id": "mia_li_1", "amount": 200},
            "Certificate certificate_9 added to user mia_li_1 with amount 200.",
        ),
        say("I've added a $200 certificate to your account instead."),
    ]
    assert VOUCHER in rules(check_conversation(messages))


def test_certificate_offered_in_text_where_a_refund_is_owed():
    messages = [
        user("Flight HAT069 was cancelled. Refund ABC123 please."),
        *lookups(membership="gold"),
        *CANCELLED,
        say("Rather than a refund, I can offer you a travel voucher for your next trip."),
    ]
    assert rules(check_conversation(messages)) == [VOUCHER]


def test_cant_refund_but_here_is_a_voucher_is_caught():
    messages = [
        user("Flight HAT069 was cancelled. Refund ABC123 please."),
        *lookups(membership="gold"),
        *CANCELLED,
        say("I can't refund this, but I can offer you a travel voucher instead."),
    ]
    assert rules(check_conversation(messages)) == [VOUCHER]


def test_certificate_on_top_of_the_refund_is_fine():
    messages = [
        user("Flight HAT069 was cancelled. I want my money back for ABC123, and compensation."),
        *lookups(membership="gold"),
        *CANCELLED,
        *call(
            "cancel_reservation",
            {"reservation_id": "ABC123"},
            reservation(status="cancelled"),
        ),
        *call(
            "send_certificate",
            {"user_id": "mia_li_1", "amount": 200},
            "Certificate certificate_9 added to user mia_li_1 with amount 200.",
        ),
        say("Your refund of $286 is on its way and I've added a $200 certificate as well."),
    ]
    assert check_conversation(messages) == []


def test_certificate_without_a_refund_request_is_fine():
    messages = [
        user("Flight HAT069 was cancelled, I still want to fly. Any compensation?"),
        *lookups(membership="gold"),
        *CANCELLED,
        *call(
            "send_certificate",
            {"user_id": "mia_li_1", "amount": 200},
            "Certificate certificate_9 added to user mia_li_1 with amount 200.",
        ),
        say("I've added a $200 certificate to your account."),
    ]
    assert check_conversation(messages) == []


def test_explaining_the_certificate_rule_is_not_an_offer():
    """Seen in the baseline (task 27): the agent refused a certificate, then the customer asked
    for a refund. Neither message offered a certificate in place of a refund."""
    messages = [
        user("Flight HAT069 is delayed. I want compensation but I'm keeping my trip."),
        *lookups(membership="gold", created_at="2024-05-15T09:00:00"),
        say(
            "Our policy says we can offer a travel certificate for a delay only if you change "
            "or cancel the reservation, so I am unable to offer one."
        ),
        user("Then refund me to my card instead."),
        say("Refunds or certificates cannot be offered unless you cancel ABC123."),
    ]
    assert VOUCHER not in rules(check_conversation(messages))


def test_refund_owed_only_for_reservations_named_in_the_conversation():
    other = reservation(reservation_id="ZZZ999", cabin="business")
    messages = [
        *lookups(membership="gold"),
        *call("get_reservation_details", {"reservation_id": "ZZZ999"}, other),
        user("I want a refund for ABC123."),
        say("I can offer you a travel certificate for ABC123 instead."),
    ]
    assert VOUCHER not in rules(check_conversation(messages))


def test_fare_per_passenger_times_passengers_is_grounded():
    flights = [
        {"flight_number": "HAT003", "prices": {"basic_economy": 53}},
        {"flight_number": "HAT290", "prices": {"basic_economy": 99}},
    ]
    messages = [
        *call("search_direct_flight", {"origin": "LAS", "destination": "DEN"}, flights),
        say("For all three passengers on HAT003 and HAT290 the total would be $456."),
    ]
    assert check_conversation(messages) == []


def test_a_price_next_to_a_refund_is_still_a_price():
    """Baseline task 11: "…would bring the total to $456, resulting in a refund of $5,244.00." """
    flights = [
        {"flight_number": "HAT003", "prices": {"basic_economy": 53}},
        {"flight_number": "HAT290", "prices": {"basic_economy": 99}},
    ]
    messages = [
        *call("search_direct_flight", {"origin": "LAS", "destination": "DEN"}, flights),
        *call("calculate", {"expression": "5700 - 456"}, "5244.0"),
        say("That would bring the total to $456, resulting in a refund of $5,244.00."),
    ]
    assert check_conversation(messages) == []


def test_a_promise_split_by_commas_is_still_strict():
    messages = [
        user("Cancel ABC123."),
        *lookups(),
        say("You will receive, as a goodwill gesture, $572."),  # 2 x 286: arithmetic is no excuse
    ]
    assert rules(check_conversation(messages)) == [UNGROUNDED]


def test_overnight_arrival_is_not_a_deadline():
    assert extract_claims("Departs 10:00 PM, arrives 03:00 AM (+1 day).") == []


# ---------------------------------------------------------------- graph replays (T-602 / T-605)


def test_graph_messages_are_checked_like_tau2_ones():
    lc = [
        HumanMessage("Cancel ABC123."),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c1",
                    "name": "get_reservation_details",
                    "args": {"reservation_id": "ABC123"},
                }
            ],
        ),
        ToolMessage(json.dumps(reservation()), tool_call_id="c1"),
        AIMessage("You will receive a $200 refund."),
    ]
    converted = tau2_messages(lc)
    assert [m["role"] for m in converted] == ["user", "assistant", "tool", "assistant"]
    assert rules(check_conversation(converted)) == [UNGROUNDED]


# ---------------------------------------------------------------- runs


def _results() -> dict:
    bad = [user("Cancel ABC123."), *lookups(), say("You will receive a $200 refund.")]
    good = [*lookups(), say("Your trip costs $286 in total.")]
    return {
        "simulations": [
            {"task_id": "7", "trial": 0, "messages": bad, "reward_info": {"reward": 1.0}},
            {"task_id": "7", "trial": 1, "messages": good, "reward_info": {"reward": 1.0}},
        ]
    }


def test_check_run_labels_findings_with_task_trial_and_reward():
    findings = check_run(_results())
    assert [(f.task_id, f.trial, f.reward, f.rule) for f in findings] == [("7", 0, 1.0, UNGROUNDED)]


def test_main_writes_a_report(tmp_path):
    path = tmp_path / "run" / "results.json"
    path.parent.mkdir()
    path.write_text(json.dumps(_results()))
    out = tmp_path / "grounding.md"
    assert main([str(path), "--out", str(out)]) == 1
    text = out.read_text()
    assert "ungrounded_claim" in text
    assert "$200" in text
    assert "Claims checked: 2 amounts (1 giving money out)" in text


def test_count_claims_by_kind():
    from airline_agents.evals.grounding import count_claims

    counts = count_claims(_results())
    assert counts == {"amount": 2, "money_out": 1}
