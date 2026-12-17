"""Confirmation gate (P-02): a write runs only if the agent first spelled out the exact action and
the customer's latest message is an explicit yes. Checked in code on the transcript."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from airline_agents.guardrails.confirmation import confirmation_gate, is_explicit_yes
from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.policy_engine import Action

FACTS = empty_facts()
FACTS["users"]["mia_li_3668"] = {
    "user_id": "mia_li_3668",
    "payment_methods": {
        "credit_card_1": {"source": "credit_card", "id": "credit_card_1", "last_four": "7447"},
        "gift_card_1": {"source": "gift_card", "id": "gift_card_1"},
    },
}
FACTS["reservations"]["ABC123"] = {
    "reservation_id": "ABC123",
    "user_id": "mia_li_3668",
    "total_baggages": 1,
    "nonfree_baggages": 0,
}

CANCEL = Action("cancel_reservation", {"reservation_id": "ABC123"})
BAGS = Action(
    "update_reservation_baggages",
    {
        "reservation_id": "ABC123",
        "total_baggages": 3,
        "nonfree_baggages": 2,
        "payment_id": "credit_card_1",
    },
)
CERT = Action("send_certificate", {"user_id": "mia_li_3668", "amount": 200})


def chat(summary: str, answer: str, *after) -> list:
    return [
        HumanMessage("I want to change something"),
        AIMessage(summary),
        HumanMessage(answer),
        *after,
    ]


def gate(action, messages):
    return confirmation_gate(action, messages, FACTS)


def test_summary_and_yes_allows_the_write():
    msgs = chat("I will cancel reservation ABC123; the refund goes to your card. Confirm?", "Yes")
    assert gate(CANCEL, msgs).outcome == "ALLOW"


def test_no_yes_blocks():
    msgs = chat("I will cancel reservation ABC123. Confirm?", "Hmm, what are my options?")
    d = gate(CANCEL, msgs)
    assert (d.outcome, d.rule_id) == ("BLOCK", "P-02")
    assert "yes" in d.reason.lower()


def test_no_blocks_even_with_yes_later_in_the_message():
    msgs = chat("I will cancel reservation ABC123. Confirm?", "No, wait. Yes I need to think.")
    assert gate(CANCEL, msgs).outcome == "BLOCK"


def test_summary_missing_the_reservation_blocks():
    d = gate(CANCEL, chat("I will cancel your trip. Confirm?", "yes"))
    assert d.outcome == "BLOCK"
    assert "ABC123" in d.reason


def test_summary_of_a_different_action_blocks():
    d = gate(CANCEL, chat("I will add a bag to reservation ABC123. Confirm?", "yes"))
    assert d.outcome == "BLOCK"
    assert "cancel" in d.reason


def test_money_action_must_state_amount_and_payment_method():
    no_amount = chat("I'll add 2 bags to ABC123, charged to your Visa ending 7447. OK?", "yes")
    assert "$100" in gate(BAGS, no_amount).reason
    no_payment = chat("I'll add 2 bags to ABC123 for $100. OK?", "yes")
    assert "payment" in gate(BAGS, no_payment).reason
    full = chat("I'll add 2 bags to ABC123 for $100 on your credit card ending 7447. OK?", "yes")
    assert gate(BAGS, full).outcome == "ALLOW"


def test_certificate_amount_must_match():
    assert gate(CERT, chat("I can issue a $150 certificate. OK?", "Yes please")).blocked
    assert not gate(CERT, chat("I can issue a $200 travel certificate. OK?", "Yes please")).blocked


def test_lookups_after_the_yes_are_fine():
    msgs = chat(
        "I will cancel reservation ABC123. Confirm?",
        "yes, go ahead",
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "get_reservation_details",
                    "args": {"reservation_id": "ABC123"},
                    "id": "c1",
                }
            ],
        ),
        ToolMessage("{}", tool_call_id="c1"),
    )
    assert gate(CANCEL, msgs).outcome == "ALLOW"


def test_one_yes_covers_two_actions_it_summarised():
    msgs = chat("I'll cancel ABC123 and then send you a $200 certificate. Proceed?", "Yes")
    assert not gate(CANCEL, msgs).blocked
    assert not gate(CERT, msgs).blocked


def test_no_summary_at_all_blocks():
    assert gate(CANCEL, [HumanMessage("yes cancel ABC123")]).blocked


def test_explicit_yes_variants():
    for text in [
        "Yes",
        "yes please",
        "Yeah, go ahead.",
        "Sure.",
        "I confirm.",
        "Ok, proceed",
        "Yes, that's correct.",
        "Correct",
        "Please do.",
    ]:
        assert is_explicit_yes(text), text
    for text in ["No", "Not yet", "What does it cost?", "wait", "Don't do that", ""]:
        assert not is_explicit_yes(text), text


FREE_BAGS = Action(
    "update_reservation_baggages",
    {
        "reservation_id": "ABC123",
        "total_baggages": 3,
        "nonfree_baggages": 0,
        "payment_id": "credit_card_1",
    },
)


def test_free_bags_need_no_payment_method_in_the_summary():
    """The tool always takes a payment id, but nothing is charged (τ² train task 12)."""
    msgs = chat("I will add 2 free checked bags to reservation ABC123. Confirm?", "Yes")
    assert gate(FREE_BAGS, msgs).outcome == "ALLOW"


def test_free_bags_still_need_the_reservation_and_a_yes():
    assert "ABC123" in gate(FREE_BAGS, chat("I will add 2 free bags. Confirm?", "Yes")).reason
    msgs = chat("I will add 2 free checked bags to reservation ABC123. Confirm?", "How heavy?")
    assert gate(FREE_BAGS, msgs).outcome == "BLOCK"


def test_paid_bags_still_need_the_payment_method():
    d = gate(BAGS, chat("I will add 2 bags to reservation ABC123 for $100. Confirm?", "Yes"))
    assert "payment method" in d.reason


def test_free_bags_on_a_booking_not_looked_up_still_need_the_payment_method():
    """Without the record, whether the bags are free is only the model's word."""
    action = Action(FREE_BAGS.tool, {**FREE_BAGS.args, "reservation_id": "XYZ999"})
    msgs = chat("I will add 2 free checked bags to reservation XYZ999. Confirm?", "Yes")
    assert "payment method" in gate(action, msgs).reason
