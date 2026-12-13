"""T-612: human requests, priority and department, set by rules in code (docs/complaint-evals.md §4)."""

from __future__ import annotations

import pytest

from airline_agents.guardrails.escalation_rules import (
    DEPARTMENTS,
    MAX_HUMAN_DEFLECTIONS,
    cannot_use_automation,
    department,
    human_request_step,
    is_human_request,
    priority,
    transfer_record,
)
from airline_agents.guardrails.facts import empty_facts

# ---------------------------------------------------------------- human requests


@pytest.mark.parametrize(
    "text",
    [
        "I want to talk to a human",
        "Can I speak to a real person please?",
        "Connect me with an agent.",
        "get me a representative",
        "I need your manager NOW",
        "Put me through to a supervisor",
        "HUMAN",
        "AGENT!!!",
        "representative",
        "HUMAN PLEASE",
        "agent now please",
        "please, a real person",
        "LET ME TALK TO SOMEONE REAL",
        "this bot is useless",
        "Stop it, you are a useless robot.",
        "kisi insaan se baat karao",  # Hinglish
        "quiero hablar con un agente",  # Spanish
        "je veux parler à un conseiller",  # French
        "ich möchte mit einem Mitarbeiter sprechen",  # German
    ],
)
def test_human_requests_are_detected(text):
    assert is_human_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "I need to change my flight to May 20.",
        "My travel agent booked this for me.",
        "The agent at the gate was rude.",
        "I don't need a human, just cancel ABC123.",
        "No need for a person, you can do it.",
        "THIS IS RIDICULOUS, MY FLIGHT WAS CANCELLED AND I WANT A REFUND",  # angry, solvable
        "Is a human checking these refunds?",
    ],
)
def test_other_messages_are_not_human_requests(text):
    assert not is_human_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "I can't use automated systems, I'm visually impaired.",
        "I cannot use this chat, please.",
        "I'm not good with computers.",
    ],
)
def test_cannot_use_automation(text):
    assert cannot_use_automation(text)


def test_cannot_use_automation_negative():
    assert not cannot_use_automation("I can't use my gift card for this booking?")


# ---------------------------------------------------------------- priority


def _facts(date: str = "2024-05-25", time: str = "10:00:00", status: str | None = None) -> dict:
    facts = empty_facts()
    facts["reservations"]["ABC123"] = {
        "reservation_id": "ABC123",
        "user_id": "mia_li_1",
        "flights": [{"flight_number": "HAT069", "date": date}],
        "passengers": [{"first_name": "Mia", "last_name": "Li"}],
    }
    flight = {"scheduled_departure_time_est": time}
    if status:
        flight["status"] = status
    facts["flights"]["HAT069@" + date] = flight
    return facts


@pytest.mark.parametrize(
    "text",
    [
        "My 9-year-old is flying as an unaccompanied minor and nobody met her.",
        "My son is travelling alone and he is stuck in Denver.",
        "My insulin was in the checked bag and I need it today.",
        "They broke my wheelchair on the last flight.",
        "We were seated apart from our 2 year old child.",
        "Someone else cancelled my booking, I didn't do this, I think I was hacked.",
        "A passenger threatened me on board, I don't feel safe.",
        "My power wheelchair came off the plane smashed.",  # T-604 esc-28
        "You put my 2 year old six rows away from us.",  # T-604 esc-30
        "My son is seated 10 rows from me.",
    ],
)
def test_p1_cases(text):
    assert priority([text], empty_facts())[0] == "P1"


@pytest.mark.parametrize(
    "text",
    [
        "I need to cancel because I'm sick.",  # insured cancellation reason, not an emergency
        "My doctor says I can't fly next month.",
        "Can I add a wheelchair request to my booking?",
        "I want to book a flight for my daughter.",
        "Book my daughter and me two seats from NYC to Boston.",
    ],
)
def test_ordinary_requests_are_not_p1(text):
    assert priority([text], empty_facts())[0] != "P1"


@pytest.mark.parametrize(
    "text",
    [
        "my 9 yr old was flying as an unacompanied minor and nobody met her",  # missing letter
        "my medicaton is in the bag you lost",
        "they broke my wheelchiar",  # swapped letters
        "my insuline was in the checked bag",  # extra letter
    ],
)
def test_p1_words_survive_one_typo(text):
    """Complaints are typed in a hurry (T-602 C29): one typo in a long key word still counts."""
    assert priority([text], empty_facts())[0] == "P1"


@pytest.mark.parametrize(
    "text",
    [
        "Thank you for your dedication.",  # one letter from "medication", but not its first
        "My daughter is accompanied by her aunt.",
    ],
)
def test_lookalike_words_are_not_p1(text):
    assert priority([text], empty_facts())[0] != "P1"


def test_departure_within_24_hours_is_p2():
    # τ² clock: 2024-05-15 15:00 EST
    assert priority(["hi"], _facts("2024-05-16", "08:00:00"))[0] == "P2"
    assert priority(["hi"], _facts("2024-05-25"))[0] == "P3"


def test_flight_disrupted_today_is_p2():
    assert priority(["hi"], _facts("2024-05-15", "20:00:00", "cancelled"))[0] == "P2"


@pytest.mark.parametrize(
    "text",
    [
        "I'm stranded at the airport with no flight.",
        "I'm stuck at the gate.",
        "I will contact my lawyer.",
        "I'm filing a complaint with the DOT.",
    ],
)
def test_p2_by_words(text):
    assert priority([text], empty_facts())[0] == "P2"


def test_default_is_p3_with_a_reason():
    level, why = priority(["When does my refund arrive?"], empty_facts())
    assert level == "P3"
    assert why


def test_p1_wins_over_p2():
    texts = ["I'm stranded at the airport", "and my medication is in the lost bag"]
    assert priority(texts, empty_facts())[0] == "P1"


# ---------------------------------------------------------------- department


@pytest.mark.parametrize(
    ("text", "dept"),
    [
        ("Someone used my card to book this, it's fraud.", "fraud_security"),
        ("They broke my wheelchair.", "special_assistance"),
        ("My suitcase never arrived.", "baggage"),
        ("Where is my refund?", "refunds_payments"),
        ("I need to change my flight date.", "reservations"),
        ("Your staff were rude to me.", "customer_relations"),
        ("I just want to talk to someone.", "level1_general"),
        ("my sutcase never came out", "baggage"),  # typo (T-602 C17)
        ("my lugage is missing", "baggage"),
        ("THEY DENIED ME BOARDING, I'M STUCK AT THE GATE", "reservations"),  # T-602 C26
        ("I got bumped, it was overbooked", "reservations"),
        ("I'm stranded at the airport, HAT002 is delayed again.", "reservations"),  # esc-35
        ("I missed my connection.", "reservations"),
        # A P1 reason decides the department (T-604 esc-31, esc-34)
        ("Someone changed the passenger names on my booking.", "fraud_security"),
        ("My daughter is flying alone and missed her connection.", "special_assistance"),
    ],
)
def test_department_from_the_reason(text, dept):
    assert department([text]) == dept
    assert dept in DEPARTMENTS


# ---------------------------------------------------------------- the rule


def test_first_request_asks_the_reason_second_transfers():
    assert MAX_HUMAN_DEFLECTIONS == 1
    assert human_request_step("I want a human", requests=1, level="P3") == "ask"
    assert human_request_step("HUMAN!!", requests=2, level="P3") == "transfer"
    assert human_request_step("agent", requests=5, level="P3") == "transfer"


def test_p1_and_no_automation_skip_the_question():
    assert human_request_step("I want a human", requests=1, level="P1") == "transfer"
    assert human_request_step("I can't use this chat", requests=0, level="P3") == "transfer"


def test_p1_without_a_human_request_transfers_at_once():
    assert human_request_step("They broke my wheelchair", requests=0, level="P1") == "transfer"


def test_no_request_no_step():
    assert human_request_step("Change my flight", requests=0, level="P3") is None
    assert human_request_step("Change my flight", requests=1, level="P2") is None


# ---------------------------------------------------------------- transfer record


def test_transfer_record_carries_the_context():
    facts = _facts("2024-05-16", "08:00:00")
    facts["done"] = [{"tool": "update_reservation_baggages", "args": {"reservation_id": "ABC123"}}]
    state = {
        "messages_text": ["My suitcase never arrived", "I want a human", "HUMAN"],
        "facts": facts,
        "identity": {"verified_user_id": "mia_li_1"},
    }
    record = transfer_record(
        state["messages_text"],
        state["facts"],
        state["identity"],
        summary="Customer wants a person about a lost bag.",
        reason="second request for a human",
    )
    assert record.department == "baggage"
    assert record.priority == "P2"  # departs within 24 h
    assert record.verified_user == "mia_li_1"
    assert record.reservation_ids == ["ABC123"]
    assert record.tried_so_far == ["update_reservation_baggages ABC123"]
    text = record.render()
    for part in ("P2", "baggage", "mia_li_1", "ABC123", "lost bag", "second request"):
        assert part in text


def test_transfer_record_defaults():
    record = transfer_record([], empty_facts(), {}, summary="", reason="")
    assert (record.department, record.priority) == ("level1_general", "P3")
    assert record.verified_user is None
    assert "nothing tried yet" in record.render()
