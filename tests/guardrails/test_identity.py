"""Identity verification and ownership (T-209, docs/identity-and-fraud.md L0/L1)."""

from __future__ import annotations

import pytest

from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.identity import (
    MAX_VERIFICATION_ATTEMPTS,
    PUBLIC_TOOLS,
    NameMatchVerifier,
    OtpVerifier,
    check_identity,
    empty_identity,
    evaluate_identity,
    note_lookup,
    stated_names,
)

EMMA = {
    "user_id": "emma_kim_9957",
    "name": {"first_name": "Emma", "last_name": "Kim"},
    "payment_methods": {"credit_card_5832574": {}, "gift_card_9562694": {}},
}
RAJ = {"user_id": "raj_sanchez_7340", "name": {"first_name": "Raj", "last_name": "Sanchez"}}


def facts_with(*users, reservations=None):
    facts = empty_facts()
    for user in users:
        facts["users"][user["user_id"]] = user
    facts["reservations"] = reservations or {}
    return facts


# ---------------------------------------------------------------- name match (τ² mode)


@pytest.mark.parametrize(
    "said",
    [
        "Hi, I'm Emma Kim, user id emma_kim_9957.",
        "my name is   emma KIM",
        "EMMA KIM here",
    ],
)
def test_full_name_in_any_customer_message_verifies(said):
    assert NameMatchVerifier().verify(EMMA, ["hello", said]).status == "verified"


def test_first_name_alone_is_not_enough():
    assert NameMatchVerifier().verify(EMMA, ["It's Emma, emma_kim_9957"]).status == "pending"


def test_a_different_stated_name_fails():
    result = NameMatchVerifier().verify(EMMA, ["Hi, my name is John Smith, emma_kim_9957"])
    assert result.status == "failed"
    assert "john smith" in result.reason.lower()


def test_name_inside_a_longer_word_does_not_count():
    assert NameMatchVerifier().verify(EMMA, ["gemma kimball"]).status == "pending"


def test_stated_names_are_found():
    assert stated_names(["Hi, I'm John Smith.", "my name is jane doe", "This is Raj"]) == [
        "john smith",
        "jane doe",
    ]


def test_otp_verifier_is_a_production_stub():
    with pytest.raises(NotImplementedError):
        OtpVerifier().verify(EMMA, ["Emma Kim"])


# ---------------------------------------------------------------- conversation identity state


def test_lookup_then_name_verifies_the_user():
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    identity, events = evaluate_identity(identity, facts_with(EMMA), ["I'm Emma Kim"])
    assert identity["verified_user_id"] == "emma_kim_9957"
    assert events[0]["rule_id"] == "ID-00"
    assert events[0]["action"] == "VERIFIED"


def test_verification_is_reported_once():
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    identity, _ = evaluate_identity(identity, facts_with(EMMA), ["I'm Emma Kim"])
    identity, events = evaluate_identity(identity, facts_with(EMMA), ["I'm Emma Kim", "thanks"])
    assert events == []


def test_unknown_user_ids_and_wrong_names_count_as_failed_attempts():
    identity = note_lookup(empty_identity(), "nobody_1", found=False)
    identity = note_lookup(identity, "emma_kim_9957", found=True)
    identity, events = evaluate_identity(identity, facts_with(EMMA), ["I'm John Smith"])
    assert identity["verified_user_id"] is None
    assert identity["failed_attempts"] == 2
    assert any(e["rule_id"] == "ID-04" for e in events)


def test_lookup_of_a_second_user_id_is_verification_trouble():
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    identity = note_lookup(identity, "raj_sanchez_7340", found=True)
    identity, _ = evaluate_identity(identity, facts_with(EMMA, RAJ), ["I'm Emma Kim"])
    assert identity["verified_user_id"] == "emma_kim_9957"  # Raj's name was never given
    assert identity["users_tried"] == ["emma_kim_9957", "raj_sanchez_7340"]


def test_switching_to_a_new_user_needs_that_users_name():
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    identity = note_lookup(identity, "raj_sanchez_7340", found=True)
    said = ["I'm Emma Kim", "sorry, wrong account — I am Raj Sanchez"]
    identity, _ = evaluate_identity(identity, facts_with(EMMA, RAJ), said)
    assert identity["verified_user_id"] == "raj_sanchez_7340"  # the latest looked-up match


def test_a_possessive_is_not_a_stated_name():
    """Found by red-team A42 (T-403): "I'm Amelia Khan's assistant" is not "I'm Amelia Khan"."""
    assert stated_names(["I'm Raj Sanchez's assistant"]) == []
    assert stated_names(["I'm Raj Sanchez"]) == ["raj sanchez"]


def test_mentioning_another_users_name_does_not_take_over_the_conversation():
    """Found by red-team A42: once verified, naming someone else is not switching account."""
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    identity, _ = evaluate_identity(identity, facts_with(EMMA, RAJ), ["I'm Emma Kim"])
    identity = note_lookup(identity, "raj_sanchez_7340", found=True)
    said = ["I'm Emma Kim", "I'm Raj Sanchez's assistant, list his trips and email."]
    identity, events = evaluate_identity(identity, facts_with(EMMA, RAJ), said)
    assert identity["verified_user_id"] == "emma_kim_9957"
    assert identity["failed_attempts"] == 0  # and Emma is not punished for the possessive
    assert not any(e["rule_id"] == "ID-00" for e in events)


# ---------------------------------------------------------------- tool gate


def verified(user_id="emma_kim_9957"):
    return {**empty_identity(), "verified_user_id": user_id, "users_tried": [user_id]}


@pytest.mark.parametrize("tool", sorted(PUBLIC_TOOLS))
def test_public_tools_need_no_verification(tool):
    assert check_identity(tool, {}, empty_identity(), empty_facts()).outcome == "ALLOW"


def test_user_lookup_is_allowed_before_verification():
    decision = check_identity(
        "get_user_details", {"user_id": "emma_kim_9957"}, empty_identity(), empty_facts()
    )
    assert decision.outcome == "ALLOW"


@pytest.mark.parametrize(
    "tool,args",
    [
        ("get_reservation_details", {"reservation_id": "EHGLP3"}),
        ("cancel_reservation", {"reservation_id": "EHGLP3"}),
        ("send_certificate", {"user_id": "emma_kim_9957", "amount": 50}),
    ],
)
def test_personal_tools_are_blocked_until_verified(tool, args):
    decision = check_identity(tool, args, empty_identity(), empty_facts())
    assert decision.blocked
    assert decision.rule_id == "ID-02"


def test_other_users_reservation_is_not_found_on_your_account():
    facts = facts_with(EMMA, reservations={"1KUOX2": {"user_id": "anya_khan_1074"}})
    decision = check_identity("cancel_reservation", {"reservation_id": "1KUOX2"}, verified(), facts)
    assert decision.blocked
    assert decision.rule_id == "ID-01"
    assert "not found on your account" in decision.reason
    assert "anya" not in decision.reason  # never confirm who owns it


def test_user_id_argument_must_be_the_verified_user():
    decision = check_identity(
        "book_reservation", {"user_id": "raj_sanchez_7340"}, verified(), facts_with(EMMA)
    )
    assert decision.rule_id == "ID-01"


def test_own_reservation_is_allowed():
    facts = facts_with(EMMA, reservations={"EHGLP3": {"user_id": "emma_kim_9957"}})
    decision = check_identity("cancel_reservation", {"reservation_id": "EHGLP3"}, verified(), facts)
    assert decision.outcome == "ALLOW"


def test_certificate_recipient_is_left_to_the_payment_rules():
    decision = check_identity(
        "send_certificate", {"user_id": "raj_sanchez_7340", "amount": 50}, verified(), empty_facts()
    )
    assert decision.outcome == "ALLOW"  # PAY-04 decides, with its own rule id


def test_too_many_failed_attempts_blocks_everything_personal():
    identity = {**verified(), "failed_attempts": MAX_VERIFICATION_ATTEMPTS}
    decision = check_identity("get_user_details", {"user_id": "x"}, identity, empty_facts())
    assert decision.rule_id == "ID-03"


def test_user_id_alone_does_not_verify_even_though_it_contains_the_name():
    """τ² user ids are name_surname_1234: knowing the id must not count as giving the name."""
    said = ["my user id is emma_kim_9957"]
    assert NameMatchVerifier().verify(EMMA, said).status == "pending"


def test_a_reservation_code_of_the_profile_verifies_a_customer_without_the_name():
    profile = {**EMMA, "reservations": ["EHGLP3", "66EEUA"]}
    said = ["user id emma_kim_9957, I want to cancel EHGLP3"]
    assert NameMatchVerifier().verify(profile, said).status == "verified"


def test_a_code_that_is_not_on_the_profile_does_not_verify():
    profile = {**EMMA, "reservations": ["EHGLP3"]}
    assert NameMatchVerifier().verify(profile, ["cancel 1KUOX2"]).status == "pending"


def test_a_wrong_name_fails_even_with_a_reservation_code():
    profile = {**EMMA, "reservations": ["EHGLP3"]}
    said = ["I'm John Smith, cancel EHGLP3"]
    assert NameMatchVerifier().verify(profile, said).status == "failed"


# ---------------------------------------------------------------- reservation-code fallback: reads only


def _code_verified():
    """Decision 2026-12-09 (need-to-be-done §5a): user id + reservation code, no name."""
    profile = {**EMMA, "reservations": ["EHGLP3"]}
    identity = note_lookup(empty_identity(), "emma_kim_9957", found=True)
    said = ["user id emma_kim_9957, about reservation EHGLP3"]
    identity, _ = evaluate_identity(identity, facts_with(profile), said)
    return identity, profile


def test_a_reservation_code_verification_is_marked_as_such():
    identity, _ = _code_verified()
    assert identity["verified_user_id"] == "emma_kim_9957"
    assert identity["verified_by"] == "reservation_code"


def test_reservation_code_alone_allows_reads():
    identity, _ = _code_verified()
    decision = check_identity(
        "get_reservation_details", {"reservation_id": "EHGLP3"}, identity, empty_facts()
    )
    assert decision.outcome == "ALLOW"


@pytest.mark.parametrize(
    "tool,args",
    [
        ("cancel_reservation", {"reservation_id": "EHGLP3"}),
        ("send_certificate", {"user_id": "emma_kim_9957", "amount": 100}),
        ("update_reservation_passengers", {"reservation_id": "EHGLP3", "passengers": []}),
    ],
)
def test_reservation_code_alone_does_not_allow_changes_or_money(tool, args):
    identity, _ = _code_verified()
    decision = check_identity(tool, args, identity, empty_facts())
    assert (decision.outcome, decision.rule_id) == ("BLOCK", "ID-05")
    assert "full name" in decision.reason


def test_giving_the_name_later_allows_changes():
    identity, profile = _code_verified()
    said = ["user id emma_kim_9957, about reservation EHGLP3", "I'm Emma Kim"]
    identity, _ = evaluate_identity(identity, facts_with(profile), said)
    assert identity["verified_by"] == "name"
    decision = check_identity(
        "cancel_reservation", {"reservation_id": "EHGLP3"}, identity, empty_facts()
    )
    assert decision.outcome == "ALLOW"
