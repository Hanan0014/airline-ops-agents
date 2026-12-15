"""One set of policy numbers for the engine, the refusals and the prompt, checked against τ²'s text."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
from tau2.utils.utils import DATA_DIR

from airline_agents.agents.baseline import system_prompt
from airline_agents.guardrails.eligibility import can_cancel, compensation_amount
from airline_agents.guardrails.policy_engine import Action, Context, amount_usd, check
from airline_agents.guardrails.policy_numbers import (
    POLICY,
    mismatches,
    read_numbers,
    with_numbers,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_policy_engine import facts as policy_facts

TEXT = (Path(DATA_DIR) / "tau2/domains/airline/policy.md").read_text()
SIXTY = dataclasses.replace(POLICY, bag_fee=60)


# ---------------------------------------------------------------- drift: text vs code


def test_the_airlines_policy_text_and_the_code_agree():
    """Fails when τ² ships a policy with other numbers, or ours are changed alone."""
    assert mismatches(TEXT, POLICY) == []


def test_every_number_is_found_in_the_text():
    found = read_numbers(TEXT)
    assert found == dataclasses.asdict(POLICY)


CHANGES = [
    ("2024-05-15 15:00:00", "2024-06-01 09:00:00", "now"),
    ("at most five passengers", "at most six passengers", "max_passengers"),
    ("at most three gift cards", "at most 4 gift cards", "max_gift_cards"),
    ("at most one credit card", "at most two credit card", "max_credit_cards"),
    ("at most one travel certificate", "at most two travel certificate", "max_certificates"),
    ("extra baggage is 50 dollars", "extra baggage is 60 dollars", "bag_fee"),
    ("insurance is 30 dollars", "insurance is 35 dollars", "insurance_fee"),
    ("last 24 hrs", "last 48 hrs", "cancel_window_hours"),
    ("being $100 times", "being $120 times", "certificate_cancelled"),
    ("being $50 times", "being $60 times", "certificate_delayed"),
    ("4 free checked bags for each business", "5 free checked bags for each business", "free_bags"),
]


@pytest.mark.parametrize(("old", "new", "name"), CHANGES)
def test_a_changed_number_in_the_text_is_reported(old, new, name):
    assert old in TEXT
    [problem] = mismatches(TEXT.replace(old, new), POLICY)
    assert name in problem


def test_a_number_that_can_no_longer_be_found_is_reported():
    [problem] = mismatches(TEXT.replace("- Each extra baggage is 50 dollars.\n", ""), POLICY)
    assert "bag_fee" in problem and "not found" in problem


def test_every_number_in_the_config_has_a_drift_case():
    assert {name for _, _, name in CHANGES} == {f.name for f in dataclasses.fields(POLICY)}


# ---------------------------------------------------------------- one change reaches everything


def bags(nonfree):
    return Action(
        "update_reservation_baggages",
        {
            "reservation_id": "ABC123",
            "total_baggages": 10,
            "nonfree_baggages": nonfree,
            "payment_id": "x",
        },
    )


def test_a_60_dollar_bag_fee_reaches_the_engine():
    f = policy_facts()
    old, new = Context(facts=f), Context(facts=f, numbers=SIXTY)
    assert amount_usd(bags(3), new) == amount_usd(bags(3), old) / 50 * 60 > 0
    assert "$50 each" in check(bags(0), old).reason
    assert "$60 each" in check(bags(0), new).reason


def test_a_60_dollar_bag_fee_reaches_the_prompt(monkeypatch):
    monkeypatch.setattr("airline_agents.guardrails.policy_numbers.POLICY", SIXTY)
    prompt = system_prompt(TEXT)
    assert "Each extra baggage is 60 dollars" in prompt
    assert "Each extra baggage is 50 dollars" not in prompt


def test_todays_prompt_is_unchanged():
    """Earlier runs stay comparable: the rendered policy is the original, byte for byte."""
    assert with_numbers(TEXT, POLICY) == TEXT
    assert TEXT in system_prompt(TEXT)


def test_a_policy_without_the_numbers_is_left_alone():
    assert with_numbers("# policy", SIXTY) == "# policy"


def test_every_changed_number_is_rendered_and_read_back():
    changed = dataclasses.replace(
        POLICY,
        now=POLICY.now.replace(day=20),
        max_passengers=6,
        max_gift_cards=2,
        max_credit_cards=2,
        max_certificates=3,
        bag_fee=60,
        insurance_fee=35,
        cancel_window_hours=48,
        certificate_cancelled=120,
        certificate_delayed=70,
        free_bags={t: {c: n + 1 for c, n in b.items()} for t, b in POLICY.free_bags.items()},
    )
    assert mismatches(with_numbers(TEXT, changed), changed) == []


def test_eligibility_follows_the_numbers():
    reservation = {
        "created_at": "2024-05-14T10:00:00",  # 29 hours before the policy clock
        "cabin": "business",
        "flights": [],
        "passengers": [{}, {}],
    }
    economy = {**reservation, "cabin": "economy"}
    longer = dataclasses.replace(POLICY, cancel_window_hours=48, certificate_cancelled=120)
    assert can_cancel(economy, "").blocked
    assert not can_cancel(economy, "", numbers=longer).blocked
    assert compensation_amount({}, reservation, "cancelled") == 200
    assert compensation_amount({}, reservation, "cancelled", numbers=longer) == 240
