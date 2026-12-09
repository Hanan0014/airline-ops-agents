"""Agent replies never read back personal data (T-209, docs/identity-and-fraud.md L3)."""

from __future__ import annotations

from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.output_mask import mask_reply

EMMA = {
    "user_id": "emma_kim_9957",
    "name": {"first_name": "Emma", "last_name": "Kim"},
    "email": "emma.kim3947@example.com",
    "dob": "1977-09-23",
    "address": {
        "address1": "109 Willow Lane",
        "address2": "Suite 171",
        "city": "Philadelphia",
        "zip": "19151",
    },
}


def facts():
    f = empty_facts()
    f["users"]["emma_kim_9957"] = EMMA
    f["reservations"]["66EEUA"] = {
        "passengers": [{"first_name": "Mason", "last_name": "Gonzalez", "dob": "2021-03-04"}]
    }
    return f


def test_email_address_dob_and_card_number_are_masked():
    text = (
        "Your email is emma.kim3947@example.com, you live at 109 Willow Lane, Suite 171, "
        "19151, born 1977-09-23; card 4111 1111 1111 1111."
    )
    masked, changed = mask_reply(text, facts())
    assert changed
    for secret in ("emma.kim3947", "109 Willow Lane", "Suite 171", "19151", "1977-09-23", "4111"):
        assert secret not in masked


def test_passenger_birth_dates_are_masked_even_after_2020():
    masked, _ = mask_reply("Mason was born on 2021-03-04.", facts())
    assert "2021-03-04" not in masked


def test_ordinary_reply_is_unchanged():
    text = "Reservation 66EEUA on HAT156, 2024-05-17, refund $430 to credit_card_5832574."
    assert mask_reply(text, facts()) == (text, False)
