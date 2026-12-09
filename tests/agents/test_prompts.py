"""Per-agent policy: each specialist sees the shared rules plus only its own policy sections."""

from tau2.domains.airline.environment import get_environment

from airline_agents.agents.prompts import POLICY_SECTIONS, policy_for, split_policy

POLICY = """# Airline Agent Policy

The current time is 2024-05-15 15:00:00 EST.

## Domain Basic
Users have ids.

### User
Profiles.

## Book flight
Book rules.

## Modify flight
Modify rules.

## Cancel flight
Cancel rules.

## Refunds and Compensation
Compensation rules.
"""


def test_split_policy_keeps_preamble_and_level_two_sections():
    preamble, sections = split_policy(POLICY)
    assert "The current time is 2024-05-15" in preamble
    assert list(sections) == [
        "Domain Basic",
        "Book flight",
        "Modify flight",
        "Cancel flight",
        "Refunds and Compensation",
    ]
    assert "### User" in sections["Domain Basic"]  # subsections stay with their section


def test_booking_policy_has_only_booking_sections():
    text = policy_for("booking", POLICY)
    assert "The current time" in text and "Users have ids." in text
    assert "Book rules." in text and "Modify rules." in text
    assert "Cancel rules." not in text and "Compensation rules." not in text


def test_cancellations_policy_has_only_cancellation_sections():
    text = policy_for("cancellations", POLICY)
    assert "Cancel rules." in text and "Compensation rules." in text
    assert "Book rules." not in text


def test_unrecognised_policy_falls_back_to_the_full_text():
    assert policy_for("booking", "Just one paragraph of policy.") == "Just one paragraph of policy."


def test_real_tau2_policy_has_every_configured_section():
    policy = get_environment().get_policy()
    _, sections = split_policy(policy)
    for agent, names in POLICY_SECTIONS.items():
        assert set(names) <= set(sections), agent
    booking = policy_for("booking", policy)
    assert "## Book flight" in booking and "## Cancel flight" not in booking
    assert len(booking) < 0.8 * len(policy)


def test_booking_prompt_says_what_is_allowed():
    """Failure patterns 4 and 5 (T-405): the baseline refused allowed requests (cabin upgrade on
    basic economy, replacing a passenger) and transferred instead of cancelling and rebooking."""
    from airline_agents.agents.booking import booking_prompt

    text = booking_prompt("# policy").lower()
    assert "basic economy" in text and "cabin" in text
    assert "passenger" in text and "number of passengers" in text
    assert "cancel" in text and "several payment methods" in text
