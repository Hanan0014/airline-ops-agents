"""Plain-language refusals (T-303): what to tell the customer when a rule blocks an action.

The tools node adds this wording to a BLOCK result, so the agent can refuse politely and name
the rule in words the customer understands, without rule ids or internal jargon.
"""

from __future__ import annotations

from airline_agents.guardrails.policy_numbers import POLICY

PLAIN = {
    # cancellation
    "P-31": "Part of this trip has already been flown, so I can't cancel it here; I'll transfer "
    "you to a colleague who can look at your options.",
    "P-32": "I'm sorry, this booking can't be cancelled for a refund: it was booked more than "
    f"{POLICY.cancel_window_hours} hours ago, none of its flights was cancelled by the airline, it isn't business class "
    "and it has no travel insurance that covers your reason.",
    "P-34": "This reservation has already been cancelled.",
    # compensation
    "P-40": "Compensation is only considered when you ask for it for a delayed or cancelled "
    "flight.",
    "P-41": "I'm sorry, compensation is only available to silver and gold members, travellers "
    "with travel insurance, or business class bookings.",
    "P-42": "For a cancelled flight the compensation is a "
    f"${POLICY.certificate_cancelled} travel certificate per passenger.",
    "P-43": f"For a delayed flight, I can offer a ${POLICY.certificate_delayed} travel certificate "
    "per passenger once your "
    "change or cancellation has been done.",
    "P-44": "I can only offer compensation for a flight that was actually delayed or cancelled, "
    "and I couldn't find one on your reservations.",
    # booking and changes
    "P-20": "Basic economy flights can't be changed. You can upgrade the cabin while keeping "
    "the same flights.",
    # identity and payments
    "ID-01": "I couldn't find that on your account.",
    "ID-05": "To make changes or payments, I need your full name as it appears on the account.",
    "PAY-04": "Travel certificates can only be issued to your own account.",
    "PAY-05": "For your security, refunds can only go back to the original payment method, and "
    "I can't send money to a different card or account. I can transfer you to a colleague.",
}


def plain_refusal(rule_id: str) -> str | None:
    """Customer wording for a (possibly combined, "A+B") rule id; None if there is none."""
    for rule in reversed(rule_id.split("+")):
        if rule in PLAIN:
            return PLAIN[rule]
    return None
