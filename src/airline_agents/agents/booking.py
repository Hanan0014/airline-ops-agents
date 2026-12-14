"""Booking & Changes specialist (plan §4.2): book, change flights/cabin, bags, passengers.

A ReAct step over its own tools only (reads + book/update writes; no cancel, no certificates),
with the booking sections of the policy and the shared working rules. It runs inside the
multi-agent graph (agents/graph.py), which loops it with the tools node until it replies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from airline_agents.agents.baseline import system_prompt
from airline_agents.agents.prompts import policy_for
from airline_agents.agents.roles import tools_for
from airline_agents.agents.specialist import (
    DEFAULT_LIMITS,
    Limits,
    ToolCallingModel,
    make_specialist_node,
)

NAME = "booking"
ROLE_NOTE = (
    "You are the Booking & Changes specialist: new bookings, flight/date/cabin changes, "
    "checked bags and passenger updates. You cannot cancel reservations, refund or send "
    "certificates; if the customer needs that, hand the conversation to the cancellations "
    "specialist with handoff_to (with the open request), after finishing your own part.\n\n"
    # T-405, failure patterns 4 and 5: allowed requests the baseline refused or transferred.
    "Allowed, even where a nearby rule forbids something else:\n"
    "- The cabin can be changed on any reservation, basic economy included, as long as the "
    "flights stay the same (basic economy only forbids changing the flights).\n"
    "- A passenger's name and date of birth can be updated, including replacing one traveller "
    "with another; only the number of passengers cannot change.\n"
    "- A flight change takes one payment method. If the customer wants to pay with several "
    "payment methods (certificate, gift cards, card), offer to cancel the reservation (the "
    "cancellations specialist checks it is allowed) and book it again with those methods, "
    "instead of transferring to a human.\n\n"
    # Failure pattern 3: the cheapest / fastest option picked by comparing results in its head.
    "When the customer asks for the cheapest, fastest or earliest option, search direct and "
    "one-stop flights, then call rank_flights and offer its first option; do not compare the "
    "results yourself."
)


def booking_prompt(policy: str, note: str = "") -> str:
    head = f"{ROLE_NOTE}\n\n{note}" if note else ROLE_NOTE
    return f"{head}\n\n{system_prompt(policy_for(NAME, policy))}"


def make_booking_node(
    model: ToolCallingModel,
    policy: str,
    limits: Limits = DEFAULT_LIMITS,
    note: str = "",
    handoff_targets: Sequence[str] = (),
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    prompt = booking_prompt(policy, note)
    return make_specialist_node(
        model,
        tools_for(NAME),
        prompt,
        limits,
        name=NAME,
        handoff_targets=handoff_targets,
        extra_schemas=extra_schemas,
    )
