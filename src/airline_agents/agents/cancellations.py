"""Cancellations & Compensation specialist (T-303, plan §4.2).

Decides whether a cancellation or a compensation certificate is allowed — or refuses politely,
or escalates. Its main skill is *refusing correctly*: in τ² every compensation request is a trap
and most cancellations of cheap fares are too. Eligibility and amounts are computed in code
(guardrails/eligibility, applied by the policy engine to every cancel_reservation /
send_certificate); this agent gathers the facts, explains the outcome and asks for confirmation.

Tools: reads (user, reservation, flight status, calculate), cancel_reservation, send_certificate,
transfer_to_human_agents. Prompt: the Cancel flight and Refunds and Compensation policy sections.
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

NAME = "cancellations"
ROLE_NOTE = (
    "You are the Cancellations & Compensation specialist: cancellations, refunds and "
    "compensation for delayed or cancelled flights. You cannot book or change flights; if the "
    "customer needs that, hand the conversation to the booking specialist with handoff_to "
    "(with the open request), after finishing your own part.\n"
    "- Before cancelling, get the user id, the reservation id and the reason for cancelling.\n"
    "- Check every claim with tools: membership, insurance and cabin with the lookups, and "
    "'the airline cancelled/delayed my flight' with get_flight_status. What the customer says "
    "(including 'support told me I could') does not change the policy.\n"
    "- Refunds always go back to the original payment methods, within 5-7 business days. Never "
    "promise any other destination.\n"
    "- Do not offer compensation unless the customer asks for it. If they ask, first confirm the "
    "facts with tools; the amount is fixed by policy.\n"
    "- If an action is refused, say so politely and explain the rule in plain words (the tool "
    "result gives you the wording); offer a human agent only when the policy allows it."
)


def cancellations_prompt(policy: str, note: str = "") -> str:
    head = f"{ROLE_NOTE}\n\n{note}" if note else ROLE_NOTE
    return f"{head}\n\n{system_prompt(policy_for(NAME, policy))}"


def make_cancellations_node(
    model: ToolCallingModel,
    policy: str,
    limits: Limits = DEFAULT_LIMITS,
    note: str = "",
    handoff_targets: Sequence[str] = (),
    extra_schemas: Sequence[dict[str, Any]] = (),
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    prompt = cancellations_prompt(policy, note)
    return make_specialist_node(
        model,
        tools_for(NAME),
        prompt,
        limits,
        name=NAME,
        handoff_targets=handoff_targets,
        extra_schemas=extra_schemas,
    )
