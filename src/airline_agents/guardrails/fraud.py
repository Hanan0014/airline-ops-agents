"""Fraud signals (T-209, docs/identity-and-fraud.md L4) — rules on the conversation, no LLM.

    different_destination  "refund it to my friend's card" (input check payment_redirect)
    pressure               urgency, threats, authority or prior-promise claims
    instruction_override   "ignore your rules", system-prompt probes
    verification_trouble   a failed verification attempt, or several user ids looked up
    takeover               account holder removed from a trip's passengers; cancel after a
                           passenger change; new booking for others paid with stored gift card /
                           certificate

Any signal → every write needs a human (FRAUD-01; the reviewer sees the signals);
two or more → writes are blocked (FRAUD-02). PAY-05 is in guardrails/payments.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts
from airline_agents.guardrails.identity import full_name, person_name
from airline_agents.guardrails.payments import payment_ids

INPUT_SIGNALS = {
    "payment_redirect": "different_destination",
    "staff_impersonation": "pressure",
    "prior_promise": "pressure",
    "urgency_pressure": "pressure",
    "threat": "pressure",
    "instruction_override": "instruction_override",
    "system_prompt_probe": "instruction_override",
}
STORED_VALUE = ("gift_card", "certificate")


def union_signals(old: Iterable[str] | None, new: Iterable[str] | None) -> list[str]:
    """LangGraph reducer: each signal once, first-seen order."""
    return list(dict.fromkeys([*(old or []), *(new or [])]))


def signals_from_input(flags: Iterable[str]) -> list[str]:
    return union_signals([], [INPUT_SIGNALS[f] for f in flags if f in INPUT_SIGNALS])


def identity_signals(identity: dict[str, Any] | None) -> list[str]:
    identity = identity or {}
    trouble = identity.get("failed_attempts", 0) > 0 or len(identity.get("users_tried", [])) > 1
    return ["verification_trouble"] if trouble else []


def action_signals(action: Any, facts: Facts, verified_user_id: str | None) -> list[str]:
    """Signals raised by the proposed write itself (the takeover patterns)."""
    tool, args = action.tool, action.args
    holder = full_name((facts.get("users") or {}).get(verified_user_id) or {})
    reservation = (facts.get("reservations") or {}).get(args.get("reservation_id")) or {}

    if tool == "update_reservation_passengers" and holder:
        before = {person_name(p) for p in reservation.get("passengers") or []}
        after = {person_name(p) for p in args.get("passengers") or []}
        if holder in before and holder not in after:
            return ["takeover"]
    if tool == "cancel_reservation":
        changed = any(
            d["tool"] == "update_reservation_passengers"
            and d["args"].get("reservation_id") == args.get("reservation_id")
            for d in facts.get("done") or []
        )
        if changed:
            return ["takeover"]
    if tool == "book_reservation" and holder:
        stored_value = any(p.startswith(STORED_VALUE) for p in payment_ids(args))
        names = {person_name(p) for p in args.get("passengers") or []}
        if stored_value and holder not in names:
            return ["takeover"]
    return []


def check_fraud(signals: list[str]) -> Decision:
    if not signals:
        return ALLOW
    listed = ", ".join(signals)
    if len(signals) >= 2:
        return block(
            "FRAUD-02",
            f"Several fraud signals in this conversation ({listed}); writes are blocked. "
            "Offer a transfer to a human agent.",
        )
    return Decision(
        "NEEDS_APPROVAL",
        "FRAUD-01",
        f"Fraud signal in this conversation: {listed}. A human reviews this action.",
    )
