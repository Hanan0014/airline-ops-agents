"""Confirmation gate (P-02), in code rather than the prompt.

A write runs only if
1. the customer's latest message is an explicit yes, and
2. the agent's last message to the customer before it spelled out the exact action: what (a
   word for the action), the reservation, the amount when it is known in advance, and the
   payment method when one is used.

Lookups between the "yes" and the write are fine; one summary can cover several actions.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts
from airline_agents.guardrails.policy_engine import Action, Context, amount_usd

_NO = re.compile(r"^\W*(no|nope|not|don'?t|do not|wait|hold on|stop|cancel that)\b", re.IGNORECASE)
_YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|confirm\w*|correct|absolutely|definitely|go ahead|"
    r"proceed|please do|do it|sounds good|that'?s (right|fine|correct)|affirmative)\b",
    re.IGNORECASE,
)

ACTION_WORDS = {
    "book_reservation": ("book", "reserv", "purchase"),
    "update_reservation_flights": ("flight", "change", "cabin", "upgrade", "downgrade", "move"),
    "update_reservation_baggages": ("bag", "luggage", "suitcase"),
    "update_reservation_passengers": ("passenger", "name", "date of birth", "traveler"),
    "cancel_reservation": ("cancel",),
    "send_certificate": ("certificate", "voucher", "compensat"),
}
PAYMENT_WORDS = {
    "credit_card": ("credit card", "card"),
    "gift_card": ("gift card",),
    "certificate": ("certificate",),
}


def is_explicit_yes(text: str) -> bool:
    return bool(text) and not _NO.search(text) and bool(_YES.search(text))


def confirmation_gate(action: Action, messages: Sequence[BaseMessage], facts: Facts) -> Decision:
    customer_at = _last_index(messages, HumanMessage)
    if customer_at is None:
        return _ask(action, ["a summary of the action", "the customer's yes"])
    answer = _text(messages[customer_at])
    summary = next(
        (
            _text(m)
            for m in reversed(messages[:customer_at])
            if isinstance(m, AIMessage) and _text(m) and not m.tool_calls
        ),
        "",
    )
    missing = _missing(action, summary, facts)
    if not is_explicit_yes(answer):
        missing.append("the customer's explicit yes")
    return _ask(action, missing) if missing else ALLOW


def _missing(action: Action, summary: str, facts: Facts) -> list[str]:
    text = summary.lower()
    if not text:
        return ["a summary of the action"]
    missing = []
    words = ACTION_WORDS.get(action.tool, ())
    if words and not any(w in text for w in words):
        missing.append(f"what will be done ({action.tool.replace('_', ' ')})")
    rid = action.args.get("reservation_id")
    if rid and rid.lower() not in text:
        missing.append(f"reservation {rid}")
    amount = amount_usd(action, Context(facts=facts))
    if amount and not _mentions_amount(text, amount):
        missing.append(f"the amount (${amount:,.2f})".replace(".00)", ")"))
    for payment_id in _payment_ids(action):
        if not _mentions_payment(text, payment_id, facts, action):
            missing.append(f"the payment method ({payment_id})")
    return missing


def _ask(action: Action, missing: list[str]) -> Decision:
    return block(
        "P-02",
        f"Before calling {action.tool}, tell the customer exactly what will happen and get an "
        f"explicit yes. Missing: {', '.join(missing)}.",
    )


def _mentions_amount(text: str, amount: float) -> bool:
    forms = {f"{amount:g}", f"{amount:,.0f}", f"{amount:.2f}", f"{amount:,.2f}"}
    return any(re.search(rf"(?<![\d.,]){re.escape(f)}(?![\d])", text) for f in forms)


def _payment_ids(action: Action) -> list[str]:
    if "payment_id" in action.args:
        return [action.args["payment_id"]]
    return [p["payment_id"] for p in action.args.get("payment_methods", []) if "payment_id" in p]


def _mentions_payment(text: str, payment_id: str, facts: Facts, action: Action) -> bool:
    if payment_id.lower() in text:
        return True
    method = _method(payment_id, facts, action) or {}
    last_four = method.get("last_four")
    if last_four and last_four in text:
        return True
    source = method.get("source") or payment_id.rsplit("_", 1)[0]
    return any(word in text for word in PAYMENT_WORDS.get(source, ()))


def _method(payment_id: str, facts: Facts, action: Action) -> dict[str, Any] | None:
    for user in facts["users"].values():
        method = (user.get("payment_methods") or {}).get(payment_id)
        if method:
            return method
    return None


def _last_index(messages: Sequence[BaseMessage], kind: type) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], kind):
            return i
    return None


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
