"""Telegram approval card (T-307, plan §7): a reviewer decides from a phone.

When the live runtime stores an approval, the reviewer chat (`TELEGRAM_REVIEWER_CHAT_ID`) gets a
card with the action, reservation, amount, passengers, policy rule and reason, the summary the
agent gave the customer, and Approve / Reject buttons. A press goes through the same decision path
as the approval API (`LiveRuntime.decide`); editing the arguments stays an API action, and the card
says how. Whoever decides (button, API or timeout), the card is updated and loses its buttons.

Safety:
- only presses from the reviewer chat count;
- a malformed or repeated press does nothing;
- the card never shows payment-method ids, birth dates, card numbers or emails;
- a Telegram failure never blocks an approval (runtime listeners are isolated).

The Bot API transport is injected (`BotApi`): `TelegramBotApi` (httpx) live, a fake in tests.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

from airline_agents.hitl.approvals import AlreadyDecided, ApprovalRecord
from airline_agents.hitl.runtime import NotPending
from airline_agents.observability.masking import mask_text

log = logging.getLogger(__name__)

BUTTONS = {"approve": "Approve", "reject": "Reject"}
ANSWERS = {"approve": "Approved", "reject": "Rejected"}
_PRESS = re.compile(r"^(approve|reject):(\d+)$")
_PAYMENT_ID = re.compile(r"\b(?:credit_card|gift_card|certificate|paypal)_\d+\b")
MAX_SUMMARY = 600  # Telegram messages are capped at 4,096 characters

Buttons = list[list[tuple[str, str]]]  # rows of (label, callback data)


class BotApi(Protocol):
    def send_message(self, chat_id: int, text: str, buttons: Buttons | None = None) -> int: ...

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None: ...

    def answer_callback(self, callback_id: str, text: str) -> None: ...


def _safe(text: str) -> str:
    return _PAYMENT_ID.sub("<payment method>", mask_text(text))


def render_card(record: ApprovalRecord) -> str:
    """The card text: what the reviewer needs to decide, nothing sensitive."""
    request = record.request
    args = request.get("args") or {}
    lines = [
        f"Approval #{record.id} needs a decision",
        f"Action: {request.get('tool')} ({request.get('agent')} agent)",
    ]
    if args.get("reservation_id"):
        lines.append(f"Reservation: {args['reservation_id']}")
    if request.get("amount") is not None:
        lines.append(f"Amount: ${request['amount']:,.2f}")
    if request.get("passengers"):
        lines.append(f"Passengers: {', '.join(request['passengers'])}")
    lines.append(f"Why: {request.get('rule_id')}: {_safe(str(request.get('reason', '')))}")
    summary = _safe(str(request.get("summary") or "")).strip()
    if summary:
        if len(summary) > MAX_SUMMARY:
            summary = summary[:MAX_SUMMARY] + "…"
        lines += ["", "What the agent told the customer:", f'"{summary}"']
    others = [a for a in request.get("alternatives", []) if a not in ("approve", "reject")]
    if others:
        lines.append(f"Other options: {', '.join(others)}")
    lines += [
        "",
        f"To edit the arguments, use the approval API: POST /approvals/{record.id}/decision",
    ]
    return "\n".join(lines)


def render_outcome(record: ApprovalRecord) -> str:
    who = f" by {record.reviewer}" if record.reviewer else ""
    reason = f" ({_safe(record.reason)})" if record.reason else ""
    return (
        f"{render_card(record)}\n\nDecision: {record.status.upper().replace('_', ' ')}{who}{reason}"
    )


class TelegramChannel:
    """An approval listener for the reviewer chat, plus the handler for its button presses."""

    def __init__(self, api: BotApi, chat_id: int) -> None:
        self.api = api
        self.chat_id = int(chat_id)
        self._cards: dict[int, int] = {}  # approval id -> message id (lost on restart: see below)

    # ------------------------------------------------------------ runtime listener

    def approval_created(self, record: ApprovalRecord) -> None:
        buttons = [[(BUTTONS[d], f"{d}:{record.id}") for d in ("approve", "reject")]]
        self._cards[record.id] = self.api.send_message(self.chat_id, render_card(record), buttons)

    def approval_decided(self, record: ApprovalRecord) -> None:
        message_id = self._cards.pop(record.id, None)
        if message_id is None:  # card sent before a restart: post the outcome instead
            self.api.send_message(self.chat_id, render_outcome(record))
        else:
            self.api.edit_message(self.chat_id, message_id, render_outcome(record))

    # ------------------------------------------------------------ button presses

    def handle_update(self, update: dict[str, Any], runtime: Any) -> None:
        press = update.get("callback_query")
        if not isinstance(press, dict):
            return  # plain messages are ignored
        callback_id = str(press.get("id", ""))
        chat = ((press.get("message") or {}).get("chat") or {}).get("id")
        if chat != self.chat_id:
            log.warning("telegram press from chat %s refused", chat)
            self.api.answer_callback(callback_id, "Not allowed from this chat.")
            return
        match = _PRESS.match(str(press.get("data", "")))
        if not match:
            self.api.answer_callback(callback_id, "Unknown action.")
            return
        decision, approval_id = match.group(1), int(match.group(2))
        user = press.get("from") or {}
        handle = f"@{user['username']}" if user.get("username") else user.get("first_name", "")
        reviewer = f"telegram:{handle or user.get('id', '?')}"
        try:
            runtime.decide(
                approval_id, decision, reviewer=reviewer, reason=f"{decision} in Telegram"
            )
        except KeyError:
            self.api.answer_callback(callback_id, "No such approval.")
            return
        except (AlreadyDecided, NotPending):
            current = runtime.approvals.get(approval_id)
            status = current.status if current else "unknown"
            self.api.answer_callback(callback_id, f"Already decided: {status}.")
            return
        self.api.answer_callback(callback_id, ANSWERS[decision])
