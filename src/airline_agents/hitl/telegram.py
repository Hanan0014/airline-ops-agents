"""Telegram approval card (T-307, plan §7): a reviewer decides from a phone.

When the live runtime stores an approval, the reviewer chat (`TELEGRAM_REVIEWER_CHAT_ID`) gets a
card with the action, reservation, amount, passengers, policy rule and reason, the summary the
agent gave the customer, and Approve / Reject buttons. A press goes through the same decision path
as the approval API (`LiveRuntime.decide`); editing the arguments stays an API action, and the card
says how. Whoever decides (button, API or timeout), the card is updated and loses its buttons.
The card starts with the conversation's priority (T-612). A P1 transfer sends an alert to the
same chat at once (`transfer_created`); other transfers send nothing here.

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

import httpx

from airline_agents.guardrails.escalation_rules import DEPARTMENT_NAMES, PRIORITY_NAMES
from airline_agents.hitl.approvals import AlreadyDecidedError, ApprovalRecord
from airline_agents.hitl.runtime import NotPendingError
from airline_agents.observability.masking import mask_text

log = logging.getLogger(__name__)

BUTTONS = {"approve": "Approve", "reject": "Reject"}
ANSWERS = {"approve": "Approving…", "reject": "Rejecting…"}  # the outcome shows on the card
_PRESS = re.compile(r"^(approve|reject):(\d+)$")
_PAYMENT_ID = re.compile(r"\b(?:credit_card|gift_card|certificate|paypal)_\d+\b")
MAX_SUMMARY = 600  # Telegram messages are capped at 4,096 characters

Buttons = list[list[tuple[str, str]]]  # rows of (label, callback data)


class BotApi(Protocol):
    def send_message(self, chat_id: int, text: str, buttons: Buttons | None = None) -> int: ...

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None: ...

    def answer_callback(self, callback_id: str, text: str) -> None: ...

    def get_updates(self, offset: int | None, timeout: int = 25) -> list[dict[str, Any]]: ...


def _safe(text: str) -> str:
    return _PAYMENT_ID.sub("<payment method>", mask_text(text))


def render_card(record: ApprovalRecord) -> str:
    """The card text: what the reviewer needs to decide, nothing sensitive."""
    request = record.request
    args = request.get("args") or {}
    level = request.get("priority")
    head = f"Approval #{record.id} needs a decision"
    lines = [f"[{level} {PRIORITY_NAMES[level]}] {head}" if level in PRIORITY_NAMES else head]
    if level in PRIORITY_NAMES and request.get("priority_reason"):
        lines.append(f"Priority: {level} ({request['priority_reason']})")
    lines.append(f"Action: {request.get('tool')} ({request.get('agent')} agent)")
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


def render_transfer(thread_id: str, record: dict[str, Any]) -> str:
    """The alert for a transfer (T-612): who takes it, how urgent, and the context."""
    level = record.get("priority", "P3")
    dept = record.get("department", "level1_general")
    lines = [
        f"[{level} {PRIORITY_NAMES.get(level, '')}] Transfer to {DEPARTMENT_NAMES.get(dept, dept)}",
        f"Conversation: {thread_id}",
        f"Why: {_safe(str(record.get('reason', '')))}",
    ]
    if record.get("priority_reason"):
        lines.append(f"Priority: {level} ({record['priority_reason']})")
    lines.append(f"Verified user: {record.get('verified_user') or 'not verified'}")
    if record.get("reservation_ids"):
        lines.append(f"Reservations: {', '.join(record['reservation_ids'])}")
    tried = record.get("tried_so_far") or []
    lines.append(f"Tried: {'; '.join(tried) if tried else 'nothing yet'}")
    summary = _safe(str(record.get("summary") or "")).strip()
    if summary:
        lines += ["", f'Agent summary: "{summary[:MAX_SUMMARY]}"']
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

    def transfer_created(self, thread_id: str, record: dict[str, Any]) -> None:
        """P1 transfers alert the chat at once (T-612); the others go to the normal queue."""
        if record.get("priority") == "P1":
            self.api.send_message(self.chat_id, render_transfer(thread_id, record))

    # ------------------------------------------------------------ button presses

    def poll_once(self, runtime: Any, offset: int | None, timeout: int = 25) -> int | None:
        """Fetch and handle new updates; returns the next offset. A bad update is logged and
        skipped (its offset still moves on), so it cannot block the presses after it."""
        for update in self.api.get_updates(offset, timeout):
            offset = int(update["update_id"]) + 1
            try:
                self.handle_update(update, runtime)
            except Exception:
                log.exception("telegram update %s failed", update.get("update_id"))
        return offset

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
        record = runtime.approvals.get(approval_id)
        if record is None:
            self.api.answer_callback(callback_id, "No such approval.")
            return
        # Answer before deciding: Telegram expires an unanswered press after ~15 s, and the
        # decision resumes the agent (an LLM call). The outcome then shows on the card.
        if record.status == "pending":
            self.api.answer_callback(callback_id, ANSWERS[decision])
        else:
            self.api.answer_callback(callback_id, f"Already decided: {record.status}.")
        try:  # also for a decided one: finishes it if its run did not resume
            runtime.decide(
                approval_id, decision, reviewer=reviewer, reason=f"{decision} in Telegram"
            )
        except (KeyError, AlreadyDecidedError, NotPendingError):
            if record.status != "pending":
                return  # already told
            current = runtime.approvals.get(approval_id)
            status = current.status if current else "unknown"
            self.api.send_message(
                self.chat_id,
                f"Approval #{approval_id}: already {status} elsewhere; your {decision} was not "
                "used.",
            )


# ---------------------------------------------------------------- the live Bot API client

API_URL = "https://api.telegram.org"
_LOGGERS = ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2")


class TelegramError(Exception):
    """A Bot API call failed. Never carries the bot token (it is part of every URL)."""


class _RedactToken(logging.Filter):
    def __init__(self, token: str) -> None:
        super().__init__()
        self.token = token

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if self.token in message:
            record.msg, record.args = message.replace(self.token, "<bot-token>"), ()
        return True


class TelegramBotApi:
    """The four Bot API methods the approval card needs, over httpx (sync, like the runtime)."""

    def __init__(
        self, token: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 35.0
    ) -> None:
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is empty")
        self._client = httpx.Client(
            base_url=f"{API_URL}/bot{token}/", transport=transport, timeout=timeout
        )
        redact = _RedactToken(token)
        for name in _LOGGERS:
            logging.getLogger(name).addFilter(redact)

    def _call(self, method: str, payload: dict[str, Any]) -> Any:
        try:
            response = self._client.post(method, json=payload)
            data = response.json()
        except (httpx.HTTPError, ValueError):
            # The httpx error text contains the URL, i.e. the token: raise without it or its chain.
            raise TelegramError(f"Telegram {method} failed: network or response error") from None
        if not data.get("ok"):
            description = str(data.get("description", "no description"))
            raise TelegramError(f"Telegram {method} failed ({response.status_code}): {description}")
        return data.get("result")

    def send_message(self, chat_id: int, text: str, buttons: Buttons | None = None) -> int:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if buttons:
            payload["reply_markup"] = {
                "inline_keyboard": [
                    [{"text": label, "callback_data": data} for label, data in row]
                    for row in buttons
                ]
            }
        return int(self._call("sendMessage", payload)["message_id"])

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        # No reply_markup: Telegram drops the buttons, so a decided card cannot be pressed again.
        self._call("editMessageText", {"chat_id": chat_id, "message_id": message_id, "text": text})

    def answer_callback(self, callback_id: str, text: str) -> None:
        self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})

    def get_updates(self, offset: int | None, timeout: int = 25) -> list[dict[str, Any]]:
        """Long poll for button presses (no public URL or webhook needed)."""
        payload = {"offset": offset, "timeout": timeout, "allowed_updates": ["callback_query"]}
        return list(self._call("getUpdates", payload) or [])
