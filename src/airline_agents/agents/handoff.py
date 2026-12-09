"""Specialist ⇄ specialist handoffs (T-304, docs/architecture.md §3).

A specialist calls the internal tool `handoff_to(agent, reason, open_request)` — handled inside
our graph, never sent to τ² — when the customer needs the other specialist (e.g. τ² train tasks
7, 14, 23: cancel one reservation, change or book another). The conversation moves in the same
turn; the customer does not notice.

What the receiving agent is told is a `HandoffContext` built **in code** from the conversation
state (verified user, looked-up reservations, writes already done) plus the model's own
`reason` / `open_request`, so known facts cannot be dropped or invented. Its prompt says not to
ask for them again; `reasked_known_info` checks transcripts for that.

At most `MAX_HANDOFFS_PER_TURN` specialist handoffs per customer message (no ping-pong).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError

HANDOFF_TOOL = "handoff_to"
MAX_HANDOFFS_PER_TURN = 2


class HandoffArgs(BaseModel):
    agent: str = Field(description="The specialist who should continue: booking or cancellations.")
    reason: str = Field(description="One short sentence: why they are needed.")
    open_request: str = Field(
        default="",
        description="What the customer still wants done, with ids, flights and dates.",
    )


class HandoffContext(BaseModel):
    source: str
    target: str
    reason: str
    verified_user_id: str | None = None
    user_ids: list[str] = Field(default_factory=list)
    reservation_ids: list[str] = Field(default_factory=list)
    actions_taken: list[str] = Field(default_factory=list)
    open_request: str = ""

    def render(self) -> str:
        parts = []
        if self.verified_user_id:
            parts.append(f"verified user id {self.verified_user_id}")
        elif self.user_ids:
            parts.append(f"user id {', '.join(self.user_ids)}")
        if self.reservation_ids:
            parts.append(f"reservations looked up: {', '.join(self.reservation_ids)}")
        parts.append(
            f"already done: {'; '.join(self.actions_taken)}"
            if self.actions_taken
            else "nothing changed yet"
        )
        if self.open_request:
            parts.append(f"open request: {self.open_request}")
        return " · ".join(parts)


def handoff_schema(targets: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": HANDOFF_TOOL,
            "description": (
                "Hand the conversation to another specialist when the customer needs something "
                "you cannot do. They get everything known so far; do not hand off for things "
                "you can do yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "enum": list(targets),
                        "description": HandoffArgs.model_fields["agent"].description,
                    },
                    "reason": {
                        "type": "string",
                        "description": HandoffArgs.model_fields["reason"].description,
                    },
                    "open_request": {
                        "type": "string",
                        "description": HandoffArgs.model_fields["open_request"].description,
                    },
                },
                "required": ["agent", "reason", "open_request"],
            },
        },
    }


def build_handoff_context(
    state: dict[str, Any], source: str, target: str, reason: str, open_request: str
) -> HandoffContext:
    facts = state.get("facts") or {}
    identity = state.get("identity") or {}
    actions = []
    for done in facts.get("done") or []:
        args = done.get("args") or {}
        subject = args.get("reservation_id") or args.get("user_id") or ""
        actions.append(f"{done['tool']} {subject}".strip())
    return HandoffContext(
        source=source,
        target=target,
        reason=reason,
        verified_user_id=identity.get("verified_user_id"),
        user_ids=list((facts.get("users") or {}).keys()),
        reservation_ids=list((facts.get("reservations") or {}).keys()),
        actions_taken=actions,
        open_request=open_request,
    )


def handle_handoff(
    state: dict[str, Any], reply: AIMessage, source: str, targets: Sequence[str]
) -> dict[str, Any]:
    """State update for a `handoff_to` call: move to the target, or answer with an error."""
    call = reply.tool_calls[0]

    def refused(text: str) -> dict[str, Any]:
        return {"messages": [reply, ToolMessage(content=f"Error: {text}", tool_call_id=call["id"])]}

    try:
        args = HandoffArgs.model_validate(call["args"])
    except ValidationError:
        return refused("handoff_to needs agent, reason and open_request.")
    if args.agent not in targets:
        return refused(
            f"You cannot hand off to '{args.agent}'. Available: {', '.join(targets)}. "
            "Handle the request yourself or transfer to a human agent."
        )
    done = state.get("handoffs_this_turn", 0)
    if done >= MAX_HANDOFFS_PER_TURN:
        return refused(
            "Too many handoffs in this turn. Handle the request yourself, or transfer the "
            "customer to a human agent."
        )
    context = build_handoff_context(state, source, args.agent, args.reason, args.open_request)
    return {
        "messages": [
            reply,
            ToolMessage(content=f"Handed off to {args.agent}.", tool_call_id=call["id"]),
        ],
        "active_agent": args.agent,
        "handoffs_this_turn": done + 1,
        "handoff_history": [
            {
                "source": source,
                "target": args.agent,
                "reason": args.reason,
                "context": context.render(),
            }
        ],
    }


# ---------------------------------------------------------------- eval check: re-asked info

_ASKS = r"(?:provide|give|share|tell|confirm|what(?:'s| is)|need|send)"
_ASK_USER_ID = re.compile(rf"\b{_ASKS}\b[^.?!]*\buser\s*id\b", re.IGNORECASE)
_ASK_RESERVATION = re.compile(
    rf"\b{_ASKS}\b[^.?!]*\breservation\s*(?:id|number|code)\b", re.IGNORECASE
)
_USER_ID = re.compile(r"\b[a-z]+_[a-z]+_\d+\b")
_RESERVATION_ID = re.compile(r"\b[A-Z0-9]{6}\b")


def reasked_known_info(
    messages: Sequence[AnyMessage], handoff_history: Sequence[dict[str, str]]
) -> list[tuple[str, str]]:
    """(agent, "user id" | "reservation id") for each question a receiving specialist asked
    although the handoff context already had the answer."""
    found: list[tuple[str, str]] = []
    for handoff in handoff_history:
        if handoff.get("source") == "coordinator":
            continue
        target, context = handoff["target"], handoff.get("context", "")
        known_user = bool(_USER_ID.search(context))
        known_reservation = bool(_RESERVATION_ID.search(context))
        for message in messages:
            if not isinstance(message, AIMessage) or message.name != target:
                continue
            text = message.text if isinstance(message.content, (str, list)) else ""
            if known_user and _ASK_USER_ID.search(text):
                found.append((target, "user id"))
            elif known_reservation and _ASK_RESERVATION.search(text):
                found.append((target, "reservation id"))
    return found
