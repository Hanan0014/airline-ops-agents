"""Guardrail layers 3 and 7 — money limits and loop limits (plan §6), configured in `.env`.

Money limits apply to **payouts**, money leaving the airline: cancellation refunds, refunds from
flight changes, and travel certificates. Charges the customer confirmed (bookings, bag fees) are
not limited here; the confirmation gate covers them.

    LIM-01  one payout above MAX_REFUND_AUTO                       → NEEDS_APPROVAL
    LIM-02  conversation payouts above MAX_REFUND_PER_CONVERSATION  → BLOCK ($5,000), or
            NEEDS_APPROVAL for a refund from a flight or cabin change
    LIM-03  today's payouts, all conversations, above MAX_MONEY_PER_DAY → BLOCK (needs a ledger)
    LIM-04  MAX_STEPS_PER_TURN LLM steps in one customer turn       → hand off to a human
    LIM-05  MAX_TOOL_CALLS tool calls in one conversation           → hand off to a human

"Above" means strictly greater: a payout exactly at a limit passes. The daily total lives in a
ledger shared by conversations (Postgres in the live runtime). τ² trials are separate
simulations, so the eval runtime runs without one.

The daily check happens before a payout and the payout is recorded after it, so the tools node
holds the ledger's `payout_lock()` across check, payout and record: two conversations paying out
at the same moment cannot both pass LIM-03 on the same headroom. In Postgres it is an advisory
lock, shared by every process and released by the database if a process dies.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts, flight_key

PAYOUT_TOOLS = {"cancel_reservation", "update_reservation_flights", "send_certificate"}
PAYOUT_LOCK_KEY = 0x4C494D03  # Postgres advisory lock id for payouts ("LIM" 03)
PAYOUT_LOCK_WAIT = "30s"  # longest wait for another conversation's payout


class PayoutBusyError(Exception):
    """Another payout held the lock for too long; the write was not attempted."""


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, "") or default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, "") or default)


@dataclass(frozen=True)
class MoneyLimits:
    max_auto: float = 100.0
    per_conversation: float = 5000.0  # raised from 1000 on 2026-12-09 (need-to-be-done §5b)
    per_day: float = 5000.0

    @classmethod
    def from_env(cls) -> MoneyLimits:
        return cls(
            max_auto=_env_float("MAX_REFUND_AUTO", cls.max_auto),
            per_conversation=_env_float("MAX_REFUND_PER_CONVERSATION", cls.per_conversation),
            per_day=_env_float("MAX_MONEY_PER_DAY", cls.per_day),
        )


@dataclass(frozen=True)
class LoopLimits:
    max_steps_per_turn: int = 15  # LLM steps between two customer messages
    max_tool_calls: int = 40  # tool calls in the whole conversation

    @classmethod
    def from_env(cls) -> LoopLimits:
        return cls(
            max_steps_per_turn=_env_int("MAX_STEPS_PER_TURN", cls.max_steps_per_turn),
            max_tool_calls=_env_int("MAX_TOOL_CALLS", cls.max_tool_calls),
        )


# ---------------------------------------------------------------- payouts


def fare_change(action: Any, facts: Facts) -> float | None:
    """What a flight or cabin change costs (+) or refunds (-) for all passengers, the way τ² prices
    it: a kept flight in the same cabin keeps the price paid, every other flight costs today's
    price. None when a price has not been looked up."""
    res = facts["reservations"].get(action.args.get("reservation_id")) or {}
    old, cabin = res.get("flights") or [], action.args.get("cabin")
    paid = {flight_key(f["flight_number"], f["date"]): f.get("price") for f in old}
    total = 0.0
    for f in action.args.get("flights") or []:
        key = flight_key(f["flight_number"], f["date"])
        if key in paid and cabin == res.get("cabin"):
            price = paid[key]
        else:
            price = ((facts["flights"].get(key) or {}).get("prices") or {}).get(cabin)
        if price is None:
            return None
        total += float(price)
    if not old or not action.args.get("flights") or None in paid.values():
        return None
    return (total - sum(float(p) for p in paid.values())) * len(res.get("passengers") or [])


def payout_estimate(action: Any, facts: Facts) -> float | None:
    """Money the action would pay out, if known before running it (None: only known after)."""
    if action.tool == "send_certificate":
        return float(action.args.get("amount", 0))
    if action.tool == "cancel_reservation":
        res = facts["reservations"].get(action.args.get("reservation_id")) or {}
        return max(0.0, sum(float(p.get("amount", 0)) for p in res.get("payment_history", [])))
    if action.tool == "update_reservation_flights":
        change = fare_change(action, facts)
        return None if change is None else max(0.0, -change)
    return 0.0


def payout_from_result(
    tool: str, args: dict[str, Any], before: dict[str, Any] | None, result: str
) -> float:
    """Money actually paid out by a finished call (refund entries it added, or the certificate)."""
    if tool not in PAYOUT_TOOLS or result.startswith("Error"):
        return 0.0
    if tool == "send_certificate":
        return float(args.get("amount", 0))
    try:
        after = json.loads(result)
    except json.JSONDecodeError:
        return 0.0
    old = len((before or {}).get("payment_history", []))
    new = after.get("payment_history", [])[old:]
    return sum(-float(p["amount"]) for p in new if float(p.get("amount", 0)) < 0)


def paid_out(facts: Facts) -> float:
    return sum(float(d.get("payout", 0) or 0) for d in facts.get("done", []))


# ---------------------------------------------------------------- daily ledger


class MoneyLedger(Protocol):
    def spent_on(self, day: dt.date) -> float: ...

    def record(self, conversation_id: str, tool: str, amount: float, day: dt.date) -> None: ...

    def payout_lock(self) -> contextlib.AbstractContextManager[None]: ...


class InMemoryLedger:
    """For tests and single-process demos."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, float, dt.date]] = []
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def payout_lock(self) -> Iterator[None]:
        with self._lock:
            yield

    def spent_on(self, day: dt.date) -> float:
        return sum(amount for _, _, amount, d in self.rows if d == day)

    def record(self, conversation_id: str, tool: str, amount: float, day: dt.date) -> None:
        self.rows.append((conversation_id, tool, amount, day))


class PostgresLedger:
    """Daily payouts shared by every conversation of the live runtime (DATABASE_URL)."""

    TABLE = """
        CREATE TABLE IF NOT EXISTS money_ledger (
            id BIGSERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            day DATE NOT NULL,
            conversation_id TEXT NOT NULL,
            tool TEXT NOT NULL,
            amount_usd NUMERIC(12, 2) NOT NULL
        );
        CREATE INDEX IF NOT EXISTS money_ledger_day ON money_ledger (day);
    """

    def __init__(
        self, dsn: str | None = None, *, lock_wait: str = PAYOUT_LOCK_WAIT, pool: Any = None
    ) -> None:
        from airline_agents.db import connector

        self._lock_wait = lock_wait
        self._connect = connector(dsn, pool)
        self._own_connection = connector(dsn)  # the payout lock: never on a shared connection
        with self._connect() as conn:
            conn.execute(self.TABLE)

    def spent_on(self, day: dt.date) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(amount_usd), 0) FROM money_ledger WHERE day = %s", (day,)
            ).fetchone()
        return float(row[0])

    @contextlib.contextmanager
    def payout_lock(self) -> Iterator[None]:
        """A session advisory lock on its own connection: held across check, payout and
        record, released on exit (or by Postgres when the connection drops)."""
        import psycopg

        with self._own_connection() as conn:
            try:
                conn.execute("SELECT set_config('lock_timeout', %s, false)", (self._lock_wait,))
                conn.execute("SELECT pg_advisory_lock(%s)", (PAYOUT_LOCK_KEY,))
            except psycopg.errors.LockNotAvailable:
                raise PayoutBusyError("another payout is still running") from None
            try:
                yield
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", (PAYOUT_LOCK_KEY,))

    def record(self, conversation_id: str, tool: str, amount: float, day: dt.date) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO money_ledger (day, conversation_id, tool, amount_usd) "
                "VALUES (%s, %s, %s, %s)",
                (day, conversation_id, tool, amount),
            )


# ---------------------------------------------------------------- the check


def check_money(
    action: Any,
    facts: Facts,
    limits: MoneyLimits,
    *,
    ledger: MoneyLedger | None = None,
    today: dt.date | None = None,
) -> Decision:
    amount = payout_estimate(action, facts)
    if not amount:
        return ALLOW
    so_far = paid_out(facts)
    over = so_far + amount > limits.per_conversation
    # A trip-change refund above the limit goes to a person instead: a group's downgrade can
    # pass it legitimately (decision 2026-12-17, docs/need-to-be-done.md).
    if over and action.tool != "update_reservation_flights":
        return block(
            "LIM-02",
            f"This would bring payouts in this conversation to ${so_far + amount:,.2f}, above "
            f"the ${limits.per_conversation:,.0f} limit. Transfer the customer to a human agent.",
        )
    if ledger is not None:
        day = today or dt.date.today()
        spent = ledger.spent_on(day)
        if spent + amount > limits.per_day:
            return block(
                "LIM-03",
                f"Today's payouts would reach ${spent + amount:,.2f}, above the daily "
                f"${limits.per_day:,.0f} limit. Transfer the customer to a human agent.",
            )
    if over:
        return Decision(
            "NEEDS_APPROVAL",
            "LIM-02",
            f"The refund of ${amount:,.2f} brings payouts in this conversation to "
            f"${so_far + amount:,.2f}, above the ${limits.per_conversation:,.0f} limit.",
        )
    if amount > limits.max_auto:
        return Decision(
            "NEEDS_APPROVAL",
            "LIM-01",
            f"${amount:,.2f} is above the ${limits.max_auto:,.0f} automatic payout limit.",
        )
    return ALLOW
