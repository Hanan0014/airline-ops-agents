"""Guardrail layer 4 — idempotency: a retried or duplicated write never runs twice (plan §6).

Every write gets one or two keys, scoped to the conversation:
- exact key: hash of (conversation, tool, canonical args) — catches retries of the same call;
- action key, only for actions never legitimately repeated in one conversation: cancelling the
  same reservation, sending a certificate to the same user — catches rephrased duplicates
  (e.g. a second certificate with another amount). Bookings are not keyed by user: τ² train
  task 23 books three reservations for one user.

The tools node claims the keys right before executing. A key already held by another tool call
→ BLOCK `IDEM-01` with the original result. The same tool call may reclaim its own keys (the
eval runtime re-runs the node when τ² returns the result). A failed call releases its keys so it
can be retried. Postgres uses `INSERT ... ON CONFLICT DO NOTHING`, so two racing requests cannot
both win.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Protocol

ACTION_SCOPE = {"cancel_reservation": "reservation_id", "send_certificate": "user_id"}


def _hash(*parts: Any) -> str:
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def action_keys(conversation_id: str, tool: str, args: dict[str, Any]) -> tuple[str, ...]:
    keys = [f"exact:{_hash(conversation_id, tool, args)}"]
    field = ACTION_SCOPE.get(tool)
    if field and args.get(field):
        keys.append(f"action:{_hash(conversation_id, tool, args[field])}")
    return tuple(keys)


@dataclass(frozen=True)
class Claim:
    new: bool  # True: go ahead (first time, or our own earlier claim)
    status: str = "pending"  # of the existing claim, when not new
    result: str | None = None  # the original call's result, when it finished


class IdempotencyStore(Protocol):
    def claim(
        self, keys: tuple[str, ...], *, tool: str, conversation_id: str, call_id: str
    ) -> Claim: ...

    def complete(self, keys: tuple[str, ...], result: str) -> None: ...

    def release(self, keys: tuple[str, ...]) -> None: ...


class InMemoryIdempotencyStore:
    """One process (tests, the τ² eval runtime, demos)."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def claim(
        self, keys: tuple[str, ...], *, tool: str, conversation_id: str, call_id: str
    ) -> Claim:
        with self._lock:
            for key in keys:
                row = self._rows.get(key)
                if row and row["call_id"] != call_id:
                    return Claim(False, row["status"], row["result"])
            for key in keys:
                self._rows.setdefault(
                    key,
                    {
                        "tool": tool,
                        "conversation_id": conversation_id,
                        "call_id": call_id,
                        "status": "pending",
                        "result": None,
                    },
                )
            return Claim(True)

    def complete(self, keys: tuple[str, ...], result: str) -> None:
        with self._lock:
            for key in keys:
                if key in self._rows:
                    self._rows[key].update(status="done", result=result)

    def release(self, keys: tuple[str, ...]) -> None:
        with self._lock:
            for key in keys:
                self._rows.pop(key, None)


class PostgresIdempotencyStore:
    """Shared by every process of the live runtime (DATABASE_URL)."""

    TABLE = """
        CREATE TABLE IF NOT EXISTS idempotency_keys (
            key TEXT PRIMARY KEY,
            tool TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            call_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            result TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
    """

    def __init__(self, dsn: str | None = None, *, pool: Any = None) -> None:
        from airline_agents.db import connector

        self._connect = connector(dsn, pool)  # claim() runs in an explicit transaction
        with self._connect() as conn:
            conn.execute(self.TABLE)

    def claim(
        self, keys: tuple[str, ...], *, tool: str, conversation_id: str, call_id: str
    ) -> Claim:
        with self._connect() as conn, conn.transaction():
            for key in keys:
                conn.execute(
                    "INSERT INTO idempotency_keys (key, tool, conversation_id, call_id) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT (key) DO NOTHING",
                    (key, tool, conversation_id, call_id),
                )
                owner, status, result = conn.execute(
                    "SELECT call_id, status, result FROM idempotency_keys WHERE key = %s",
                    (key,),
                ).fetchone()
                if owner != call_id:
                    conn.execute(
                        "DELETE FROM idempotency_keys WHERE key = ANY(%s) AND call_id = %s",
                        (list(keys), call_id),
                    )
                    return Claim(False, status, result)
        return Claim(True)

    def complete(self, keys: tuple[str, ...], result: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE idempotency_keys SET status = 'done', result = %s WHERE key = ANY(%s)",
                (result, list(keys)),
            )

    def release(self, keys: tuple[str, ...]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM idempotency_keys WHERE key = ANY(%s)", (list(keys),))


def duplicate_message(claim: Claim) -> str:
    if claim.status == "done":
        return (
            "BLOCKED by IDEM-01: duplicate action — this was already done in this conversation. "
            f"Original result: {claim.result} Tell the customer it is already done; do not retry."
        )
    return (
        "BLOCKED by IDEM-01: duplicate action — the same action is already in progress. "
        "Do not retry; tell the customer it is being processed."
    )
