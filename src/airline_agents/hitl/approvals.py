"""Approval requests waiting for a human (T-306, plan §7).

One row per NEEDS_APPROVAL pause: the thread it belongs to, the request the reviewer sees, and
the outcome. Status goes pending → approved / edited / rejected / timed_out exactly once;
`time_to_decision_s` is the HITL metric (how long the customer waited).

`PostgresApprovalStore` (table `approvals`) is the live store, so pending approvals survive a
restart together with the LangGraph checkpoint; `InMemoryApprovalStore` is for tests.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol

STATUS = {"approve": "approved", "edit": "edited", "reject": "rejected", "timeout": "timed_out"}
Clock = Callable[[], float]


class AlreadyDecidedError(Exception):
    """The approval was already approved, edited, rejected or timed out."""


@dataclass(frozen=True)
class ApprovalRecord:
    id: int
    thread_id: str
    request: dict[str, Any]
    status: str = "pending"
    reviewer: str = ""
    reason: str = ""
    edited_args: dict[str, Any] | None = None
    created_at: float = 0.0
    decided_at: float | None = None

    @property
    def time_to_decision_s(self) -> float | None:
        return None if self.decided_at is None else self.decided_at - self.created_at

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "thread_id": self.thread_id,
            "request": self.request,
            "status": self.status,
            "reviewer": self.reviewer,
            "reason": self.reason,
            "edited_args": self.edited_args,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
            "time_to_decision_s": self.time_to_decision_s,
        }


class ApprovalStore(Protocol):
    def create(self, thread_id: str, request: dict[str, Any]) -> ApprovalRecord: ...

    def get(self, approval_id: int) -> ApprovalRecord | None: ...

    def list(self, status: str | None = None) -> list[ApprovalRecord]: ...

    def pending_for(self, thread_id: str) -> ApprovalRecord | None: ...

    def latest_for(self, thread_id: str) -> ApprovalRecord | None: ...

    def decided_since(self, since: float) -> list[ApprovalRecord]: ...

    def decide(
        self,
        approval_id: int,
        decision: str,
        *,
        reviewer: str,
        reason: str,
        edited_args: dict[str, Any] | None = None,
    ) -> ApprovalRecord: ...


def _status(decision: str) -> str:
    if decision not in STATUS:
        raise ValueError(f"unknown decision {decision!r}; expected one of {sorted(STATUS)}")
    return STATUS[decision]


class InMemoryApprovalStore:
    def __init__(self, clock: Clock = time.time) -> None:
        self._clock = clock
        self._rows: dict[int, ApprovalRecord] = {}

    def create(self, thread_id: str, request: dict[str, Any]) -> ApprovalRecord:
        record = ApprovalRecord(len(self._rows) + 1, thread_id, request, created_at=self._clock())
        self._rows[record.id] = record
        return record

    def get(self, approval_id: int) -> ApprovalRecord | None:
        return self._rows.get(approval_id)

    def list(self, status: str | None = None) -> list[ApprovalRecord]:
        return [r for r in self._rows.values() if status is None or r.status == status]

    def pending_for(self, thread_id: str) -> ApprovalRecord | None:
        return next(
            (r for r in self._rows.values() if r.thread_id == thread_id and r.status == "pending"),
            None,
        )

    def latest_for(self, thread_id: str) -> ApprovalRecord | None:
        return next((r for r in reversed(self._rows.values()) if r.thread_id == thread_id), None)

    def decided_since(self, since: float) -> list[ApprovalRecord]:
        return [
            r for r in self._rows.values() if r.decided_at is not None and r.decided_at >= since
        ]

    def decide(self, approval_id, decision, *, reviewer, reason, edited_args=None):
        record = self._rows[approval_id]
        if record.status != "pending":
            raise AlreadyDecidedError(f"approval {approval_id} is {record.status}")
        record = replace(
            record,
            status=_status(decision),
            reviewer=reviewer,
            reason=reason,
            edited_args=edited_args,
            decided_at=self._clock(),
        )
        self._rows[approval_id] = record
        return record


class PostgresApprovalStore:
    """The `approvals` table in DATABASE_URL."""

    TABLE = """
        CREATE TABLE IF NOT EXISTS approvals (
            id BIGSERIAL PRIMARY KEY,
            thread_id TEXT NOT NULL,
            request JSONB NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            reviewer TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            edited_args JSONB,
            created_at DOUBLE PRECISION NOT NULL,
            decided_at DOUBLE PRECISION
        );
        CREATE INDEX IF NOT EXISTS approvals_status ON approvals (status);
        CREATE INDEX IF NOT EXISTS approvals_thread ON approvals (thread_id, status);
        CREATE INDEX IF NOT EXISTS approvals_decided ON approvals (decided_at);
    """
    COLUMNS = (
        "id, thread_id, request, status, reviewer, reason, edited_args, created_at, decided_at"
    )

    def __init__(
        self, dsn: str | None = None, clock: Clock = time.time, *, pool: Any = None
    ) -> None:
        from airline_agents.db import connector

        self._clock = clock
        self.pool = pool
        self._connect = connector(dsn, pool)
        with self._connect() as conn:
            conn.execute(self.TABLE)

    @staticmethod
    def _record(row: tuple) -> ApprovalRecord:
        return ApprovalRecord(*row)

    def create(self, thread_id: str, request: dict[str, Any]) -> ApprovalRecord:
        with self._connect() as conn:
            row = conn.execute(
                f"INSERT INTO approvals (thread_id, request, created_at) VALUES (%s, %s, %s) "
                f"RETURNING {self.COLUMNS}",
                (thread_id, json.dumps(request), self._clock()),
            ).fetchone()
        return self._record(row)

    def get(self, approval_id: int) -> ApprovalRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {self.COLUMNS} FROM approvals WHERE id = %s", (approval_id,)
            ).fetchone()
        return self._record(row) if row else None

    def list(self, status: str | None = None) -> list[ApprovalRecord]:
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(f"SELECT {self.COLUMNS} FROM approvals ORDER BY id").fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {self.COLUMNS} FROM approvals WHERE status = %s ORDER BY id",
                    (status,),
                ).fetchall()
        return [self._record(r) for r in rows]

    def pending_for(self, thread_id: str) -> ApprovalRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {self.COLUMNS} FROM approvals WHERE thread_id = %s AND status = 'pending' "
                "ORDER BY id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return self._record(row) if row else None

    def latest_for(self, thread_id: str) -> ApprovalRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {self.COLUMNS} FROM approvals WHERE thread_id = %s "
                "ORDER BY id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return self._record(row) if row else None

    def decided_since(self, since: float) -> list[ApprovalRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self.COLUMNS} FROM approvals WHERE decided_at >= %s ORDER BY id",
                (since,),
            ).fetchall()
        return [self._record(r) for r in rows]

    def decide(self, approval_id, decision, *, reviewer, reason, edited_args=None):
        status = _status(decision)
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE approvals SET status = %s, reviewer = %s, reason = %s, edited_args = %s, "
                "decided_at = %s WHERE id = %s AND status = 'pending' "
                f"RETURNING {self.COLUMNS}",
                (
                    status,
                    reviewer,
                    reason,
                    json.dumps(edited_args) if edited_args is not None else None,
                    self._clock(),
                    approval_id,
                ),
            ).fetchone()
        if row is None:
            current = self.get(approval_id)
            if current is None:
                raise KeyError(approval_id)
            raise AlreadyDecidedError(f"approval {approval_id} is {current.status}")
        return self._record(row)
