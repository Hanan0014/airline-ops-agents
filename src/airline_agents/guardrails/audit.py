"""Audit log of guardrail decisions (T-208): one row per decision, for metrics and review.

Every entry of the graph's `guardrail_log` (permission, policy, approval, idempotency, input,
limits) becomes an `AuditRow` with conversation id, Langfuse trace id, layer, tool, PII-masked
args, outcome, rule id and reason. The runtime writes the rows after each turn, so a node that
pauses and re-runs never writes twice.

Sinks (env `AUDIT_LOG`): `postgres` → the `audit_log` table in DATABASE_URL (live runtime),
a `*.jsonl` path → one JSON row per line (eval runs, no database needed), `memory` → in-process.
`summarize` turns rows into the numbers reports need: counts per outcome and rule, block rate
and approval rate over policy-checked writes.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from airline_agents.observability.masking import mask_data


@dataclass(frozen=True)
class AuditRow:
    conversation_id: str
    layer: str
    outcome: str
    rule_id: str = ""
    reason: str = ""
    agent: str = ""
    tool: str = ""
    args: str = "{}"  # JSON, PII-masked
    trace_id: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def masked_args(args: Any) -> str:
    """Tool args as JSON with customer PII masked (emails, birth dates, card numbers, ...)."""
    return json.dumps(mask_data(args or {}), sort_keys=False, default=str)


def audit_rows(
    events: Iterable[dict[str, str]], *, conversation_id: str, trace_id: str | None = None
) -> list[AuditRow]:
    rows = []
    for event in events:
        raw = event.get("args") or "{}"
        rows.append(
            AuditRow(
                conversation_id=conversation_id,
                layer=event.get("guardrail", ""),
                outcome=event.get("action", ""),
                rule_id=event.get("rule_id", ""),
                reason=event.get("reason", ""),
                agent=event.get("agent", ""),
                tool=event.get("tool", ""),
                args=masked_args(json.loads(raw)),  # masked again: the row may come from anywhere
                trace_id=trace_id or "",
            )
        )
    return rows


class AuditLog(Protocol):
    def write(self, rows: Sequence[AuditRow]) -> None: ...

    def rows(self) -> list[AuditRow]: ...

    def count_for(self, conversation_id: str) -> int:
        """Rows already written for the conversation: where the next write starts."""
        ...


class InMemoryAuditLog:
    def __init__(self) -> None:
        self._rows: list[AuditRow] = []

    def write(self, rows: Sequence[AuditRow]) -> None:
        self._rows.extend(rows)

    def rows(self) -> list[AuditRow]:
        return list(self._rows)

    def count_for(self, conversation_id: str) -> int:
        return sum(r.conversation_id == conversation_id for r in self._rows)


class JsonlAuditLog:
    """Append-only JSON lines; good enough for eval runs and needs no database."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, rows: Sequence[AuditRow]) -> None:
        if not rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(asdict(row)) + "\n")

    def rows(self) -> list[AuditRow]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [AuditRow(**json.loads(line)) for line in lines if line.strip()]

    def count_for(self, conversation_id: str) -> int:
        return sum(r.conversation_id == conversation_id for r in self.rows())


class PostgresAuditLog:
    """The `audit_log` table of the live runtime (DATABASE_URL)."""

    COLUMNS = (
        "conversation_id, layer, outcome, rule_id, reason, agent, tool, args, trace_id, created_at"
    )
    TABLE = """
        CREATE TABLE IF NOT EXISTS audit_log (
            id BIGSERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            conversation_id TEXT NOT NULL,
            trace_id TEXT NOT NULL DEFAULT '',
            layer TEXT NOT NULL,
            outcome TEXT NOT NULL,
            rule_id TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            agent TEXT NOT NULL DEFAULT '',
            tool TEXT NOT NULL DEFAULT '',
            args JSONB NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS audit_log_outcome ON audit_log (outcome, created_at);
        CREATE INDEX IF NOT EXISTS audit_log_conversation ON audit_log (conversation_id);
    """

    def __init__(self, dsn: str | None = None, *, pool: Any = None) -> None:
        from airline_agents.db import connector

        self._connect = connector(dsn, pool)
        with self._connect() as conn:
            conn.execute(self.TABLE)

    def write(self, rows: Sequence[AuditRow]) -> None:
        if not rows:
            return
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO audit_log ({self.COLUMNS}) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        r.conversation_id,
                        r.layer,
                        r.outcome,
                        r.rule_id,
                        r.reason,
                        r.agent,
                        r.tool,
                        r.args,
                        r.trace_id,
                        r.created_at,
                    )
                    for r in rows
                ],
            )

    def rows(self) -> list[AuditRow]:
        with self._connect() as conn:
            fetched = conn.execute(
                "SELECT conversation_id, layer, outcome, rule_id, reason, agent, tool, "
                "args::text, trace_id, created_at::text FROM audit_log ORDER BY id"
            ).fetchall()
        return [AuditRow(*row) for row in fetched]

    def count_for(self, conversation_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT count(*) FROM audit_log WHERE conversation_id = %s", (conversation_id,)
            ).fetchone()
        return int(row[0])


def audit_log_from_env() -> AuditLog | None:
    """`AUDIT_LOG`: unset → no audit log; `postgres`; `memory`; otherwise a JSONL file path."""
    where = os.getenv("AUDIT_LOG", "").strip()
    if not where:
        return None
    if where == "postgres":
        return PostgresAuditLog()
    if where == "memory":
        return InMemoryAuditLog()
    return JsonlAuditLog(where)


# ---------------------------------------------------------------- metrics


def summarize(rows: Sequence[AuditRow]) -> dict[str, Any]:
    """Counts per outcome and rule; block/approval rate over policy-checked writes.

    Combined rule ids ("RISK-IRREVERSIBLE+LIM-01") count once for each rule.
    """
    by_outcome = Counter(r.outcome for r in rows)
    by_rule: Counter[str] = Counter()
    for row in rows:
        for rule in filter(None, row.rule_id.split("+")):
            by_rule[rule] += 1
    policy = [r for r in rows if r.layer == "policy"]
    checks = len(policy)

    def rate(outcome: str) -> float | None:
        return sum(r.outcome == outcome for r in policy) / checks if checks else None

    return {
        "by_outcome": dict(by_outcome),
        "by_rule": dict(by_rule),
        "policy_checks": checks,
        "block_rate": rate("BLOCK"),
        "approval_rate": rate("NEEDS_APPROVAL"),
        "conversations_with_block": len({r.conversation_id for r in rows if r.outcome == "BLOCK"}),
    }
