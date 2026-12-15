"""Live runtime with human approvals (T-306, plan §7, docs/architecture.md §5).

Our tool executor runs the tools; when a guardrail says NEEDS_APPROVAL the graph pauses with
`interrupt(approval_request)`. The pause is durable: the LangGraph checkpoint lives in Postgres
(`PostgresSaver`) and the request is a row in `approvals`, so a restart loses nothing. A
reviewer's decision (approve / edit / reject, via the approval API) resumes the same thread with
`Command(resume=decision)`; the agent then tells the customer the outcome.

While an approval is pending, the customer is told a colleague is reviewing the request; further
messages are not processed until the decision is in.

Timeout (T-308): `time_out_overdue` resolves every approval pending longer than the timeout as
`timed_out` and resumes its run. The graph treats that as a no: nothing is written, the agent is
given a fixed message for the customer, and the case stays in the `timed_out` list for follow-up.
A reviewer's decision that arrives later is refused (the approval is no longer pending).

Audit (T-208): after every run the conversation's new guardrail decisions are written to the
audit log. The log counts what it already has per conversation, so a restarted service neither
repeats nor skips rows; an audit outage is logged and never stops the conversation.

Transfers (T-612): after every run, a new transfer record (department, priority, context) is
passed once to each listener that has `transfer_created`; Telegram alerts on P1.

Recovery: the decision is stored before the run resumes. If the resume fails (backend or
database down), the run still waits on the approval; the customer's next message, the reviewer
deciding again, or the sweep (`resume_stuck`) finishes it with the stored decision. A stored
decision is matched to the pause by its tool call id, so an older approval is never reused.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from typing import Any, Protocol

from langgraph.types import Command

from airline_agents.agents.baseline import start_input
from airline_agents.guardrails.audit import AuditLog, audit_rows
from airline_agents.guardrails.permissions import MCP
from airline_agents.hitl.approvals import (
    STATUS,
    AlreadyDecidedError,
    ApprovalRecord,
    ApprovalStore,
    Clock,
)

DEFAULT_GREETING = "Hi! How can I help you today?"
TIMEOUT_REVIEWER = "system:timeout"
# What the graph is told for each stored decision ("timeout" is stored as status timed_out).
GRAPH_DECISION = {"approve": "approve", "edit": "edit", "reject": "reject", "timeout": "timed_out"}
STORED_DECISION = {status: decision for decision, status in STATUS.items()}  # approved -> approve
STUCK_WINDOW_S = 24 * 3600  # the sweep finishes decided approvals this recent
HOLD_TEXT = (
    "Thanks — this needs a quick check by a colleague before I can complete it. I'll get back "
    "to you as soon as it's reviewed."
)


log = logging.getLogger(__name__)


class ApprovalListener(Protocol):
    """A channel that shows approvals to reviewers (Telegram, T-307). Called after the approval
    is stored; a listener that raises is logged and skipped, never blocking the approval."""

    def approval_created(self, record: ApprovalRecord) -> None: ...

    def approval_decided(self, record: ApprovalRecord) -> None: ...

    # Optional (T-612): called once per transfer, with the transfer record.
    # def transfer_created(self, thread_id: str, record: dict[str, Any]) -> None: ...


class NotPendingError(Exception):
    """The thread is not waiting for this approval."""


def postgres_checkpointer(dsn: str | None = None):
    """A PostgresSaver on a connection pool shared by every conversation; `.setup()` creates
    its tables once."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    from airline_agents.db import connection_pool

    saver = PostgresSaver(connection_pool(dsn, prepare_threshold=0, row_factory=dict_row))
    saver.setup()
    return saver


class LiveRuntime:
    def __init__(
        self,
        graph: Any,
        approvals: ApprovalStore,
        clock: Clock = time.time,
        listeners: Sequence[ApprovalListener] = (),
        audit: AuditLog | None = None,
    ) -> None:
        self.graph = graph
        self.approvals = approvals
        self.clock = clock
        self.listeners = list(listeners)
        self.audit = audit
        self._settled: set[int] = set()  # decided approvals whose run has moved on
        self._reported: set[tuple[str, str]] = set()  # transfers already told to listeners

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def start(self, thread_id: str, greeting: str = DEFAULT_GREETING) -> dict[str, Any]:
        return self._advance(
            thread_id, self.graph.invoke(start_input(greeting), self._config(thread_id))
        )

    def send(self, thread_id: str, text: str) -> dict[str, Any]:
        """The customer's message → what the customer sees next.

        The checkpoint says whether the run waits for a reviewer, not the approvals table: if
        storing the approval failed after the run paused, the record is created now, so the
        customer's message is never taken for a reviewer's decision."""
        pause = self.current(thread_id)
        if pause is not None and pause.get("kind") == "approval":
            pending = self.approvals.pending_for(thread_id)
            if pending is not None:
                return self._hold(pending)
            decided = self._decided_for(thread_id, pause)
            if decided is not None:  # decided, but the run did not resume: finish it now
                return self._resume(decided)
            return self._hold(self._record_approval(thread_id, pause))
        out = self.graph.invoke(Command(resume=text), self._config(thread_id))
        return self._advance(thread_id, out)

    def decide(
        self,
        approval_id: int,
        decision: str,
        *,
        reviewer: str,
        reason: str = "",
        edited_args: dict[str, Any] | None = None,
    ) -> tuple[ApprovalRecord, dict[str, Any]]:
        """Record the reviewer's decision and resume the paused run; returns the record and what
        the customer sees next. The decision is stored first, so it can only be taken once."""
        record = self.approvals.get(approval_id)
        if record is None:
            raise KeyError(approval_id)
        if _outside(record):  # no run to resume: the MCP server picks the decision up (T-501)
            record = self.approvals.decide(
                approval_id, decision, reviewer=reviewer, reason=reason, edited_args=edited_args
            )
            self._tell("approval_decided", record)
            return record, {"kind": "stored", "text": ""}
        pause = self.current(record.thread_id)
        if pause is None or pause.get("kind") != "approval":
            raise NotPendingError(f"thread {record.thread_id} is not paused for an approval")
        if record.status != "pending" and _belongs(record, pause):
            return record, self._resume(record)  # stored earlier; its resume failed
        record = self.approvals.decide(
            approval_id, decision, reviewer=reviewer, reason=reason, edited_args=edited_args
        )
        self._tell("approval_decided", record)
        return record, self._resume(record)

    def resume_stuck(self, since: float) -> list[tuple[ApprovalRecord, dict[str, Any]]]:
        """Finish runs whose approval was decided at or after `since` but did not resume."""
        finished = []
        recent = self.approvals.decided_since(since)
        self._settled &= {r.id for r in recent}  # forget what left the window
        for record in recent:
            if record.id in self._settled or _outside(record):
                continue
            pause = self.current(record.thread_id)
            if pause is None or pause.get("kind") != "approval" or not _belongs(record, pause):
                self._settled.add(record.id)  # its run moved on; a run never returns to it
                continue
            try:
                finished.append((record, self._resume(record)))
                self._settled.add(record.id)
            except Exception:  # still failing: the next sweep tries again
                log.exception("approval %s could not be resumed", record.id)
        return finished

    def time_out_overdue(self, timeout_s: float) -> list[tuple[ApprovalRecord, dict[str, Any]]]:
        """Resolve every approval pending for `timeout_s` or longer as timed out (safe default:
        no write) and resume its run; returns each record and what its customer sees next."""
        now = self.clock()
        resolved = []
        for record in self.approvals.list(status="pending"):
            if now - record.created_at < timeout_s:
                continue
            try:
                resolved.append(
                    self.decide(
                        record.id,
                        "timeout",
                        reviewer=TIMEOUT_REVIEWER,
                        reason=f"no reviewer decision within {timeout_s / 60:g} minutes",
                    )
                )
            except (AlreadyDecidedError, NotPendingError):
                continue  # a reviewer decided in the meantime, or the run is not paused
        return resolved

    def current(self, thread_id: str) -> dict[str, Any] | None:
        """What the thread is paused on now (survives restarts: read from the checkpoint)."""
        interrupts = self.graph.get_state(self._config(thread_id)).interrupts
        return interrupts[0].value if interrupts else None

    # ------------------------------------------------------------ internals

    def _resume(self, record: ApprovalRecord) -> dict[str, Any]:
        """Resume the run with the decision stored in `record`."""
        choice = GRAPH_DECISION[STORED_DECISION[record.status]]
        verdict = {
            "decision": choice,
            "approved": choice in ("approve", "edit"),
            "reviewer": record.reviewer,
            "reason": record.reason,
            "edited_args": record.edited_args,
        }
        out = self.graph.invoke(Command(resume=verdict), self._config(record.thread_id))
        return self._advance(record.thread_id, out)

    def _decided_for(self, thread_id: str, pause: dict[str, Any]) -> ApprovalRecord | None:
        latest = self.approvals.latest_for(thread_id)
        if latest is None or latest.status == "pending" or not _belongs(latest, pause):
            return None
        return latest

    def _advance(self, thread_id: str, out: dict[str, Any]) -> dict[str, Any]:
        self._write_audit(thread_id)
        self._report_transfer(thread_id)
        [pause] = out["__interrupt__"]
        value = pause.value
        if value.get("kind") == "approval":
            return self._hold(self._record_approval(thread_id, value))
        return value

    def _record_approval(self, thread_id: str, request: dict[str, Any]) -> ApprovalRecord:
        record = self.approvals.create(thread_id, request)
        self._tell("approval_created", record)
        return record

    def _write_audit(self, thread_id: str) -> None:
        """The run's guardrail decisions not yet in the audit log (read from the checkpoint)."""
        if self.audit is None:
            return
        try:
            log_ = self.graph.get_state(self._config(thread_id)).values.get("guardrail_log") or []
            new = log_[self.audit.count_for(thread_id) :]
            if new:
                self.audit.write(audit_rows(new, conversation_id=thread_id))
        except Exception:  # the next run writes what this one could not
            log.exception("audit log write failed for thread %s", thread_id)

    def _report_transfer(self, thread_id: str) -> None:
        """Tell the listeners about a transfer this run made, once per transfer call."""
        try:
            record = self.graph.get_state(self._config(thread_id)).values.get("transfer")
        except Exception:
            log.exception("transfer check failed for thread %s", thread_id)
            return
        if not record or (thread_id, record.get("call_id")) in self._reported:
            return
        self._reported.add((thread_id, record.get("call_id")))
        for listener in self.listeners:
            report = getattr(listener, "transfer_created", None)
            if report is None:
                continue
            try:
                report(thread_id, record)
            except Exception:  # a channel outage must not stop the conversation
                log.exception("listener %s failed on transfer_created", type(listener).__name__)

    def _tell(self, event: str, record: ApprovalRecord) -> None:
        for listener in self.listeners:
            try:
                getattr(listener, event)(record)
            except Exception:  # a channel outage must not block approvals or other channels
                log.exception("approval listener %s failed on %s", type(listener).__name__, event)

    @staticmethod
    def _hold(record: ApprovalRecord) -> dict[str, Any]:
        return {"kind": "pending_approval", "approval_id": record.id, "text": HOLD_TEXT}


def _outside(record: ApprovalRecord) -> bool:
    """The request came from the MCP server, so there is no graph run behind it."""
    return record.thread_id.startswith(f"{MCP}:")


def _belongs(record: ApprovalRecord, pause: dict[str, Any]) -> bool:
    """The stored approval is the one this pause waits for (same tool call)."""
    call_id = pause.get("call_id")
    return bool(call_id) and record.request.get("call_id") == call_id


def build_live_runtime(
    model: Any,
    *,
    dsn: str | None = None,
    policy: str | None = None,
    run_tool: Any = None,
) -> LiveRuntime:
    """The guarded multi-agent graph on Postgres: checkpoints, approvals, money ledger,
    idempotency keys and audit log all in DATABASE_URL; tools run on a copy of the τ² airline DB."""
    from airline_agents.agents.baseline import backend_tool_runner
    from airline_agents.agents.graph import build_multiagent_graph
    from airline_agents.db import connection_pool
    from airline_agents.guardrails.audit import PostgresAuditLog
    from airline_agents.guardrails.idempotency import PostgresIdempotencyStore
    from airline_agents.guardrails.limits import PostgresLedger
    from airline_agents.hitl.approvals import PostgresApprovalStore
    from airline_agents.tools.tau2_adapter import Tau2Adapter

    dsn = dsn or os.environ["DATABASE_URL"]
    stores = connection_pool(dsn)  # approvals, ledger, idempotency keys
    if policy is None:
        from tau2.domains.airline.environment import get_environment

        policy = get_environment().get_policy()
    graph = build_multiagent_graph(
        model,
        policy=policy,
        run_tool=run_tool or backend_tool_runner(Tau2Adapter()),
        checkpointer=postgres_checkpointer(dsn),
        guardrails=True,
        approver=None,  # NEEDS_APPROVAL → interrupt → approvals table → API
        ledger=PostgresLedger(dsn, pool=stores),
        idempotency=PostgresIdempotencyStore(dsn, pool=stores),
    )
    return LiveRuntime(
        graph, PostgresApprovalStore(dsn, pool=stores), audit=PostgresAuditLog(dsn, pool=stores)
    )
