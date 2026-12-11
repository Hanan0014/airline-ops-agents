"""The approvals table (T-306): pending → approved / edited / rejected / timed_out, with timing."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pg import postgres_dsn

from airline_agents.hitl.approvals import (
    AlreadyDecidedError,
    InMemoryApprovalStore,
    PostgresApprovalStore,
)

REQUEST = {"kind": "approval", "tool": "cancel_reservation", "args": {"reservation_id": "X"}}


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(params=["memory", "postgres"])
def store_and_clock(request):
    clock = Clock()
    if request.param == "memory":
        return InMemoryApprovalStore(clock=clock), clock
    dsn = postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    return PostgresApprovalStore(dsn, clock=clock), clock


def thread():
    return f"t-{uuid.uuid4().hex[:8]}"


def test_a_new_request_is_pending(store_and_clock):
    store, _ = store_and_clock
    t = thread()
    record = store.create(t, REQUEST)
    assert record.status == "pending" and record.thread_id == t
    assert store.get(record.id).request == REQUEST
    assert record.id in [r.id for r in store.list(status="pending")]
    assert store.pending_for(t).id == record.id


def test_decision_records_reviewer_reason_and_time_to_decision(store_and_clock):
    store, clock = store_and_clock
    t = thread()
    record = store.create(t, REQUEST)
    clock.now += 42
    decided = store.decide(record.id, "edit", reviewer="hanan", reason="fix", edited_args={"a": 1})
    assert (decided.status, decided.reviewer, decided.reason) == ("edited", "hanan", "fix")
    assert decided.edited_args == {"a": 1}
    assert decided.time_to_decision_s == pytest.approx(42)
    assert store.pending_for(t) is None
    assert record.id not in [r.id for r in store.list(status="pending")]


@pytest.mark.parametrize(
    "decision,status", [("approve", "approved"), ("reject", "rejected"), ("timeout", "timed_out")]
)
def test_status_per_decision(store_and_clock, decision, status):
    store, _ = store_and_clock
    record = store.create(thread(), REQUEST)
    assert store.decide(record.id, decision, reviewer="r", reason="").status == status


def test_a_request_is_decided_only_once(store_and_clock):
    store, _ = store_and_clock
    record = store.create(thread(), REQUEST)
    store.decide(record.id, "approve", reviewer="a", reason="")
    with pytest.raises(AlreadyDecidedError):
        store.decide(record.id, "reject", reviewer="b", reason="")


def test_unknown_id(store_and_clock):
    store, _ = store_and_clock
    assert store.get(999_999_999) is None


def test_latest_for_a_thread_is_its_newest_record_whatever_its_status(store_and_clock):
    store, _ = store_and_clock
    t = thread()
    assert store.latest_for(t) is None
    first = store.create(t, REQUEST)
    store.decide(first.id, "approve", reviewer="r", reason="")
    assert store.latest_for(t).id == first.id
    second = store.create(t, REQUEST)
    store.create(thread(), REQUEST)  # another conversation
    assert store.latest_for(t).id == second.id


def test_decided_since_lists_recent_decisions_only(store_and_clock):
    store, clock = store_and_clock
    old = store.create(thread(), REQUEST)
    store.decide(old.id, "approve", reviewer="r", reason="")
    clock.now += 100
    since = clock.now
    new = store.create(thread(), REQUEST)
    still_pending = store.create(thread(), REQUEST)
    store.decide(new.id, "reject", reviewer="r", reason="")
    ids = [r.id for r in store.decided_since(since)]
    assert new.id in ids and old.id not in ids and still_pending.id not in ids
