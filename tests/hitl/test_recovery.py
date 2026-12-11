"""The live runtime recovers when storage or a resumed run fails around an approval.

The checkpoint, not the approval table, says what a run is paused on, so a failure between the two
must never leave a conversation that crashes on every message or that no one can resume.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, ConversationScript

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.hitl.approvals import InMemoryApprovalStore
from airline_agents.hitl.runtime import HOLD_TEXT, LiveRuntime
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.tau2_adapter import Tau2Adapter


class FlakyStore(InMemoryApprovalStore):
    """Fails the first `create`, like a database hiccup right after the graph paused."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next_create = True

    def create(self, thread_id, request):
        if self.fail_next_create:
            self.fail_next_create = False
            raise ConnectionError("database hiccup")
        return super().create(thread_id, request)


class Created:
    def __init__(self) -> None:
        self.created: list[int] = []

    def approval_created(self, record) -> None:
        self.created.append(record.id)

    def approval_decided(self, record) -> None:
        pass


def runtime_with(store, run_tool=None):
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=run_tool or backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    return LiveRuntime(graph, store)


def test_a_lost_approval_record_is_recreated_and_the_customer_is_held():
    channel = Created()
    runtime = runtime_with(FlakyStore())
    runtime.listeners.append(channel)
    runtime.start("t1")
    runtime.send("t1", INTRO)
    with pytest.raises(ConnectionError):
        runtime.send("t1", "yes")  # paused on the approval, but the record was not stored
    assert runtime.current("t1")["kind"] == "approval"

    reply = runtime.send("t1", "hello? is anyone there?")
    assert reply["kind"] == "pending_approval" and reply["text"] == HOLD_TEXT
    [record] = runtime.approvals.list(status="pending")
    assert record.thread_id == "t1" and record.request["kind"] == "approval"
    assert channel.created == [record.id]  # reviewers see it now
    assert runtime.send("t1", "still waiting")["approval_id"] == record.id  # not created twice

    runtime.decide(record.id, "approve", reviewer="r")
    assert runtime.current("t1")["kind"] == "reply"


# ---------------------------------------------------------------- a decided approval whose resume failed


class FailingWriteOnce:
    """The backend is down for the first write after the reviewer decided."""

    def __init__(self) -> None:
        self.run = backend_tool_runner(Tau2Adapter())
        self.failed = False
        self.writes: list[str] = []

    def __call__(self, name, args):
        if TOOLS[name].is_write and name != "transfer_to_human_agents":
            if not self.failed:
                self.failed = True
                raise ConnectionError("backend down")
            self.writes.append(name)
        return self.run(name, args)


def stuck_after_approval():
    backend = FailingWriteOnce()
    runtime = runtime_with(InMemoryApprovalStore(), run_tool=backend)
    runtime.start("t1")
    runtime.send("t1", INTRO)
    approval_id = runtime.send("t1", "yes")["approval_id"]
    with pytest.raises(ConnectionError):
        runtime.decide(approval_id, "approve", reviewer="hanan")
    assert runtime.approvals.get(approval_id).status == "approved"
    assert runtime.current("t1")["kind"] == "approval"  # the decision is in, the run is not
    return runtime, backend, approval_id


def test_the_customers_next_message_finishes_the_decided_approval():
    runtime, backend, _ = stuck_after_approval()
    reply = runtime.send("t1", "hello?")
    assert reply["kind"] == "reply"
    assert len(backend.writes) == 1  # the approved write ran once, now
    assert runtime.approvals.list(status="pending") == []  # no new approval was opened


def test_the_reviewer_pressing_again_finishes_it_with_the_stored_decision():
    runtime, backend, approval_id = stuck_after_approval()
    record, nxt = runtime.decide(approval_id, "approve", reviewer="hanan")
    assert record.status == "approved" and nxt["kind"] == "reply"
    assert len(backend.writes) == 1


def test_the_sweep_finishes_decided_approvals_whose_run_did_not_resume():
    runtime, backend, approval_id = stuck_after_approval()
    [(record, nxt)] = runtime.resume_stuck(since=0)
    assert record.id == approval_id and nxt["kind"] == "reply"
    assert len(backend.writes) == 1
    assert runtime.resume_stuck(since=0) == []  # nothing left to finish


def test_an_older_decision_is_never_reused_for_a_new_pause():
    store = FlakyStore()
    store.fail_next_create = False
    runtime = runtime_with(store)
    older = store.create("t1", {"kind": "approval", "call_id": "an-earlier-call"})
    store.decide(older.id, "approve", reviewer="r", reason="")
    runtime.start("t1")
    runtime.send("t1", INTRO)
    store.fail_next_create = True
    with pytest.raises(ConnectionError):
        runtime.send("t1", "yes")
    reply = runtime.send("t1", "hello?")
    assert reply["kind"] == "pending_approval"  # held for a reviewer, not approved by the old one
    assert reply["approval_id"] != older.id


def test_the_sweep_checks_each_settled_decision_only_once():
    """Decisions whose run finished are not re-read on every sweep (one checkpoint read each)."""
    runtime = runtime_with(InMemoryApprovalStore())
    runtime.start("t1")
    runtime.send("t1", INTRO)
    approval_id = runtime.send("t1", "yes")["approval_id"]
    runtime.decide(approval_id, "approve", reviewer="r")  # resumed fine: settled

    reads: list[str] = []
    current = runtime.current
    runtime.current = lambda thread_id: reads.append(thread_id) or current(thread_id)
    assert runtime.resume_stuck(since=0) == []
    assert runtime.resume_stuck(since=0) == []
    assert reads == ["t1"]  # read by the first sweep only
