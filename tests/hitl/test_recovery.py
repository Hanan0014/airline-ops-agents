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
