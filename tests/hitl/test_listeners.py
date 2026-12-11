"""Approval listeners (T-307): channels such as Telegram hear about every new approval and every
decision, whoever took it (API, Telegram, timeout). A failing channel never blocks approvals."""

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
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.tools.tau2_adapter import Tau2Adapter


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, str]] = []

    def approval_created(self, record) -> None:
        self.events.append(("created", record.id, record.status))

    def approval_decided(self, record) -> None:
        self.events.append(("decided", record.id, record.status))


class Broken:
    def approval_created(self, record) -> None:
        raise ConnectionError("telegram is down")

    def approval_decided(self, record) -> None:
        raise ConnectionError("telegram is down")


def runtime(*listeners):
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    return LiveRuntime(graph, InMemoryApprovalStore(), listeners=list(listeners))


def pending(rt, thread="t1"):
    rt.start(thread)
    rt.send(thread, INTRO)
    return rt.send(thread, "yes")["approval_id"]


def test_listeners_hear_new_approvals_and_decisions():
    recorder = Recorder()
    rt = runtime(recorder)
    approval_id = pending(rt)
    rt.decide(approval_id, "approve", reviewer="hanan")
    assert recorder.events == [
        ("created", approval_id, "pending"),
        ("decided", approval_id, "approved"),
    ]


def test_listeners_hear_timeouts_too():
    recorder = Recorder()
    rt = runtime(recorder)
    approval_id = pending(rt)
    rt.time_out_overdue(0)
    assert recorder.events[-1] == ("decided", approval_id, "timed_out")


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_a_failing_listener_never_blocks_the_approval(decision):
    recorder = Recorder()
    rt = runtime(Broken(), recorder)
    approval_id = pending(rt)
    record, _ = rt.decide(approval_id, decision, reviewer="hanan")
    assert record.status in ("approved", "rejected")
    assert [e[0] for e in recorder.events] == ["created", "decided"]  # later listeners still run
