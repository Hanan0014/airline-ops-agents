"""Approval timeout and safe default (T-308): nobody decides in time → nothing irreversible
happens, the customer is told a specialist will follow up, the case is flagged, and a late
decision is refused. Uses a fake clock, so no real waiting."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, ConversationScript

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.agents.nodes import TIMEOUT_TEXT
from airline_agents.hitl.api import SECRET_HEADER, create_app, timeout_from_env
from airline_agents.hitl.approvals import InMemoryApprovalStore
from airline_agents.hitl.runtime import TIMEOUT_REVIEWER, LiveRuntime
from airline_agents.tools.tau2_adapter import Tau2Adapter

TIMEOUT_S = 15 * 60


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def runtime(clock):
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    return LiveRuntime(graph, InMemoryApprovalStore(clock=clock), clock=clock)


def pending(runtime, thread="t1"):
    runtime.start(thread)
    runtime.send(thread, INTRO)
    return runtime.send(thread, "yes")["approval_id"]


def state(runtime, thread="t1"):
    return runtime.graph.get_state({"configurable": {"thread_id": thread}}).values


def test_nothing_times_out_before_the_deadline(runtime, clock):
    approval_id = pending(runtime)
    clock.now += TIMEOUT_S - 1
    assert runtime.time_out_overdue(TIMEOUT_S) == []
    assert runtime.approvals.get(approval_id).status == "pending"


def test_an_overdue_approval_times_out_without_any_write(runtime, clock):
    approval_id = pending(runtime)
    clock.now += TIMEOUT_S
    [(record, shown)] = runtime.time_out_overdue(TIMEOUT_S)
    assert (record.id, record.status, record.reviewer) == (
        approval_id,
        "timed_out",
        TIMEOUT_REVIEWER,
    )
    assert record.time_to_decision_s == TIMEOUT_S
    assert state(runtime)["facts"]["done"] == []  # nothing irreversible happened
    tool_results = [m.content for m in state(runtime)["messages"] if m.type == "tool"]
    assert TIMEOUT_TEXT in tool_results[-1]  # the agent is given the fixed customer message
    assert shown["kind"] == "reply"


def test_a_timed_out_case_is_in_the_follow_up_queue(runtime, clock):
    approval_id = pending(runtime)
    clock.now += TIMEOUT_S
    runtime.time_out_overdue(TIMEOUT_S)
    assert [r.id for r in runtime.approvals.list(status="timed_out")] == [approval_id]
    [review] = [e for e in state(runtime)["guardrail_log"] if e["guardrail"] == "approval"]
    assert review["follow_up"] is True


def test_the_customer_is_no_longer_on_hold_after_a_timeout(runtime, clock):
    pending(runtime)
    clock.now += TIMEOUT_S
    runtime.time_out_overdue(TIMEOUT_S)
    assert runtime.send("t1", "ok, thanks")["kind"] != "pending_approval"


def test_a_late_decision_is_refused(runtime, clock):
    approval_id = pending(runtime)
    clock.now += TIMEOUT_S
    runtime.time_out_overdue(TIMEOUT_S)
    client = TestClient(create_app(runtime, "s"))
    late = client.post(
        f"/approvals/{approval_id}/decision",
        json={"decision": "approve", "reviewer": "hanan"},
        headers={SECRET_HEADER: "s"},
    )
    assert late.status_code == 409
    assert state(runtime)["facts"]["done"] == []


def test_each_overdue_thread_times_out_once(runtime, clock):
    first = pending(runtime, "t1")
    clock.now += 60
    second = pending(runtime, "t2")
    clock.now += TIMEOUT_S - 30  # only t1 is overdue
    assert [r.id for r, _ in runtime.time_out_overdue(TIMEOUT_S)] == [first]
    clock.now += 60
    assert [r.id for r, _ in runtime.time_out_overdue(TIMEOUT_S)] == [second]
    assert runtime.time_out_overdue(TIMEOUT_S) == []


# ---------------------------------------------------------------- the sweep in the API process


@pytest.mark.parametrize(
    ("value", "minutes"),
    [(None, 15), ("", 15), ("5", 5), ("0.5", 0.5), ("abc", 15), ("0", 15), ("-3", 15)],
)
def test_timeout_comes_from_the_environment_with_a_safe_default(monkeypatch, value, minutes):
    """A missing or unusable value never disables the timeout: it falls back to 15 minutes."""
    if value is None:
        monkeypatch.delenv("APPROVAL_TIMEOUT_MINUTES", raising=False)
    else:
        monkeypatch.setenv("APPROVAL_TIMEOUT_MINUTES", value)
    assert timeout_from_env() == minutes * 60


def test_the_api_process_times_out_overdue_approvals_in_the_background(runtime, clock):
    approval_id = pending(runtime)
    clock.now += TIMEOUT_S
    app = create_app(runtime, "s", timeout_s=TIMEOUT_S, sweep_every_s=0.01)
    with TestClient(app):  # the sweep runs while the app is up
        deadline = time.monotonic() + 5
        while runtime.approvals.get(approval_id).status == "pending":
            assert time.monotonic() < deadline, "the background sweep never ran"
            time.sleep(0.02)
    assert runtime.approvals.get(approval_id).status == "timed_out"
    assert state(runtime)["facts"]["done"] == []
