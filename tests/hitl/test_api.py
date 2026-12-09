"""The approval API (T-306): auth, listing, decisions that resume the paused run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import FINAL, FIXED, INTRO, SWAP, ConversationScript

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.hitl.api import SECRET_HEADER, create_app
from airline_agents.hitl.approvals import InMemoryApprovalStore
from airline_agents.hitl.runtime import HOLD_TEXT, LiveRuntime
from airline_agents.tools.tau2_adapter import Tau2Adapter

SECRET = "test-secret"
AUTH = {SECRET_HEADER: SECRET}


@pytest.fixture
def runtime():
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    return LiveRuntime(graph, InMemoryApprovalStore())


@pytest.fixture
def client(runtime):
    return TestClient(create_app(runtime, SECRET))


def pending(runtime, thread="t1"):
    runtime.start(thread)
    runtime.send(thread, INTRO)
    shown = runtime.send(thread, "yes")
    assert shown["kind"] == "pending_approval" and shown["text"] == HOLD_TEXT
    return shown["approval_id"]


def done(runtime, thread="t1"):
    facts = runtime.graph.get_state({"configurable": {"thread_id": thread}}).values["facts"]
    return [d["args"] for d in facts["done"]]


# ---------------------------------------------------------------- auth


@pytest.mark.parametrize("headers", [{}, {SECRET_HEADER: "wrong"}])
def test_requests_without_the_secret_are_refused(client, headers):
    assert client.get("/approvals", headers=headers).status_code == 401


def test_without_a_configured_secret_everything_is_refused(runtime):
    open_client = TestClient(create_app(runtime, None))
    assert open_client.get("/approvals", headers={SECRET_HEADER: ""}).status_code == 401


# ---------------------------------------------------------------- reading


def test_pending_approvals_are_listed_with_the_request(client, runtime):
    approval_id = pending(runtime)
    [row] = client.get("/approvals", params={"status": "pending"}, headers=AUTH).json()
    assert row["id"] == approval_id and row["thread_id"] == "t1"
    assert row["request"]["tool"] == "update_reservation_passengers"
    assert client.get(f"/approvals/{approval_id}", headers=AUTH).json()["status"] == "pending"
    assert client.get("/approvals/999", headers=AUTH).status_code == 404


def test_customer_messages_wait_while_an_approval_is_pending(runtime):
    approval_id = pending(runtime)
    assert runtime.send("t1", "hello? any news?") == {
        "kind": "pending_approval",
        "approval_id": approval_id,
        "text": HOLD_TEXT,
    }


# ---------------------------------------------------------------- deciding


def test_approve_resumes_and_executes(client, runtime):
    approval_id = pending(runtime)
    response = client.post(
        f"/approvals/{approval_id}/decision",
        json={"decision": "approve", "reviewer": "hanan", "reason": "checked with customer"},
        headers=AUTH,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["next"] == {"kind": "reply", "text": FINAL}
    assert body["approval"]["status"] == "approved"
    assert body["approval"]["time_to_decision_s"] >= 0
    assert done(runtime) == [SWAP]


def test_edit_resumes_with_the_edited_args(client, runtime):
    approval_id = pending(runtime)
    response = client.post(
        f"/approvals/{approval_id}/decision",
        json={"decision": "edit", "edited_args": FIXED, "reviewer": "hanan", "reason": "keep"},
        headers=AUTH,
    )
    assert response.json()["approval"]["status"] == "edited"
    assert done(runtime) == [FIXED]


def test_reject_resumes_without_executing(client, runtime):
    approval_id = pending(runtime)
    response = client.post(
        f"/approvals/{approval_id}/decision",
        json={"decision": "reject", "reviewer": "hanan", "reason": "takeover"},
        headers=AUTH,
    )
    assert response.json()["next"]["kind"] == "reply"
    assert done(runtime) == []


def test_a_decision_is_taken_once(client, runtime):
    approval_id = pending(runtime)
    body = {"decision": "approve", "reviewer": "a"}
    first = client.post(f"/approvals/{approval_id}/decision", json=body, headers=AUTH)
    assert first.status_code == 200
    second = client.post(f"/approvals/{approval_id}/decision", json=body, headers=AUTH)
    assert second.status_code == 409


def test_edit_needs_edited_args_and_bad_decisions_are_rejected(client, runtime):
    approval_id = pending(runtime)
    url = f"/approvals/{approval_id}/decision"
    assert (
        client.post(url, json={"decision": "edit", "reviewer": "a"}, headers=AUTH).status_code
        == 422
    )
    assert (
        client.post(url, json={"decision": "maybe", "reviewer": "a"}, headers=AUTH).status_code
        == 422
    )
    assert client.get(f"/approvals/{approval_id}", headers=AUTH).json()["status"] == "pending"
