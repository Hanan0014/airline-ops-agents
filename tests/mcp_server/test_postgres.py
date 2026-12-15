"""The MCP server on the shared Postgres: a reviewer decides in the approval API."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hitl"))
from pg import postgres_dsn

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.hitl.api import SECRET_HEADER, create_app
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.mcp_server.__main__ import shared_stores
from airline_agents.mcp_server.gateway import Answer, Gateway
from airline_agents.tools.tau2_adapter import Tau2Adapter

DSN = postgres_dsn()


@pytest.mark.skipif(DSN is None, reason="project Postgres is not running")
def test_approved_in_the_api_then_made_by_the_server():
    backend, stores = Tau2Adapter(), shared_stores(DSN)
    del stores["ledger"]  # a test refund must not use up today's real limit
    gate = Gateway(backend_tool_runner(backend), "liam_muller_4931", **stores)
    args = {"reservation_id": "SJZTCZ"}
    gate.run("get_reservation_details", args)
    question = gate.question("cancel_reservation", args)
    gate.run("cancel_reservation", args, question, Answer(confirm=True, reason="health"))
    record = stores["approvals"].pending_for(gate.thread_id)

    api = TestClient(create_app(LiveRuntime(None, stores["approvals"]), "s"))
    answer = api.post(
        f"/approvals/{record.id}/decision",
        headers={SECRET_HEADER: "s"},
        json={"decision": "approve", "reviewer": "test"},
    )
    assert answer.status_code == 200
    assert not gate.check_approval(record.id).error
    assert backend.call("get_reservation_details", args).status == "cancelled"
    outcomes = [r.outcome for r in stores["audit"].rows() if r.conversation_id == gate.thread_id]
    assert outcomes == ["NEEDS_APPROVAL", "APPROVED"]
