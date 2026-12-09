"""T-306 "Done when": a run pauses for approval, the process dies, a new process resumes it from
the Postgres checkpoint with the decision sent through the API — for approve, edit and reject."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pg import postgres_dsn
from script_model import FINAL, FIXED, SWAP, ConversationScript

from airline_agents.hitl.api import SECRET_HEADER, create_app
from airline_agents.hitl.runtime import HOLD_TEXT, build_live_runtime

pytestmark = pytest.mark.skipif(
    postgres_dsn() is None, reason="project Postgres not running (docker compose up -d postgres)"
)
ROOT = HERE.parents[1]


def run_until_approval_then_die(thread: str) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, str(HERE / "restart_worker.py"), thread],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "decision,edited,status,executed",
    [
        ("approve", None, "approved", [SWAP]),
        ("edit", FIXED, "edited", [FIXED]),
        ("reject", None, "rejected", []),
    ],
)
def test_a_paused_run_survives_a_restart(decision, edited, status, executed):
    thread = f"restart-{uuid.uuid4().hex[:10]}"
    shown = run_until_approval_then_die(thread)
    assert shown["kind"] == "pending_approval" and shown["text"] == HOLD_TEXT

    # A new process: nothing in memory, everything from Postgres.
    runtime = build_live_runtime(ConversationScript(), dsn=postgres_dsn(), policy="# policy")
    assert runtime.current(thread)["kind"] == "approval"
    client = TestClient(create_app(runtime, "s3cret"))
    body = {"decision": decision, "reviewer": "hanan", "reason": "restart test"}
    if edited:
        body["edited_args"] = edited
    response = client.post(
        f"/approvals/{shown['approval_id']}/decision", json=body, headers={SECRET_HEADER: "s3cret"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["status"] == status
    assert response.json()["next"] == {"kind": "reply", "text": FINAL}  # agent tells the outcome

    state = runtime.graph.get_state({"configurable": {"thread_id": thread}}).values
    assert [d["args"] for d in state["facts"]["done"]] == executed
    assert state["identity"]["verified_user_id"] == "emma_kim_9957"  # earlier turns restored
