"""The live runtime shares pooled Postgres connections and survives dropped ones.

Before pools, the checkpointer held one connection for every conversation (all graph steps queued
behind it, and the service was dead after a database restart until it was restarted too), and
each store opened a new connection per call.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pg import postgres_dsn
from script_model import INTRO, ConversationScript

from airline_agents.hitl.runtime import build_live_runtime


@pytest.fixture
def dsn():
    found = postgres_dsn()
    if found is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    return found


def drop_all_other_connections(dsn):
    """What a database restart does to every open connection of the service."""
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )


def test_the_live_runtime_uses_connection_pools(dsn):
    from psycopg_pool import ConnectionPool

    runtime = build_live_runtime(ConversationScript(), dsn=dsn, policy="# policy")
    assert isinstance(runtime.graph.checkpointer.conn, ConnectionPool)
    assert isinstance(runtime.approvals.pool, ConnectionPool)


def test_conversations_continue_after_the_database_dropped_every_connection(dsn):
    import uuid

    runtime = build_live_runtime(ConversationScript(), dsn=dsn, policy="# policy")
    thread = f"pool-{uuid.uuid4().hex[:8]}"
    runtime.start(thread)
    runtime.send(thread, INTRO)

    drop_all_other_connections(dsn)

    approval = runtime.send(thread, "yes")  # checkpoint read/write + approvals insert
    assert approval["kind"] == "pending_approval"
    drop_all_other_connections(dsn)
    record, nxt = runtime.decide(approval["approval_id"], "approve", reviewer="r")
    assert record.status == "approved" and nxt["kind"] == "reply"
