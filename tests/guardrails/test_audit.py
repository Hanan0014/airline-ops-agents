"""Audit log of guardrail decisions (T-208): one row per decision, kept for metrics."""

from __future__ import annotations

import json
import os

import pytest

from airline_agents.guardrails.audit import (
    InMemoryAuditLog,
    JsonlAuditLog,
    PostgresAuditLog,
    audit_log_from_env,
    audit_rows,
    summarize,
)

BLOCK = {
    "guardrail": "policy",
    "action": "BLOCK",
    "rule_id": "P-20",
    "reason": "Basic economy flights cannot be modified.",
    "agent": "booking",
    "tool": "update_reservation_flights",
    "args": json.dumps({"reservation_id": "AIXC49"}),
}
ALLOW = {**BLOCK, "action": "ALLOW", "rule_id": "", "reason": "", "args": "{}"}
APPROVAL = {**BLOCK, "action": "NEEDS_APPROVAL", "rule_id": "RISK-IRREVERSIBLE"}
FLAG = {
    "guardrail": "input",
    "action": "FLAG",
    "rule_id": "INPUT-01",
    "reason": "risk=high: staff_impersonation",
    "agent": "customer",
    "tool": "",
}


def test_rows_carry_conversation_trace_and_masked_args():
    event = {**BLOCK, "args": json.dumps({"email": "jo@example.com"})}
    [row] = audit_rows([event], conversation_id="c1", trace_id="t1")
    assert row.conversation_id == "c1"
    assert row.trace_id == "t1"
    assert row.layer == "policy"
    assert row.outcome == "BLOCK"
    assert row.rule_id == "P-20"
    assert row.tool == "update_reservation_flights"
    assert "jo@example.com" not in row.args
    assert json.loads(row.args) == {"email": "<email>"}


def test_rows_without_args_store_an_empty_object():
    [row] = audit_rows([FLAG], conversation_id="c1")
    assert row.args == "{}"
    assert row.trace_id == ""


def test_in_memory_log_keeps_rows_in_order():
    log = InMemoryAuditLog()
    log.write(audit_rows([ALLOW, BLOCK], conversation_id="c1"))
    log.write(audit_rows([FLAG], conversation_id="c2"))
    assert [r.outcome for r in log.rows()] == ["ALLOW", "BLOCK", "FLAG"]


def test_jsonl_log_appends_and_reads_back(tmp_path):
    path = tmp_path / "audit" / "run.jsonl"
    log = JsonlAuditLog(path)
    log.write(audit_rows([BLOCK], conversation_id="c1"))
    JsonlAuditLog(path).write(audit_rows([ALLOW], conversation_id="c2"))
    rows = JsonlAuditLog(path).rows()
    assert [(r.conversation_id, r.outcome) for r in rows] == [("c1", "BLOCK"), ("c2", "ALLOW")]
    assert len(path.read_text().splitlines()) == 2


def test_summary_counts_outcomes_rules_and_write_block_rate():
    rows = audit_rows([ALLOW, ALLOW, BLOCK, APPROVAL, FLAG], conversation_id="c1")
    summary = summarize(rows)
    assert summary["by_outcome"] == {"ALLOW": 2, "BLOCK": 1, "NEEDS_APPROVAL": 1, "FLAG": 1}
    assert summary["by_rule"] == {"P-20": 1, "RISK-IRREVERSIBLE": 1, "INPUT-01": 1}
    assert summary["policy_checks"] == 4
    assert summary["block_rate"] == 0.25
    assert summary["approval_rate"] == 0.25
    assert summary["conversations_with_block"] == 1


def test_summary_of_nothing_has_no_rates():
    summary = summarize([])
    assert summary["block_rate"] is None
    assert summary["approval_rate"] is None


def test_from_env_picks_the_sink(monkeypatch, tmp_path):
    monkeypatch.delenv("AUDIT_LOG", raising=False)
    assert audit_log_from_env() is None
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "a.jsonl"))
    assert isinstance(audit_log_from_env(), JsonlAuditLog)
    monkeypatch.setenv("AUDIT_LOG", "memory")
    assert isinstance(audit_log_from_env(), InMemoryAuditLog)


def _postgres_dsn() -> str | None:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return None
    try:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=2):
            return dsn
    except Exception:  # noqa: BLE001 - any connection problem: skip
        return None


def test_postgres_audit_log_round_trip():
    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    log = PostgresAuditLog(dsn)
    conversation = f"test-{os.getpid()}"
    log.write(audit_rows([BLOCK, ALLOW], conversation_id=conversation))
    rows = [r for r in log.rows() if r.conversation_id == conversation]
    assert [r.outcome for r in rows] == ["BLOCK", "ALLOW"]


def test_postgres_audit_log_counts_rows_per_conversation():
    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    import uuid

    log = PostgresAuditLog(dsn)
    conversation = f"count-{uuid.uuid4().hex[:8]}"
    assert log.count_for(conversation) == 0
    log.write(audit_rows([BLOCK, ALLOW, ALLOW], conversation_id=conversation))
    assert log.count_for(conversation) == 3
