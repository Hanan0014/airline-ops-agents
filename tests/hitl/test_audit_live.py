"""The live runtime writes every guardrail decision to the audit log (T-208), exactly once.

Until now only the τ² eval runtime wrote audit rows; the live service, where real approvals
happen, wrote none. The log itself says how many rows a conversation has, so a restarted
service neither repeats nor skips rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, ConversationScript

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.guardrails.audit import InMemoryAuditLog, JsonlAuditLog, audit_rows
from airline_agents.hitl.approvals import InMemoryApprovalStore
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.tools.tau2_adapter import Tau2Adapter


def graph():
    return build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )


def approved_conversation(runtime, thread="t1"):
    runtime.start(thread)
    runtime.send(thread, INTRO)
    approval_id = runtime.send(thread, "yes")["approval_id"]
    runtime.decide(approval_id, "approve", reviewer="hanan")


def logged(runtime, thread="t1"):
    values = runtime.graph.get_state({"configurable": {"thread_id": thread}}).values
    return values.get("guardrail_log") or []


def test_every_guardrail_decision_of_a_live_conversation_is_audited_once():
    audit = InMemoryAuditLog()
    runtime = LiveRuntime(graph(), InMemoryApprovalStore(), audit=audit)
    approved_conversation(runtime)
    rows = audit.rows()
    assert len(rows) == len(logged(runtime)) > 0
    assert {r.conversation_id for r in rows} == {"t1"}
    outcomes = [(r.layer, r.outcome) for r in rows]
    assert ("policy", "NEEDS_APPROVAL") in outcomes and ("approval", "APPROVED") in outcomes


def test_a_restarted_service_neither_repeats_nor_skips_rows():
    audit = InMemoryAuditLog()
    shared_graph = graph()
    first = LiveRuntime(shared_graph, InMemoryApprovalStore(), audit=audit)
    first.start("t1")
    first.send("t1", INTRO)
    before = len(audit.rows())
    restarted = LiveRuntime(shared_graph, first.approvals, audit=audit)  # forgets everything
    approval_id = restarted.send("t1", "yes")["approval_id"]
    restarted.decide(approval_id, "approve", reviewer="hanan")
    assert len(audit.rows()) == len(logged(restarted)) > before


def test_an_audit_outage_does_not_stop_the_conversation():
    class Down(InMemoryAuditLog):
        def write(self, rows):
            raise ConnectionError("audit database down")

    runtime = LiveRuntime(graph(), InMemoryApprovalStore(), audit=Down())
    approved_conversation(runtime)  # no exception
    assert runtime.current("t1")["kind"] == "reply"


def test_each_sink_counts_its_rows_per_conversation(tmp_path):
    for log in (InMemoryAuditLog(), JsonlAuditLog(tmp_path / "audit.jsonl")):
        event = {"guardrail": "policy", "action": "ALLOW"}
        log.write(audit_rows([event, event], conversation_id="a"))
        log.write(audit_rows([event], conversation_id="b"))
        assert (log.count_for("a"), log.count_for("b"), log.count_for("c")) == (2, 1, 0)
