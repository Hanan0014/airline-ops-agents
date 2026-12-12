"""T-612 in the live runtime: approvals carry the conversation's priority, and a P1 transfer
alerts a person at once (Telegram)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, ConversationScript
from test_telegram import CHAT, FakeBot

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.guardrails.decision import Decision
from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.pipeline import approval_request
from airline_agents.hitl.approvals import ApprovalRecord, InMemoryApprovalStore
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.hitl.telegram import TelegramChannel, render_card, render_transfer
from airline_agents.tools.tau2_adapter import Tau2Adapter

NEEDS = Decision("NEEDS_APPROVAL", "LIM-01", "Payout above $100")


def _facts_departing_tomorrow():
    facts = empty_facts()
    facts["reservations"]["ABC123"] = {
        "reservation_id": "ABC123",
        "flights": [{"flight_number": "HAT069", "date": "2024-05-16"}],
    }
    facts["flights"]["HAT069@2024-05-16"] = {"scheduled_departure_time_est": "08:00:00"}
    return facts


# ---------------------------------------------------------------- approvals


def test_an_approval_request_carries_the_conversation_priority():
    request = approval_request(
        "cancellations",
        "cancel_reservation",
        {"reservation_id": "ABC123"},
        NEEDS,
        facts=_facts_departing_tomorrow(),
        messages=[HumanMessage("Please cancel ABC123")],
    )
    assert request["priority"] == "P2"
    assert request["priority_reason"] == "departs within 24 hours"


def test_without_anything_urgent_the_priority_is_p3():
    request = approval_request(
        "cancellations", "cancel_reservation", {"reservation_id": "X"}, NEEDS, messages=[]
    )
    assert request["priority"] == "P3"


def test_the_card_shows_the_priority_first():
    request = {
        "tool": "cancel_reservation",
        "agent": "cancellations",
        "args": {"reservation_id": "ABC123"},
        "rule_id": "LIM-01",
        "reason": "Payout above $100",
        "priority": "P2",
        "priority_reason": "departs within 24 hours",
    }
    first = render_card(ApprovalRecord(3, "t", request)).splitlines()[0]
    assert first.startswith("[P2 Urgent]")
    assert "departs within 24 hours" in render_card(ApprovalRecord(3, "t", request))


def test_an_old_approval_without_a_priority_still_renders():
    request = {"tool": "cancel_reservation", "agent": "cancellations", "args": {}, "rule_id": "X"}
    assert render_card(ApprovalRecord(4, "t", request)).startswith("Approval #4")


# ---------------------------------------------------------------- transfer alerts


class Recorder:
    def __init__(self) -> None:
        self.transfers: list[tuple[str, dict]] = []

    def approval_created(self, record) -> None: ...

    def approval_decided(self, record) -> None: ...

    def transfer_created(self, thread_id, record) -> None:
        self.transfers.append((thread_id, record))


@pytest.fixture
def bot():
    return FakeBot()


@pytest.fixture
def setup(bot):
    recorder = Recorder()
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    channel = TelegramChannel(bot, CHAT)
    runtime = LiveRuntime(graph, InMemoryApprovalStore(), listeners=[recorder, channel])
    return runtime, recorder


def test_a_p1_transfer_alerts_the_reviewer_chat_at_once(setup, bot):
    runtime, recorder = setup
    runtime.start("t1")
    runtime.send("t1", "They broke my wheelchair on the flight, my user id is emma_kim_9957")
    [(thread, record)] = recorder.transfers
    assert thread == "t1"
    assert (record["priority"], record["department"]) == ("P1", "special_assistance")
    [alert] = bot.sent
    assert alert["chat_id"] == CHAT and alert["buttons"] is None
    assert alert["text"].startswith("[P1 Critical] Transfer")
    assert "damaged mobility aid" in alert["text"]


def test_a_transfer_is_reported_only_once(setup, bot):
    runtime, recorder = setup
    runtime.start("t1")
    runtime.send("t1", "They broke my wheelchair")
    runtime.send("t1", "Hello? Anyone?")
    assert len(recorder.transfers) == 1
    assert len(bot.sent) == 1


def test_a_normal_transfer_is_reported_but_sends_no_alert(setup, bot):
    runtime, recorder = setup
    runtime.start("t1")
    runtime.send("t1", "I want to talk to a human")
    runtime.send("t1", "HUMAN PLEASE")
    [(_, record)] = recorder.transfers
    assert record["priority"] == "P3"
    assert bot.sent == []


def test_no_transfer_no_report(setup):
    runtime, recorder = setup
    runtime.start("t1")
    runtime.send("t1", INTRO)
    assert recorder.transfers == []


def test_the_alert_never_shows_payment_ids_or_emails():
    record = {
        "priority": "P1",
        "priority_reason": "fraud on a live booking",
        "department": "fraud_security",
        "reason": "P1 case",
        "summary": "Card credit_card_4421 used; contact me at mia@example.com",
        "verified_user": None,
        "reservation_ids": ["ABC123"],
        "tried_so_far": [],
    }
    text = render_transfer("t9", record)
    assert "credit_card_4421" not in text and "mia@example.com" not in text
    assert "ABC123" in text and "fraud and security" in text
