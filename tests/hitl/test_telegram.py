"""Telegram approval card (T-307): the card a reviewer sees, the Approve / Reject buttons, and the
card update after any decision. A fake Bot API stands in for Telegram (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, SWAP, ConversationScript

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.hitl.approvals import ApprovalRecord, InMemoryApprovalStore
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.hitl.telegram import TelegramChannel, render_card
from airline_agents.tools.tau2_adapter import Tau2Adapter

CHAT = 4242


class FakeBot:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.edited: list[dict] = []
        self.answers: list[dict] = []

    def send_message(self, chat_id, text, buttons=None) -> int:
        self.sent.append({"chat_id": chat_id, "text": text, "buttons": buttons})
        return 100 + len(self.sent)

    def edit_message(self, chat_id, message_id, text) -> None:
        self.edited.append({"chat_id": chat_id, "message_id": message_id, "text": text})

    def answer_callback(self, callback_id, text) -> None:
        self.answers.append({"id": callback_id, "text": text})


@pytest.fixture
def bot():
    return FakeBot()


@pytest.fixture
def setup(bot):
    channel = TelegramChannel(bot, CHAT)
    graph = build_multiagent_graph(
        ConversationScript(),
        policy="# policy",
        run_tool=backend_tool_runner(Tau2Adapter()),
        checkpointer=InMemorySaver(),
        guardrails=True,
    )
    runtime = LiveRuntime(graph, InMemoryApprovalStore(), listeners=[channel])
    return runtime, channel


def pending(runtime, thread="t1"):
    runtime.start(thread)
    runtime.send(thread, INTRO)
    return runtime.send(thread, "yes")["approval_id"]


def press(data, *, chat=CHAT, user="hanan", callback="cb1"):
    return {
        "update_id": 1,
        "callback_query": {
            "id": callback,
            "data": data,
            "from": {"id": 7, "username": user, "first_name": "Hanan"},
            "message": {"message_id": 101, "chat": {"id": chat}},
        },
    }


def done(runtime, thread="t1"):
    facts = runtime.graph.get_state({"configurable": {"thread_id": thread}}).values["facts"]
    return [d["args"] for d in facts["done"]]


# ---------------------------------------------------------------- the card


def test_a_new_approval_sends_a_card_with_approve_and_reject_buttons(setup, bot):
    runtime, _ = setup
    approval_id = pending(runtime)
    [card] = bot.sent
    assert card["chat_id"] == CHAT
    assert card["buttons"] == [
        [("Approve", f"approve:{approval_id}"), ("Reject", f"reject:{approval_id}")]
    ]
    text = card["text"]
    for part in (
        f"Approval #{approval_id}",
        "update_reservation_passengers",
        "66EEUA",
        "John Smith, Jane Smith",
        "FRAUD-01",
        "I will update the passengers on reservation 66EEUA",  # the agent's summary
        f"/approvals/{approval_id}/decision",  # how to edit
    ):
        assert part in text, part


def test_the_card_never_shows_payment_ids_or_birth_dates():
    request = {
        "kind": "approval",
        "agent": "cancellations",
        "tool": "cancel_reservation",
        "args": {"reservation_id": "EHGLP3", "payment_id": "credit_card_123"},
        "rule_id": "LIM-01",
        "reason": "Payout above $100",
        "amount": 1743.0,
        "passengers": ["Emma Kim"],
        "summary": "I will cancel EHGLP3 and refund $1,743 to credit_card_123.",
        "alternatives": ["approve", "edit", "reject", "transfer"],
    }
    text = render_card(ApprovalRecord(5, "t", request))
    assert "$1,743.00" in text and "LIM-01" in text and "EHGLP3" in text
    assert "credit_card_123" not in text  # masked in the summary too
    assert "1990-01-01" not in render_card(ApprovalRecord(6, "t", {**request, "args": SWAP}))


# ---------------------------------------------------------------- the buttons


def test_approve_button_takes_the_same_decision_path_as_the_api(setup, bot):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(f"approve:{approval_id}"), runtime)
    record = runtime.approvals.get(approval_id)
    assert (record.status, record.reviewer) == ("approved", "telegram:@hanan")
    assert done(runtime) == [SWAP]  # the agent finished the action
    assert bot.answers[-1]["text"] == "Approved"


def test_reject_button_rejects_without_any_write(setup, bot):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(f"reject:{approval_id}"), runtime)
    assert runtime.approvals.get(approval_id).status == "rejected"
    assert done(runtime) == []


def test_the_card_is_updated_with_the_decision_and_loses_its_buttons(setup, bot):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(f"approve:{approval_id}"), runtime)
    [edit] = bot.edited
    assert edit["message_id"] == 101  # the card that was sent
    assert "APPROVED by telegram:@hanan" in edit["text"]


def test_decisions_taken_elsewhere_update_the_card_too(setup, bot):
    """API decision or timeout: the reviewer's phone must not keep showing live buttons."""
    runtime, _ = setup
    approval_id = pending(runtime)
    runtime.time_out_overdue(0)
    assert "TIMED OUT" in bot.edited[-1]["text"]
    assert runtime.approvals.get(approval_id).status == "timed_out"


def test_presses_from_another_chat_are_refused(setup, bot):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(f"approve:{approval_id}", chat=999), runtime)
    assert runtime.approvals.get(approval_id).status == "pending"
    assert done(runtime) == []
    assert bot.answers[-1]["text"] == "Not allowed from this chat."


def test_a_second_press_is_refused_after_the_decision(setup, bot):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(f"approve:{approval_id}"), runtime)
    channel.handle_update(press(f"reject:{approval_id}", callback="cb2"), runtime)
    assert runtime.approvals.get(approval_id).status == "approved"
    assert bot.answers[-1]["text"] == "Already decided: approved."


@pytest.mark.parametrize("data", ["approve", "edit:1", "approve:x", "drop table", "approve:999"])
def test_malformed_or_unknown_presses_do_nothing(setup, bot, data):
    runtime, channel = setup
    approval_id = pending(runtime)
    channel.handle_update(press(data), runtime)
    assert runtime.approvals.get(approval_id).status == "pending"
    assert bot.answers  # the button spinner is always answered


def test_updates_that_are_not_button_presses_are_ignored(setup, bot):
    runtime, channel = setup
    channel.handle_update(
        {"update_id": 2, "message": {"text": "hi", "chat": {"id": CHAT}}}, runtime
    )
    assert bot.answers == [] and bot.edited == []
