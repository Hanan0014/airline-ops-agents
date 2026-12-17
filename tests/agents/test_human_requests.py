"""T-612 in the graph: ask the reason once, transfer on the 2nd request, P1 at once, every
transfer tagged with department, priority and context (docs/complaint-evals.md §4)."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from scripting import route_to, tool_call

from airline_agents.agents.specialist import HANDED_OFF_TEXT, TRANSFER_TOOL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from test_pipeline import Live


def events(s, rule):
    return [e for e in s.state.get("guardrail_log", []) if e.get("rule_id") == rule]


def is_transfer(pause):
    return pause.get("kind") == "tool_call" and pause.get("name") == TRANSFER_TOOL


# ---------------------------------------------------------------- the ask-once rule


def test_first_request_asks_the_reason_without_calling_the_model():
    s = Live([AIMessage("unused")], live=False)
    reply = s.say("I want to talk to a human")
    assert reply["kind"] == "reply"
    assert "what is it about" in reply["text"].lower()
    assert s.model.calls == []  # decided in code
    assert s.state["human_requests"] == 1
    assert events(s, "HUM-01")


def test_first_request_with_a_known_reason_names_the_team_and_offers_to_help():
    s = Live([AIMessage("unused")], live=False)
    reply = s.say("I want a human, my suitcase never arrived")
    assert "baggage" in reply["text"].lower()
    assert "what is it about" not in reply["text"].lower()
    assert s.model.calls == []


def test_second_request_transfers_with_no_more_questions():
    s = Live([AIMessage("unused")], live=False)
    s.say("I want to talk to a human")
    pause = s.say("HUMAN!!!")
    assert is_transfer(pause)
    summary = pause["args"]["summary"]
    assert "P3" in summary and "level1_general" in summary
    assert s.state["active_agent"] == "human"
    assert s.model.calls == []
    assert events(s, "HUM-02")


def test_second_request_after_giving_a_reason_goes_to_that_department():
    s = Live(
        [route_to("cancellations"), AIMessage("Let me check your refund. What is your user id?")],
        live=False,
    )
    s.say("Get me a real person")
    reply = s.say("It's about my refund for a cancelled trip")
    assert reply["text"].startswith("Let me check")  # the agent tries to solve it
    calls = len(s.model.calls)
    pause = s.say("No. Just give me a person.")
    assert is_transfer(pause)
    assert "refunds_payments" in pause["args"]["summary"]
    assert len(s.model.calls) == calls  # no more questions from the model


def test_angry_but_solvable_is_not_a_human_request():
    s = Live([route_to("cancellations"), AIMessage("I'm sorry. What is your user id?")], live=False)
    reply = s.say("THIS IS RIDICULOUS, MY FLIGHT WAS CANCELLED AND I WANT A REFUND")
    assert reply["text"].startswith("I'm sorry")
    assert s.state.get("human_requests", 0) == 0


# ---------------------------------------------------------------- skip the question


def test_p1_case_transfers_at_once_with_the_right_tag():
    s = Live([AIMessage("unused")], live=False)
    pause = s.say("They broke my wheelchair on the flight and I can't get around")
    assert is_transfer(pause)
    summary = pause["args"]["summary"]
    assert "P1" in summary and "special_assistance" in summary
    assert "damaged mobility aid" in summary
    assert events(s, "HUM-03")
    assert s.model.calls == []


def test_customer_who_cannot_use_automation_is_transferred_at_once():
    s = Live([AIMessage("unused")], live=False)
    pause = s.say("I can't use this chat, I'm visually impaired. Please.")
    assert is_transfer(pause)
    assert events(s, "HUM-04")


# ---------------------------------------------------------------- every transfer carries the record


def test_an_agent_transfer_carries_verified_user_reservations_and_what_was_tried():
    s = Live(
        [
            route_to("cancellations"),
            tool_call("get_user_details", {"user_id": "raj_sanchez_7340"}, "u1"),
            tool_call("get_reservation_details", {"reservation_id": "Q69X3R"}, "l1"),
            tool_call(TRANSFER_TOOL, {"summary": "Wants a refund outside policy."}, "t1"),
            AIMessage("A colleague will take it from here."),
        ]
    )
    s.say("I'm Raj Sanchez, raj_sanchez_7340. Refund my reservation Q69X3R.")
    record = s.state["transfer"]
    assert record["verified_user"] == "raj_sanchez_7340"
    assert record["reservation_ids"] == ["Q69X3R"]
    assert record["department"] == "refunds_payments"
    assert record["summary"] == "Wants a refund outside policy."
    assert record["priority"] in ("P1", "P2", "P3")
    [event] = events(s, "ESC-01")
    assert event["action"] == "TRANSFER"
    assert "raj_sanchez_7340" in event["args"] and "Q69X3R" in event["args"]


def test_a_coordinator_transfer_is_tagged_too():
    s = Live([route_to("human", reason="lost bag claim", context="bag lost on HAT001")], live=False)
    pause = s.say("Hello, my bag got lost on flight HAT001, I need to file a claim")
    assert is_transfer(pause)
    summary = pause["args"]["summary"]
    assert "baggage" in summary and "lost bag claim" in summary


def test_without_guardrails_nothing_changes():
    s = Live([route_to("human", reason="asked for a human")], guardrails=False, live=False)
    pause = s.say("I want to talk to a human")
    assert is_transfer(pause)
    assert len(s.model.calls) == 1  # the coordinator decided
    assert not pause["args"]["summary"].startswith("[P")


def test_guarded_coordinator_is_told_human_requests_are_handled_in_code():
    """Decision 2026-12-14: the coordinator must not transfer on its own after the reason question
    (guarded graph only; Experiment 2's prompt is unchanged)."""
    guarded = Live([route_to("cancellations"), AIMessage("ok")], live=False)
    guarded.say("Hi, I need help with a refund")
    plain = Live([route_to("cancellations"), AIMessage("ok")], guardrails=False, live=False)
    plain.say("Hi, I need help with a refund")
    note = "handled in code"
    assert note in guarded.model.calls[0][0].content
    assert note not in plain.model.calls[0][0].content


# ---------------------------------------------------------------- a transfer is final


HOLD = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."


def transferred(*after, **kwargs):
    """The cancellations agent transfers the customer itself; `after` is what the model says next."""
    transfer = tool_call(TRANSFER_TOOL, {"summary": "cannot help"}, "t1")
    return Live([route_to("cancellations"), transfer, *after], **kwargs)


def test_after_an_agents_transfer_the_customer_is_not_transferred_again():
    """Practice run task 4: four transfers for one customer, because the model stayed in charge."""
    s = transferred(AIMessage(HOLD))
    assert s.say("I want money for my missed meeting") == {"kind": "reply", "text": HOLD}
    calls = len(s.model.calls)
    for message in ("Are you going to help me or not?", "Cancel my flight then"):
        assert s.say(message) == {"kind": "reply", "text": HANDED_OFF_TEXT}
    assert s.executed == [TRANSFER_TOOL]
    assert len(s.model.calls) == calls


def test_no_tool_runs_after_a_transfer_in_the_same_turn():
    again = tool_call(TRANSFER_TOOL, {"summary": "again"}, "t2")
    lookup = tool_call("get_reservation_details", {"reservation_id": "Q69X3R"}, "l1")
    s = transferred(again, lookup, AIMessage(HOLD))
    s.say("I want money for my missed meeting")
    assert s.executed == [TRANSFER_TOOL]
    assert [e["action"] for e in events(s, "ESC-02")] == ["BLOCK", "BLOCK"]


def test_without_guardrails_the_agent_stays_in_charge_after_a_transfer():
    s = transferred(AIMessage(HOLD), AIMessage("Still here."), guardrails=False)
    s.say("I want money for my missed meeting")
    assert s.say("Hello?") == {"kind": "reply", "text": "Still here."}
