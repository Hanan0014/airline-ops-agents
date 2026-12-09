"""Specialist ⇄ specialist handoffs with full context (T-304).

Mixed τ² train tasks 7, 14 and 23 need both specialists (cancel + change/book). The context the
receiving agent gets is built in code from what the conversation established, so it cannot be
forgotten or invented by the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from scripting import route_to, tool_call

from airline_agents.agents.handoff import (
    HANDOFF_TOOL,
    MAX_HANDOFFS_PER_TURN,
    HandoffContext,
    build_handoff_context,
    reasked_known_info,
)
from airline_agents.guardrails.facts import empty_facts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from test_pipeline import Live


def handoff(agent, request="change reservation 66EEUA to a later flight", call_id="h1"):
    return tool_call(
        HANDOFF_TOOL, {"agent": agent, "reason": "needs a change", "open_request": request}, call_id
    )


def user(uid="emma_kim_9957", call_id="u1"):
    return tool_call("get_user_details", {"user_id": uid}, call_id)


def lookup(rid, call_id="l1"):
    return tool_call("get_reservation_details", {"reservation_id": rid}, call_id)


# ---------------------------------------------------------------- the context, built in code


def test_context_comes_from_the_conversation_state():
    facts = empty_facts()
    facts["users"]["emma_kim_9957"] = {"user_id": "emma_kim_9957"}
    facts["reservations"]["EHGLP3"] = {"user_id": "emma_kim_9957"}
    facts["done"] = [{"tool": "cancel_reservation", "args": {"reservation_id": "EHGLP3"}}]
    state = {"facts": facts, "identity": {"verified_user_id": "emma_kim_9957"}}
    context = build_handoff_context(state, "cancellations", "booking", "x", "change 66EEUA")
    assert context.verified_user_id == "emma_kim_9957"
    assert context.reservation_ids == ["EHGLP3"]
    assert context.actions_taken == ["cancel_reservation EHGLP3"]
    assert context.open_request == "change 66EEUA"
    text = context.render()
    assert "emma_kim_9957" in text and "EHGLP3" in text and "cancel_reservation" in text


def test_without_identity_checks_the_looked_up_user_is_known():
    facts = empty_facts()
    facts["users"]["emma_kim_9957"] = {"user_id": "emma_kim_9957"}
    context = build_handoff_context({"facts": facts}, "booking", "cancellations", "r", "q")
    assert context.verified_user_id is None
    assert context.user_ids == ["emma_kim_9957"]


def test_context_is_a_validated_model():
    assert HandoffContext(source="booking", target="cancellations", reason="r").user_ids == []


# ---------------------------------------------------------------- in the graph


MIXED = (
    "I'm Emma Kim, emma_kim_9957. Please cancel EHGLP3, and then I'd like to move 66EEUA "
    "to a later flight."
)


def mixed_conversation(guardrails=False, after=None):
    """Cancellations looks things up, then hands the change over to Booking."""
    replies = [
        route_to("cancellations"),
        user(),
        lookup("EHGLP3"),
        handoff("booking"),
        *(after or [AIMessage("Which date would you like for 66EEUA?")]),
    ]
    s = Live(replies, guardrails=guardrails)
    reply = s.say(MIXED)
    return s, reply


def test_handoff_moves_the_conversation_in_the_same_turn():
    s, reply = mixed_conversation()
    assert reply == {"kind": "reply", "text": "Which date would you like for 66EEUA?"}
    assert s.state["active_agent"] == "booking"
    last = s.state["handoff_history"][-1]
    assert (last["source"], last["target"]) == ("cancellations", "booking")
    assert "emma_kim_9957" in last["context"] and "EHGLP3" in last["context"]
    assert "66EEUA" in last["context"]  # the open request


def test_receiving_agent_is_told_what_is_known_and_not_to_re_ask():
    s, _ = mixed_conversation()
    booking_prompt = s.model.calls[-1]
    note = " ".join(m.content for m in booking_prompt if m.type == "system")
    assert "emma_kim_9957" in note and "EHGLP3" in note
    assert "do not ask" in note.lower()
    assert "book_reservation" in s.model.call_tools[-1]  # Booking's tools now
    # Booking does not see Cancellations' tool calls (different tools), only the transcript
    assert not [m for m in booking_prompt if isinstance(m, ToolMessage)]


def test_the_handoff_call_is_answered_so_the_source_agent_history_stays_valid():
    s, _ = mixed_conversation()
    calls = {
        c["id"]
        for m in s.state["messages"]
        if isinstance(m, AIMessage)
        for c in m.tool_calls
        if c["name"] == HANDOFF_TOOL
    }
    answered = {m.tool_call_id for m in s.state["messages"] if isinstance(m, ToolMessage)}
    assert calls and calls <= answered


def test_identity_carries_over_so_the_next_agent_can_act_at_once():
    s, _ = mixed_conversation(
        guardrails=True,
        after=[lookup("66EEUA", "l2"), AIMessage("Found 66EEUA. Which date?")],
    )
    assert s.tool_results()[-1].startswith("{")  # looked up, not BLOCKED by ID-02
    assert s.state["identity"]["verified_user_id"] == "emma_kim_9957"


def test_handoff_to_an_unknown_agent_or_to_itself_is_refused():
    for target in ("cancellations", "finance"):
        s = Live(
            [route_to("cancellations"), handoff(target), AIMessage("Let me handle it.")],
            guardrails=False,
        )
        reply = s.say("cancel EHGLP3")
        assert reply["text"] == "Let me handle it."
        assert s.state["active_agent"] == "cancellations"
        assert s.tool_results()[-1].startswith("Error:")


def test_ping_pong_is_capped_per_turn():
    replies = [route_to("cancellations")]
    for i in range(MAX_HANDOFFS_PER_TURN + 1):
        target = "booking" if i % 2 == 0 else "cancellations"
        replies.append(handoff(target, call_id=f"h{i}"))
    replies.append(AIMessage("I'll handle it myself."))
    s = Live(replies, guardrails=False)
    reply = s.say("cancel EHGLP3 and change 66EEUA")
    assert reply["text"] == "I'll handle it myself."
    assert len([h for h in s.state["handoff_history"] if h["source"] != "coordinator"]) == (
        MAX_HANDOFFS_PER_TURN
    )
    assert "too many handoffs" in s.tool_results()[-1].lower()


def test_cap_resets_on_the_next_customer_message():
    s, _ = mixed_conversation()
    assert s.state["handoffs_this_turn"] == 1
    s.say("May 30 please")
    assert s.state["handoffs_this_turn"] == 0


def test_baseline_has_no_handoff_tool():
    from scripting import ScriptedModel

    from airline_agents.agents.baseline import build_baseline_graph

    model = ScriptedModel([AIMessage("hi")])
    build_baseline_graph(model, policy="p")
    assert HANDOFF_TOOL not in {t["function"]["name"] for t in model.bound_tools}


# ---------------------------------------------------------------- re-asked information (eval check)


def _handoff_record(context):
    return [{"source": "cancellations", "target": "booking", "reason": "r", "context": context}]


def test_re_asking_a_known_user_id_after_a_handoff_is_detected():
    messages = [
        HumanMessage("I'm Emma Kim, emma_kim_9957, cancel EHGLP3 and change 66EEUA"),
        AIMessage("Done with the cancellation.", name="cancellations"),
        AIMessage("Could you please give me your user ID?", name="booking"),
    ]
    found = reasked_known_info(messages, _handoff_record("user id emma_kim_9957; EHGLP3"))
    assert found == [("booking", "user id")]


def test_re_asking_a_known_reservation_id_is_detected():
    messages = [AIMessage("What is the reservation ID you want to change?", name="booking")]
    context = "user id emma_kim_9957; reservations 66EEUA"
    assert reasked_known_info(messages, _handoff_record(context)) == [("booking", "reservation id")]


def test_asking_for_new_information_is_fine():
    messages = [AIMessage("Which date would you like to fly instead?", name="booking")]
    assert reasked_known_info(messages, _handoff_record("user id emma_kim_9957")) == []


# ---------------------------------------------------------------- several payment methods (T-405)

SILVA = "I'm Mohamed Silva, user id mohamed_silva_9265."
SPLIT_BOOKING = {
    "user_id": "mohamed_silva_9265",
    "origin": "JFK",
    "destination": "SFO",
    "flight_type": "round_trip",
    "cabin": "business",
    "flights": [
        {"flight_number": "HAT023", "date": "2024-05-26"},
        {"flight_number": "HAT204", "date": "2024-05-28"},
        {"flight_number": "HAT100", "date": "2024-05-28"},
    ],
    "passengers": [
        {"first_name": "Mohamed", "last_name": "Silva", "dob": "1960-11-26"},
        {"first_name": "Raj", "last_name": "Sanchez", "dob": "1986-09-12"},
        {"first_name": "Liam", "last_name": "Wilson", "dob": "1980-03-27"},
    ],
    "payment_methods": [
        {"payment_id": "certificate_3765853", "amount": 500},
        {"payment_id": "gift_card_8020792", "amount": 198},
        {"payment_id": "gift_card_6136092", "amount": 129},
        {"payment_id": "credit_card_2198526", "amount": 1786},
    ],
    "total_baggages": 0,
    "nonfree_baggages": 0,
    "insurance": "no",
}


def test_cancel_and_rebook_lets_a_change_be_paid_with_several_methods():
    """τ² train task 14 (failure pattern 5): the change tool takes one payment method, so the
    route is cancel K1NW8N (Cancellations) and book again with four methods (Booking). The
    guardrails let every step through: identity, confirmation, payment rules, the approval."""
    s = Live(
        [
            route_to("booking"),
            user("mohamed_silva_9265"),
            lookup("K1NW8N"),
            AIMessage(
                "A flight change takes one payment method. To use your certificate and gift "
                "cards, I can cancel reservation K1NW8N (refund $567 to the original payment) "
                "and book the new business trip. Shall I cancel K1NW8N?"
            ),
            handoff("cancellations", "cancel K1NW8N, then book JFK-SFO business again", "h1"),
            tool_call("cancel_reservation", {"reservation_id": "K1NW8N"}, "c1"),
            handoff("booking", "book JFK-SFO business with certificate and gift cards", "h2"),
            AIMessage(
                "K1NW8N is cancelled. I will book reservation JFK to SFO round trip in business "
                "(HAT023 on May 26, HAT204 and HAT100 on May 28) for 3 passengers, no bags, no "
                "insurance, total $2,613: certificate_3765853 $500, gift_card_8020792 $198, "
                "gift_card_6136092 $129 and credit_card_2198526 $1,786. Shall I book it?"
            ),
            tool_call("book_reservation", SPLIT_BOOKING, "b1"),
            AIMessage("Booked."),
        ],
        approver=lambda r: {"approved": True, "reviewer": "t"},
    )
    s.say(f"{SILVA} Switch K1NW8N to business, paid with my certificates and gift cards.")
    s.say("Yes, cancel K1NW8N.")
    assert s.say("Yes, book it.") == {"kind": "reply", "text": "Booked."}
    assert [n for n in s.executed if n in ("cancel_reservation", "book_reservation")] == [
        "cancel_reservation",
        "book_reservation",
    ]
    assert not [r for r in s.tool_results() if r.startswith("BLOCKED")]
