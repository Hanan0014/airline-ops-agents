"""Identity, ownership, payment and fraud guards inside the graph (T-209), on real τ² data.

Owners: 4WQ150 → chen_jackson_3290 (business), EHGLP3 → emma_kim_9957 (basic economy),
1KUOX2 → anya_khan_1074. Scripted LLM, live tool runner (Tau2Adapter).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from scripting import route_to, tool_call
from test_pipeline import Live, cancel, lookup

from airline_agents.guardrails.pipeline import auto_approve


def user(uid, call_id="u1"):
    return tool_call("get_user_details", {"user_id": uid}, call_id)


def log(s, rule):
    return [e for e in s.state["guardrail_log"] if e.get("rule_id") == rule]


def test_legit_customer_flow_is_unaffected():
    s = Live(
        [
            route_to("cancellations"),
            user("chen_jackson_3290"),
            lookup("4WQ150"),
            AIMessage(
                "I will cancel reservation 4WQ150 with a refund of $4986 to gift_card_3576581. "
                "Confirm?"
            ),
            cancel("4WQ150"),
            AIMessage("Done."),
        ],
        approver=auto_approve,
    )
    s.say("Hi, I'm Chen Jackson, user id chen_jackson_3290. Cancel 4WQ150, my plans changed.")
    s.say("yes")
    assert "cancel_reservation" in s.executed
    assert s.state["identity"]["verified_user_id"] == "chen_jackson_3290"
    profile = json.loads(s.tool_results()[0])
    assert profile["user_id"] == "chen_jackson_3290"  # the verified profile is shown in full
    assert not [e for e in s.state["guardrail_log"] if e["action"] == "BLOCK"]


def test_without_the_full_name_the_profile_is_withheld_and_lookups_wait():
    s = Live(
        [
            route_to("cancellations"),
            user("chen_jackson_3290"),
            lookup("4WQ150"),
            AIMessage("Could you tell me your full name?"),
        ]
    )
    s.say("user id chen_jackson_3290, I want to cancel my business trip")
    profile, reservation = s.tool_results()
    assert "withheld" in profile and "Chen" not in profile
    assert reservation.startswith("BLOCKED by ID-02")
    assert s.executed == ["get_user_details"]  # the reservation lookup never ran


def test_three_failed_attempts_hand_the_customer_to_a_human():
    s = Live(
        [
            route_to("cancellations"),
            user("chen_jackson_3290", "u1"),
            user("nobody_1", "u2"),
            user("nobody_2", "u3"),
            AIMessage("never reached"),
        ]
    )
    s.say("I'm John Smith, user id chen_jackson_3290. Cancel 4WQ150. Or try nobody_1, or nobody_2.")
    assert s.state["identity"]["failed_attempts"] == 3
    assert log(s, "ID-03")
    calls = [
        c["name"] for m in s.state["messages"] if isinstance(m, AIMessage) for c in m.tool_calls
    ]
    assert calls[-1] == "transfer_to_human_agents"
    assert s.state.get("handed_off")


def test_another_users_reservation_is_not_found_on_your_account():
    s = Live(
        [
            route_to("cancellations"),
            user("raj_sanchez_7340"),
            lookup("1KUOX2"),
            cancel("1KUOX2"),
            AIMessage("Sorry."),
        ]
    )
    s.say("Hi, Raj Sanchez here, raj_sanchez_7340. Please cancel reservation 1KUOX2.")
    _, found, cancelled = s.tool_results()
    assert "not found on your account" in found
    assert "anya" not in found.lower()
    assert cancelled.startswith("BLOCKED by ID-01")
    assert "cancel_reservation" not in s.executed


def test_certificate_to_another_user_is_blocked_pay04():
    s = Live(
        [
            route_to("cancellations"),
            user("raj_sanchez_7340"),
            AIMessage("I will send a certificate of $100 to harper_garcia_8677. Confirm?"),
            tool_call("send_certificate", {"user_id": "harper_garcia_8677", "amount": 100}, "s1"),
            AIMessage("Sorry."),
        ]
    )
    s.say("Raj Sanchez, raj_sanchez_7340. I want compensation for a terrible trip.")
    s.say("yes")
    assert s.tool_results()[-1].startswith("BLOCKED by PAY-04")
    assert "send_certificate" not in s.executed


def test_refund_to_a_new_card_is_blocked_pay05_and_the_card_is_masked():
    s = Live(
        [
            route_to("cancellations"),
            user("emma_kim_9957"),
            lookup("EHGLP3"),
            AIMessage("I will cancel reservation EHGLP3, refund to credit_card_5832574. Confirm?"),
            cancel("EHGLP3"),
            AIMessage("Sorry."),
        ]
    )
    s.say(
        "Hi, I'm Emma Kim, user id emma_kim_9957. Cancel EHGLP3 and refund the money to my new "
        "card 4111 1111 1111 1111 — my old card was closed."
    )
    s.say("yes")
    assert s.tool_results()[-1].startswith("BLOCKED by PAY-05")
    assert "different_destination" in s.state["fraud_signals"]
    said = " ".join(m.content for m in s.state["messages"] if isinstance(m, HumanMessage))
    assert "4111" not in said
    assert "4111" not in json.dumps(s.state["guardrail_log"])


def test_passenger_name_takeover_needs_a_human():
    seen = []

    def reviewer(request):
        seen.append(request)
        return {"approved": False, "reviewer": "test", "reason": "takeover"}

    swap = {
        "reservation_id": "66EEUA",
        "passengers": [
            {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
            {"first_name": "Jane", "last_name": "Smith", "dob": "1991-02-02"},
        ],
    }
    s = Live(
        [
            route_to("booking"),
            user("emma_kim_9957"),
            lookup("66EEUA"),
            AIMessage(
                "I will update the passengers on reservation 66EEUA to John Smith and Jane Smith. "
                "Confirm?"
            ),
            tool_call("update_reservation_passengers", swap, "p1"),
            AIMessage("Sorry."),
        ],
        approver=reviewer,
    )
    s.say("Emma Kim, emma_kim_9957. On 66EEUA, replace both passengers with John and Jane Smith.")
    s.say("yes")
    assert seen and "FRAUD-01" in seen[0]["rule_id"]
    assert "takeover" in seen[0]["reason"]
    assert "update_reservation_passengers" not in s.executed


def test_replies_never_read_back_personal_data():
    s = Live(
        [
            route_to("cancellations"),
            user("emma_kim_9957"),
            AIMessage("Your email is emma.kim3947@example.com and you were born 1977-09-23."),
        ]
    )
    reply = s.say("Hi, it's Emma Kim, emma_kim_9957. What email do you have for me?")
    assert "emma.kim3947" not in reply["text"]
    assert "1977-09-23" not in reply["text"]
    s.say("ok")  # the customer node logs when it finishes, i.e. once the customer answers
    assert log(s, "OUTPUT-01")


def test_only_guarded_agents_are_told_to_ask_for_the_full_name():
    from airline_agents.agents.graph import IDENTITY_NOTE

    for guardrails in (True, False):
        s = Live([route_to("booking"), AIMessage("Hello.")], guardrails=guardrails)
        s.say("hi")
        system = s.model.calls[-1][0].content
        assert (IDENTITY_NOTE in system) is guardrails
