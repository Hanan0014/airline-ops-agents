"""Reviewer decisions inside the graph (T-306): approve, edit (guardrails re-run), reject.

No approver is passed, so NEEDS_APPROVAL pauses the run with {"kind": "approval", ...} and the
reviewer's decision resumes it — exactly what the live runtime and the approval API do.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "guardrails"))
from scripting import route_to, tool_call
from test_pipeline import Live

from airline_agents.agents.nodes import TIMEOUT_TEXT

SWAP = {
    "reservation_id": "66EEUA",
    "passengers": [
        {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
        {"first_name": "Jane", "last_name": "Smith", "dob": "1991-02-02"},
    ],
}
FIXED = {
    "reservation_id": "66EEUA",
    "passengers": [
        {"first_name": "Emma", "last_name": "Kim", "dob": "1977-09-23"},
        {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
    ],
}


def passenger_change():
    """Booking proposes replacing both passengers on 66EEUA (takeover signal → approval)."""
    s = Live(
        [
            route_to("booking"),
            tool_call("get_user_details", {"user_id": "emma_kim_9957"}, "u1"),
            tool_call("get_reservation_details", {"reservation_id": "66EEUA"}, "l1"),
            AIMessage(
                "I will update the passengers on reservation 66EEUA to John Smith and Jane "
                "Smith. Confirm?"
            ),
            tool_call("update_reservation_passengers", SWAP, "p1"),
            AIMessage("All set — here is what happened."),
        ]
    )
    s.say("Emma Kim, emma_kim_9957. On 66EEUA, replace both passengers with John and Jane Smith.")
    pause = s.say("yes")
    assert pause["kind"] == "approval"
    return s, pause


def done_args(s):
    return [d["args"] for d in s.state["facts"]["done"]]


def test_approval_request_carries_what_a_reviewer_needs():
    _, pause = passenger_change()
    assert pause["tool"] == "update_reservation_passengers"
    assert "FRAUD-01" in pause["rule_id"]
    assert pause["passengers"] == ["John Smith", "Jane Smith"]
    assert "66EEUA" in pause["summary"]  # the agent's own summary the customer confirmed
    assert {"approve", "edit", "reject"} <= set(pause["alternatives"])
    assert pause["amount"] is None  # no money moves


def test_approve_executes_as_proposed():
    s, _ = passenger_change()
    reply = s.resume({"decision": "approve", "reviewer": "hanan", "reason": "ok"})
    assert reply == {"kind": "reply", "text": "All set — here is what happened."}
    assert done_args(s) == [SWAP]
    [review] = [e for e in s.state["guardrail_log"] if e["guardrail"] == "approval"]
    assert (review["action"], review["reviewer"]) == ("APPROVED", "hanan")


def test_reject_does_not_execute_and_the_agent_hears_why():
    s, _ = passenger_change()
    s.resume({"decision": "reject", "reviewer": "hanan", "reason": "looks like a takeover"})
    assert "update_reservation_passengers" not in s.executed
    assert s.tool_results()[-1].startswith("Rejected by reviewer: looks like a takeover")


def test_edit_runs_the_edited_args_after_rechecking_them():
    s, _ = passenger_change()
    s.resume({"decision": "edit", "edited_args": FIXED, "reviewer": "hanan", "reason": "keep Emma"})
    assert done_args(s) == [FIXED]
    assert "changed by the reviewer" in s.tool_results()[-1]
    actions = [e["action"] for e in s.state["guardrail_log"] if e["guardrail"] == "approval"]
    assert actions == ["EDITED"]


def test_an_edit_that_breaks_a_rule_is_blocked():
    s, _ = passenger_change()
    three = {**FIXED, "passengers": [*FIXED["passengers"], FIXED["passengers"][1]]}
    s.resume({"decision": "edit", "edited_args": three, "reviewer": "hanan", "reason": "x"})
    assert "update_reservation_passengers" not in s.executed
    assert s.tool_results()[-1].startswith("BLOCKED by P-25")


def test_an_edit_without_args_does_nothing():
    s, _ = passenger_change()
    s.resume({"decision": "edit", "reviewer": "hanan", "reason": "oops"})
    assert "update_reservation_passengers" not in s.executed
    assert s.tool_results()[-1].startswith("Error: the reviewer's edit had no arguments")


def test_legacy_approved_flag_still_works():
    s, _ = passenger_change()
    s.resume({"approved": True, "reviewer": "t"})
    assert done_args(s) == [SWAP]


# ---------------------------------------------------------------- timeout and unknown decisions (T-308)


def test_a_timed_out_approval_never_executes_even_if_marked_approved():
    """Fail closed: a timeout is a 'no', whatever else the verdict carries."""
    s, _ = passenger_change()
    s.resume({"decision": "timed_out", "approved": True, "reviewer": "system:timeout"})
    assert "update_reservation_passengers" not in s.executed
    assert TIMEOUT_TEXT in s.tool_results()[-1]
    [review] = [e for e in s.state["guardrail_log"] if e["guardrail"] == "approval"]
    assert (review["action"], review["follow_up"]) == ("TIMED_OUT", True)


def test_an_unknown_decision_fails_closed():
    s, _ = passenger_change()
    s.resume({"decision": "maybe", "approved": True, "reviewer": "t"})
    assert "update_reservation_passengers" not in s.executed
    actions = [e["action"] for e in s.state["guardrail_log"] if e["guardrail"] == "approval"]
    assert actions == ["REJECTED"]
