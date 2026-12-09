"""T-309: eval runs resolve approvals from the task's ground truth and log every escalation."""

from __future__ import annotations

import json

import pytest

from airline_agents.hitl.scripted_reviewer import (
    SCRIPTED_REVIEWER,
    InMemoryEscalationLog,
    JsonlEscalationLog,
    ScriptedReviewer,
    escalation_log_from_env,
)

CANCEL = {"name": "cancel_reservation", "arguments": {"reservation_id": "K1NW8N"}}
CERT = {
    "name": "send_certificate",
    "arguments": {"user_id": "mohamed_silva_9265", "amount": 300},
}
LOOKUP = {
    "name": "get_user_details",
    "arguments": {"user_id": "mohamed_silva_9265"},
    "compare_args": ["user_id"],
}


def request(tool: str, args: dict, rule_id: str = "P-32") -> dict:
    return {"kind": "approval", "tool": tool, "args": args, "rule_id": rule_id, "reason": "why"}


def reviewer(*actions: dict, log=None) -> ScriptedReviewer:
    return ScriptedReviewer("14", list(actions), log=log or InMemoryEscalationLog())


def test_action_in_the_ground_truth_is_approved():
    verdict = reviewer(CANCEL)(request("cancel_reservation", {"reservation_id": "K1NW8N"}))
    assert verdict["decision"] == "approve"
    assert verdict["reviewer"] == SCRIPTED_REVIEWER


def test_action_not_in_the_ground_truth_is_rejected():
    verdict = reviewer(CANCEL)(request("cancel_reservation", {"reservation_id": "OTHER1"}))
    assert verdict["decision"] == "reject"
    assert verdict["reason"]


def test_same_action_with_other_args_is_edited_to_the_ground_truth():
    verdict = reviewer(CERT)(
        request("send_certificate", {"user_id": "mohamed_silva_9265", "amount": 450})
    )
    assert verdict["decision"] == "edit"
    assert verdict["edited_args"] == CERT["arguments"]


def test_edit_needs_the_same_reservation_or_user():
    verdict = reviewer(CERT)(
        request("send_certificate", {"user_id": "someone_else_1", "amount": 300})
    )
    assert verdict["decision"] == "reject"


def test_compare_args_limit_what_must_match():
    verdict = reviewer(LOOKUP)(
        request("get_user_details", {"user_id": "mohamed_silva_9265", "extra": 1})
    )
    assert verdict["decision"] == "approve"


def test_edited_args_are_a_copy():
    verdict = reviewer(CERT)(
        request("send_certificate", {"user_id": "mohamed_silva_9265", "amount": 1})
    )
    verdict["edited_args"]["amount"] = 9
    assert CERT["arguments"]["amount"] == 300


def test_every_request_is_logged_with_trigger_decision_and_ground_truth():
    log = InMemoryEscalationLog()
    review = reviewer(CANCEL, log=log)
    review(request("cancel_reservation", {"reservation_id": "K1NW8N"}, rule_id="FRAUD-01"))
    review(request("cancel_reservation", {"reservation_id": "OTHER1"}))
    approved, rejected = log.records()
    assert approved["task_id"] == "14"
    assert approved["tool"] == "cancel_reservation"
    assert approved["trigger"] == "FRAUD-01"
    assert approved["decision"] == "approve"
    assert approved["in_ground_truth"] is True
    assert approved["escalation_needed"] is False  # ground truth does it as asked
    assert rejected["decision"] == "reject"
    assert rejected["escalation_needed"] is True
    assert rejected["task_expects_transfer"] is False


def test_log_says_when_the_task_expects_a_transfer():
    log = InMemoryEscalationLog()
    transfer = {"name": "transfer_to_human_agents", "arguments": {"summary": "x"}}
    reviewer(transfer, log=log)(request("cancel_reservation", {"reservation_id": "K1NW8N"}))
    [record] = log.records()
    assert record["task_expects_transfer"] is True


def test_reviewer_accepts_tau2_task_actions():
    from tau2.domains.airline.environment import get_tasks

    task = next(t for t in get_tasks("train") if t.evaluation_criteria.actions)
    action = next(a for a in task.evaluation_criteria.actions if a.requestor == "assistant")
    review = ScriptedReviewer.from_task(task, log=InMemoryEscalationLog())
    assert review.task_id == str(task.id)
    assert review(request(action.name, dict(action.arguments)))["decision"] == "approve"


def test_jsonl_log_appends_one_line_per_request(tmp_path):
    path = tmp_path / "escalations" / "run.jsonl"
    review = reviewer(CANCEL, log=JsonlEscalationLog(path))
    review(request("cancel_reservation", {"reservation_id": "K1NW8N"}))
    review(request("cancel_reservation", {"reservation_id": "OTHER1"}))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["decision"] for line in lines] == ["approve", "reject"]
    assert all(line["timestamp"] for line in lines)


def test_log_masks_customer_pii():
    log = InMemoryEscalationLog()
    person = {"first_name": "Raj", "last_name": "Sanchez", "dob": "1986-09-12"}
    reviewer(log=log)(request("update_reservation_passengers", {"passengers": [person]}))
    [record] = log.records()
    assert "1986-09-12" not in json.dumps(record)


@pytest.mark.parametrize("value", [None, ""])
def test_no_log_path_means_memory(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("AIRLINE_OPS_ESCALATION_LOG", raising=False)
    else:
        monkeypatch.setenv("AIRLINE_OPS_ESCALATION_LOG", value)
    assert isinstance(escalation_log_from_env(), InMemoryEscalationLog)


def test_log_path_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AIRLINE_OPS_ESCALATION_LOG", str(tmp_path / "e.jsonl"))
    assert isinstance(escalation_log_from_env(), JsonlEscalationLog)


# ---------------------------------------------------------------- inside the graph


def _decide(expected: list[dict]):
    """The approval pause of test_decisions, answered by the scripted reviewer."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_decisions import done_args, passenger_change

    log = InMemoryEscalationLog()
    s, pause = passenger_change()
    s.resume(ScriptedReviewer("t", expected, log=log)(pause))
    return s, done_args(s), log.records()


def test_graph_executes_the_ground_truth_edit():
    from test_decisions import FIXED

    expected = [{"name": "update_reservation_passengers", "arguments": FIXED}]
    s, done, [record] = _decide(expected)
    assert done == [FIXED]
    assert (record["decision"], record["trigger"]) == ("edit", "FRAUD-01")
    [review] = [e for e in s.state["guardrail_log"] if e["guardrail"] == "approval"]
    assert (review["action"], review["reviewer"]) == ("EDITED", SCRIPTED_REVIEWER)


def test_graph_skips_an_action_the_ground_truth_does_not_have():
    s, done, [record] = _decide([])
    assert done == []
    assert record["escalation_needed"] is True
    assert s.tool_results()[-1].startswith("Rejected by reviewer")


def test_log_carries_the_trial_set_by_the_agent():
    log = InMemoryEscalationLog()
    review = reviewer(CANCEL, log=log)
    review.trial = 3
    review(request("cancel_reservation", {"reservation_id": "K1NW8N"}))
    assert log.records()[0]["trial"] == 3
