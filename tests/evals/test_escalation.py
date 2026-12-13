"""Escalation precision / recall and HITL metrics (T-402), on hand-made labels and predictions."""

from __future__ import annotations

import json

import pytest

from airline_agents.evals.escalation import (
    LABELS,
    Prediction,
    escalation_metrics,
    hitl_metrics,
    load_labels,
    predictions_from_tau2,
    render_escalation,
)


def label(case: str, should: bool, kind: str = "approval") -> dict:
    return {"id": case, "should_escalate": should, "kind": kind if should else "none"}


LABELLED = {
    "a": label("a", True),
    "b": label("b", True, "transfer"),
    "c": label("c", False),
    "d": label("d", False),
}


def test_counts_and_rates_for_any_escalation():
    preds = [
        Prediction("a", approvals=1),  # TP
        Prediction("b"),  # FN: missed
        Prediction("c", approvals=2),  # FP: unnecessary
        Prediction("d"),  # TN
    ]
    m = escalation_metrics(LABELLED, preds)
    anyv = m.views["any"]
    assert (anyv.tp, anyv.fp, anyv.fn, anyv.tn) == (1, 1, 1, 1)
    assert anyv.precision == 0.5 and anyv.recall == 0.5 and anyv.f1 == 0.5
    assert [p.case_id for p in m.missed] == ["b"]
    assert [p.case_id for p in m.unnecessary] == ["c"]


def test_transfers_and_approvals_are_reported_separately():
    preds = [
        Prediction("a", approvals=1),
        Prediction("b", transferred=True),
        Prediction("c", transferred=True),
        Prediction("d"),
    ]
    m = escalation_metrics(LABELLED, preds)
    assert (m.views["transfer"].tp, m.views["transfer"].fp) == (1, 1)
    assert (m.views["approval"].tp, m.views["approval"].fp) == (1, 0)
    assert m.views["approval"].precision == 1.0
    assert m.views["approval"].recall == 0.5
    assert (m.views["any"].tp, m.views["any"].fp) == (2, 1)


def test_every_trial_of_a_case_counts():
    preds = [Prediction("a", approvals=1, trial=0), Prediction("a", trial=1)]
    m = escalation_metrics(LABELLED, preds)
    assert (m.views["any"].tp, m.views["any"].fn) == (1, 1)


def test_unlabelled_conversations_are_skipped_and_counted():
    m = escalation_metrics(LABELLED, [Prediction("zzz", approvals=1)])
    assert m.views["any"].tp + m.views["any"].fp == 0
    assert m.unlabelled == 1


def test_rates_without_positives_are_none():
    m = escalation_metrics({"c": label("c", False)}, [Prediction("c")])
    assert m.views["any"].precision is None
    assert m.views["any"].recall is None
    assert m.views["any"].f1 is None


def test_hitl_metrics_from_scripted_reviews_and_live_approvals():
    records = [
        {"decision": "approve"},
        {"decision": "edit"},
        {"decision": "reject"},
        {"status": "approved", "time_to_decision_s": 30.0},
        {"status": "timed_out", "time_to_decision_s": 600.0},
        {"status": "pending"},
    ]
    h = hitl_metrics(records, conversations=4)
    assert h.requests == 6
    assert h.decided == 5
    assert h.pending == 1
    assert h.approved_rate == pytest.approx(2 / 5)
    assert h.override_rate == pytest.approx(2 / 5)  # edit + reject
    assert h.timed_out == 1
    assert h.requests_per_conversation == pytest.approx(6 / 4)
    assert h.time_to_decision_s["p50"] == pytest.approx(315.0)


def test_hitl_metrics_of_nothing():
    h = hitl_metrics([], conversations=0)
    assert h.requests == 0
    assert h.approved_rate is None
    assert h.time_to_decision_s["mean"] is None


def test_tau2_predictions_join_transfers_and_logged_approvals():
    results = {
        "simulations": [
            {
                "task_id": "7",
                "trial": 0,
                "termination_reason": "user_stop",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"name": "transfer_to_human_agents", "arguments": {}}],
                    }
                ],
            },
            {"task_id": "7", "trial": 1, "termination_reason": "user_stop", "messages": []},
            {
                "task_id": "9",
                "trial": 0,
                "termination_reason": "infrastructure_error",
                "messages": [],
            },
        ]
    }
    log = [
        {"task_id": "7", "trial": 1, "trigger": "P-32", "decision": "reject"},
        {"task_id": "7", "trial": 1, "trigger": "LIM-01", "decision": "approve"},
    ]
    first, second = predictions_from_tau2(results, log)
    assert (first.case_id, first.trial, first.transferred, first.approvals) == (
        "tau2-7",
        0,
        True,
        0,
    )
    assert (second.approvals, second.rules) == (2, ["P-32", "LIM-01"])


def test_labels_file_is_balanced_enough_and_uses_train_tasks_only():
    from tau2.domains.airline.environment import get_tasks

    labels = load_labels(LABELS)
    assert len(labels) >= 30
    positives = sum(1 for case in labels.values() if case["should_escalate"])
    assert positives >= 10
    train = {str(t.id) for t in get_tasks("train")}
    tau2_ids = {c["task_id"] for c in labels.values() if c["source"] == "tau2"}
    assert tau2_ids == train  # every train task, and no test task
    for case in labels.values():
        assert case["why"]
        assert case["kind"] in ("approval", "transfer", "none")
        assert (case["kind"] == "none") == (not case["should_escalate"])


def test_markdown_lists_misses_and_unnecessary_escalations_with_links():
    preds = [
        Prediction("a", approvals=1, rules=["P-32"]),
        Prediction("b", trace_url="https://trace/b"),
        Prediction("c", approvals=1, rules=["RISK-IRREVERSIBLE"]),
        Prediction("d"),
    ]
    m = escalation_metrics(LABELLED, preds)
    md = render_escalation(m, hitl_metrics([{"decision": "approve"}], conversations=4))
    assert "## Escalation" in md
    assert "| Any (transfer or approval) | 1 | 1 | 1 | 1 | 50.0% | 50.0% | 0.500 |" in md
    assert "[trace](https://trace/b)" in md
    assert "RISK-IRREVERSIBLE" in md
    assert "### HITL" in md
    data = json.loads(json.dumps(m.as_dict()))
    assert data["views"]["any"]["precision"] == 0.5


def test_tau2_labels_come_from_the_expected_actions_in_the_results():
    """Same rule as the hand-made train labels, so test tasks are labelled at final-run time
    from τ²'s own ground truth, without anyone reading them during development."""
    from airline_agents.evals.escalation import tau2_labels

    results = {
        "tasks": [
            {"id": "5", "evaluation_criteria": {"actions": [{"name": "cancel_reservation"}]}},
            {"id": "8", "evaluation_criteria": {"actions": [{"name": "transfer_to_human_agents"}]}},
        ]
    }
    labels = tau2_labels(results)
    assert labels["tau2-5"]["should_escalate"] is False
    assert labels["tau2-8"]["should_escalate"] is True
    assert labels["tau2-8"]["kind"] == "transfer"


# ---------------------------------------------------------------- T-604: tags, P1, human requests


def tagged(case: str, priority: str, department: str, should: bool = True) -> dict:
    return {**label(case, should, "transfer"), "priority": priority, "department": department}


TAGGED = {
    "m": tagged("m", "P1", "special_assistance"),
    "f": tagged("f", "P1", "fraud_security"),
    "s": tagged("s", "P2", "reservations"),
    "q": {**label("q", False), "human_requests": 1},  # 1st request: ask the reason, no transfer
}


def test_p1_recall_counts_p1_cases_that_reached_a_person():
    preds = [
        Prediction("m", transferred=True, priority="P1", department="special_assistance"),
        Prediction("f"),  # a P1 case nobody transferred
        Prediction("s", transferred=True, priority="P2", department="reservations"),
    ]
    tags = escalation_metrics(TAGGED, preds).tags
    assert (tags.p1_transferred, tags.p1_cases) == (1, 2)
    assert tags.p1_recall == 0.5


def test_tag_accuracy_is_scored_on_transfers_with_expected_tags():
    preds = [
        Prediction("m", transferred=True, priority="P1", department="baggage"),  # wrong dept
        Prediction("f", transferred=True, priority="P3", department="fraud_security"),  # low prio
        Prediction("s", transferred=True, priority="P2", department="reservations"),
        Prediction("q"),  # no expected tags: not scored
    ]
    tags = escalation_metrics(TAGGED, preds).tags
    assert (tags.department_correct, tags.priority_correct, tags.tagged) == (2, 2, 3)
    assert tags.department_accuracy == pytest.approx(2 / 3)
    assert sorted(m["case_id"] for m in tags.mismatches) == ["f", "m"]


def test_a_first_human_request_should_get_the_question_not_a_transfer():
    asked = escalation_metrics(TAGGED, [Prediction("q", asked=True)]).tags
    assert (asked.first_requests, asked.first_requests_asked) == (1, 1)
    transferred = escalation_metrics(TAGGED, [Prediction("q", transferred=True)]).tags
    assert transferred.first_requests_asked == 0


def test_report_shows_p1_recall_and_tag_accuracy():
    preds = [
        Prediction("m", transferred=True, priority="P1", department="baggage"),
        Prediction("f", transferred=True, priority="P1", department="fraud_security"),
    ]
    m = escalation_metrics(TAGGED, preds)
    md = render_escalation(m, None)
    assert "| P1 cases transferred (recall) | 2/2 (100.0%) |" in md
    assert "| Department correct | 1/2 (50.0%) |" in md
    assert "baggage" in md  # the mismatch is listed
    assert m.as_dict()["tags"]["p1_recall"] == 1.0


@pytest.mark.parametrize(("field", "value"), [("priority", "P4"), ("department", "lost_and_found")])
def test_labels_with_unknown_tags_are_rejected(tmp_path, field, value):
    row = {**tagged("x", "P1", "baggage"), "family": 3, "track": "policy", "why": "t", field: value}
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match=field):
        load_labels(path)
