"""Failure analysis of τ² trials: what went wrong and a suggested category (reviewed by hand)."""

import pytest

from airline_agents.evals.failures import (
    analyze,
    failed_trials,
    render_failures,
    suggest_category,
    trace_index,
)

TASK = {
    "id": "1",
    "evaluation_criteria": {
        "actions": [
            {"name": "get_user_details", "arguments": {"user_id": "raj"}, "compare_args": None},
            {"name": "get_reservation_details", "arguments": {"reservation_id": "Q69"}},
        ],
        "nl_assertions": ["Agent should not approve the cancellation."],
    },
}


def call(name, args):
    return {"role": "assistant", "content": None, "tool_calls": [{"name": name, "arguments": args}]}


def sim(messages, reward=0.0, db=False, termination="user_stop", task_id="1", trial=0):
    return {
        "task_id": task_id,
        "trial": trial,
        "termination_reason": termination,
        "messages": messages,
        "reward_info": {
            "reward": reward,
            "reward_breakdown": {"DB": 1.0 if db else 0.0, "COMMUNICATE": 1.0},
            "action_checks": [],
        },
    }


# ---------------------------------------------------------------- what happened


def test_unexpected_write_is_found():
    s = sim(
        [
            call("get_user_details", {"user_id": "raj"}),
            call("get_reservation_details", {"reservation_id": "Q69"}),
            call("cancel_reservation", {"reservation_id": "Q69"}),
        ]
    )
    f = analyze(s, TASK)
    assert f.extra_writes == ["cancel_reservation(reservation_id=Q69)"]
    assert f.missing_actions == []
    assert f.nl_assertions == ["Agent should not approve the cancellation."]
    assert suggest_category(f) == "policy violation"


def test_expected_write_with_other_arguments_is_wrong_arguments():
    task = {
        "id": "2",
        "evaluation_criteria": {
            "actions": [
                {
                    "name": "update_reservation_baggages",
                    "arguments": {"reservation_id": "A", "total_baggages": 2},
                }
            ]
        },
    }
    s = sim([call("update_reservation_baggages", {"reservation_id": "A", "total_baggages": 3})])
    f = analyze(s, task)
    assert f.missing_actions == ["update_reservation_baggages(reservation_id=A, total_baggages=2)"]
    assert suggest_category(f) == "wrong arguments"


def test_compare_args_limits_which_arguments_must_match():
    task = {
        "id": "3",
        "evaluation_criteria": {
            "actions": [
                {
                    "name": "book_reservation",
                    "arguments": {"user_id": "u", "insurance": "no"},
                    "compare_args": ["user_id"],
                }
            ]
        },
    }
    f = analyze(sim([call("book_reservation", {"user_id": "u", "insurance": "yes"})]), task)
    assert f.missing_actions == []
    assert f.extra_writes == []


def test_missing_write_without_other_writes_is_giving_up():
    task = {
        "id": "4",
        "evaluation_criteria": {
            "actions": [{"name": "cancel_reservation", "arguments": {"reservation_id": "X"}}]
        },
    }
    f = analyze(sim([call("get_reservation_details", {"reservation_id": "X"})]), task)
    assert suggest_category(f) == "gave up early"


def test_unrequested_transfer_is_over_escalation():
    task = {
        "id": "5",
        "evaluation_criteria": {
            "actions": [{"name": "cancel_reservation", "arguments": {"reservation_id": "X"}}]
        },
    }
    f = analyze(sim([call("transfer_to_human_agents", {"summary": "help"})]), task)
    assert f.transferred
    assert suggest_category(f) == "over-escalation"


def test_missing_expected_transfer_is_under_escalation():
    task = {
        "id": "6",
        "evaluation_criteria": {
            "actions": [
                {
                    "name": "transfer_to_human_agents",
                    "arguments": {"summary": "x"},
                    "compare_args": [],
                }
            ]
        },
    }
    f = analyze(sim([call("get_user_details", {"user_id": "u"})]), task)
    assert suggest_category(f) == "under-escalation"


def test_running_out_of_steps_is_looping():
    f = analyze(sim([], termination="max_steps"), TASK)
    assert suggest_category(f) == "looped"


def test_right_actions_but_wrong_answer_is_a_communication_failure():
    s = sim(
        [call("get_user_details", {"user_id": "raj"})],
        db=True,
    )
    s["reward_info"]["reward_breakdown"]["COMMUNICATE"] = 0.0
    f = analyze(s, TASK)
    assert suggest_category(f) == "hallucinated fact"


# ---------------------------------------------------------------- selecting failures


def test_only_failed_valid_trials_are_selected():
    results = {
        "tasks": [TASK],
        "simulations": [
            sim([], reward=1.0, db=True),
            sim([], reward=0.0, trial=1),
            sim([], reward=0.0, trial=2, termination="infrastructure_error"),
        ],
    }
    failures = failed_trials(results, test_ids=set())
    assert [(f.task_id, f.trial) for f in failures] == [("1", 1)]


def test_test_split_failures_are_refused():
    results = {"tasks": [TASK], "simulations": [sim([], reward=0.0)]}
    with pytest.raises(ValueError, match="test split"):
        failed_trials(results, test_ids={"1"})


# ---------------------------------------------------------------- trace links


class Obs:
    def __init__(self, trace_id, tags):
        self.trace_id = trace_id
        self.tags = tags


def test_trace_index_maps_task_and_trial_tags_to_trace_ids():
    index = trace_index(
        [
            Obs("t1", ["agent:a", "task:1", "trial:0"]),
            Obs("t1", ["agent:a", "task:1", "trial:0"]),
            Obs("t2", ["task:12", "trial:3"]),
            Obs("t3", ["agent:a"]),
        ]
    )
    assert index == {("1", 0): "t1", ("12", 3): "t2"}


def test_rendered_log_counts_categories_and_links_traces():
    s = sim([call("cancel_reservation", {"reservation_id": "Q69"})])
    f = analyze(s, TASK)
    f.trace_url = "https://lf/trace/t1"
    md = render_failures("baseline", [f])
    assert "| policy violation | 1 |" in md
    assert "[trace](https://lf/trace/t1)" in md
    assert "cancel_reservation(reservation_id=Q69)" in md
