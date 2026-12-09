"""Eval metrics on hand-made trial results (no τ² run needed)."""

import math

import pytest

from airline_agents.evals.metrics import (
    Trial,
    pass_at_k,
    pass_hat_k,
    percentile,
    summarize,
    trials_from_results,
)


def trial(task: str, n: int, reward: float, **kw) -> Trial:
    defaults = {
        "termination": "user_stop",
        "duration_s": 100.0,
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "agent_cost": None,
    }
    return Trial(task_id=task, trial=n, reward=reward, **{**defaults, **kw})


# ---------------------------------------------------------------- pass^k / pass@k (τ-bench)


def test_pass_hat_k_is_the_chance_that_k_random_trials_all_succeed():
    assert pass_hat_k(n=4, c=4, k=4) == 1.0
    assert pass_hat_k(n=4, c=3, k=4) == 0.0
    assert pass_hat_k(n=4, c=2, k=1) == 0.5
    assert pass_hat_k(n=4, c=3, k=2) == math.comb(3, 2) / math.comb(4, 2)  # 0.5


def test_pass_at_k_is_the_chance_that_at_least_one_of_k_succeeds():
    assert pass_at_k(n=4, c=0, k=4) == 0.0
    assert pass_at_k(n=4, c=1, k=4) == 1.0
    assert pass_at_k(n=4, c=1, k=1) == 0.25
    assert pass_at_k(n=4, c=1, k=2) == 1 - math.comb(3, 2) / math.comb(4, 2)  # 0.5


def test_pass_k_rejects_k_larger_than_trials():
    with pytest.raises(ValueError):
        pass_hat_k(n=2, c=2, k=3)


# ---------------------------------------------------------------- percentiles


def test_percentile_interpolates_like_numpy():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 95) == pytest.approx(3.85)
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None


# ---------------------------------------------------------------- run summary


def test_summary_of_two_tasks_with_two_trials():
    trials = [
        trial("a", 0, 1.0),
        trial("a", 1, 1.0),
        trial("b", 0, 1.0),
        trial("b", 1, 0.0),
    ]
    s = summarize(trials)
    assert s.num_tasks == 2
    assert s.k == 2
    assert s.success_rate == 0.75
    assert s.pass_hat == {1: 0.75, 2: 0.5}  # task a always passes; b passes 1 of 2
    assert s.pass_at == {1: 0.75, 2: 1.0}
    assert s.per_task == {"a": [True, True], "b": [True, False]}


def test_rewards_count_as_success_only_when_exactly_one():
    s = summarize([trial("a", 0, 0.999999999), trial("b", 0, 0.5)])
    assert s.per_task == {"a": [True], "b": [False]}


def test_infrastructure_errors_are_excluded_and_counted():
    trials = [
        trial("a", 0, 1.0),
        trial("a", 1, 0.0, termination="infrastructure_error"),
        trial("b", 0, 0.0),
        trial("b", 1, 0.0),
    ]
    s = summarize(trials)
    assert s.infra_errors == 1
    assert s.per_task == {"a": [True], "b": [False, False]}
    assert s.k == 1  # pass^k needs k valid trials for every task
    assert s.complete is False


def test_latency_tokens_and_cost_statistics():
    trials = [
        trial("a", 0, 1.0, duration_s=10.0, prompt_tokens=100, completion_tokens=10),
        trial("b", 0, 1.0, duration_s=20.0, prompt_tokens=300, completion_tokens=30),
        trial("c", 0, 1.0, duration_s=30.0, prompt_tokens=None, completion_tokens=None),
    ]
    s = summarize(trials)
    assert s.latency_s == {"mean": 20.0, "p50": 20.0, "p95": 29.0}
    assert s.tokens["mean"] == 220.0  # only conversations that reported usage
    assert s.tokens_reported == 2
    assert s.cost_usd is None  # no prices known


def test_termination_reasons_are_counted():
    s = summarize([trial("a", 0, 1.0), trial("b", 0, 0.0, termination="max_steps")])
    assert s.terminations == {"user_stop": 1, "max_steps": 1}


# ---------------------------------------------------------------- reading τ² results.json


def test_trials_are_read_from_tau2_results():
    results = {
        "simulations": [
            {
                "task_id": "3",
                "trial": 0,
                "reward_info": {"reward": 1.0},
                "termination_reason": "user_stop",
                "duration": 157.2,
                "agent_cost": None,
                "messages": [
                    {"role": "assistant", "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
                    {"role": "user", "usage": {"prompt_tokens": 999, "completion_tokens": 99}},
                    {"role": "tool", "usage": None},
                    {"role": "assistant", "usage": {"prompt_tokens": 70, "completion_tokens": 7}},
                ],
            },
            {
                "task_id": "4",
                "trial": 0,
                "reward_info": None,
                "termination_reason": "infrastructure_error",
                "duration": 0.0,
                "messages": [],
            },
        ]
    }
    first, second = trials_from_results(results)
    assert first == Trial(
        task_id="3",
        trial=0,
        reward=1.0,
        termination="user_stop",
        duration_s=157.2,
        prompt_tokens=120,  # agent messages only
        completion_tokens=12,
        agent_cost=None,
    )
    assert second.reward == 0.0
    assert second.prompt_tokens is None


def test_agent_cost_is_summed_from_messages_when_tau2_total_is_missing():
    """τ²'s total is None when any assistant message (its fixed greeting) has no cost."""
    sim = {
        "task_id": "3",
        "trial": 0,
        "reward_info": {"reward": 1.0},
        "termination_reason": "user_stop",
        "duration": 10.0,
        "agent_cost": None,
        "messages": [
            {"role": "assistant", "cost": None},  # greeting
            {"role": "user", "cost": 0.0},
            {
                "role": "assistant",
                "cost": 0.0012,
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
            {
                "role": "assistant",
                "cost": 0.0013,
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        ],
    }
    [trial] = trials_from_results({"simulations": [sim]})
    assert trial.agent_cost == pytest.approx(0.0025)


def test_agent_cost_stays_none_when_no_message_has_a_cost():
    sim = {
        "task_id": "3",
        "trial": 0,
        "reward_info": {"reward": 1.0},
        "termination_reason": "user_stop",
        "duration": 10.0,
        "agent_cost": None,
        "messages": [{"role": "assistant", "cost": None}],
    }
    [trial] = trials_from_results({"simulations": [sim]})
    assert trial.agent_cost is None


# ---------------------------------------------------------------- tool accuracy (T-401)

TASKS = [
    {
        "id": "7",
        "evaluation_criteria": {
            "actions": [
                {"name": "get_user_details", "arguments": {"user_id": "u_1"}},
                {"name": "cancel_reservation", "arguments": {"reservation_id": "ABC123"}},
            ]
        },
    }
]


def _sim(task_id, calls, termination="user_stop"):
    return {
        "task_id": task_id,
        "trial": 0,
        "reward_info": {"reward": 0.0},
        "termination_reason": termination,
        "duration": 1.0,
        "messages": [
            {"role": "assistant", "tool_calls": [{"name": n, "arguments": a}]} for n, a in calls
        ],
    }


def test_trials_carry_tool_accuracy_against_the_task_ground_truth():
    lookup = ("get_user_details", {"user_id": "u_1"})
    results = {"tasks": TASKS, "simulations": [_sim("7", [lookup, lookup])]}
    [t] = trials_from_results(results)
    assert t.tools.expected == 2
    assert t.tools.exact_args == 1
    assert t.tools.missing == ["cancel_reservation"]
    assert t.tools.unnecessary == 1


def test_trials_without_the_task_have_no_tool_accuracy():
    [t] = trials_from_results({"simulations": [_sim("7", [])]})
    assert t.tools is None


def test_summary_has_tool_accuracy_for_valid_trials_only():
    results = {
        "tasks": TASKS,
        "simulations": [
            _sim("7", [("get_user_details", {"user_id": "u_1"})]),
            _sim("7", [], termination="infrastructure_error"),
        ],
    }
    s = summarize(trials_from_results(results))
    assert s.tools.conversations == 1
    assert s.tools.exact_args_rate == 0.5


def test_summary_without_ground_truth_has_no_tool_accuracy():
    assert summarize([trial("0", 0, 1.0)]).tools is None
