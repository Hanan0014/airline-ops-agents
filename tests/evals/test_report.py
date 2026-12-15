"""Eval report: header (what was run) + metrics, as Markdown and JSON."""

import json
from dataclasses import replace

from airline_agents.evals.metrics import Trial, summarize
from airline_agents.evals.report import (
    RunMeta,
    infer_split,
    meta_from_results,
    render_markdown,
    to_json,
)


def _trial(task, n, reward, termination="user_stop"):
    return Trial(task, n, reward, termination, 120.0, 2000, 100, 0.001)


SPLITS = {"train": ["0", "1", "3"], "test": ["2", "5"]}

RESULTS = {
    "timestamp": "2026-12-09T14:43:53",
    "info": {
        "git_commit": "c05a4ce6f5064a0f7d75026dd106d97b4d081a20",
        "num_trials": 2,
        "seed": 42,
        "agent_info": {
            "implementation": "airline_ops_baseline",
            "llm": "gemini/gemini-3.5-flash-lite",
        },
        "user_info": {"implementation": "user_simulator", "llm": "gemini/gemma-4-31b-it"},
    },
    "simulations": [{"task_id": "0"}, {"task_id": "1"}, {"task_id": "0"}, {"task_id": "1"}],
}


def test_split_is_inferred_from_the_task_ids():
    assert infer_split(["0", "1"], SPLITS) == "train"
    assert infer_split(["2"], SPLITS) == "test"
    assert infer_split(["0", "2"], SPLITS) == "mixed"


def test_our_own_complaint_tasks_are_named_as_such():
    splits = {**SPLITS, "complaints": ["complaint-01", "complaint-02"]}
    assert infer_split(["complaint-02"], splits) == "complaints"
    assert infer_split(["complaint-02", "0"], splits) == "mixed"


def test_meta_comes_from_tau2_results():
    meta = meta_from_results("baseline", RESULTS, SPLITS, results_path="data/x/results.json")
    assert meta == RunMeta(
        run="baseline",
        split="train",
        agent="airline_ops_baseline",
        agent_model="gemini/gemini-3.5-flash-lite",
        user_model="gemini/gemma-4-31b-it",
        tasks=["0", "1"],
        trials=2,
        seed=42,
        git_commit="c05a4ce",
        date="2026-12-09",
        results_path="data/x/results.json",
    )


def _meta(**kw):
    defaults = {
        "run": "baseline",
        "split": "train",
        "agent": "airline_ops_baseline",
        "agent_model": "gemini/gemini-3.5-flash-lite",
        "user_model": "gemini/gemma-4-31b-it",
        "tasks": ["0", "1"],
        "trials": 2,
        "seed": 42,
        "git_commit": "c05a4ce",
        "date": "2026-12-09",
        "results_path": "data/x/results.json",
    }
    return RunMeta(**{**defaults, **kw})


def test_markdown_report_has_header_metrics_and_per_task_table():
    summary = summarize(
        [_trial("0", 0, 1.0), _trial("0", 1, 1.0), _trial("1", 0, 0.0), _trial("1", 1, 1.0)]
    )
    md = render_markdown(summary, _meta())
    assert md.startswith("# Eval: baseline")
    for expected in (
        "| Split | **train** |",
        "| Agent | `airline_ops_baseline` |",
        "| Agent model | `gemini/gemini-3.5-flash-lite` |",
        "| Trials per task (k) | 2 |",
        "| Success rate | 75.0% |",
        "| pass^1 | 0.750 |",
        "| pass^2 | 0.500 |",
        "| pass@2 | 1.000 |",
        "| 0 | ✓✓ | 2/2 |",
        "| 1 | ✗✓ | 1/2 |",
    ):
        assert expected in md, expected
    assert "⚠" not in md  # complete run, no warnings


def test_incomplete_runs_are_flagged_loudly():
    summary = summarize(
        [
            _trial("0", 0, 1.0),
            _trial("0", 1, 0.0, termination="infrastructure_error"),
            _trial("1", 0, 1.0),
        ]
    )
    md = render_markdown(summary, _meta())
    assert "⚠ **Incomplete run**" in md
    assert "1 infrastructure error" in md


def test_test_split_reports_carry_a_warning():
    summary = summarize([_trial("2", 0, 1.0)])
    assert "final numbers only" in render_markdown(summary, _meta(split="test", tasks=["2"]))


def test_json_report_round_trips():
    summary = summarize([_trial("0", 0, 1.0), _trial("1", 0, 0.0)])
    data = json.loads(to_json(summary, _meta()))
    assert data["meta"]["split"] == "train"
    assert data["metrics"]["pass_hat"] == {"1": 0.5}
    assert data["metrics"]["per_task"] == {"0": [True], "1": [False]}


def _tool_summary():
    from airline_agents.evals.tool_accuracy import ToolAccuracy

    trials = [
        replace(
            _trial("0", 0, 1.0),
            tools=ToolAccuracy(expected=2, right_tool=2, exact_args=2, normalised_args=2),
        ),
        replace(
            _trial("1", 0, 0.0),
            tools=ToolAccuracy(
                expected=2,
                right_tool=1,
                exact_args=0,
                normalised_args=1,
                missing=["cancel_reservation"],
                unnecessary=2,
                unnecessary_writes=1,
            ),
        ),
    ]
    return summarize(trials)


def test_markdown_report_has_tool_accuracy():
    md = render_markdown(_tool_summary(), _meta())
    for expected in (
        "## Tool accuracy",
        "| Right tool | 75.0% |",
        "| Exact arguments | 50.0% |",
        "| Normalised arguments | 75.0% |",
        "| Unnecessary calls per conversation | 1.00 |",
        "| Unnecessary writes per conversation | 0.50 |",
        "| Missing expected actions | 1 (in 1 of 2 conversations) |",
        "`cancel_reservation` × 1",
    ):
        assert expected in md, expected


def test_json_report_has_tool_accuracy():
    data = json.loads(to_json(_tool_summary(), _meta()))
    assert data["metrics"]["tools"]["exact_args_rate"] == 0.5


def test_report_says_when_there_is_no_ground_truth():
    md = render_markdown(summarize([_trial("0", 0, 1.0)]), _meta())
    assert "## Tool accuracy" in md
    assert "no expected actions in the results" in md
