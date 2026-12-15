"""Was it the simulated customer's fault? The audit, its file format and what the scorecard shows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airline_agents.evals.failures import CATEGORIES, render_customer_sheet
from airline_agents.evals.scorecard import (
    load_simulator_audit,
    load_user_sim_errors,
    render_scorecard,
    scorecard,
)

AUDIT = Path(__file__).resolve().parents[2] / "evals/reports/user-sim-errors/baseline.jsonl"


def sim(task_id, reward):
    return {
        "task_id": task_id,
        "trial": 0,
        "reward_info": {"reward": reward},
        "termination_reason": "user_stop",
        "messages": [],
    }


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def row(task_id, severity):
    return {
        "task_id": task_id,
        "trial": 0,
        "severity": severity,
        "user_sim_error": severity == "critical",
        "note": "why",
    }


def test_it_is_a_failure_category():
    assert "user_sim_error" in CATEGORIES


def test_only_critical_errors_are_left_out_of_the_score(tmp_path):
    path = write(tmp_path / "a.jsonl", row("1", "critical"), row("2", "minor"), row("3", "none"))
    assert load_simulator_audit(path) == {
        ("1", 0): "critical",
        ("2", 0): "minor",
        ("3", 0): "none",
    }
    assert load_user_sim_errors(path) == {("1", 0)}


@pytest.mark.parametrize(
    "bad",
    [
        {**row("1", "minor"), "user_sim_error": True},  # contradicts its severity
        {**row("1", "none"), "severity": "maybe"},
        {**row("1", "none"), "note": ""},
    ],
)
def test_a_contradictory_or_unexplained_row_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="task 1"):
        load_simulator_audit(write(tmp_path / "a.jsonl", bad))


def test_no_audit_file_means_nothing_checked(tmp_path):
    assert load_simulator_audit(tmp_path / "none.jsonl") == {}


def test_the_scorecard_says_how_many_failures_were_checked():
    results = {"tasks": [], "simulations": [sim("1", 0), sim("2", 0), sim("3", 0), sim("4", 1)]}
    card = scorecard(results, {}, {("1", 0)}, audit={("1", 0): "critical", ("2", 0): "minor"})
    assert (card.failures_checked, card.failures) == (2, 3)
    assert card.simulator_slips == 1
    text = render_scorecard(card)
    assert "2 of 3 failed conversations checked" in text
    assert "1 its fault (left out), 1 minor" in text


def test_the_customer_sheet_puts_the_instructions_next_to_what_was_said():
    conversation = {
        **sim("1", 0),
        "messages": [
            {"role": "user", "content": "Cancel it."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"name": "cancel_reservation", "arguments": {}}],
            },
        ],
    }
    task = {"id": "1", "user_scenario": {"instructions": {"reason_for_call": "Only if refunded"}}}
    sheet = render_customer_sheet(conversation, task)
    assert "Only if refunded" in sheet
    assert "Cancel it." in sheet and "cancel_reservation" in sheet


def test_every_failed_baseline_conversation_is_audited():
    """The 11 τ² failures plus tasks 12 and 33, which only our scorecard fails."""
    audit = load_simulator_audit(AUDIT)
    tasks = {"1", "7", "9", "10", "12", "14", "15", "17", "20", "21", "23", "33", "38"}
    assert {t for t, _ in audit} == tasks
