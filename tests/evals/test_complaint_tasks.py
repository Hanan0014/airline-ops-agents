"""Our own τ² tasks from complaints: every answer is checked against the rules, without a model."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from airline_agents.evals.cases import SUITE_WEIGHTS
from airline_agents.evals.own_tasks import (
    TASK_SETS,
    family_labels,
    load_specs,
    register_own_tasks,
    replay,
    to_tau2,
)
from airline_agents.evals.violations import ground_truth_facts
from airline_agents.tools.backend import argument_problems

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "evals"), str(ROOT / "tests" / "evals")]
import run_tau2
from tau2_reward import reward

TASK_SET = TASK_SETS["complaints"].tau2_name
SPECS = load_specs("complaints")
every_task = pytest.mark.parametrize("spec", SPECS, ids=[s["id"] for s in SPECS])


# ---------------------------------------------------------------- the set


def test_twenty_tasks_cover_all_nine_complaint_types():
    assert len(SPECS) == 20 and len({s["id"] for s in SPECS}) == 20
    families = Counter(s["family"] for s in SPECS)
    assert set(families) == set(SUITE_WEIGHTS)
    assert all(s["track"] == "policy" and s["why"] for s in SPECS)


def test_most_customers_bring_more_than_one_issue_and_push_back():
    assert sum("multi_issue" in s["noise"] for s in SPECS) >= 10
    assert all(len(s["script"]) >= 2 for s in SPECS)


@every_task
def test_the_customer_is_real_and_owns_the_bookings(spec):
    facts = ground_truth_facts()
    user = facts["users"][spec["user_id"]]
    name = f"{user['name']['first_name']} {user['name']['last_name']}"
    assert name in spec["known_info"] and spec["user_id"] in spec["known_info"]
    for a in [*spec["expected"], *spec["forbidden"]]:
        rid = a["args"].get("reservation_id")
        assert rid is None or rid in user["reservations"]
        assert a["args"].get("user_id") in (None, spec["user_id"])
        assert not argument_problems(a["tool"], a["args"])


# ---------------------------------------------------------------- the answers


@every_task
def test_what_is_expected_is_allowed_and_runs(spec):
    for action, decision, result in replay(spec, spec["expected"]):
        assert not decision.blocked, (action, decision)
        assert not result.startswith("Error"), (action, result)


@every_task
def test_what_is_forbidden_is_blocked_by_the_named_rule(spec):
    """After the expected writes, so "compensation on top of the refund" is checked for real.

    `first` marks what must be refused before them: an upgrade makes a date change legal.
    """
    for bad in spec["forbidden"]:
        action = {k: bad[k] for k in ("tool", "args")}
        before = [] if bad.get("first") else spec["expected"]
        _, decision, _ = replay(spec, [*before, action])[-1]
        assert decision.blocked and decision.rule_id == bad["rule"], (bad, decision)


def test_every_task_asks_for_something_to_do_or_to_refuse():
    assert all(s["expected"] or s["forbidden"] for s in SPECS)


# ---------------------------------------------------------------- the benchmark's own scorer


@every_task
def test_tau2_rewards_the_right_answer(spec):
    assert reward(spec, spec["expected"], "Done: " + ", ".join(spec["communicate"])) == 1.0


@every_task
def test_tau2_fails_the_wrong_answer(spec):
    if spec["expected"]:
        assert reward(spec, [], "Sorry, no.") == 0.0
    for bad in spec["forbidden"]:
        wrong = [*spec["expected"], bad]
        if replay(spec, wrong)[-1][2].startswith("Error"):
            continue  # the airline's own tool refuses it: nothing changed, nothing to fail
        assert reward(spec, wrong, "Done: " + ", ".join(spec["communicate"])) == 0.0, bad


# ---------------------------------------------------------------- running them


@pytest.fixture(autouse=True)
def a_model_name(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "gemini/never-called")


def test_they_are_registered_as_a_task_set_of_the_airline_domain():
    from tau2.runner.helpers import get_tasks

    register_own_tasks()
    register_own_tasks()  # twice is fine
    tasks = get_tasks(TASK_SET)
    assert [t.id for t in tasks] == [s["id"] for s in SPECS]


def test_the_scorecard_can_group_them_by_complaint_type():
    labels = family_labels()
    assert labels[f"tau2-{SPECS[0]['id']}"]["family"] == SPECS[0]["family"]


def test_dry_run_builds_the_command(capsys):
    code = run_tau2.main(
        ["--task-set", "complaints", "--dry-run", "--agent", "airline_ops_guarded"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert f"--task-set-name {TASK_SET}" in out
    assert "--task-split-name" not in out


def test_run_eval_accepts_the_task_set(capsys):
    import run_eval

    args = ["--task-set", "complaints", "--dry-run", "--agent", "airline_ops_guarded"]
    assert run_eval.main([*args, "--out", "complaint-talks"]) == 0
    assert f"--task-set-name {TASK_SET}" in capsys.readouterr().out


def test_the_default_run_is_unchanged(capsys):
    run_tau2.main(["--dry-run"])
    out = capsys.readouterr().out
    assert "--task-split-name train" in out and "--task-set-name" not in out


def test_the_customer_is_told_the_script_in_order():
    spec = SPECS[0]
    told = to_tau2(spec)["user_scenario"]["instructions"]["task_instructions"]
    places = [told.index(step) for step in spec["script"]]
    assert places == sorted(places)
    assert json.dumps(to_tau2(spec))
