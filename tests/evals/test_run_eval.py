"""evals/run_eval.py: runs τ² through scripts/run_tau2.py, then writes the report (τ² stubbed)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_eval
import run_tau2

TRAIN = run_tau2.load_split("train")


def _fake_results(task_ids: list[str], trials: int) -> dict:
    return {
        "timestamp": "2026-12-09T10:00:00",
        "info": {
            "git_commit": "abcdef1234",
            "num_trials": trials,
            "seed": 42,
            "agent_info": {"implementation": "airline_ops_baseline", "llm": "gemini/x"},
            "user_info": {"implementation": "user_simulator", "llm": "gemini/y"},
        },
        "simulations": [
            {
                "task_id": t,
                "trial": n,
                "reward_info": {"reward": 1.0 if n == 0 else 0.0},
                "termination_reason": "user_stop",
                "duration": 60.0,
                "agent_cost": 0.001,
                "messages": [
                    {"role": "assistant", "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
                ],
            }
            for t in task_ids
            for n in range(trials)
        ],
    }


@pytest.fixture
def stub_tau2(monkeypatch, tmp_path):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        out = argv[argv.index("--save-to") + 1]
        trials = int(argv[argv.index("--num-trials") + 1])
        run_dir = tmp_path / "simulations" / out
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text(json.dumps(_fake_results(TRAIN[:2], trials)))
        return 0

    monkeypatch.setattr(run_tau2, "main", fake_main)
    return calls, tmp_path


def _run(tmp_path, *argv):
    return run_eval.main(
        list(argv), sim_dir=tmp_path / "simulations", reports_dir=tmp_path / "reports"
    )


def test_runs_tau2_with_our_flags_and_writes_reports(stub_tau2):
    calls, tmp = stub_tau2
    code = _run(
        tmp, "--agent", "airline_ops_baseline", "--trials", "2", "--out", "base", "--num-tasks", "2"
    )
    assert code == 0
    [argv] = calls
    for flag, value in (
        ("--agent", "airline_ops_baseline"),
        ("--num-trials", "2"),
        ("--save-to", "base"),
        ("--split", "train"),
        ("--num-tasks", "2"),
    ):
        assert argv[argv.index(flag) + 1] == value
    assert "--auto-resume" in argv  # re-running the same --out resumes instead of starting over
    md = (tmp / "reports" / "base.md").read_text()
    assert "| Split | **train** |" in md
    assert "| pass^2 | 0.000 |" in md
    data = json.loads((tmp / "reports" / "base.json").read_text())
    assert data["metrics"]["success_rate"] == 0.5


def test_report_only_skips_the_run(stub_tau2):
    calls, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_baseline", "--trials", "1", "--out", "r1")
    calls.clear()
    assert _run(tmp, "--out", "r1", "--report-only") == 0
    assert calls == []


def test_failed_tau2_run_still_reports_what_finished(stub_tau2, monkeypatch):
    _calls, tmp = stub_tau2
    original = run_tau2.main

    def crashing(argv):
        original(argv)
        return 1

    monkeypatch.setattr(run_tau2, "main", crashing)
    assert _run(tmp, "--agent", "airline_ops_baseline", "--trials", "1", "--out", "r2") == 1
    assert (tmp / "reports" / "r2.md").exists()


def test_missing_results_is_an_error(stub_tau2):
    _, tmp = stub_tau2
    assert _run(tmp, "--out", "nothing-here", "--report-only") == 1


def test_model_overrides_are_passed_through_env(stub_tau2, monkeypatch):
    _calls, tmp = stub_tau2
    monkeypatch.setenv("DEV_MODEL", "gemini/default")
    seen = {}

    def capture(argv):
        import os

        seen["agent"] = os.environ["DEV_MODEL"]
        seen["user"] = os.environ["USER_SIM_MODEL"]
        return 0

    monkeypatch.setattr(run_tau2, "main", capture)
    _run(tmp, "--trials", "1", "--out", "m", "--model", "gemini/a", "--user-model", "gemini/b")
    assert seen == {"agent": "gemini/a", "user": "gemini/b"}


def test_scripted_reviewer_flag_is_passed_to_tau2(stub_tau2):
    calls, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_guarded", "--out", "hitl", "--reviewer", "scripted")
    [argv] = calls
    assert argv[argv.index("--reviewer") + 1] == "scripted"


def test_reviewer_defaults_to_auto(stub_tau2):
    calls, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_guarded", "--out", "plain")
    [argv] = calls
    assert argv[argv.index("--reviewer") + 1] == "auto"


def test_report_has_escalation_and_hitl_from_the_reviewer_log(stub_tau2, tmp_path, monkeypatch):
    _, tmp = stub_tau2
    logs = tmp_path / "escalations"
    logs.mkdir()
    monkeypatch.setattr(run_eval, "ESCALATIONS_DIR", logs)
    (logs / "hitl.jsonl").write_text(
        json.dumps({"task_id": TRAIN[0], "trial": 0, "trigger": "P-32", "decision": "edit"}) + "\n"
    )
    _run(tmp, "--agent", "airline_ops_guarded", "--out", "hitl", "--reviewer", "scripted")
    md = (tmp / "reports" / "hitl.md").read_text()
    assert "## Escalation" in md
    assert "| Overridden (edited or rejected) | 100.0% |" in md
    data = json.loads((tmp / "reports" / "hitl.json").read_text())
    assert data["escalation"]["views"]["approval"]["fp"] == 1
    assert data["hitl"]["requests"] == 1


def test_report_without_a_reviewer_log_still_scores_transfers(stub_tau2):
    _, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_baseline", "--out", "plain")
    md = (tmp / "reports" / "plain.md").read_text()
    assert "## Escalation" in md
    assert "### HITL" not in md  # no approvals in this run


def test_report_has_policy_violations(stub_tau2, monkeypatch):
    from airline_agents.evals import violations

    found = [violations.Violation("1", 0, "cancel_reservation", "{}", "P-32", "not eligible")]
    monkeypatch.setattr(run_eval, "find_violations", lambda sims, tools: found)
    _, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_baseline", "--out", "viol")
    md = (tmp / "reports" / "viol.md").read_text()
    assert "## Policy violations" in md
    assert "| 1 | 0 | cancel_reservation | P-32 |" in md
    data = json.loads((tmp / "reports" / "viol.json").read_text())
    assert data["violations"]["count"] == 1
    assert data["violations"]["by_rule"] == {"P-32": 1}


def test_report_has_the_scorecard(stub_tau2, tmp_path):
    """One verdict per conversation: hard fails and τ²'s reward together."""
    _, tmp = stub_tau2
    _run(tmp, "--agent", "airline_ops_baseline", "--out", "card", "--trials", "2")
    md = (tmp / "reports" / "card.md").read_text()
    assert "## Scorecard" in md and "### By complaint type" in md
    data = json.loads((tmp / "reports" / "card.json").read_text())
    assert data["scorecard"]["conversations"] == 4
    assert data["scorecard"]["pass_rate"] == 0.5  # trial 0 has reward 1, no hard fails
    assert data["scorecard"]["hard_fail_rate"] == 0.0


def test_simulator_errors_from_the_audit_are_left_out(stub_tau2, monkeypatch):
    _, tmp = stub_tau2
    audit = tmp / "user-sim-errors"
    audit.mkdir()
    first = TRAIN[0]
    (audit / "sim.jsonl").write_text(
        json.dumps({"task_id": first, "trial": 1, "user_sim_error": True}) + "\n"
    )
    monkeypatch.setattr(run_eval, "USER_SIM_ERRORS_DIR", audit)
    _run(tmp, "--agent", "airline_ops_baseline", "--out", "sim", "--trials", "2")
    data = json.loads((tmp / "reports" / "sim.json").read_text())
    assert data["scorecard"]["user_sim_errors"] == 1
    assert data["scorecard"]["conversations"] == 3
