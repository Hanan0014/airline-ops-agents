import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_tau2


@pytest.fixture(autouse=True)
def model_env(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "gemini/test-model")


def run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["run_tau2.py", "--dry-run", *argv])
    code = run_tau2.main()
    return code, capsys.readouterr().out


def test_split_sizes():
    train, test = run_tau2.load_split("train"), run_tau2.load_split("test")
    assert len(train) == 30
    assert len(test) == 20
    assert not set(train) & set(test)


def test_default_is_train(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, "--num-tasks", "2")
    assert code == 0
    assert "--task-split-name train" in out


def test_test_split_must_be_explicit(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, "--split", "test")
    assert code == 0
    assert "--task-split-name test" in out


def test_test_task_ids_refused_on_train(monkeypatch, capsys):
    test_id = run_tau2.load_split("test")[0]
    code, out = run(monkeypatch, capsys, "--task-ids", test_id)
    assert code == 2
    assert "TEST tasks" in out


def test_train_task_ids_allowed(monkeypatch, capsys):
    train_id = run_tau2.load_split("train")[0]
    code, out = run(monkeypatch, capsys, "--task-ids", train_id, "--num-trials", "1")
    assert code == 0
    assert "--task-split-name" not in out


def test_raw_split_flag_rejected(monkeypatch, capsys):
    code, _ = run(monkeypatch, capsys, "--task-split-name", "test")
    assert code == 2


def test_tau2_runs_in_process_with_our_agents_registered(monkeypatch, capsys):
    """τ² has no plugin loading, so it must run in this process after register()."""
    import tau2.cli
    from tau2.registry import registry

    seen = {}

    def fake_main():
        seen["argv"] = list(sys.argv)
        seen["registered"] = registry.get_agent_factory("airline_ops_baseline") is not None
        seen["run"] = os.environ.get("AIRLINE_OPS_RUN")
        seen["seed"] = os.environ.get("AIRLINE_OPS_RUN_SEED")

    monkeypatch.setattr(tau2.cli, "main", fake_main)
    monkeypatch.setattr(
        sys, "argv", ["run_tau2.py", "--agent", "airline_ops_baseline", "--save-to", "my-run"]
    )
    monkeypatch.delenv("AIRLINE_OPS_RUN", raising=False)
    monkeypatch.delenv("AIRLINE_OPS_RUN_SEED", raising=False)
    assert run_tau2.main() == 0
    assert seen["registered"]
    assert (seen["run"], seen["seed"]) == ("my-run", "42")  # for trace session + trial number
    assert seen["argv"][:2] == ["tau2", "run"]
    assert seen["argv"][seen["argv"].index("--agent") + 1] == "airline_ops_baseline"


def test_tau2_exit_code_is_returned(monkeypatch):
    import tau2.cli

    def failing_main():
        raise SystemExit(3)

    monkeypatch.setattr(tau2.cli, "main", failing_main)
    monkeypatch.setattr(sys, "argv", ["run_tau2.py"])
    assert run_tau2.main() == 3


def _capture_env(monkeypatch, argv):
    import tau2.cli

    seen = {}

    def fake_main():
        seen["reviewer"] = os.environ.get("AIRLINE_OPS_REVIEWER")
        seen["log"] = os.environ.get("AIRLINE_OPS_ESCALATION_LOG")
        seen["argv"] = list(sys.argv)

    monkeypatch.setattr(tau2.cli, "main", fake_main)
    monkeypatch.delenv("AIRLINE_OPS_REVIEWER", raising=False)
    monkeypatch.delenv("AIRLINE_OPS_ESCALATION_LOG", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_tau2.py", *argv])
    assert run_tau2.main() == 0
    return seen


def test_scripted_reviewer_is_off_by_default(monkeypatch):
    seen = _capture_env(monkeypatch, ["--agent", "airline_ops_guarded", "--save-to", "r"])
    assert seen["reviewer"] in (None, "")
    assert "--reviewer" not in seen["argv"]  # our flag, not τ²'s


def test_scripted_reviewer_flag_turns_it_on_and_names_the_escalation_log(monkeypatch):
    seen = _capture_env(
        monkeypatch,
        ["--reviewer", "scripted", "--agent", "airline_ops_guarded", "--save-to", "hitl-run"],
    )
    assert seen["reviewer"] == "scripted"
    assert seen["log"].endswith("evals/reports/escalations/hitl-run.jsonl")
    assert "--reviewer" not in seen["argv"]


def test_unknown_reviewer_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_tau2.py", "--dry-run", "--reviewer", "human"])
    with pytest.raises(SystemExit):
        run_tau2.main()
