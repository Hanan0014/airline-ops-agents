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
