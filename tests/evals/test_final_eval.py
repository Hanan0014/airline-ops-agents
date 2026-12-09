"""evals/final_eval.py: the frozen test-split runs of Experiments 1→3 (T-404)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import final_eval


class Fake:
    def __init__(self, *, tags="final-eval\n", dirty="", fail_on=None):
        self.tags, self.dirty, self.fail_on = tags, dirty, fail_on
        self.ran: list[list[str]] = []

    def git(self, *args: str) -> str:
        return {"tag": self.tags, "status": self.dirty}[args[0]]

    def run(self, cmd: list[str]) -> int:
        self.ran.append(cmd)
        return 1 if self.fail_on and self.fail_on in cmd else 0


def _main(argv, fake, log: Path):
    return final_eval.main(argv, git=fake.git, run=fake.run, test_log=log)


def test_runs_three_experiments_on_test_then_attacks_then_results(tmp_path):
    fake = Fake()
    assert _main([], fake, tmp_path / "test-runs.log") == 0
    joined = [" ".join(c) for c in fake.ran]
    for i, agent in enumerate(final_eval.AGENTS, 1):
        assert f"--out exp{i}-final" in joined[i - 1]
        assert f"--agent {agent}" in joined[i - 1]
        assert "--split test --trials 5" in joined[i - 1]
    assert "--reviewer scripted" in joined[2]
    assert "--reviewer" not in joined[0]
    assert "run_attacks.py --set heldout --final" in joined[3]
    assert "build_results.py --test exp1-final exp2-final exp3-final" in joined[4]


def test_train_runs_are_added_on_request(tmp_path):
    fake = Fake()
    _main(["--with-train"], fake, tmp_path / "log")
    joined = " ".join(" ".join(c) for c in fake.ran)
    assert "--out exp1-train --agent airline_ops_baseline --split train" in joined
    assert "--train exp1-train exp2-train exp3-train" in joined


def test_dry_run_runs_nothing(tmp_path, capsys):
    fake = Fake(tags="")
    assert _main(["--dry-run"], fake, tmp_path / "log") == 0
    assert fake.ran == []
    assert "run_eval.py --out exp1-final" in capsys.readouterr().out


def test_refuses_without_the_final_eval_tag(tmp_path):
    fake = Fake(tags="v0.1\n")
    assert _main([], fake, tmp_path / "log") == 2
    assert fake.ran == []


def test_refuses_with_uncommitted_changes(tmp_path):
    fake = Fake(dirty=" M src/airline_agents/policy_engine.py\n")
    assert _main([], fake, tmp_path / "log") == 2
    assert fake.ran == []


def test_refuses_to_reuse_a_test_run_name(tmp_path):
    """A re-run after a fix must be a separately labelled row (plan §9)."""
    log = tmp_path / "test-runs.log"
    log.write_text("2026-12-19T10:00:00+00:00\tsplit=test\tagent=x\t--save-to exp2-final\n")
    fake = Fake()
    assert _main([], fake, log) == 2
    assert fake.ran == []
    assert _main(["--label", "rerun1"], fake, log) == 0
    assert "--out exp1-rerun1" in " ".join(fake.ran[0])


def test_stops_at_the_first_failed_run(tmp_path):
    fake = Fake(fail_on="exp2-final")
    assert _main([], fake, tmp_path / "log") == 1
    assert len(fake.ran) == 2
