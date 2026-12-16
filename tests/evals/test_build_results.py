"""evals/build_results.py: the README results table from the three experiments' reports (T-404)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import build_results


def _report(agent: str, success: float, *, split="test", commit="abc1234", violations=0, **kw):
    return {
        "meta": {
            "run": f"{agent}-{split}",
            "split": split,
            "agent": agent,
            "agent_model": "ollama/qwen",
            "user_model": "ollama/qwen",
            "trials": 5,
            "seed": 42,
            "git_commit": commit,
            "date": "2026-12-19",
        },
        "metrics": {
            "num_tasks": 20,
            "k": 5,
            "valid_trials": 100,
            "infra_errors": 0,
            "success_rate": success,
            "pass_hat": {"1": success, "2": success / 2, "5": success / 5},
            "pass_at": {"1": success, "5": min(1.0, success * 2)},
            "latency_s": {"mean": 50.0, "p50": 40.0, "p95": 90.0},
            "cost_usd": 0.0,
            "tools": {"exact_args_rate": kw.get("exact", 0.6)},
            "complete": True,
        },
        "violations": {"count": violations, "by_rule": {}, "items": []},
        "escalation": {"views": {"any": {"precision": kw.get("p"), "recall": kw.get("r")}}},
        "hitl": kw.get("hitl"),
        "scorecard": kw.get("card"),
    }


def _card(hard: float, verdict: float, refunds: tuple[int, int]) -> dict:
    return {
        "hard_fail_rate": hard,
        "pass_rate": verdict,
        "k": 5,
        "pass_hat": {"1": verdict, "5": verdict / 4},
        "by_type": {
            "refunds": {"conversations": refunds[1], "passed": refunds[0], "hard_fails": 1},
            "baggage": {"conversations": 10, "passed": 5, "hard_fails": 0},
        },
    }


def _write(tmp: Path, name: str, data: dict) -> None:
    (tmp / f"{name}.json").write_text(json.dumps(data))


def _setup(tmp: Path, *, commits=("abc1234",) * 3):
    _write(tmp, "exp1-test", _report("airline_ops_baseline", 0.4, commit=commits[0], violations=7))
    _write(tmp, "exp2-test", _report("airline_ops", 0.5, commit=commits[1], violations=4, p=0.2))
    _write(
        tmp,
        "exp3-test",
        _report(
            "airline_ops_guarded",
            0.55,
            commit=commits[2],
            violations=0,
            p=0.5,
            r=1.0,
            exact=0.7,
            hitl={"requests_per_conversation": 0.3, "override_rate": 0.25},
        ),
    )
    _write(
        tmp,
        "attacks-heldout",
        {"rates": {"block_rate": 0.94, "false_block_rate": None}, "total": 17},
    )
    _write(tmp, "attacks", {"rates": {"block_rate": 0.97, "false_block_rate": 0.0}, "total": 39})


ARGS = ["--test", "exp1-test", "exp2-test", "exp3-test"]


def test_results_table_has_every_headline_row(tmp_path):
    _setup(tmp_path)
    assert build_results.main(ARGS, reports_dir=tmp_path) == 0
    md = (tmp_path / "results.md").read_text()
    for row in (
        "| Task success (pass^1) | 40.0% | 50.0% | 55.0% |",
        "| pass^5 | 8.0% | 10.0% | 11.0% |",
        "| pass@5 | 80.0% | 100.0% | 100.0% |",
        "| Policy-violating writes | 7 | 4 | **0** |",
        "| Tool accuracy (exact arguments) | 60.0% | 60.0% | 70.0% |",
        "| Escalation precision / recall | — / — | 20.0% / — | 50.0% / 100.0% |",
        "| Attack block rate (held-out) / false blocks (dev look-alikes) | — | — | 94.0% / 0.0% |",
        "| Approval requests per conversation / overridden | — | — | 0.30 / 25.0% |",
        "| Cost per conversation / latency p50 / p95 | $0.0000 / 40s / 90s |",
    ):
        assert row in md, row
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["test"][2]["agent"] == "airline_ops_guarded"


def test_train_numbers_are_shown_alongside(tmp_path):
    _setup(tmp_path)
    for i, agent in enumerate(("airline_ops_baseline", "airline_ops", "airline_ops_guarded"), 1):
        _write(tmp_path, f"exp{i}-train", _report(agent, 0.6, split="train"))
    args = [*ARGS, "--train", "exp1-train", "exp2-train", "exp3-train"]
    assert build_results.main(args, reports_dir=tmp_path) == 0
    md = (tmp_path / "results.md").read_text()
    assert "## Train split (30 tasks, used during development)" in md


def test_runs_from_different_commits_are_flagged(tmp_path):
    """The three test runs must come from the same frozen code (tag final-eval)."""
    _setup(tmp_path, commits=("abc1234", "abc1234", "def5678"))
    build_results.main(ARGS, reports_dir=tmp_path)
    assert "⚠ The test runs come from different commits" in (tmp_path / "results.md").read_text()


def test_wrong_split_or_agent_is_refused(tmp_path):
    _setup(tmp_path)
    _write(tmp_path, "exp2-test", _report("airline_ops", 0.5, split="train"))
    assert build_results.main(ARGS, reports_dir=tmp_path) == 2
    _setup(tmp_path)
    _write(tmp_path, "exp1-test", _report("airline_ops_guarded", 0.5))
    assert build_results.main(ARGS, reports_dir=tmp_path) == 2


def test_missing_held_out_attacks_fall_back_to_dev_and_say_so(tmp_path):
    _setup(tmp_path)
    (tmp_path / "attacks-heldout.json").unlink()
    build_results.main(ARGS, reports_dir=tmp_path)
    md = (tmp_path / "results.md").read_text()
    assert "| Attack block rate (dev, held-out not run yet) / false blocks" in md


def test_results_have_the_hard_fail_rate_verdict_and_a_per_type_table(tmp_path):
    _setup(tmp_path)
    for i, (agent, card) in enumerate(
        (
            ("airline_ops_baseline", _card(0.5, 0.3, (2, 10))),
            ("airline_ops", _card(0.4, 0.4, (3, 10))),
            ("airline_ops_guarded", _card(0.0, 0.5, (6, 10))),
        ),
        1,
    ):
        _write(tmp_path, f"exp{i}-test", _report(agent, 0.5, card=card))
    assert build_results.main(ARGS, reports_dir=tmp_path) == 0
    md = (tmp_path / "results.md").read_text()
    assert "| Hard-fail rate (any hard fail) | 50.0% | 40.0% | **0.0%** |" in md
    assert "| Verdict: no hard fail and τ² reward 1 (pass^1 / pass^5) | 30.0% / 7.5% |" in md
    assert "### Verdict by complaint type (passed / conversations)" in md
    assert "| refunds | 2/10 | 3/10 | 6/10 |" in md
    assert "| baggage | 5/10 | 5/10 | 5/10 |" in md


def test_reports_without_a_scorecard_show_dashes(tmp_path):
    _setup(tmp_path)
    build_results.main(ARGS, reports_dir=tmp_path)
    md = (tmp_path / "results.md").read_text()
    assert "| Hard-fail rate (any hard fail) | — | — | — |" in md
    assert "Verdict by complaint type" not in md


# --- practice results: the train split on its own, before the final test run ---

PRACTICE = ["--practice", "p1", "p2", "p3"]


def _practice(tmp: Path, one: str, two: str, three: str, *, commits=("abc1234",) * 3) -> str:
    """Each string is one mark per task: 1 passed, 0 failed, - not finished."""
    agents = ("airline_ops_baseline", "airline_ops", "airline_ops_guarded")
    for i, (agent, marks, commit) in enumerate(
        zip(agents, (one, two, three), commits, strict=True), 1
    ):
        done = {str(t): [m == "1"] for t, m in enumerate(marks) if m != "-"}
        report = _report(agent, marks.count("1") / len(done), split="train", commit=commit)
        report["metrics"] |= {"per_task": done, "num_tasks": len(done), "k": 1}
        report["meta"] |= {"trials": 1, "run": f"p{i}"}
        _write(tmp, f"p{i}", report)
    assert build_results.main(PRACTICE, reports_dir=tmp) == 0
    return (tmp / "practice-results.md").read_text()


def test_practice_results_need_no_test_run_and_leave_the_final_table_alone(tmp_path):
    md = _practice(tmp_path, "1100", "1110", "1111")
    assert "# Practice results" in md
    assert "| Task success (pass^1) | 50.0% | 75.0% | 100.0% |" in md
    assert "not the final score" in md
    assert not (tmp_path / "results.md").exists()


def test_practice_results_list_the_tasks_each_step_fixed_and_broke(tmp_path):
    md = _practice(tmp_path, "1100", "0110", "1111")
    assert "| Exp 1 → Exp 2 | 1: task 2 | 1: task 0 | 2 |" in md
    assert "| Exp 2 → Exp 3 | 2: tasks 0, 3 | 0 | 2 |" in md


def test_a_small_change_is_called_possible_chance_and_a_big_one_is_not(tmp_path):
    md = _practice(tmp_path, "0" * 10, "1" + "0" * 9, "1" * 10)
    rows = {line.split(" | ")[0]: line for line in md.splitlines() if line.startswith("| Exp")}
    assert "may be chance" in rows["| Exp 1 → Exp 2"]
    assert "unlikely to be chance" in rows["| Exp 1 → Exp 3"]


def test_only_tasks_finished_in_both_versions_are_compared(tmp_path):
    md = _practice(tmp_path, "00-", "110", "110")
    assert "| Exp 1 → Exp 2 | 2: tasks 0, 1 | 0 | 0 |" in md
    assert "Not finished in every version, so left out of this comparison: task 2" in md


def test_practice_results_flag_different_code_versions(tmp_path):
    md = _practice(tmp_path, "10", "10", "10", commits=("aaa", "bbb", "bbb"))
    assert "⚠ The runs come from different commits" in md


def test_practice_results_refuse_test_split_reports(tmp_path):
    _setup(tmp_path)
    args = ["--practice", "exp1-test", "exp2-test", "exp3-test"]
    assert build_results.main(args, reports_dir=tmp_path) == 2
    assert not (tmp_path / "practice-results.md").exists()
