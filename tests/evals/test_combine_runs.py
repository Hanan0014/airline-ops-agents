"""evals/combine_runs.py: one run split over several days becomes one result, one trial per task."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import combine_runs

from airline_agents.evals.report import meta_from_results


def _sim(task: str, reward: float | None, trial: int = 0) -> dict:
    end = "infrastructure_error" if reward is None else "user_stop"
    info = None if reward is None else {"reward": reward}
    return {"task_id": task, "trial": trial, "termination_reason": end, "reward_info": info}


def _run(sims: list[dict], *, commit="a" * 40, model="gemini/x", seed=42) -> dict:
    return {
        "timestamp": "2026-12-17",
        "info": {
            "git_commit": commit,
            "num_trials": 5,
            "seed": seed,
            "agent_info": {"implementation": "airline_ops_baseline", "llm": model},
            "user_info": {"implementation": "user_simulator", "llm": "gemini/y"},
        },
        "tasks": [{"id": t} for t in sorted({s["task_id"] for s in sims})],
        "simulations": sims,
        "simulation_index": [{"stale": True}],
    }


def _save(root: Path, name: str, data: dict) -> None:
    (root / name).mkdir()
    (root / name / "results.json").write_text(json.dumps(data))


def _combined(root: Path) -> dict:
    return json.loads((root / "all" / "results.json").read_text())


def _main(root: Path) -> int:
    return combine_runs.main(["old", "new", "--out", "all"], sim_dir=root)


def test_unfinished_conversations_are_replaced_by_the_later_run(tmp_path):
    _save(tmp_path, "old", _run([_sim("1", 1.0), _sim("2", None)]))
    _save(tmp_path, "new", _run([_sim("2", 0.0)], commit="b" * 40))
    assert _main(tmp_path) == 0
    data = _combined(tmp_path)
    assert [(s["task_id"], s["reward_info"]["reward"]) for s in data["simulations"]] == [
        ("1", 1.0),
        ("2", 0.0),
    ]
    assert [t["id"] for t in data["tasks"]] == ["1", "2"]
    assert data["info"]["num_trials"] == 1
    assert "simulation_index" not in data


def test_the_first_finished_conversation_counts_not_the_best_one(tmp_path):
    """Picking the better of two tries would inflate the score."""
    _save(tmp_path, "old", _run([_sim("1", 0.0), _sim("1", 1.0, trial=1)]))
    _save(tmp_path, "new", _run([_sim("1", 1.0)]))
    assert _main(tmp_path) == 0
    assert [s["reward_info"]["reward"] for s in _combined(tmp_path)["simulations"]] == [0.0]


def test_a_task_that_never_finished_stays_visible_as_an_error(tmp_path):
    _save(tmp_path, "old", _run([_sim("1", 1.0), _sim("2", None)]))
    _save(tmp_path, "new", _run([_sim("2", None)]))
    assert _main(tmp_path) == 0
    ends = {s["task_id"]: s["termination_reason"] for s in _combined(tmp_path)["simulations"]}
    assert ends == {"1": "user_stop", "2": "infrastructure_error"}


def test_the_report_names_every_code_version(tmp_path):
    _save(tmp_path, "old", _run([_sim("1", 1.0)], commit="a" * 40))
    _save(tmp_path, "new", _run([_sim("2", 1.0)], commit="b" * 40))
    _main(tmp_path)
    meta = meta_from_results("all", _combined(tmp_path), {"train": ["1", "2"]}, "x")
    assert meta.git_commit == "aaaaaaa + bbbbbbb"


def test_runs_that_differ_in_model_or_seed_are_refused(tmp_path):
    _save(tmp_path, "old", _run([_sim("1", 1.0)]))
    _save(tmp_path, "new", _run([_sim("2", 1.0)], model="other/model"))
    assert _main(tmp_path) == 2
    (tmp_path / "new" / "results.json").write_text(json.dumps(_run([_sim("2", 1.0)], seed=7)))
    assert _main(tmp_path) == 2
    assert not (tmp_path / "all").exists()


def test_an_existing_run_is_never_overwritten(tmp_path):
    _save(tmp_path, "old", _run([_sim("1", 1.0)]))
    _save(tmp_path, "new", _run([_sim("2", 1.0)]))
    assert combine_runs.main(["old", "new", "--out", "old"], sim_dir=tmp_path) == 2
    assert len(json.loads((tmp_path / "old" / "results.json").read_text())["simulations"]) == 1
