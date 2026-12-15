"""evals/compare.py: side-by-side table of two eval reports, overall and per request type."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import compare


def _report(per_task: dict[str, list[bool]], tokens: float, transfers: int) -> dict:
    flat = [r for rs in per_task.values() for r in rs]
    return {
        "meta": {"agent": "x", "split": "train", "trials": 2},
        "metrics": {
            "num_tasks": len(per_task),
            "k": 2,
            "valid_trials": len(flat),
            "infra_errors": 0,
            "success_rate": sum(flat) / len(flat),
            "pass_hat": {"1": sum(flat) / len(flat), "2": 0.25},
            "pass_at": {},
            "latency_s": {"mean": 50.0, "p50": 40.0, "p95": 90.0},
            "tokens": {"mean": tokens, "p50": tokens, "p95": tokens},
            "tokens_reported": len(flat),
            "cost_usd": 0.01,
            "terminations": {"user_stop": len(flat) - transfers, "transfer": transfers},
            "per_task": per_task,
            "complete": True,
        },
    }


LABELS = {"1": "booking", "2": "booking", "3": "cancellations"}


def test_category_success_uses_routing_labels():
    per_task = {"1": [True, True], "2": [False, True], "3": [False, False]}
    assert compare.category_success(per_task, LABELS) == {
        "booking": (3, 4),
        "cancellations": (0, 2),
    }


def test_markdown_table_has_both_runs_and_the_delta():
    a = _report({"1": [True, False], "2": [True, True], "3": [True, True]}, 20000, 0)
    b = _report({"1": [True, True], "2": [True, True], "3": [False, False]}, 15000, 2)
    md = compare.render(("baseline", a), ("multiagent", b), LABELS)
    assert "| Success rate | 83.3% | 66.7% | -16.7 pp |" in md
    assert "| booking tasks (2) | 75.0% | 100.0% | +25.0 pp |" in md
    assert "| cancellations tasks (1) | 100.0% | 0.0% | -100.0 pp |" in md
    assert "| Tokens / conversation (mean) | 20,000 | 15,000 | -25.0% |" in md


def test_labels_come_from_the_routing_set(tmp_path):
    rows = [
        {"id": "tau2-train-4", "expected_agent": "cancellations"},
        {"id": "bitext-x-0", "expected_agent": "booking"},
    ]
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert compare.task_labels(path) == {"4": "cancellations"}


def test_main_writes_the_comparison(tmp_path):
    for name, ok in (("a", True), ("b", False)):
        (tmp_path / f"{name}.json").write_text(json.dumps(_report({"1": [ok, ok]}, 100, 0)))
    assert compare.main(["a", "b", "--out", "a-vs-b"], reports_dir=tmp_path) == 0
    assert "| Success rate | 100.0% | 0.0% |" in (tmp_path / "a-vs-b.md").read_text()


def test_table_has_tool_accuracy_when_both_reports_have_it():
    a = _report({"1": [True, False]}, 1000, 0)
    b = _report({"1": [True, True]}, 1200, 0)
    a["metrics"]["tools"] = {"exact_args_rate": 0.6, "unnecessary_writes_per_conversation": 0.5}
    b["metrics"]["tools"] = {"exact_args_rate": 0.8, "unnecessary_writes_per_conversation": 0.1}
    md = compare.render(("baseline", a), ("guarded", b), LABELS)
    assert "| Tool calls with exact arguments | 60.0% | 80.0% | +20.0 pp |" in md
    assert "| Unnecessary writes / conversation | 0.50 | 0.10 |" in md


def test_older_reports_without_tool_accuracy_show_a_dash():
    a = _report({"1": [True]}, 1000, 0)
    md = compare.render(("old", a), ("new", a), LABELS)
    assert "| Tool calls with exact arguments | — | — |" in md


def test_runs_on_different_tasks_show_the_gap_with_its_uncertainty():
    fixed = _report({str(i): [i % 5 != 0] for i in range(30)}, 100, 0)
    generated = _report({f"gen-{i:02d}": [i % 2 == 0] for i in range(50)}, 100, 0)
    md = compare.render(("fixed", fixed), ("generated", generated), {})
    assert "different tasks" in md
    assert "-30.0 pp" in md and "95% interval -50.2 to -9.8 pp" in md


def test_runs_on_the_same_tasks_have_no_such_note():
    a = _report({"1": [True], "2": [False]}, 100, 0)
    assert "different tasks" not in compare.render(("a", a), ("b", a), {})
