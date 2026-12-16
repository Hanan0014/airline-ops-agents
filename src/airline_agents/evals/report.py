"""Eval reports: what was run (split, agent, models, seed, commit) and the metrics, as MD + JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from airline_agents.evals.metrics import Summary


@dataclass(frozen=True)
class RunMeta:
    run: str
    split: str  # train / test / complaints / generated / mixed — inferred from the task ids, never trusted from a flag
    agent: str
    agent_model: str
    user_model: str
    tasks: list[str]
    trials: int
    seed: int | None
    git_commit: str
    date: str
    results_path: str


def infer_split(task_ids: Sequence[str], splits: Mapping[str, Sequence[str]]) -> str:
    ids = set(task_ids)
    for name in ("train", "test", "complaints", "generated"):
        if ids <= set(splits.get(name, ())):
            return name
    return "mixed"


def meta_from_results(
    run: str, results: dict[str, Any], splits: Mapping[str, Sequence[str]], results_path: str
) -> RunMeta:
    info = results.get("info", {})
    tasks = sorted({str(s["task_id"]) for s in results["simulations"]}, key=_task_key)
    return RunMeta(
        run=run,
        split=infer_split(tasks, splits),
        agent=info.get("agent_info", {}).get("implementation", "?"),
        agent_model=info.get("agent_info", {}).get("llm", "?"),
        user_model=info.get("user_info", {}).get("llm", "?"),
        tasks=tasks,
        trials=int(info.get("num_trials") or 0),
        seed=info.get("seed"),
        git_commit=" + ".join(
            str(c or "?")[:7] for c in info.get("combined_commits") or [info.get("git_commit")]
        ),
        date=str(results.get("timestamp", ""))[:10],
        results_path=results_path,
    )


def _task_key(task_id: str) -> tuple[int, str]:
    return (int(task_id), "") if task_id.isdigit() else (10**9, task_id)


def _num(value: float | None, fmt: str = "{:.1f}") -> str:
    return "—" if value is None else fmt.format(value)


def render_markdown(summary: Summary, meta: RunMeta, extra: str = "") -> str:
    """`extra`: more sections (e.g. escalation, T-402), appended at the end."""
    lines = [f"# Eval: {meta.run}", ""]
    if meta.split == "test":
        lines += ["> ⚠ TEST split — final numbers only. Do not tune on these results.", ""]
    if not summary.complete:
        parts = []
        if summary.infra_errors:
            plural = "s" if summary.infra_errors != 1 else ""
            parts.append(f"{summary.infra_errors} infrastructure error{plural} excluded")
        parts.append("tasks do not all have the same number of valid trials")
        lines += [
            (
                f"> ⚠ **Incomplete run**: {'; '.join(parts)}. "
                f"Resume it (same command; τ² `--auto-resume`) before quoting pass^k."
            ),
            "",
        ]

    lines += [
        "| | |",
        "|---|---|",
        f"| Split | **{meta.split}** |",
        f"| Agent | `{meta.agent}` |",
        f"| Agent model | `{meta.agent_model}` |",
        f"| User simulator | `{meta.user_model}` |",
        f"| Tasks | {summary.num_tasks} |",
        f"| Trials per task (k) | {meta.trials} |",
        f"| Seed | {meta.seed} |",
        f"| Date | {meta.date} |",
        f"| Git commit | `{meta.git_commit}` |",
        f"| τ² results | `{meta.results_path}` |",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Success rate | {_num(_pct(summary.success_rate), '{:.1f}%')} |",
    ]
    lines += [f"| pass^{k} | {v:.3f} |" for k, v in summary.pass_hat.items()]
    lines += [f"| pass@{k} | {v:.3f} |" for k, v in summary.pass_at.items()]
    lines += [
        f"| Valid conversations | {summary.valid_trials} |",
        "",
        (
            "pass^k = chance that k trials of a task **all** succeed (reliability); "
            "pass@k = chance that at least one does."
        ),
        "",
        "## Cost and latency (per conversation)",
        "",
        "| | mean | p50 | p95 |",
        "|---|---|---|---|",
        "| Latency (s) | "
        + " | ".join(_num(summary.latency_s[s]) for s in ("mean", "p50", "p95"))
        + " |",
        "| Agent tokens | "
        + " | ".join(_num(summary.tokens[s], "{:,.0f}") for s in ("mean", "p50", "p95"))
        + " |",
        "",
        (
            f"Agent tokens reported for {summary.tokens_reported} of {summary.valid_trials} "
            f"conversations. Mean agent cost at list price: "
            f"{_num(summary.cost_usd, '${:.4f}')} (free tier: $0)."
        ),
        "",
        *_tool_lines(summary),
        "## How conversations ended",
        "",
        "| Termination | Count |",
        "|---|---|",
    ]
    lines += [f"| {reason} | {count} |" for reason, count in sorted(summary.terminations.items())]
    lines += ["", "## Per task", "", "| Task | Trials | Passed |", "|---|---|---|"]
    for task, results in summary.per_task.items():
        marks = "".join("✓" if ok else "✗" for ok in results)
        lines.append(f"| {task} | {marks} | {sum(results)}/{len(results)} |")
    if extra:
        lines += ["", extra.rstrip("\n")]
    return "\n".join(lines) + "\n"


def _tool_lines(summary: Summary) -> list[str]:
    """T-401; matching rules in evals/tool_accuracy.py."""
    lines = ["## Tool accuracy", ""]
    tools = summary.tools
    if tools is None:
        return [*lines, "Not measured: no expected actions in the results.", ""]
    missing = ", ".join(f"`{name}` × {n}" for name, n in tools.missing_by_tool.items())
    extra = _num(tools.unnecessary_per_conversation, "{:.2f}")
    extra_writes = _num(tools.unnecessary_writes_per_conversation, "{:.2f}")
    missing_count = (
        f"{tools.missing_actions} (in {tools.conversations_with_missing} of "
        f"{tools.conversations} conversations)"
    )
    lines += [
        "| Metric | Value |",
        "|---|---|",
        f"| Right tool | {_num(_pct(tools.right_tool_rate), '{:.1f}%')} |",
        f"| Exact arguments | {_num(_pct(tools.exact_args_rate), '{:.1f}%')} |",
        f"| Normalised arguments | {_num(_pct(tools.normalised_args_rate), '{:.1f}%')} |",
        f"| Unnecessary calls per conversation | {extra} |",
        f"| Unnecessary writes per conversation | {extra_writes} |",
        f"| Missing expected actions | {missing_count} |",
        "",
        (
            f"Rates are over all {tools.expected_actions} expected actions. Exact = τ²'s own "
            "argument check; normalised also accepts case/spacing/list-order differences."
        ),
    ]
    if missing:
        lines += ["", f"Missing by tool: {missing}."]
    return [*lines, ""]


def _pct(value: float | None) -> float | None:
    return None if value is None else value * 100


def to_json(summary: Summary, meta: RunMeta, extra: dict | None = None) -> str:
    metrics = asdict(summary)
    metrics["complete"] = summary.complete
    return json.dumps({"meta": asdict(meta), "metrics": metrics, **(extra or {})}, indent=2)
