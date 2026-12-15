"""Run an agent on τ²-bench and write a comparable report (evals/reports/<out>.md + .json).

Usage:
    uv run python evals/run_eval.py --agent airline_ops_baseline --trials 5 --out baseline
    uv run python evals/run_eval.py --agent airline_ops_baseline --trials 1 --num-tasks 5 --out quick
    uv run python evals/run_eval.py --out baseline --report-only      # rebuild the report
    uv run python evals/run_eval.py --agent airline_ops_guarded --reviewer scripted --out hitl

Runs go through scripts/run_tau2.py, so its rules apply: TRAIN split by default, test task ids
refused unless --split test, every test run logged in evals/reports/test-runs.log.
Re-running the same --out resumes the run (τ² --auto-resume), e.g. after the free-tier quota
ran out — conversations that hit an infrastructure error are retried, finished ones are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_tau2

from airline_agents.evals.escalation import (
    escalation_metrics,
    hitl_metrics,
    load_labels,
    predictions_from_tau2,
    read_jsonl,
    render_escalation,
    tau2_labels,
)
from airline_agents.evals.metrics import summarize, trials_from_results
from airline_agents.evals.own_tasks import TASK_SETS, family_labels, load_specs
from airline_agents.evals.report import meta_from_results, render_markdown, to_json
from airline_agents.evals.scorecard import (
    load_simulator_audit,
    load_user_sim_errors,
    render_scorecard,
    scorecard,
)
from airline_agents.evals.violations import find_violations
from airline_agents.tools.registry import TOOLS

REPORTS_DIR = ROOT / "evals" / "reports"
ESCALATIONS_DIR = run_tau2.ESCALATIONS_DIR
# Simulator-error audit output, one file per run: conversations the simulated customer got wrong.
USER_SIM_ERRORS_DIR = REPORTS_DIR / "user-sim-errors"


def main(
    argv: list[str] | None = None,
    *,
    sim_dir: Path | None = None,
    reports_dir: Path = REPORTS_DIR,
) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--out", required=True, help="run name: τ² --save-to and report name")
    parser.add_argument("--agent", default="airline_ops_baseline")
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--task-set", choices=["tau2", *TASK_SETS], default="tau2")
    parser.add_argument("--dry-run", action="store_true", help="print the command, run nothing")
    parser.add_argument("--trials", type=int, default=1, help="trials per task (k)")
    parser.add_argument("--num-tasks", type=int, help="first N tasks of the split")
    parser.add_argument("--task-ids", nargs="+", help="explicit task ids")
    parser.add_argument("--model", help="agent model (overrides DEV_MODEL)")
    parser.add_argument("--user-model", help="user simulator model (overrides USER_SIM_MODEL)")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument(
        "--reviewer",
        choices=["auto", "scripted"],
        default="auto",
        help="approvals in guarded runs: auto, or scripted from ground truth (T-309)",
    )
    parser.add_argument("--report-only", action="store_true", help="only rebuild the report")
    args = parser.parse_args(argv)

    code = 0
    if not args.report_only:
        if args.model:
            os.environ["DEV_MODEL"] = args.model
        if args.user_model:
            os.environ["USER_SIM_MODEL"] = args.user_model
        tau2_args = [
            "--split", args.split,
            "--task-set", args.task_set,
            "--agent", args.agent,
            "--num-trials", str(args.trials),
            "--save-to", args.out,
            "--max-concurrency", str(args.max_concurrency),
            "--auto-resume",
            "--reviewer", args.reviewer,
        ]  # fmt: skip
        if args.num_tasks:
            tau2_args += ["--num-tasks", str(args.num_tasks)]
        if args.task_ids:
            tau2_args += ["--task-ids", *args.task_ids]
        if args.dry_run:
            return run_tau2.main([*tau2_args, "--dry-run"])
        code = run_tau2.main(tau2_args)

    results_path = (sim_dir or _tau2_sim_dir()) / args.out / "results.json"
    if not results_path.exists():
        print(f"No τ² results at {results_path}")
        return 1
    results = json.loads(results_path.read_text())
    splits = {name: run_tau2.load_split(name) for name in ("train", "test")}
    splits |= {name: [s["id"] for s in load_specs(name)] for name in TASK_SETS}
    summary = summarize(trials_from_results(results))
    meta = meta_from_results(args.out, results, splits, results_path=_display(results_path))

    extra_md, extra_json = _escalation(results, args.out)
    violations_md, violations_json = _violations(results)
    card = scorecard(
        results,
        {**tau2_labels(results), **load_labels(), **family_labels()},
        load_user_sim_errors(USER_SIM_ERRORS_DIR / f"{args.out}.jsonl"),
        audit=load_simulator_audit(USER_SIM_ERRORS_DIR / f"{args.out}.jsonl"),
    )
    extra_md = render_scorecard(card) + "\n" + violations_md + "\n" + extra_md
    extra_json["violations"] = violations_json
    extra_json["scorecard"] = card.as_dict()
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{args.out}.md").write_text(render_markdown(summary, meta, extra_md))
    (reports_dir / f"{args.out}.json").write_text(to_json(summary, meta, extra_json))
    print(f"Report: {_display(reports_dir / f'{args.out}.md')}")
    print(
        f"split={meta.split} tasks={summary.num_tasks} k={summary.k} "
        f"success={summary.success_rate} pass^k={summary.pass_hat} infra_errors={summary.infra_errors}"
    )
    return code


def _escalation(results: dict, out: str) -> tuple[str, dict]:
    """T-402: transfers from the results, approvals from the scripted reviewer's log (if the run
    used `--reviewer scripted`), scored against evals/escalation/labels.jsonl."""
    from dataclasses import asdict

    log = read_jsonl(ESCALATIONS_DIR / f"{out}.jsonl")
    predictions = predictions_from_tau2(results, log)
    # Hand-made train labels (with reasons) win; other tasks (the final test run) get the same
    # rule from τ²'s ground truth in the results file.
    metrics = escalation_metrics({**tau2_labels(results), **load_labels()}, predictions)
    hitl = hitl_metrics(log, conversations=len(predictions)) if log else None
    return render_escalation(metrics, hitl), {
        "escalation": metrics.as_dict(),
        "hitl": asdict(hitl) if hitl else None,
    }


def _violations(results: dict) -> tuple[str, dict]:
    """Policy-violating writes: every executed write replayed against the policy engine with the
    full DB as ground truth (T-303, here for all write tools)."""
    from collections import Counter

    sims = [
        s for s in results["simulations"] if s.get("termination_reason") != "infrastructure_error"
    ]
    writes = [name for name, spec in TOOLS.items() if spec.is_write]
    found = find_violations(sims, writes)
    by_rule = dict(Counter(v.rule_id for v in found).most_common())
    lines = [
        "## Policy violations",
        "",
        (
            f"**{len(found)}** policy-violating writes in {len(sims)} conversations (every write "
            "tool replayed against the policy engine, full DB as ground truth)."
        ),
    ]
    if found:
        lines += ["", "| Task | Trial | Tool | Rule | Reason |", "|---|---|---|---|---|"]
        lines += [
            f"| {v.task_id} | {v.trial} | {v.tool} | {v.rule_id} | {v.reason} |" for v in found
        ]
    items = [
        {"task_id": v.task_id, "trial": v.trial, "tool": v.tool, "rule_id": v.rule_id}
        for v in found
    ]
    return "\n".join(lines) + "\n", {"count": len(found), "by_rule": by_rule, "items": items}


def _tau2_sim_dir() -> Path:
    from tau2.utils.utils import DATA_DIR

    return Path(DATA_DIR) / "simulations"


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path).replace(str(Path.home()), "~")


if __name__ == "__main__":
    sys.exit(main())
