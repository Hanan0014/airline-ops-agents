"""Join runs of the same experiment that were split over several days into one result.

    uv run python evals/combine_runs.py baseline practice-baseline --out practice-single
    uv run python evals/run_eval.py --out practice-single --report-only

The free-tier quota can stop a run halfway. This keeps ONE conversation per task: the first one
that finished, in the order the runs are given (never the better of two, which would inflate the
score). A task that never finished stays in the result as an infrastructure error. The source runs
are not changed, and runs with a different agent, model, simulated customer or seed are refused.
Every code version is kept in the result, so the report names them all.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airline_agents.evals.metrics import INFRA_ERROR


def _settings(run: dict) -> dict:
    info = run["info"]
    return {
        "agent": info["agent_info"]["implementation"],
        "agent model": info["agent_info"]["llm"],
        "agent settings": info["agent_info"].get("llm_args"),
        "simulated customer": info["user_info"]["llm"],
        "customer settings": info["user_info"].get("llm_args"),
        "seed": info.get("seed"),
    }


def combine(runs: list[dict]) -> dict:
    """One trial per task; raises ValueError when the runs are not the same experiment."""
    first = _settings(runs[0])
    for run in runs[1:]:
        for name, value in _settings(run).items():
            if value != first[name]:
                raise ValueError(f"different {name}: {first[name]} and {value}")

    chosen: dict[str, dict] = {}
    commits: list[str] = []
    for run in runs:
        for sim in sorted(run["simulations"], key=lambda s: s.get("trial") or 0):
            task = str(sim["task_id"])
            finished = sim.get("termination_reason") != INFRA_ERROR
            kept = chosen.get(task)
            if kept and (kept["termination_reason"] != INFRA_ERROR or not finished):
                continue
            chosen[task] = {**sim, "trial": 0}
            commit = str(run["info"].get("git_commit") or "?")
            if finished and commit not in commits:
                commits.append(commit)

    tasks = {str(t["id"]): t for run in runs for t in run.get("tasks") or []}
    last = runs[-1]
    out = {k: v for k, v in last.items() if k != "simulation_index"}  # the index would be stale
    out["info"] = {**last["info"], "num_trials": 1, "combined_commits": commits}
    out["tasks"] = [tasks[t] for t in chosen if t in tasks]
    out["simulations"] = list(chosen.values())
    return out


def main(argv: list[str] | None = None, *, sim_dir: Path | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("runs", nargs="+", help="run names, oldest first")
    parser.add_argument("--out", required=True, help="name of the combined run")
    args = parser.parse_args(argv)
    if sim_dir is None:
        from tau2.utils.utils import DATA_DIR

        sim_dir = Path(DATA_DIR) / "simulations"

    target = sim_dir / args.out
    if target.exists():
        print(f"{args.out} already exists: choose a new --out name.")
        return 2
    try:
        data = combine(
            [json.loads((sim_dir / name / "results.json").read_text()) for name in args.runs]
        )
    except ValueError as error:
        print(f"These runs cannot be joined, {error}.")
        return 2
    target.mkdir()
    (target / "results.json").write_text(json.dumps(data))
    open_ = [s["task_id"] for s in data["simulations"] if s["termination_reason"] == INFRA_ERROR]
    print(
        f"{args.out}: {len(data['simulations'])} tasks, not finished: {', '.join(open_) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
