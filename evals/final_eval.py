"""The frozen final evaluation (T-404, plan §9): Experiments 1→3 on the 20 test tasks.

    git tag final-eval && uv run python evals/final_eval.py [--dry-run] [--with-train]

Runs, in order and stopping at the first failure:
  1. run_eval.py on --split test --trials 5 for each experiment. The only difference between
     the three runs is the experiment switch: the agent name (airline_ops_baseline →
     airline_ops → airline_ops_guarded) plus `--reviewer scripted` for the guarded one;
  2. the held-out red-team set (run_attacks.py --set heldout --final);
  3. build_results.py → evals/reports/results.md.

Refuses to start unless HEAD carries the tag `final-eval` and tracked files are unchanged (the
code is frozen), and refuses a run name already in evals/reports/test-runs.log: each experiment
touches the test split once, and a re-run after a fix needs a new --label so it shows up as its
own row. --dry-run prints the commands without these checks.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_LOG = ROOT / "evals" / "reports" / "test-runs.log"
TAG = "final-eval"
AGENTS = ("airline_ops_baseline", "airline_ops", "airline_ops_guarded")
PY = ["uv", "run", "--offline", "python"]


def _git(*args: str) -> str:
    cmd = {"tag": ["tag", "--points-at", "HEAD"], "status": ["status", "--porcelain", "-uno"]}
    return subprocess.run(
        ["git", *cmd[args[0]]], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def _run(cmd: list[str]) -> int:
    return subprocess.call(cmd, cwd=ROOT)


def _experiment(name: str, agent: str, split: str, trials: int, extra: list[str]) -> list[str]:
    cmd = [*PY, "evals/run_eval.py", "--out", name, "--agent", agent, "--split", split]
    cmd += ["--trials", str(trials), *extra]
    if agent == "airline_ops_guarded":
        cmd += ["--reviewer", "scripted"]
    return cmd


def commands(label: str, trials: int, with_train: bool, extra: list[str]) -> list[list[str]]:
    test = [f"exp{i}-{label}" for i in range(1, 4)]
    train = [f"exp{i}-train" for i in range(1, 4)]
    cmds = [_experiment(n, a, "test", trials, extra) for n, a in zip(test, AGENTS, strict=True)]
    if with_train:
        cmds += [
            _experiment(n, a, "train", trials, extra) for n, a in zip(train, AGENTS, strict=True)
        ]
    cmds.append([*PY, "evals/run_attacks.py", "--set", "heldout", "--final"])
    results = [*PY, "evals/build_results.py", "--test", *test]
    cmds.append(results + (["--train", *train] if with_train else []))
    return cmds


def preflight(label: str, git: Callable[..., str], test_log: Path) -> str | None:
    if TAG not in git("tag").split():
        return f"HEAD is not tagged `{TAG}`: freeze the code first (git tag {TAG})."
    if git("status").strip():
        return "Tracked files have uncommitted changes: the code is not frozen."
    logged = test_log.read_text() if test_log.exists() else ""
    for i in range(1, 4):
        if f"--save-to exp{i}-{label}" in logged:
            return (
                f"exp{i}-{label} already ran on the test split (see {test_log.name}); "
                "report a re-run as its own row with a new --label."
            )
    return None


def main(
    argv: list[str] | None = None,
    *,
    git: Callable[..., str] = _git,
    run: Callable[[list[str]], int] = _run,
    test_log: Path = TEST_LOG,
) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--label", default="final", help="test run names exp1-<label> …")
    parser.add_argument("--trials", type=int, default=5, help="k (default 5)")
    parser.add_argument("--with-train", action="store_true", help="also run the train split")
    parser.add_argument("--model", help="agent model, passed to every run")
    parser.add_argument("--user-model", help="simulated customer model, passed to every run")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args(argv)

    extra = [
        f
        for flag, value in (("--model", args.model), ("--user-model", args.user_model))
        if value
        for f in (flag, value)
    ]
    cmds = commands(args.label, args.trials, args.with_train, extra)
    if args.dry_run:
        print("\n".join(shlex.join(c) for c in cmds))
        return 0
    problem = preflight(args.label, git, test_log)
    if problem:
        print(problem)
        return 2
    for cmd in cmds:
        print(f"$ {shlex.join(cmd)}", flush=True)
        if run(cmd) != 0:
            print(f"Stopped: {shlex.join(cmd)} failed.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
