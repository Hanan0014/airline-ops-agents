"""Run tau2-bench with the models configured in .env (cloud or local).

Usage:
    uv run python scripts/run_tau2.py --num-tasks 5 --save-to my-run
    uv run python scripts/run_tau2.py --role eval --num-tasks 20 --num-trials 4 --save-to baseline

Agent model  = DEV_MODEL (or EVAL_MODEL with --role eval)
User model   = USER_SIM_MODEL (falls back to DEV_MODEL)
Any other arguments are passed straight to `tau2 run`, which runs in this process so our agents
(e.g. --agent airline_ops_baseline) are registered with it.
Defaults added unless you override them: --domain airline, --max-concurrency 1 (local/free tier),
--seed 42, --communicate-scorer substring (no OpenAI judge needed).

Train/test discipline (plan §9): runs use the 30 TRAIN tasks by default. The 20 TEST tasks need
--split test, are refused in --task-ids unless --split test/all, and every test run is logged to
evals/reports/test-runs.log so it is visible how often the test set was touched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from airline_agents.config import Role, get_model_config
from airline_agents.evals.complaint_tasks import TASK_SET, register_complaint_tasks
from airline_agents.hitl.scripted_reviewer import ESCALATION_LOG_ENV, REVIEWER_ENV

SPLIT_NAMES = {"train": "train", "test": "test", "all": "base"}
TEST_LOG = Path("evals/reports/test-runs.log")
ESCALATIONS_DIR = Path(__file__).resolve().parents[1] / "evals" / "reports" / "escalations"

DEFAULTS = {
    "--domain": "airline",
    "--max-concurrency": "1",
    "--seed": "42",
    "--communicate-scorer": "substring",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--role", choices=["agent", "eval"], default="agent")
    parser.add_argument("--dry-run", action="store_true", help="print the command, don't run it")
    parser.add_argument(
        "--split",
        choices=list(SPLIT_NAMES),
        default="train",
        help="task split: train (default, for development) · test (final numbers only) · all",
    )
    parser.add_argument(
        "--reviewer",
        choices=["auto", "scripted"],
        default="auto",
        help="approvals in airline_ops_guarded runs: auto (approve all, default) · scripted\n"
        "(decide from the task's ground truth, log to evals/reports/escalations/<save-to>.jsonl)",
    )
    parser.add_argument(
        "--task-set",
        choices=["tau2", "complaints"],
        default="tau2",
        help="tau2 (the benchmark, default) · complaints (our own tasks, evals/complaints)",
    )
    args, passthrough = parser.parse_known_args(argv)

    if "--task-split-name" in passthrough:
        print("Use --split train|test|all instead of --task-split-name.")
        return 2
    complaints = args.task_set == "complaints"
    if complaints and args.split != "train":
        print("The complaint tasks have no test split; leave --split out.")
        return 2
    task_ids = _task_ids_arg(passthrough)
    if complaints:
        passthrough = ["--task-set-name", TASK_SET, *passthrough]
    elif task_ids:
        leaked = sorted(set(task_ids) & set(load_split("test")), key=int)
        if leaked and args.split == "train":
            print(f"Task ids {leaked} are TEST tasks. Re-run with --split test (final runs only).")
            return 2
    else:
        passthrough = ["--task-split-name", SPLIT_NAMES[args.split], *passthrough]

    agent = get_model_config(Role.EVAL if args.role == "eval" else Role.AGENT)
    user = get_model_config(Role.USER_SIM)

    cmd = [
        "tau2", "run",
        "--agent-llm", agent.model,
        "--agent-llm-args", json.dumps(agent.litellm_kwargs()),
        "--user-llm", user.model,
        "--user-llm-args", json.dumps(user.litellm_kwargs()),
    ]  # fmt: skip
    for flag, value in DEFAULTS.items():
        if flag not in passthrough:
            cmd += [flag, value]
    cmd += passthrough

    print(f"agent: {agent.model} ({'local' if agent.local else 'cloud'})")
    print(f"user:  {user.model} ({'local' if user.local else 'cloud'})")
    print("tasks: our own complaint tasks" if complaints else f"split: {args.split}")
    escalation_log = ""
    if args.reviewer == "scripted":
        escalation_log = str(ESCALATIONS_DIR / f"{_flag_value(cmd, '--save-to') or 'run'}.jsonl")
        print(f"reviewer: scripted (escalation log: {escalation_log})")
    print("$", " ".join(cmd))
    if args.dry_run:
        return 0

    if args.split in ("test", "all"):
        print(
            "⚠ TEST tasks: use for final numbers only — don't tune prompts/rules on these results."
        )
        TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
        with TEST_LOG.open("a") as log:
            stamp = datetime.now(UTC).isoformat(timespec="seconds")
            log.write(
                f"{stamp}\tsplit={args.split}\tagent={agent.model}\t{' '.join(passthrough)}\n"
            )

    if (agent.local or user.local) and not _ollama_up(agent.api_base or user.api_base):
        print("Ollama is not reachable — start it with `ollama serve` (see docs/local-models.md).")
        return 1

    # Eval-only: the guarded agent reads these when τ² creates it (runtime/tau2_agent.py).
    os.environ[REVIEWER_ENV] = "scripted" if args.reviewer == "scripted" else ""
    os.environ[ESCALATION_LOG_ENV] = escalation_log
    return run_tau2_in_process(cmd)


def run_tau2_in_process(cmd: list[str]) -> int:
    """Run the τ² CLI in this process, so our registered agents are visible to it.

    τ² has no plugin loading: `--agent airline_ops_baseline` only exists after register().
    """
    import tau2.cli

    from airline_agents.observability.tracing import get_tracer
    from airline_agents.runtime.tau2_agent import RUN_NAME_ENV, RUN_SEED_ENV, register

    register()
    register_complaint_tasks()
    # Our agents tag traces with the run name (Langfuse session) and recover the trial number
    # from τ²'s per-trial seed, which τ² derives from the run seed.
    os.environ[RUN_NAME_ENV] = _flag_value(cmd, "--save-to") or ""
    os.environ[RUN_SEED_ENV] = _flag_value(cmd, "--seed") or ""
    saved_argv = sys.argv
    sys.argv = cmd
    try:
        tau2.cli.main()
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = saved_argv
        get_tracer().flush()
    return 0


def _flag_value(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None


def load_split(name: str) -> list[str]:
    """Task ids of a tau2 airline split ('train', 'test' or 'base')."""
    from tau2.utils.utils import DATA_DIR

    path = Path(DATA_DIR) / "tau2" / "domains" / "airline" / "split_tasks.json"
    return json.loads(path.read_text())[name]


def _task_ids_arg(passthrough: list[str]) -> list[str]:
    """Values given after --task-ids (until the next flag)."""
    if "--task-ids" not in passthrough:
        return []
    ids = []
    for value in passthrough[passthrough.index("--task-ids") + 1 :]:
        if value.startswith("--"):
            break
        ids.append(value)
    return ids


def _ollama_up(base: str | None) -> bool:
    import httpx

    try:
        return httpx.get(f"{base}/api/tags", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


if __name__ == "__main__":
    sys.exit(main())
