"""Run tau2-bench with the models configured in .env (cloud or local).

Usage:
    uv run python scripts/run_tau2.py --num-tasks 5 --save-to my-run
    uv run python scripts/run_tau2.py --role eval --num-tasks 20 --num-trials 4 --save-to baseline

Agent model  = DEV_MODEL (or EVAL_MODEL with --role eval)
User model   = USER_SIM_MODEL (falls back to DEV_MODEL)
Any other arguments are passed straight to `tau2 run`.
Defaults added unless you override them: --domain airline, --max-concurrency 1 (local/free tier),
--seed 42, --communicate-scorer substring (no OpenAI judge needed).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from airline_agents.config import Role, get_model_config

DEFAULTS = {
    "--domain": "airline",
    "--max-concurrency": "1",
    "--seed": "42",
    "--communicate-scorer": "substring",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--role", choices=["agent", "eval"], default="agent")
    parser.add_argument("--dry-run", action="store_true", help="print the command, don't run it")
    args, passthrough = parser.parse_known_args()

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
    print("$", " ".join(cmd))
    if args.dry_run:
        return 0

    if (agent.local or user.local) and not _ollama_up(agent.api_base or user.api_base):
        print("Ollama is not reachable — start it with `ollama serve` (see docs/local-models.md).")
        return 1

    if shutil.which("tau2") is None:
        print("tau2 not found — run this with `uv run`.")
        return 1
    return subprocess.call(cmd, env=os.environ.copy())


def _ollama_up(base: str | None) -> bool:
    import httpx

    try:
        return httpx.get(f"{base}/api/tags", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


if __name__ == "__main__":
    sys.exit(main())
