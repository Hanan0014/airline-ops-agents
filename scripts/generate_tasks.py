"""Write generated multi-issue tasks (T-610).

    uv run python scripts/generate_tasks.py                      # the committed set: 50, seed 1
    uv run python scripts/generate_tasks.py --seed 7 --out x.jsonl   # fresh tasks

To run fresh tasks, write them over evals/generated/tasks.jsonl and use
`evals/run_eval.py --task-set generated`; note the seed in the report's name.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from loguru import logger

from airline_agents.evals.generated_tasks import generate
from airline_agents.evals.own_tasks import TASK_SETS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=TASK_SETS["generated"].path)
    args = parser.parse_args(argv)
    logger.disable("tau2")  # one warning per tried cancellation
    specs = generate(args.count, args.seed)
    args.out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs))
    print(f"{len(specs)} tasks (seed {args.seed}) → {args.out}")
    for kind, n in Counter(k for s in specs for k in s["intents"]).most_common():
        print(f"  {kind}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
