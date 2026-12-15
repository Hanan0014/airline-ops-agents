"""Write the disruption scenarios to evals/scenarios (T-301).

uv run python scripts/gen_disruption_scenarios.py [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.evals.scenarios import SCENARIOS_DIR, generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    scenarios = generate(json.loads(Path(AIRLINE_DB_PATH).read_text()), args.seed)
    for old in SCENARIOS_DIR.glob("dis-*.json"):
        old.unlink()
    for s in scenarios:
        (SCENARIOS_DIR / f"{s['id']}.json").write_text(json.dumps(s, indent=2) + "\n")
        e, actions = s["event"], Counter(a["action"] for a in s["expected_actions"])
        print(s["id"], s["type"], e["flight_number"], e["date"], e["delay_minutes"] or "",
              f"{s['passengers']} passengers", dict(actions),
              s["situation"])  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
