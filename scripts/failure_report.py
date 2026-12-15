"""Draft a failure report for one τ² run: every failed trial, a suggested category, a trace link.

Usage:
    uv run python scripts/failure_report.py baseline        # writes evals/reports/baseline-failures.md

Refuses runs that contain test-split tasks (plan §9). Trace links come from Langfuse (traces
are tagged task:<id> / trial:<n>); without Langfuse keys the report is written without links.
Categories are suggestions — review each failure and record it in docs/failure-log.md.

--customer also writes evals/reports/raw/<run>-customer-sheet.md (not committed): each failed
conversation next to the simulated customer's instructions, to check for its mistakes. Verdicts go
in evals/reports/user-sim-errors/<run>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_tau2

from airline_agents.evals.failures import (
    failed_trials,
    render_customer_sheet,
    render_failures,
    trace_index,
)
from airline_agents.evals.scorecard import scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run name (the --save-to / --out value)")
    parser.add_argument("--days", type=int, default=7, help="how far back to look in Langfuse")
    parser.add_argument("--customer", action="store_true", help="also write the customer sheet")
    args = parser.parse_args()

    from tau2.utils.utils import DATA_DIR

    results_path = Path(DATA_DIR) / "simulations" / args.run / "results.json"
    if not results_path.exists():
        print(f"No τ² results at {results_path}")
        return 1
    results = json.loads(results_path.read_text())
    try:
        failures = failed_trials(results, test_ids=set(run_tau2.load_split("test")))
    except ValueError as exc:
        print(exc)
        return 2

    links = _trace_links(args.run, args.days)
    for f in failures:
        f.trace_url = links.get((f.task_id, f.trial))

    if args.customer:
        # every conversation the scorecard fails, which is more than τ²'s own failures
        tests = set(run_tau2.load_split("test"))
        rows = scorecard(results, {}).rows
        failed = {(r.task_id, r.trial) for r in rows if not r.passed and r.task_id not in tests}
        tasks = {str(t["id"]): t for t in results["tasks"]}
        sheets = [
            render_customer_sheet(s, tasks[str(s["task_id"])])
            for s in results["simulations"]
            if (str(s["task_id"]), int(s.get("trial") or 0)) in failed
        ]
        sheet = ROOT / "evals" / "reports" / "raw" / f"{args.run}-customer-sheet.md"
        sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.write_text("\n".join(sheets))
        print(f"{len(sheets)} conversations to check -> {sheet.relative_to(ROOT)}")

    out = ROOT / "evals" / "reports" / f"{args.run}-failures.md"
    out.write_text(render_failures(args.run, failures))
    linked = sum(1 for f in failures if f.trace_url)
    print(f"{len(failures)} failed trials ({linked} with trace links) -> {out.relative_to(ROOT)}")
    return 0


def _trace_links(run: str, days: int) -> dict[tuple[str, int], str]:
    from airline_agents.observability.tracing import Tracer

    client = Tracer.from_env().client
    if client is None:
        print("Langfuse not configured: no trace links.")
        return {}
    since = datetime.now(UTC) - timedelta(days=days)
    observations = (
        obs
        for page in client.iter_observation_pages(
            session_id=run,
            is_root_observation=True,
            from_start_time=since,
            limit=1000,
            fields="core,trace_context",
        )
        for obs in page.data
    )
    index = trace_index(observations)
    return {key: client.get_trace_url(trace_id=trace_id) for key, trace_id in index.items()}


if __name__ == "__main__":
    sys.exit(main())
