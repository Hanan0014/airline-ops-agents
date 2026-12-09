"""List the Langfuse traces of one τ² run: one line per conversation, with errors and a link.

Usage:
    uv run python scripts/show_traces.py t104-traced          # run name = --save-to value
    uv run python scripts/show_traces.py t104-traced --days 7

Each conversation is one trace in the run's Langfuse session. For every trace it prints the
number of LLM calls and tool calls, the failed tool calls (level ERROR) and the trace URL, so a
failed task can be opened straight in the Langfuse UI.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta

from airline_agents.observability.masking import mask_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run name (the --save-to value; the Langfuse session id)")
    parser.add_argument("--days", type=int, default=3, help="how far back to look (default 3)")
    args = parser.parse_args()

    from airline_agents.observability.tracing import Tracer

    tracer = Tracer.from_env()
    client = tracer.client
    if client is None:
        print("Langfuse is not configured (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env).")
        return 1

    since = datetime.now(UTC) - timedelta(days=args.days)
    by_trace: dict[str, list] = defaultdict(list)
    for page in client.iter_observation_pages(
        session_id=args.run, from_start_time=since, limit=1000, fields="core,basic"
    ):
        for obs in page.data:
            by_trace[obs.trace_id].append(obs)

    if not by_trace:
        print(f"No traces for run {args.run!r} in the last {args.days} days.")
        return 1

    def started(trace_id: str) -> datetime:
        return min(o.start_time for o in by_trace[trace_id])

    for trace_id in sorted(by_trace, key=started):
        observations = by_trace[trace_id]
        kinds = defaultdict(int)
        for obs in observations:
            kinds[str(obs.type).upper()] += 1
        errors = [o for o in observations if str(o.level).upper().endswith("ERROR")]
        print(
            f"{started(trace_id):%Y-%m-%d %H:%M}  trace {trace_id}  "
            f"llm={kinds['GENERATION']} tools={kinds['TOOL']} errors={len(errors)}"
        )
        for obs in errors:
            print(f"    ✗ {obs.name}: {mask_text(obs.status_message or '')[:120]}")
        print(f"    {client.get_trace_url(trace_id=trace_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
