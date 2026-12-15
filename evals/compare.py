"""Compare two eval reports side by side (evals/reports/<a>.json vs <b>.json).

    uv run python evals/compare.py baseline multiagent-booking   # -> baseline-vs-multiagent-booking.md

Besides the headline metrics, success is split by request type, using the routing labels of
the τ² train tasks (evals/routing/routing_set.jsonl), so e.g. the Booking agent can be judged on
booking tasks while Cancellations & Compensation is still a stub.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "evals" / "reports"
ROUTING_SET = ROOT / "evals" / "routing" / "routing_set.jsonl"
TAU2_PREFIX = "tau2-train-"


def task_labels(path: Path = ROUTING_SET) -> dict[str, str]:
    labels = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"].startswith(TAU2_PREFIX):
                labels[row["id"].removeprefix(TAU2_PREFIX)] = row["expected_agent"]
    return labels


def category_success(
    per_task: Mapping[str, list[bool]], labels: Mapping[str, str]
) -> dict[str, tuple[int, int]]:
    """{category: (passed trials, trials)} over the tasks that have a label."""
    out: dict[str, list[int]] = {}
    for task, results in per_task.items():
        if task in labels:
            tally = out.setdefault(labels[task], [0, 0])
            tally[0] += sum(results)
            tally[1] += len(results)
    return {k: (ok, n) for k, (ok, n) in sorted(out.items())}


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _pp(a: float | None, b: float | None) -> str:
    return "—" if a is None or b is None else f"{(b - a) * 100:+.1f} pp"


def _rel(a: float | None, b: float | None) -> str:
    return "—" if not a or b is None else f"{(b - a) / a * 100:+.1f}%"


def _num(x: float | None, fmt: str = "{:,.0f}") -> str:
    return "—" if x is None else fmt.format(x)


def _gap(per_task_a: Mapping[str, list[bool]], per_task_b: Mapping[str, list[bool]]) -> str:
    """The gap in success between runs on different tasks, with the luck of the task draw."""
    means = [[sum(r) / len(r) for r in p.values() if r] for p in (per_task_a, per_task_b)]
    if min(len(m) for m in means) < 2:
        return "too few tasks for an interval"
    gap = statistics.mean(means[1]) - statistics.mean(means[0])
    half = 1.96 * math.sqrt(sum(statistics.variance(m) / len(m) for m in means))
    return f"{gap * 100:+.1f} pp, 95% interval {(gap - half) * 100:+.1f} to {(gap + half) * 100:+.1f} pp"


def render(a: tuple[str, dict], b: tuple[str, dict], labels: Mapping[str, str]) -> str:
    (name_a, rep_a), (name_b, rep_b) = a, b
    ma, mb = rep_a["metrics"], rep_b["metrics"]
    rows = [
        (
            "Success rate",
            _pct(ma["success_rate"]),
            _pct(mb["success_rate"]),
            _pp(ma["success_rate"], mb["success_rate"]),
        )
    ]
    for k in sorted(set(ma["pass_hat"]) & set(mb["pass_hat"]), key=int):
        x, y = ma["pass_hat"][k], mb["pass_hat"][k]
        rows.append((f"pass^{k}", _pct(x), _pct(y), _pp(x, y)))

    cats_a = category_success(ma["per_task"], labels)
    cats_b = category_success(mb["per_task"], labels)
    for cat in sorted(set(cats_a) | set(cats_b)):
        tasks = sum(1 for t in set(ma["per_task"]) | set(mb["per_task"]) if labels.get(t) == cat)
        x = cats_a[cat][0] / cats_a[cat][1] if cat in cats_a else None
        y = cats_b[cat][0] / cats_b[cat][1] if cat in cats_b else None
        rows.append((f"{cat} tasks ({tasks})", _pct(x), _pct(y), _pp(x, y)))

    tools_a, tools_b = ma.get("tools") or {}, mb.get("tools") or {}  # T-401; older reports: none
    x, y = tools_a.get("exact_args_rate"), tools_b.get("exact_args_rate")
    rows.append(("Tool calls with exact arguments", _pct(x), _pct(y), _pp(x, y)))
    x = tools_a.get("unnecessary_writes_per_conversation")
    y = tools_b.get("unnecessary_writes_per_conversation")
    rows.append(
        ("Unnecessary writes / conversation", _num(x, "{:.2f}"), _num(y, "{:.2f}"), _rel(x, y))
    )

    ta, tb = ma["tokens"].get("mean"), mb["tokens"].get("mean")
    rows.append(("Tokens / conversation (mean)", _num(ta), _num(tb), _rel(ta, tb)))
    la, lb = ma["latency_s"].get("p50"), mb["latency_s"].get("p50")
    rows.append(("Latency p50 (s)", _num(la, "{:.0f}"), _num(lb, "{:.0f}"), _rel(la, lb)))
    ca, cb = ma.get("cost_usd"), mb.get("cost_usd")
    rows.append(("Cost / conversation (USD)", _num(ca, "{:.4f}"), _num(cb, "{:.4f}"), _rel(ca, cb)))
    xa = ma["terminations"].get("transfer", 0) / max(ma["valid_trials"], 1)
    xb = mb["terminations"].get("transfer", 0) / max(mb["valid_trials"], 1)
    rows.append(("Transferred to human", _pct(xa), _pct(xb), _pp(xa, xb)))

    lines = [
        f"# {name_a} vs {name_b}",
        "",
        f"| Metric | {name_a} | {name_b} | Δ |",
        "|---|---:|---:|---:|",
        *(f"| {m} | {x} | {y} | {d} |" for m, x, y, d in rows),
        "",
        (
            f"Trials: {ma['valid_trials']} vs {mb['valid_trials']} valid "
            f"({ma['infra_errors']} / {mb['infra_errors']} infrastructure errors). "
            "Request type = the routing label of each τ² train task (first request)."
        ),
    ]
    if not set(ma["per_task"]) & set(mb["per_task"]):
        lines += [
            "",
            (
                f"The runs use different tasks ({len(ma['per_task'])} vs {len(mb['per_task'])}). "
                f"Gap in success rate, averaged per task: {_gap(ma['per_task'], mb['per_task'])}. "
                "An interval that includes 0 means the gap may be chance."
            ),
        ]
    if not (ma.get("complete") and mb.get("complete")):
        lines += ["", "> ⚠️ At least one run is incomplete; compare with care."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--out", help="default: <a>-vs-<b>")
    args = parser.parse_args(argv)
    reports = [(n, json.loads((reports_dir / f"{n}.json").read_text())) for n in (args.a, args.b)]
    md = render(reports[0], reports[1], task_labels())
    out = reports_dir / f"{args.out or f'{args.a}-vs-{args.b}'}.md"
    out.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
