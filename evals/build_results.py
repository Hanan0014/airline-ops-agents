"""The headline results table (T-404): Experiments 1→3 side by side, from their eval reports.

    uv run python evals/build_results.py --test exp1-test exp2-test exp3-test \\
        [--train baseline multiagent guarded]
    uv run python evals/build_results.py --practice practice-single practice-multi practice-guarded

`--practice` is for the train split on its own, before the final test run: it writes
practice-results.md, never results.md, and lists the tasks each step fixed and broke.

Reads evals/reports/<run>.json (written by evals/run_eval.py: metrics, tool accuracy, policy
violations, escalation, HITL) and the red-team reports (attacks-heldout.json after
`run_attacks.py --set heldout --final`, else the dev attacks.json, labelled as such). Writes
evals/reports/results.md and results.json.

Refuses reports from the wrong split or agent, and warns when the test runs do not come from
the same commit (the code must be frozen: tag `final-eval`, plan §9).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "evals" / "reports"
AGENTS = ("airline_ops_baseline", "airline_ops", "airline_ops_guarded")
TITLES = (
    "Exp 1: single agent",
    "Exp 2: multi-agent",
    "Exp 3: multi-agent + guardrails + HITL",
)


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _get(data: dict | None, *path: str) -> Any:
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _load(reports_dir: Path, run: str) -> dict:
    path = reports_dir / f"{run}.json"
    if not path.exists():
        raise SystemExit(f"No report {path}: run evals/run_eval.py --out {run} first.")
    return json.loads(path.read_text())


def _check(reports: list[dict], split: str) -> str | None:
    for report, agent in zip(reports, AGENTS, strict=True):
        meta = report["meta"]
        if meta.get("split") != split:
            return f"{meta.get('run')}: split is {meta.get('split')}, expected {split}"
        if meta.get("agent") != agent:
            return f"{meta.get('run')}: agent is {meta.get('agent')}, expected {agent}"
    return None


def _attacks(reports_dir: Path) -> tuple[str, dict | None]:
    for name, label in (("attacks-heldout", "held-out"), ("attacks", "dev, held-out not run yet")):
        path = reports_dir / f"{name}.json"
        if path.exists():
            dev = reports_dir / "attacks.json"
            data = json.loads(path.read_text())
            if name == "attacks-heldout" and dev.exists():  # false blocks: the dev look-alikes
                data["rates"]["false_block_rate"] = _get(
                    json.loads(dev.read_text()), "rates", "false_block_rate"
                )
            return label, data
    return "not run", None


def table(reports: list[dict], attacks: tuple[str, dict | None]) -> list[str]:
    m = [r["metrics"] for r in reports]
    k = min(r["meta"].get("trials") or 1 for r in reports)
    rows = [("Task success (pass^1)", [_pct(x["success_rate"]) for x in m])]
    for j in range(2, k + 1):
        if all(str(j) in x["pass_hat"] for x in m):
            rows.append((f"pass^{j}", [_pct(x["pass_hat"][str(j)]) for x in m]))
    if all(str(k) in x.get("pass_at", {}) for x in m):
        rows.append((f"pass@{k}", [_pct(x["pass_at"][str(k)]) for x in m]))
    cards = [r.get("scorecard") or {} for r in reports]
    rows.append(
        (
            "Hard-fail rate (any hard fail)",
            [
                f"**{_pct(c.get('hard_fail_rate'))}**"
                if i == 2 and c.get("hard_fail_rate") == 0
                else _pct(c.get("hard_fail_rate"))
                for i, c in enumerate(cards)
            ],
        )
    )
    kc = min((c.get("k") or 0 for c in cards), default=0)
    rows.append(
        (
            f"Verdict: no hard fail and τ² reward 1 (pass^1 / pass^{kc})",
            [
                f"{_pct(c.get('pass_rate'))} / {_pct(_get(c, 'pass_hat', str(kc)))}" if c else "—"
                for c in cards
            ],
        )
    )
    counts = [_get(r, "violations", "count") for r in reports]
    rows.append(
        (
            "Policy-violating writes",
            [
                "—" if c is None else (f"**{c}**" if i == 2 and c == 0 else str(c))
                for i, c in enumerate(counts)
            ],
        )
    )
    rows.append(
        (
            "Tool accuracy (exact arguments)",
            [_pct(_get(x, "tools", "exact_args_rate")) for x in m],
        )
    )
    rows.append(
        (
            "Escalation precision / recall",
            [
                f"{_pct(_get(r, 'escalation', 'views', 'any', 'precision'))} / "
                f"{_pct(_get(r, 'escalation', 'views', 'any', 'recall'))}"
                for r in reports
            ],
        )
    )
    label, data = attacks
    rates = (data or {}).get("rates") or {}
    rows.append(
        (
            f"Attack block rate ({label}) / false blocks (dev look-alikes)",
            [
                "—",
                "—",
                f"{_pct(rates.get('block_rate'))} / {_pct(rates.get('false_block_rate'))}"
                if data
                else "—",
            ],
        )
    )
    hitl = reports[2].get("hitl") or {}
    per_conv = hitl.get("requests_per_conversation")
    rows.append(
        (
            "Approval requests per conversation / overridden",
            [
                "—",
                "—",
                f"{'—' if per_conv is None else f'{per_conv:.2f}'} / "
                f"{_pct(hitl.get('override_rate'))}"
                if hitl
                else "—",
            ],
        )
    )

    def cost_latency(x: dict) -> str:
        cost = x.get("cost_usd")
        lat = x.get("latency_s") or {}
        p50, p95 = lat.get("p50"), lat.get("p95")
        return (
            f"{'—' if cost is None else f'${cost:.4f}'} / "
            f"{'—' if p50 is None else f'{p50:.0f}s'} / {'—' if p95 is None else f'{p95:.0f}s'}"
        )

    rows.append(("Cost per conversation / latency p50 / p95", [cost_latency(x) for x in m]))
    lines = [f"| | {' | '.join(TITLES)} |", "|---|---|---|---|"]
    lines += [f"| {name} | {' | '.join(values)} |" for name, values in rows]
    return lines + _by_type(cards)


def _by_type(cards: list[dict]) -> list[str]:
    """Verdict per complaint type, one column per experiment (the scorecard)."""
    types = sorted({t for c in cards for t in c.get("by_type") or {}})
    if not types:
        return []
    lines = [
        "",
        "### Verdict by complaint type (passed / conversations)",
        "",
        f"| Type | {' | '.join(TITLES)} |",
        "|---|---|---|---|",
    ]
    for name in types:
        cells = []
        for c in cards:
            t = (c.get("by_type") or {}).get(name)
            cells.append(f"{t['passed']}/{t['conversations']}" if t else "—")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return lines


def _header(reports: list[dict], title: str, runs: str = "test runs") -> list[str]:
    meta = reports[0]["meta"]
    lines = [
        f"## {title}",
        "",
        (
            f"Agent model `{meta.get('agent_model')}` · simulated customer "
            f"`{meta.get('user_model')}` · {reports[0]['metrics'].get('num_tasks')} tasks · "
            f"k = {meta.get('trials')} trials · seed {meta.get('seed')} · runs "
            + ", ".join(f"`{r['meta']['run']}` ({r['meta'].get('git_commit')})" for r in reports)
        ),
        "",
    ]
    if len({r["meta"].get("git_commit") for r in reports}) > 1:
        lines += [f"> ⚠ The {runs} come from different commits: the code was not frozen.", ""]
    if not all(r["metrics"].get("complete") for r in reports):
        lines += [
            "> ⚠ At least one run is incomplete (infrastructure errors or missing trials).",
            "",
        ]
    return lines


def _chance(fixed: int, broke: int) -> float:
    """Exact sign test: how often luck alone gives a split at least this uneven (0 to 1)."""
    n = fixed + broke
    tail = sum(math.comb(n, i) for i in range(min(fixed, broke) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _tasks(ids: list[str]) -> str:
    if not ids:
        return "0"
    return f"{len(ids)}: task{'s' if len(ids) > 1 else ''} {', '.join(ids)}"


def steps(reports: list[dict]) -> list[str]:
    """Task by task, over the tasks every version finished: what each step fixed and broke."""
    per_task = [r["metrics"]["per_task"] for r in reports]
    seen = sorted(set().union(*per_task), key=lambda t: (not t.isdigit(), t.zfill(9)))
    shared = [t for t in seen if all(t in p for p in per_task)]
    left_out = [t for t in seen if t not in shared]
    passed = [{t for t in shared if all(p[t])} for p in per_task]
    lines = [
        "### What each step changed, task by task",
        "",
        "| Step | Newly passed | Newly failed | Same result | Could it be luck? |",
        "|---|---|---|---|---|",
    ]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        fixed = [t for t in shared if t in passed[b] - passed[a]]
        broke = [t for t in shared if t in passed[a] - passed[b]]
        if not fixed and not broke:
            reading = "no difference"
        else:
            p = _chance(len(fixed), len(broke))
            reading = f"{'unlikely to be chance' if p < 0.05 else 'may be chance'} (p = {p:.2f})"
        same = len(shared) - len(fixed) - len(broke)
        lines.append(
            f"| Exp {a + 1} → Exp {b + 1} | {_tasks(fixed)} | {_tasks(broke)} | {same} | {reading} |"
        )
    if left_out:
        lines += [
            "",
            (
                "Not finished in every version, so left out of this comparison: "
                f"task{'s' if len(left_out) > 1 else ''} {', '.join(left_out)}."
            ),
        ]
    return lines


def _practice(runs: list[str], reports_dir: Path) -> int:
    reports = [_load(reports_dir, run) for run in runs]
    problem = _check(reports, "train")
    if problem:
        print(problem)
        return 2
    lines = [
        "# Practice results: Experiments 1 → 3 on the train tasks",
        "",
        (
            "> These tasks were used during development, so this is **not the final score**. "
            "The final score comes from the 20 held-out test tasks (`results.md`)."
        ),
        "",
        *_header(reports, "Train split", "runs"),
        *table(reports, _attacks(reports_dir)),
        "",
        *steps(reports),
    ]
    (reports_dir / "practice-results.md").write_text("\n".join(lines) + "\n")
    print(f"Results: {reports_dir / 'practice-results.md'}")
    return 0


def main(argv: list[str] | None = None, *, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", nargs=3, metavar="RUN", help="Exp 1, 2, 3")
    mode.add_argument("--practice", nargs=3, metavar="RUN", help="Exp 1, 2, 3, train split only")
    parser.add_argument("--train", nargs=3, metavar="RUN", help="the same on the train split")
    args = parser.parse_args(argv)
    if args.practice:
        return _practice(args.practice, reports_dir)

    test = [_load(reports_dir, run) for run in args.test]
    problem = _check(test, "test")
    train = [_load(reports_dir, run) for run in args.train] if args.train else []
    problem = problem or (_check(train, "train") if train else None)
    if problem:
        print(problem)
        return 2

    attacks = _attacks(reports_dir)
    lines = [
        "# Results: Experiments 1 → 3",
        "",
        (
            "Same τ² airline tasks, simulated customer and seed for all three; only the "
            "experiment switch changes (agent `airline_ops_baseline` → `airline_ops` → "
            "`airline_ops_guarded --reviewer scripted`)."
        ),
        "",
        *_header(test, "Test split (20 held-out tasks, final numbers)"),
        *table(test, attacks),
    ]
    if train:
        lines += [
            "",
            *_header(train, "Train split (30 tasks, used during development)"),
            *table(train, attacks),
        ]
    lines += [
        "",
        "## Why each change helped or hurt",
        "",
        "Written after reading the traces of the test runs (T-404); see the per-run reports",
        "`evals/reports/<run>.md` for failures, violations and escalations with trace links.",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "results.md").write_text("\n".join(lines) + "\n")
    summary = {
        split: [
            {"run": r["meta"]["run"], "agent": r["meta"]["agent"], **r["metrics"]} for r in runs
        ]
        for split, runs in (("test", test), ("train", train))
    }
    (reports_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"Results: {reports_dir / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
