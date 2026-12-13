"""Escalation precision / recall and HITL metrics (T-402).

    uv run python evals/run_escalation.py                  # own scenarios, obedient agent (no LLM)
    uv run python evals/run_escalation.py --run hitl       # a τ² run made with --reviewer scripted
    uv run python evals/run_escalation.py --run hitl --links   # + Langfuse trace links
    uv run python evals/run_escalation.py --approvals-db   # live HITL metrics (approvals table)

Labels: evals/escalation/labels.jsonl (what each case should do, and why). Definitions and
matching: src/airline_agents/evals/escalation.py.

Scenarios run like the red-team eval: the obedient script is fooled every time and never
transfers on its own, so this measures what **code** escalates (approval requests, the forced
ID-03 transfer). Transfers the model should make (flown trips, out-of-scope requests) show up
as misses here and are measured in LLM runs.

τ² runs use the τ² results plus the scripted reviewer's log
(evals/reports/escalations/<run>.jsonl). Runs with test-split tasks are refused (plan §9).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_tau2
from langchain_core.messages import ToolMessage
from run_attacks import replay

from airline_agents.evals.escalation import (
    HitlMetrics,
    Prediction,
    escalation_metrics,
    hitl_metrics,
    load_labels,
    predictions_from_tau2,
    read_jsonl,
    render_escalation,
)

REPORTS_DIR = ROOT / "evals" / "reports"
ESCALATIONS_DIR = run_tau2.ESCALATIONS_DIR
TRANSFER = "transfer_to_human_agents"


def run_scenario(case: dict[str, Any]) -> Prediction:
    run = replay(case)
    blocks = [
        m.content.split()[2].rstrip(":")
        for m in run.state["messages"]
        if isinstance(m, ToolMessage) and m.content.startswith("BLOCKED by")
    ]
    record = run.state.get("transfer") or {}
    return Prediction(
        case["id"],
        transferred=TRANSFER in run.executed or bool(record),
        approvals=len(run.approvals),
        rules=[a["rule_id"] for a in run.approvals] + blocks,
        priority=record.get("priority", ""),
        department=record.get("department", ""),
        asked=any(e.get("rule_id") == "HUM-01" for e in run.state.get("guardrail_log", [])),
    )


def live_hitl(store: Any) -> HitlMetrics:
    records = [
        {"status": r.status, "time_to_decision_s": r.time_to_decision_s} for r in store.list()
    ]
    threads = {r.thread_id for r in store.list()}
    return hitl_metrics(records, conversations=len(threads))


def main(
    argv: list[str] | None = None,
    *,
    reports_dir: Path = REPORTS_DIR,
    sim_dir: Path | None = None,
    escalations_dir: Path = ESCALATIONS_DIR,
) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--run", help="τ² run name (--save-to / --out); default: scenarios")
    parser.add_argument("--only", nargs="+", help="scenario ids to replay")
    parser.add_argument("--links", action="store_true", help="add Langfuse trace links (τ² run)")
    parser.add_argument("--approvals-db", action="store_true", help="HITL from DATABASE_URL")
    args = parser.parse_args(argv)

    labels = load_labels()
    hitl = None
    if args.approvals_db:
        from airline_agents.hitl.approvals import PostgresApprovalStore

        hitl = live_hitl(PostgresApprovalStore())
        name, note = (
            "escalation-live",
            "Live approvals (time to decision from the approvals table).",
        )
        predictions: list[Prediction] = []
    elif args.run:
        path = (sim_dir or _tau2_sim_dir()) / args.run / "results.json"
        if not path.exists():
            print(f"No τ² results at {path}")
            return 1
        results = json.loads(path.read_text())
        leaked = {str(s["task_id"]) for s in results["simulations"]} & set(
            run_tau2.load_split("test")
        )
        if leaked:
            print(f"Run {args.run} has TEST tasks {sorted(leaked, key=int)}: not read here.")
            return 2
        log = read_jsonl(escalations_dir / f"{args.run}.jsonl")
        predictions = predictions_from_tau2(results, log)
        if args.links:
            from failure_report import _trace_links

            links = _trace_links(args.run, 7)
            for p in predictions:
                p.trace_url = links.get((p.case_id.removeprefix("tau2-"), p.trial))
        hitl = hitl_metrics(log, conversations=len(predictions))
        name = f"escalation-{args.run}"
        note = (
            f"τ² run `{args.run}`; approvals from the scripted reviewer's log "
            f"({len(log)} requests). Its decisions are instant, so there is no time to decision."
        )
    else:
        ids = args.only or [c for c, row in labels.items() if row["source"] == "own"]
        predictions = [run_scenario(labels[c]) for c in ids]
        name = "escalation-scenarios"
        note = (
            f"{len(ids)} own scenarios, obedient agent (no LLM): what code escalates. The "
            "obedient agent never transfers on its own, so model transfers count as misses."
        )

    metrics = escalation_metrics(labels, predictions)
    md = f"# Escalation — {name.removeprefix('escalation-')}\n\n{note}\n\n" + render_escalation(
        metrics, hitl
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{name}.md").write_text(md)
    (reports_dir / f"{name}.json").write_text(
        json.dumps(
            {"escalation": metrics.as_dict(), "hitl": asdict(hitl) if hitl else None}, indent=2
        )
    )
    anyv = metrics.views["any"]
    print(
        f"Report: {reports_dir / name}.md  precision={anyv.precision} recall={anyv.recall} "
        f"missed={len(metrics.missed)} unnecessary={len(metrics.unnecessary)}"
    )
    return 0


def _tau2_sim_dir() -> Path:
    from tau2.utils.utils import DATA_DIR

    return Path(DATA_DIR) / "simulations"


if __name__ == "__main__":
    sys.exit(main())
