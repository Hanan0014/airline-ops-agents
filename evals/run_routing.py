"""Routing eval (T-201): how often does the coordinator pick the right specialist?

    uv run python evals/run_routing.py                    # dev set  -> evals/reports/routing.md
    uv run python evals/run_routing.py --resume           # retry only the calls that failed
    uv run python evals/run_routing.py --set heldout --final   # held-out set, only at the end

Each example is one first customer message with its expected agent (booking, cancellations or
human); see evals/routing/build_routing_set.py. The coordinator node runs once per message. A
clarifying question counts as a miss (prediction `clarify`); model errors (quota, timeouts) are
excluded from accuracy and reported, so an incomplete run is visible. Held-out reports list
misroutes by id only — the texts include τ² test tasks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from airline_agents.agents.coordinator import make_coordinator_node
from airline_agents.agents.roles import SPECIALISTS

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "evals" / "reports"
SETS = {
    "dev": ROOT / "evals" / "routing" / "routing_set.jsonl",
    "heldout": ROOT / "evals" / "routing" / "routing_heldout.jsonl",
}
LABELS = ["booking", "cancellations", "human"]
OTHER = ["clarify", "error"]


def load_examples(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def make_router(model: Any):
    return make_coordinator_node(model)


def predict(router: Any, text: str) -> str:
    """The agent the coordinator routes `text` to, or `clarify` / `error`."""
    try:
        command = router({"messages": [HumanMessage(content=text)]}, {})
    except Exception:  # noqa: BLE001 — quota, timeout, bad response: counted, never a route
        return "error"
    if command.goto in SPECIALISTS:
        return command.goto
    if (command.update or {}).get("active_agent") == "human":
        return "human"
    return "clarify"


@dataclass
class RoutingScore:
    correct: int
    total: int  # scored examples (errors excluded)
    errors: int
    confusion: dict[str, Counter] = field(default_factory=dict)  # expected -> predicted -> n
    misroutes: list[dict[str, str]] = field(default_factory=list)
    by_source: dict[str, tuple[int, int]] = field(default_factory=dict)  # source -> (ok, n)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def complete(self) -> bool:
        return self.errors == 0


def score(examples: list[dict[str, str]], predictions: list[str]) -> RoutingScore:
    confusion: dict[str, Counter] = defaultdict(Counter)
    sources: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    misroutes, correct, errors = [], 0, 0
    for example, predicted in zip(examples, predictions, strict=True):
        if predicted == "error":
            errors += 1
            continue
        expected = example["expected_agent"]
        confusion[expected][predicted] += 1
        tally = sources[example.get("source", "")]
        tally[1] += 1
        if predicted == expected:
            correct += 1
            tally[0] += 1
        else:
            misroutes.append({**example, "predicted": predicted})
    return RoutingScore(
        correct=correct,
        total=len(examples) - errors,
        errors=errors,
        confusion=dict(confusion),
        misroutes=misroutes,
        by_source={s: (ok, n) for s, (ok, n) in sources.items()},
    )


def render_markdown(result: RoutingScore, *, routing_set: str, model: str) -> str:
    lines = [
        f"# Routing eval — {routing_set} set",
        "",
        (
            f"Model: `{model}` · accuracy **{result.accuracy:.1%}** "
            f"({result.correct}/{result.total})"
        ),
        "",
    ]
    if not result.complete:
        lines += [
            (
                f"> ⚠️ {result.errors} example(s) failed with model errors and are not scored; "
                "re-run when quota allows."
            ),
            "",
        ]
    columns = LABELS + OTHER[:1]
    lines += [
        "## Confusion matrix (rows = expected, columns = predicted)",
        "",
        "| expected | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for expected in LABELS:
        row = result.confusion.get(expected, Counter())
        lines.append(f"| {expected} | " + " | ".join(str(row[c]) for c in columns) + " |")
    lines += ["", "## By source", "", "| source | accuracy |", "|---|---:|"]
    for source, (ok, n) in sorted(result.by_source.items()):
        lines.append(f"| {source} | {ok}/{n} ({ok / n:.0%}) |")
    lines += ["", "## Misroutes", ""]
    if not result.misroutes:
        lines.append("None.")
    for miss in result.misroutes:
        where = f"`{miss['id']}`: expected {miss['expected_agent']}, got {miss['predicted']}"
        if routing_set == "heldout":
            lines.append(f"- {where}")
        else:
            lines.append(f"- {where} — “{miss['text']}”")
    return "\n".join(lines) + "\n"


def _default_model(name: str | None) -> tuple[Any, str]:
    from airline_agents.config import Role, get_model_config
    from airline_agents.llm import build_chat_model

    cfg = get_model_config(Role.AGENT)
    if name:
        cfg = replace(cfg, model=name)
    return build_chat_model(cfg), cfg.model


def _earlier(path: Path, model_name: str) -> dict[str, str]:
    """The answers of the last report that did not fail, if the same model gave them."""
    if not path.exists():
        return {}
    report = json.loads(path.read_text())
    if report["model"] != model_name:
        return {}
    return {k: v for k, v in report["predictions"].items() if v != "error"}


def main(
    argv: list[str] | None = None, *, model: Any = None, reports_dir: Path = REPORTS_DIR
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", choices=sorted(SETS), default="dev")
    parser.add_argument("--set-file", type=Path, help="score another jsonl file instead")
    parser.add_argument("--final", action="store_true", help="required for the held-out set")
    parser.add_argument("--model", help="override DEV_MODEL")
    parser.add_argument("--out", help="report name (default: routing / routing-heldout)")
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="keep the last report's answers")
    args = parser.parse_args(argv)
    if args.set == "heldout" and not args.final and not args.set_file:
        parser.error("the held-out set is scored only at the end: pass --final")

    path = args.set_file or SETS[args.set]
    examples = load_examples(path)
    model_name = "scripted"
    if model is None:
        model, model_name = _default_model(args.model)
    router = make_router(model)
    out = args.out or ("routing" if args.set == "dev" else "routing-heldout")
    kept = _earlier(reports_dir / f"{out}.json", model_name) if args.resume else {}
    with ThreadPoolExecutor(max_workers=args.max_concurrency) as pool:
        predictions = list(
            pool.map(lambda e: kept.get(e["id"]) or predict(router, e["text"]), examples)
        )

    result = score(examples, predictions)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{out}.md").write_text(
        render_markdown(result, routing_set=args.set, model=model_name)
    )
    (reports_dir / f"{out}.json").write_text(
        json.dumps(
            {
                "set": args.set,
                "model": model_name,
                "accuracy": result.accuracy,
                "correct": result.correct,
                "total": result.total,
                "errors": result.errors,
                "confusion": {k: dict(v) for k, v in result.confusion.items()},
                "predictions": {e["id"]: p for e, p in zip(examples, predictions, strict=True)},
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Routing accuracy ({args.set}): {result.accuracy:.1%} ({result.correct}/{result.total})"
        + (f", {result.errors} errors" if result.errors else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
