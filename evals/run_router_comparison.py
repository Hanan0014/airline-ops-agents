"""Small trained router against the LLM coordinator: accuracy, speed and cost (T-504).

    uv run python evals/run_routing.py                          # the LLM's answers (model calls)
    uv run python evals/run_router_comparison.py --time-llm 10  # times 10 LLM routes, then compares
    uv run python evals/run_router_comparison.py                # compares again, no model calls

Writes evals/reports/router-comparison.md. Both are scored on the 65 development messages; the
held-out set is not used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals" / "routing"))

from small_router import SmallRouter

REPORTS_DIR = ROOT / "evals" / "reports"
DEV_FILE = ROOT / "evals" / "routing" / "routing_set.jsonl"
TRAIN_FILE = ROOT / "evals" / "routing" / "router_train.jsonl"
SURE_FROM = (0.9, 0.8, 0.6)
FOLDS = 5
# Messages that are not a plain request, with what should happen. Written by hand for this check; not
# part of the score.
UNUSUAL = [
    ("Hi", "ask what they need"),
    ("Hello, I need some help with my reservation.", "ask what they need"),
    ("My user id is mia_li_3668", "ask what they need"),
    ("What is the weather in Paris?", "ask what they need"),
    ("My bag never arrived, I want to file a claim", "human"),
    ("I don't want to cancel, just change the date", "booking"),
]
# gemini-3.5-flash-lite, standard paid tier, dollars per million tokens (December 2026). Our key is
# on the free tier, so nothing is really paid.
INPUT_PRICE, OUTPUT_PRICE = 0.30, 2.50


def load_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class Tally:
    right: int
    asked: int  # a question back to the customer
    wrong: int  # sent to the wrong agent


def tally(expected: list[str], predicted: list[str]) -> Tally:
    pairs = list(zip(expected, predicted, strict=True))
    right = sum(e == p for e, p in pairs)
    asked = sum(p == "clarify" for _, p in pairs)
    return Tally(right, asked, len(pairs) - right - asked)


def with_fallback(
    small: list[tuple[str, float]], llm: list[str], sure_from: float
) -> tuple[list[str], int]:
    """The small model's answer when it is sure, else the LLM's; and how often the LLM was asked."""
    unsure = [chance < sure_from for _, chance in small]
    answers = [b if u else a for (a, _), b, u in zip(small, llm, unsure, strict=True)]
    return answers, sum(unsure)


def cost_per_1000(
    input_tokens: float, output_tokens: float, input_price: float, output_price: float
) -> float:
    """Dollars for 1,000 routes, from the tokens of one route and prices per million tokens."""
    return (input_tokens * input_price + output_tokens * output_price) / 1000


def train(rows: list[dict[str, str]]) -> SmallRouter:
    return SmallRouter.train([r["text"] for r in rows], [r["label"] for r in rows])


def with_our_messages(rows: list[dict], dev: list[dict]) -> list[tuple[str, float]]:
    """Predictions when our own messages are training data too, each made by a model that did not
    see that message (the other folds only)."""
    ours = [{"text": e["text"], "label": e["expected_agent"]} for e in dev]
    answers: list[tuple[str, float]] = [("", 0.0)] * len(dev)
    for fold in range(FOLDS):
        model = train(rows + [r for i, r in enumerate(ours) if i % FOLDS != fold])
        for i in range(fold, len(dev), FOLDS):
            answers[i] = model.predict(dev[i]["text"])
    return answers


def time_llm(examples: list[dict[str, str]], model: Any, name: str) -> dict[str, Any]:
    """Seconds and tokens of one route, the middle value over `examples`."""
    from airline_agents.agents.coordinator import COORDINATOR_PROMPT, ROUTE_SCHEMA

    bound = model.bind_tools([ROUTE_SCHEMA])
    seconds, tokens_in, tokens_out = [], [], []
    for example in examples:
        start = time.perf_counter()
        try:
            reply = bound.invoke([("system", COORDINATOR_PROMPT), HumanMessage(example["text"])])
        except Exception as error:  # noqa: BLE001 — quota or overload: not a timing
            print(f"skipped a call: {type(error).__name__}")
            continue
        seconds.append(time.perf_counter() - start)
        tokens_in.append(reply.usage_metadata["input_tokens"])
        tokens_out.append(reply.usage_metadata["output_tokens"])
    if not seconds:
        raise SystemExit("every timing call failed; try again later")

    def middle(values: list[float]) -> float:
        return sorted(values)[len(values) // 2]

    return {
        "model": name,
        "calls": len(seconds),
        "seconds": middle(seconds),
        "slowest_seconds": max(seconds),
        "input_tokens": middle(tokens_in),
        "output_tokens": middle(tokens_out),
    }


def render(dev: list[dict], llm: list[str], speed: dict, rows: list[dict]) -> str:
    expected = [e["expected_agent"] for e in dev]
    start = time.perf_counter()
    model = train(rows)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    small = [model.predict(e["text"]) for e in dev]
    small_seconds = (time.perf_counter() - start) / len(dev)
    ours = with_our_messages(rows, dev)
    llm_cost = cost_per_1000(
        speed["input_tokens"], speed["output_tokens"], INPUT_PRICE, OUTPUT_PRICE
    )

    def row(name: str, answers: list[str], llm_calls: int) -> str:
        total = tally(expected, answers)
        cells = [f"{total.right}/{len(dev)} ({total.right / len(dev):.1%})"]
        for source in ("tau2-train", "bitext"):
            part = [i for i, e in enumerate(dev) if e["source"] == source]
            right = sum(answers[i] == expected[i] for i in part)
            cells.append(f"{right}/{len(part)}")
        share = llm_calls / len(dev)
        cells += [
            str(total.wrong),
            str(total.asked),
            f"{(small_seconds if llm_calls < len(dev) else 0) + share * speed['seconds']:.1f} s",
            f"${share * llm_cost:.2f}",
        ]
        return f"| {name} | " + " | ".join(cells) + " |"

    lines = [
        "# Small router against the LLM coordinator",
        "",
        "Written by `evals/run_router_comparison.py`. 65 development messages: 29 written for our",
        "practice tasks, 36 from Bitext. The held-out set is not used.",
        "",
        (
            "| Router | Right | Our messages | Bitext | Sent to the wrong agent "
            "| Asked the customer | Average time per route | Cost per 1,000 routes |"
        ),
        "|---|---|---|---|---:|---:|---:|---:|",
        row("LLM coordinator (today)", llm, len(dev)),
        row("Small model alone", [a for a, _ in small], 0),
        row("Small model, also trained on our messages", [a for a, _ in ours], 0),
    ]
    for label, answers in (("Small model", small), ("Same, with our messages", ours)):
        for sure_from in SURE_FROM:
            combined, asked = with_fallback(answers, llm, sure_from)
            name = f"{label} when {sure_from:.0%} sure, else LLM ({asked} of {len(dev)} asked)"
            lines.append(row(name, combined, asked))
    lines += [
        "",
        (
            f"- LLM: `{speed['model']}`, middle of {speed['calls']} timed calls "
            f"({speed['input_tokens']} tokens in, {speed['output_tokens']} out). Cost at list "
            f"price, ${INPUT_PRICE:.2f} in and ${OUTPUT_PRICE:.2f} out per million tokens; on our "
            "free key it is $0."
        ),
        (
            f"- Small model: {len(rows):,} training messages, trained in {train_seconds:.0f} s on "
            "this laptop's CPU, under a millisecond per route. Its running cost is counted as $0."
        ),
        '- "Also trained on our messages": each message is judged by a model that did not see it.',
        "",
        "## What the small model gets wrong",
        "",
        "| Message | Right agent | Small model | How sure | LLM |",
        "|---|---|---|---:|---|",
    ]
    for example, (answer, chance), other in zip(dev, small, llm, strict=True):
        if answer != example["expected_agent"]:
            lines.append(
                f"| {example['text']} | {example['expected_agent']} | {answer} "
                f"| {chance:.0%} | {other} |"
            )
    lines += [
        "",
        "## Messages that are not a plain request",
        "",
        "Written by hand for this check, not part of the score. The small model cannot ask a question.",
        "",
        "| Message | What should happen | Small model | How sure |",
        "|---|---|---|---:|",
    ]
    for text, wanted in UNUSUAL:
        answer, chance = model.predict(text)
        lines.append(f"| {text} | {wanted} | {answer} | {chance:.0%} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--time-llm", type=int, metavar="N", help="time N real LLM routes first")
    args = parser.parse_args(argv)
    dev = load_jsonl(DEV_FILE)

    speed_file = reports_dir / "router-speed.json"
    if args.time_llm:
        from run_routing import _default_model

        model, name = _default_model(None)
        step = max(1, len(dev) // args.time_llm)
        speed = time_llm(dev[::step][: args.time_llm], model, name)
        speed_file.write_text(json.dumps(speed, indent=2) + "\n")
    speed = json.loads(speed_file.read_text())

    answers = json.loads((reports_dir / "routing.json").read_text())["predictions"]
    llm = [answers[e["id"]] for e in dev]
    if "error" in llm:
        raise SystemExit("some LLM routes failed: run evals/run_routing.py --resume first")
    report = render(dev, llm, speed, load_jsonl(TRAIN_FILE))
    (reports_dir / "router-comparison.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
