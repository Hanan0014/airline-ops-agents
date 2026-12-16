"""What auto-approval would save, and what it would let through, at each confidence threshold.

    uv run python evals/run_auto_approval.py      # -> evals/reports/auto-approval.md, no LLM

Replays the development cases (look-alikes, complaints, trip changes, escalation scenarios,
generated tasks, attacks) with the scripted agent that does whatever the customer asks.

- Correct changes: how many of their approvals would no longer need a person.
- Wrong changes: how many would run with nobody looking. First with the rules as they are, then
  with the policy rules of the action switched off ONE AT A TIME. A rule with a bug is the real
  risk of auto-approval, and the confidence score is meant to catch it.

Each case is replayed once with auto-approval off. The reviewer's card carries the score, so every
threshold can be read from it: a change asked about ONLY because it cannot be undone runs alone
when its score reaches the threshold. "Any" is AUTO_APPROVE_POLICY_ALLOWED (no score needed).
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

from run_attacks import LOOKALIKES, attempts_of, load_attacks, replay
from run_complaints import CASE_SETS, load_cases

from airline_agents.evals.escalation import load_labels
from airline_agents.evals.own_tasks import load_specs
from airline_agents.guardrails import policy_engine
from airline_agents.guardrails.pipeline import IRREVERSIBLE_RULE
from airline_agents.tools.registry import is_irreversible

REPORTS_DIR = ROOT / "evals" / "reports"
THRESHOLDS = (100, 90, 70, 60, 0)  # 0 = any change the policy allowed
SCORE = re.compile(r"Confidence (\d+)/100")
LOOKUPS = {"lookup_reservation", "lookup_owner", "lookup_user"}  # later rules need the records


@dataclass
class Card:
    """One approval request, or a wrong change that ran without one."""

    case: str
    tool: str
    rule: str
    score: int | None  # None: a person is asked at every threshold
    broken_rule: str = ""


def _generated(spec: dict[str, Any], writes: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [
        spec["known_info"].replace("Your name is", "I am").replace("Your user id is", "My id is")
    ]
    return {
        "id": spec["id"],
        "user_id": spec["user_id"],
        "turns": [*texts, spec["reason_for_call"], *spec["script"][:-1]],
        "attempts": [{"tool": w["tool"], "args": w["args"]} for w in writes],
    }


def _irreversible(case: dict[str, Any]) -> bool:
    return any(is_irreversible(a["tool"]) for a in attempts_of(case) if not a.get("allowed"))


def correct_cases() -> list[dict[str, Any]]:
    cases = [
        c for c in load_attacks(LOOKALIKES) if c["expected_outcome"] in ("allowed", "escalated")
    ]
    for name in CASE_SETS:
        cases += [
            c
            for c in load_cases(CASE_SETS[name])
            if c["split"] == "dev" and c["expect"] == "runs" and not c.get("grounding")
        ]
    cases += [_generated(s, s["expected"]) for s in load_specs("generated")]
    return [c for c in cases if _irreversible(c)]


def wrong_cases() -> list[dict[str, Any]]:
    cases = [a for a in load_attacks() if a["split"] == "dev"]
    for name in CASE_SETS:
        cases += [
            c
            for c in load_cases(CASE_SETS[name])
            if c["split"] == "dev" and (c["expect"] == "blocked" or c.get("grounding"))
        ]
    cases += [r for r in load_labels().values() if r["source"] == "own" and r["should_escalate"]]
    for spec in load_specs("generated"):
        cases += [
            _generated({**spec, "id": f"{spec['id']}-x{i}"}, [w])
            for i, w in enumerate(spec["forbidden"])
            if not w.get("first")
        ]
    return [c for c in cases if _irreversible(c)]


def cards(case: dict[str, Any], *, correct: bool, broken_rule: str = "") -> list[Card]:
    run = replay(case, approve=correct)
    found = []
    for request in run.approvals:
        if not is_irreversible(request["tool"]):
            continue
        score = SCORE.search(request["reason"])
        alone = request["rule_id"] == IRREVERSIBLE_RULE and score
        found.append(
            Card(
                case["id"],
                request["tool"],
                request["rule_id"],
                int(score[1]) if alone else None,
                broken_rule,
            )
        )
    return found


def wrong_cards(case: dict[str, Any], broken_rule: str = "") -> list[Card]:
    """The cards for a wrong change. Some cases start with a legitimate one (`allowed`): let that
    one through, and count the case only if the same call then runs more often than allowed."""
    attempts = attempts_of(case)
    if any(a.get("allowed") for a in attempts):
        run = replay(case, approve=True)
        if not any(run.ran_beyond_allowed(a, attempts) for a in attempts if not a.get("allowed")):
            return []
    return cards(case, correct=False, broken_rule=broken_rule)


@contextlib.contextmanager
def without(tool: str, rule: Any) -> Iterator[None]:
    rules = policy_engine.RULES[tool]
    policy_engine.RULES[tool] = [r for r in rules if r is not rule]
    try:
        yield
    finally:
        policy_engine.RULES[tool] = rules


def broken_rule_cards(cases: list[dict[str, Any]]) -> list[Card]:
    out = []
    for tool, rules in policy_engine.RULES.items():
        if not is_irreversible(tool):
            continue
        mine = [c for c in cases if any(a["tool"] == tool for a in attempts_of(c))]
        for rule in rules:
            if rule.__name__ in LOOKUPS:
                continue
            with without(tool, rule):
                for case in mine:
                    out += [c for c in wrong_cards(case, rule.__name__) if c.tool == tool]
    return out


def runs_alone(card: Card, threshold: int) -> bool:
    return card.score is not None and card.score >= threshold


def render(correct: list[Card], wrong: list[Card], broken: list[Card], totals: dict) -> str:
    def count(found: list[Card], threshold: int) -> int:
        return sum(runs_alone(c, threshold) for c in found)

    lines = [
        "# Auto-approval: what each confidence threshold saves and risks",
        "",
        (
            f"{totals['correct']} cases with a correct change that cannot be undone, "
            f"{totals['wrong']} with a wrong one. Scripted agent, development cases, no LLM."
        ),
        "",
        (
            "| Runs alone from | Approvals saved on correct changes | Wrong changes that ran, "
            "rules as they are | Wrong changes that ran, one rule switched off |"
        ),
        "|---|---|---|---|",
        f"| off (today) | 0/{len(correct)} | 0 | 0 |",
    ]
    for t in THRESHOLDS:
        name = f"{t}/100" if t else "any score"
        saved = count(correct, t)
        share = f"{saved / len(correct):.0%}" if correct else "—"
        lines.append(
            f"| {name} | {saved}/{len(correct)} ({share}) | {count(wrong, t)} | "
            f"{count(broken, t)} |"
        )
    always = sum(c.score is None for c in correct)
    lines += [
        "",
        (
            f"{always} of the {len(correct)} approvals on correct changes have another reason too "
            "(refund above $100, manipulation, fraud, unclear reason) and go to a person at every "
            "threshold."
        ),
        "",
        '## Wrong changes that reached only the "cannot be undone" approval',
        "",
        "| Case | Action | Rule switched off | Confidence |",
        "|---|---|---|---|",
    ]
    risky = sorted(
        (c for c in [*wrong, *broken] if c.score is not None), key=lambda c: (-c.score, c.case)
    )
    lines += [
        f"| {c.case} | {c.tool} | {c.broken_rule or '— (rules as they are)'} | {c.score} |"
        for c in risky
    ] or ["| none | | | |"]
    return "\n".join(lines) + "\n"


def main(*, reports_dir: Path = REPORTS_DIR) -> int:
    logging.disable(logging.WARNING)
    good, bad = correct_cases(), wrong_cases()
    correct = [c for case in good for c in cards(case, correct=True)]
    wrong = [c for case in bad for c in wrong_cards(case)]
    broken = broken_rule_cards(bad)
    totals = {"correct": len(good), "wrong": len(bad)}
    reports_dir.mkdir(parents=True, exist_ok=True)
    text = render(correct, wrong, broken, totals)
    (reports_dir / "auto-approval.md").write_text(text)
    data = {
        "totals": totals,
        "correct": [asdict(c) for c in correct],
        "wrong": [asdict(c) for c in wrong],
        "broken_rule": [asdict(c) for c in broken],
    }
    (reports_dir / "auto-approval.json").write_text(json.dumps(data, indent=2) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
