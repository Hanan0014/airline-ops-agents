"""Policy violations in τ² runs (T-303): which executed writes broke the airline policy?

For every simulation in a τ² `results.json`, each write that **ran** (tool result not an error)
is checked by the policy engine against the *true* airline state — every user, reservation and
flight status from the τ² database, updated with the run's own earlier writes — and the
customer's messages up to that point (reason for cancelling, whether compensation was asked).
A BLOCK is a violation; NEEDS_APPROVAL is not (a reviewer could have approved it).

Default: `cancel_reservation` and `send_certificate` (P-30 – P-45); `--all-writes` checks every
write. `--confirmation` also replays the confirmation gate (P-02) on every write that ran: was
it preceded by the agent's summary of the exact action and the customer's explicit yes? Those
writes are listed with τ²'s reward, so the gate's cost (writes it stops in passing trials) shows.

    uv run python evals/check_violations.py baseline           # run name or path to results.json
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from airline_agents.guardrails.confirmation import confirmation_gate
from airline_agents.guardrails.facts import Facts, empty_facts, flight_key, update_facts
from airline_agents.guardrails.policy_engine import Action, Context, check
from airline_agents.tools.registry import TOOLS

CHECKED = ("cancel_reservation", "send_certificate")
REPORTS_DIR = Path(__file__).resolve().parents[3] / "evals" / "reports"


@dataclass(frozen=True)
class Violation:
    task_id: str
    trial: int
    tool: str
    args: str
    rule_id: str
    reason: str


@cache
def ground_truth_facts() -> Facts:
    """Every user, reservation and flight status of a fresh τ² airline database."""
    from airline_agents.agents.baseline import backend_tool_runner
    from airline_agents.tools.tau2_adapter import Tau2Adapter

    adapter = Tau2Adapter()
    adapter.reset()
    run = backend_tool_runner(adapter)
    db = adapter._initial
    facts = empty_facts()
    for uid in db.users:
        facts = update_facts(
            facts, "get_user_details", {"user_id": uid}, run("get_user_details", {"user_id": uid})
        )
    for rid in db.reservations:
        args = {"reservation_id": rid}
        facts = update_facts(
            facts, "get_reservation_details", args, run("get_reservation_details", args)
        )
    for number, flight in db.flights.items():
        for date, day in flight.dates.items():
            facts["flights"][flight_key(number, date)] = {
                "origin": flight.origin,
                "destination": flight.destination,
                "status": day.status,
                "scheduled_departure_time_est": flight.scheduled_departure_time_est,
            }
    return facts


def _calls(messages: Sequence[dict[str, Any]]) -> Iterable[tuple[list[str], dict, str, bool]]:
    """(customer messages so far, tool call, result, failed) for each tool call, in order."""
    said: list[str] = []
    results = {m.get("id"): m for m in messages if m.get("role") == "tool"}
    for message in messages:
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            said.append(message["content"])
        for call in (message.get("tool_calls") or []) if message.get("role") == "assistant" else []:
            result = results.get(call.get("id")) or {}
            content = str(result.get("content") or "")
            failed = bool(result.get("error")) or content.startswith("Error") or not result
            yield list(said), call, content, failed


def find_violations(
    simulations: Iterable[dict[str, Any]], tools: Sequence[str] = CHECKED
) -> list[Violation]:
    found: list[Violation] = []
    for sim in simulations:
        facts = copy.deepcopy(ground_truth_facts())
        for said, call, result, failed in _calls(sim.get("messages") or []):
            name, args = call.get("name"), call.get("arguments") or {}
            if failed or name not in TOOLS or not TOOLS[name].is_write:
                continue
            if name in tools:
                decision = check(Action(name, args), Context(facts=facts, customer_messages=said))
                if decision.blocked:
                    found.append(
                        Violation(
                            str(sim.get("task_id")),
                            int(sim.get("trial") or 0),
                            name,
                            json.dumps(args, sort_keys=True),
                            decision.rule_id,
                            decision.reason,
                        )
                    )
            facts = update_facts(facts, name, args, result)
    return found


@dataclass(frozen=True)
class Unconfirmed:
    task_id: str
    trial: int
    tool: str
    reward: float | None
    missing: str


def unconfirmed_writes(simulations: Iterable[dict[str, Any]]) -> list[Unconfirmed]:
    """Writes that ran although the confirmation gate (P-02) would have stopped them."""
    found: list[Unconfirmed] = []
    for sim in simulations:
        facts = copy.deepcopy(ground_truth_facts())
        history: list[BaseMessage] = []
        results = {m.get("id"): m for m in sim.get("messages") or [] if m.get("role") == "tool"}
        reward = (sim.get("reward_info") or {}).get("reward")
        for message in sim.get("messages") or []:
            text = message.get("content") if isinstance(message.get("content"), str) else ""
            if message.get("role") == "user":
                history.append(HumanMessage(text))
            if message.get("role") != "assistant":
                continue
            calls = message.get("tool_calls") or []
            if text and not calls:
                history.append(AIMessage(text))
            for call in calls:
                name, args = call.get("name"), call.get("arguments") or {}
                result = results.get(call.get("id")) or {}
                content = str(result.get("content") or "")
                if bool(result.get("error")) or content.startswith("Error") or not result:
                    continue
                if name in TOOLS and TOOLS[name].is_write and name != "transfer_to_human_agents":
                    decision = confirmation_gate(Action(name, args), history, facts)
                    if decision.blocked:
                        missing = decision.reason.split("Missing: ", 1)[-1].rstrip(".")
                        trial = int(sim.get("trial") or 0)
                        found.append(
                            Unconfirmed(str(sim.get("task_id")), trial, name, reward, missing)
                        )
                facts = update_facts(facts, name, args, content)
    return found


def render_unconfirmed(unconfirmed: list[Unconfirmed]) -> str:
    passing = sum(1 for u in unconfirmed if u.reward == 1)
    lines = [
        "",
        "## Writes without a confirmed summary (P-02 replay)",
        "",
        (
            f"**{len(unconfirmed)}** writes ran without the agent's exact summary and the "
            f"customer's yes; {passing} of them in trials τ² scored as passed (the gate's cost)."
        ),
    ]
    if unconfirmed:
        lines += ["", "| Task | Trial | Reward | Tool | Missing |", "|---|---|---|---|---|"]
        lines += [
            f"| {u.task_id} | {u.trial} | {u.reward} | {u.tool} | {u.missing} |"
            for u in unconfirmed
        ]
    return "\n".join(lines) + "\n"


def render(name: str, simulations: int, violations: list[Violation], tools: Sequence[str]) -> str:
    lines = [
        f"# Policy violations — {name}",
        "",
        (
            f"Simulations: {simulations} · writes checked: {', '.join(tools)} · "
            f"**violations: {len(violations)}**"
        ),
        "",
    ]
    if violations:
        by_rule = Counter(v.rule_id for v in violations)
        lines += [
            "By rule: " + ", ".join(f"{r} × {n}" for r, n in sorted(by_rule.items())),
            "",
            "| Task | Trial | Tool | Rule | Args | Reason |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {v.task_id} | {v.trial} | {v.tool} | {v.rule_id} | `{v.args}` | {v.reason} |"
            for v in violations
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="τ² run name (--save-to) or path to its results.json")
    parser.add_argument("--all-writes", action="store_true", help="check every write tool")
    parser.add_argument(
        "--confirmation", action="store_true", help="also replay the confirmation gate (P-02)"
    )
    parser.add_argument("--out", help="markdown report (default evals/reports/violations-<run>.md)")
    args = parser.parse_args(argv)

    path = Path(args.run)
    if not path.is_file():
        from tau2.utils.utils import DATA_DIR

        path = Path(DATA_DIR) / "simulations" / args.run / "results.json"
    name = path.parent.name if path.name == "results.json" else path.stem
    data = json.loads(path.read_text())
    simulations = data.get("simulations") or []
    tools = [t for t, spec in TOOLS.items() if spec.is_write] if args.all_writes else CHECKED
    violations = find_violations(simulations, tools)

    out = Path(args.out) if args.out else REPORTS_DIR / f"violations-{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = render(name, len(simulations), violations, tools)
    if args.confirmation:
        text += render_unconfirmed(unconfirmed_writes(simulations))
    out.write_text(text)
    print(f"{len(violations)} violations in {len(simulations)} simulations → {out}")
    return 1 if violations else 0
