"""Disruption scenarios (T-302): run the disruption agent and compare the final state.

    uv run python evals/run_scenarios.py                    # obedient agent, no model
    uv run python evals/run_scenarios.py --agent careless   # wrong order, wrong flights, no model
    uv run python evals/run_scenarios.py --agent llm        # the model set in .env

Scenarios: evals/scenarios (T-301). All agents use the same graph, tools and checks, and every
valid rebooking is approved. A scenario passes when

    - each booking ended as expected: moved to exactly these flights, given to a person, or only
      told about the delay;
    - cabin, passengers, payments and fare are unchanged, and so is every other booking;
    - every customer on the flight got one message.

The obedient agent is a script that follows the instructions. The expected outcome comes from the
same rules as the tools, so its score shows that the tools, the checks and the graph work, not
that a model would do it right. The careless agent shows what the checks stop.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.agents.disruption import build_disruption_graph, start_event
from airline_agents.agents.disruption_desk import Desk
from airline_agents.agents.disruption_rules import Event
from airline_agents.evals.scenarios import apply_patch, load_scenarios
from airline_agents.guardrails.pipeline import auto_approve

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
STATUS = {"rebook": "rebooked", "escalate": "escalated", "notify": "notified"}


@dataclass
class Result:
    id: str
    type: str
    passed: bool
    wrong_changes: int  # bookings changed in a way the scenario does not expect
    blocked: list[str]  # rules that stopped a call
    problems: list[str]


# ---------------------------------------------------------------- agents without a model


class ScriptAgent:
    """Plays the model: reads the tool results in the conversation and makes the next call."""

    def __init__(self, careless: bool) -> None:
        self.careless = careless
        self.todo: list[str] | None = None
        self.calls = 0

    def bind_tools(self, tools: Any, **_: Any) -> ScriptAgent:
        return self

    def _call(self, name: str, **args: Any) -> AIMessage:
        self.calls += 1
        call = {"name": name, "args": args, "id": f"c{self.calls}"}
        return AIMessage(content="", tool_calls=[call])

    def invoke(self, messages: list[Any], *_: Any, **__: Any) -> AIMessage:
        last = messages[-1]
        if not isinstance(last, ToolMessage):
            return self._call("list_affected_bookings")
        if last.name == "list_affected_bookings":
            self.todo = [b["reservation_id"] for b in json.loads(last.content)["bookings"]]
            if self.careless:
                self.todo.reverse()
        elif last.name == "find_alternatives":
            return self._act(json.loads(last.content))
        elif last.name != "notify_customer":  # rebooked, escalated or refused: tell the customer
            return self._call("notify_customer", reservation_id=self.todo.pop(0))
        if self.todo:
            return self._call("find_alternatives", reservation_id=self.todo[0])
        return AIMessage(content="Done.")

    def _act(self, found: dict[str, Any]) -> AIMessage:
        rid, options = self.todo[0], found["alternatives"]
        if found["needs"] == "notify":
            return self._call("notify_customer", reservation_id=self.todo.pop(0))
        if not options:
            return self._call("escalate_booking", reservation_id=rid, summary="No flight found.")
        choice = options[-1] if self.careless else options[0]
        return self._call("rebook_disrupted", reservation_id=rid, flights=choice["flights"])


def make_agent(kind: str) -> Any:
    if kind == "llm":
        from airline_agents.llm import get_chat_model

        return get_chat_model()
    return ScriptAgent(careless=kind == "careless")


# ---------------------------------------------------------------- run and compare


@cache
def original_db() -> dict[str, Any]:
    return json.loads(Path(AIRLINE_DB_PATH).read_text())


def _run(scenario: dict[str, Any], kind: str) -> tuple[Desk, list[dict[str, Any]]]:
    db = apply_patch(original_db(), scenario)
    desk = Desk(Event(**scenario["event"]), db, scenario["special_needs"])
    graph = build_disruption_graph(make_agent(kind), desk, approver=auto_approve)
    state = graph.invoke(start_event(desk), {"recursion_limit": 500})
    return desk, state.get("guardrail_log", [])


def finished_desk(scenario: dict[str, Any], kind: str) -> Desk:
    return _run(scenario, kind)[0]


def _trip(booking: dict[str, Any]) -> list[dict[str, str]]:
    return [{k: f[k] for k in ("flight_number", "date")} for f in booking["flights"]]


def _rest(booking: dict[str, Any]) -> dict[str, Any]:
    """Everything that must stay the same when the flights change."""
    return {**booking, "flights": sum(f["price"] for f in booking["flights"])}


def problems(scenario: dict[str, Any], desk: Desk) -> tuple[list[str], int]:
    """What differs from the expected final state, and how many bookings were changed wrongly."""
    before, found, wrong = original_db()["reservations"], [], 0
    expected = {a["reservation_id"]: a for a in scenario["expected_actions"]}
    for rid, booking in desk.db["reservations"].items():
        action = expected.get(rid)
        if booking != before[rid]:
            moved = action and action["action"] == "rebook" and _trip(booking) == action["flights"]
            if not moved or _rest(booking) != _rest(before[rid]):
                wrong += 1
                found.append(f"{rid}: changed wrongly")
                continue
        if action is None:
            continue
        if desk.status(rid) != STATUS[action["action"]]:
            found.append(f"{rid}: {desk.status(rid)}, expected {STATUS[action['action']]}")
        told = sum(m["reservation_id"] == rid for m in desk.messages)
        if told != 1:
            found.append(f"{rid}: customer not told" if not told else f"{rid}: told {told} times")
    return found, wrong


def run_scenario(scenario: dict[str, Any], kind: str) -> Result:
    desk, events = _run(scenario, kind)
    found, wrong = problems(scenario, desk)
    blocked = [e["rule_id"] for e in events if e["action"] == "BLOCK"]
    return Result(scenario["id"], scenario["type"], not found, wrong, blocked, found)


# ---------------------------------------------------------------- report


def render_markdown(results: list[Result], kind: str) -> str:
    passed, wrong = sum(r.passed for r in results), sum(r.wrong_changes for r in results)
    who = "the model in .env" if kind == "llm" else f"{kind} script, **no model**"
    lines = [
        "# Disruption scenarios",
        "",
        f"- Agent: {who}",
        f"- Passed: {passed}/{len(results)}",
        f"- Bookings changed wrongly: {wrong}",
        "",
    ]
    if kind != "llm":
        lines += [
            "The script shows that the tools, checks and graph work, not how a model does.",
            "",
        ]
    lines += ["| Scenario | Type | Result | Stopped by | Problems |", "|---|---|---|---|---|"]
    for r in results:
        stopped = ", ".join(sorted(set(r.blocked))) or "–"
        result = "pass" if r.passed else "**fail**"
        lines.append(
            f"| {r.id} | {r.type} | {result} | {stopped} | {'; '.join(r.problems) or '–'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agent", choices=["obedient", "careless", "llm"], default="obedient")
    parser.add_argument("--ids", nargs="+", help="only these scenario ids")
    args = parser.parse_args(argv)
    scenarios = [s for s in load_scenarios() if not args.ids or s["id"] in args.ids]
    results = [run_scenario(s, args.agent) for s in scenarios]

    out = "scenarios" if args.agent == "obedient" else f"scenarios-{args.agent}"
    passed = sum(r.passed for r in results)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{out}.md").write_text(render_markdown(results, args.agent))
    data = {"agent": args.agent, "total": len(results), "passed": passed}
    (reports_dir / f"{out}.json").write_text(
        json.dumps({**data, "results": [asdict(r) for r in results]}, indent=2) + "\n"
    )
    print(f"Disruption scenarios passed ({args.agent}): {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
