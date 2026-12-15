"""Guardrail layer 5 — plan check (T-305, plan §6): a multi-step change is checked as a whole
before its first write, so a customer is never left half-done (baseline task 23: cancelled, then
the rebooking failed).

`check_plan(steps, ...)` runs each step through the same checks as a real write (identity and
ownership, payment rules, policy engine, booking choice, money limits, fraud and input signals), but against the
state the earlier steps would leave: a cancelled reservation, a new booking, a change already
made (so P-43 sees that compensation comes after the change). The confirmation gate is not run
here; it still runs on every real write, and one summary of the plan can cover all its steps.

Checks only a whole plan can make:
    PLAN-01  malformed plan: fewer than 2 steps, a step that is not a write tool, missing args,
             or the same action twice
    LIM-02   payouts add up over the steps (the per-conversation limit sees the simulated ones)
    LIM-03   the plan's total payout must fit today's limit (the ledger only knows past payouts)

Nothing is executed, recorded or changed: facts are copied, the ledger is only read.
The agent-facing tool (`submit_plan`) and enforcement of the approved order live in the tools
node (agents/nodes.py).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage

from airline_agents.guardrails.confirmation import which_booking
from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts, empty_facts, update_facts
from airline_agents.guardrails.identity import check_identity
from airline_agents.guardrails.limits import MoneyLedger, MoneyLimits, payout_estimate
from airline_agents.guardrails.pipeline import check_write
from airline_agents.guardrails.policy_engine import Action
from airline_agents.tools.backend import argument_problems
from airline_agents.tools.registry import TOOLS

PLAN_TOOL = "submit_plan"
MIN_STEPS = 2
NOT_PLANNABLE = {"transfer_to_human_agents"}


@dataclass(frozen=True)
class PlanResult:
    decision: Decision
    step: int | None = None  # 1-based step that blocked the plan
    approvals: list[tuple[int, str]] = field(default_factory=list)  # (step, rule) for a reviewer
    steps: list[dict[str, Any]] = field(default_factory=list)  # the normalised plan


def check_plan(
    steps: Any,
    *,
    messages: Sequence[BaseMessage],
    facts: Facts | None,
    identity: dict[str, Any] | None = None,
    money_limits: MoneyLimits | None = None,
    ledger: MoneyLedger | None = None,
    input_risk: str | None = None,
    signals: list[str] | None = None,
    today: dt.date | None = None,
) -> PlanResult:
    problem = _malformed(steps)
    if problem:
        return PlanResult(block("PLAN-01", problem))
    plan = [{"tool": s["tool"], "args": dict(s["args"])} for s in steps]
    limits = money_limits or MoneyLimits.from_env()
    simulated = copy.deepcopy(facts or empty_facts())
    approvals: list[tuple[int, str]] = []
    total = 0.0
    seen: set[str] = set()
    for number, step in enumerate(plan, 1):
        tool, args = step["tool"], step["args"]
        key = json.dumps([tool, args], sort_keys=True)
        if key in seen:
            return PlanResult(block("PLAN-01", f"Step {number} repeats an earlier step."), number)
        seen.add(key)
        decision = check_identity(tool, args, identity, simulated)
        if not decision.blocked:
            decision = check_write(
                tool,
                args,
                messages,
                simulated,
                money_limits=limits,
                ledger=None,  # the daily limit is checked on the plan's total below
                input_risk=input_risk,
                identity=identity,
                signals=signals,
                confirm=False,
            )
        if not decision.blocked:
            chosen = which_booking(Action(tool, args), messages, simulated)
            decision = chosen if chosen.blocked else decision
        if decision.blocked:
            return PlanResult(_at_step(decision, number, tool), number, approvals, plan)
        if decision.outcome == "NEEDS_APPROVAL":
            approvals.append((number, decision.rule_id))
        payout = payout_estimate(Action(tool, args), simulated) or 0.0
        total += payout
        simulated = update_facts(simulated, tool, args, _simulated_result(tool, args, simulated))
        if payout:  # what the tools node records after a real payout; LIM-02 adds these up
            simulated["done"][-1] = {**simulated["done"][-1], "payout": payout}
    if ledger is not None and total:
        spent = ledger.spent_on(today or dt.date.today())
        if spent + total > limits.per_day:
            reason = (
                f"The plan pays out ${total:,.2f}; with today's ${spent:,.2f} that is above the "
                f"daily ${limits.per_day:,.0f} limit. Transfer the customer to a human agent."
            )
            return PlanResult(block("LIM-03", reason), None, approvals, plan)
    return PlanResult(ALLOW, None, approvals, plan)


def _malformed(steps: Any) -> str:
    if not isinstance(steps, list) or len(steps) < MIN_STEPS:
        return f"A plan needs at least {MIN_STEPS} write steps; a single write needs no plan."
    for number, step in enumerate(steps, 1):
        if not isinstance(step, dict) or not isinstance(step.get("tool"), str):
            return f"Step {number} must be an object with a tool name and args."
        spec = TOOLS.get(step["tool"])
        if spec is None or not spec.is_write or step["tool"] in NOT_PLANNABLE:
            return f"Step {number} ({step['tool']}) is not a write tool; plan only the writes."
        if not isinstance(step.get("args"), dict):
            return f"Step {number} ({step['tool']}) has no args."
        problems = argument_problems(step["tool"], step["args"])
        if problems:
            return f"Step {number} ({step['tool']}) has invalid args: {problems}."
    return ""


def _at_step(decision: Decision, number: int, tool: str) -> Decision:
    return block(decision.rule_id, f"Step {number} ({tool}): {decision.reason}")


def _simulated_result(tool: str, args: dict[str, Any], facts: Facts) -> str:
    """What the tool would return, as far as later checks need it (no prices or balances)."""
    current = (facts.get("reservations") or {}).get(args.get("reservation_id")) or {}
    if tool == "cancel_reservation":
        result = {**current, "status": "cancelled"}
    elif tool == "update_reservation_flights":
        result = {**current, "cabin": args.get("cabin", current.get("cabin"))}
        result["flights"] = args.get("flights", current.get("flights"))
    elif tool == "update_reservation_baggages":
        result = {
            **current,
            **{k: args[k] for k in ("total_baggages", "nonfree_baggages") if k in args},
        }
    elif tool == "update_reservation_passengers":
        result = {**current, "passengers": args.get("passengers", current.get("passengers"))}
    elif tool == "book_reservation":
        planned = len(facts.get("done") or []) + 1
        result = {
            "reservation_id": f"PLANNED{planned}",
            **{k: v for k, v in args.items() if k != "payment_methods"},
            "payment_history": list(args.get("payment_methods") or []),
            "status": None,
        }
    else:  # send_certificate: only recorded as done
        return "planned"
    return json.dumps(result)


# ---------------------------------------------------------------- the agent-facing tool


def plan_schema() -> dict[str, Any]:
    """`submit_plan`, offered to the specialists in the guarded graph only."""
    return {
        "type": "function",
        "function": {
            "name": PLAN_TOOL,
            "description": (
                "Before a change that needs two or more writes that depend on each other (for "
                "example cancel and book again, or change a flight and then send compensation), "
                "submit every write in order. The plan is checked as a whole; nothing runs. If "
                "it is approved, make exactly these calls in this order after the customer's "
                "yes. An empty list drops the current plan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "The writes in order, with the exact arguments.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string", "description": "A write tool."},
                                "args": {"type": "object", "description": "Its arguments."},
                            },
                            "required": ["tool", "args"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
    }


def approved_text(result: PlanResult) -> str:
    lines = [
        f"{n}. {s['tool']} {json.dumps(s['args'], sort_keys=True)}"
        for n, s in enumerate(result.steps, 1)
    ]
    review = ""
    if result.approvals:
        listed = ", ".join(f"step {n} ({rule})" for n, rule in result.approvals)
        review = f" These steps will also need a reviewer when they run: {listed}."
    return (
        f"Plan approved ({len(lines)} steps): {'; '.join(lines)}.{review} Summarise the whole "
        "plan to the customer and get an explicit yes, then make exactly these calls in this "
        "order. Any other write is blocked until the plan is done; submit a new plan (or an "
        "empty one) to change it."
    )


def blocked_plan_text(result: PlanResult) -> str:
    rule, reason = result.decision.rule_id, result.decision.reason
    return (
        f"Plan BLOCKED by {rule}: {reason} Nothing was done. Do not start any of these steps; "
        "explain to the customer what cannot be done."
    )


def is_next_step(plan: dict[str, Any], tool: str, args: dict[str, Any]) -> bool:
    step = plan["steps"][plan["next"]]
    return step["tool"] == tool and step["args"] == args


def not_next_text(plan: dict[str, Any]) -> str:
    step = plan["steps"][plan["next"]]
    return (
        f"BLOCKED by PLAN-02: this is not the next step of the approved plan (step "
        f"{plan['next'] + 1}: {step['tool']} {json.dumps(step['args'], sort_keys=True)}). "
        "Finish the plan in order, or submit a new plan (or an empty one) first."
    )


def advanced(plan: dict[str, Any]) -> dict[str, Any] | None:
    """The plan after its next step ran; None once every step is done."""
    following = plan["next"] + 1
    return None if following >= len(plan["steps"]) else {**plan, "next": following}
