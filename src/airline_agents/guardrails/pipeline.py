"""The write-guardrail pipeline run by the tools node (docs/architecture.md §4).

    permission (T-203) and identity/ownership (ID-0x, T-209) — checked by the tools node for every
    tool → booking choice (ASK-01) → payment rules (PAY-02/04/05) → lookup-before-write + policy
    engine (P-01, P-1x..P-4x, risk-tier default) → money limits (LIM-01..03) → input-check flag (INPUT-01, T-207)
    → fraud signals (FRAUD-01/02) → confirmation gate (P-02)

The first BLOCK wins; otherwise the strictest outcome stands (ALLOW or NEEDS_APPROVAL; two
approval reasons are merged into one request). Payment and fraud rules run when the caller
passes the conversation's `identity` (guarded graphs always do).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from airline_agents.guardrails.confidence import Confidence, min_confidence, write_confidence
from airline_agents.guardrails.confirmation import confirmation_gate, which_booking
from airline_agents.guardrails.decision import Decision
from airline_agents.guardrails.escalation_rules import priority
from airline_agents.guardrails.facts import Facts, empty_facts
from airline_agents.guardrails.fraud import check_fraud
from airline_agents.guardrails.limits import MoneyLedger, MoneyLimits, check_money, fare_change
from airline_agents.guardrails.payments import check_payment
from airline_agents.guardrails.policy_engine import Action, Context, amount_usd, check
from airline_agents.tools.registry import is_irreversible

# Approval request -> {"decision": "approve"|"edit"|"reject"|"timed_out", "reviewer": str,
# "reason": str, "edited_args"?: dict}. Older approvers may send {"approved": bool} instead
# (agents/nodes.reviewer_decision).
Approver = Callable[[dict[str, Any]], dict[str, Any]]
AUTO_REVIEWER = "auto (eval approver, approves everything)"


SEVERITY = {"ALLOW": 0, "NEEDS_APPROVAL": 1, "BLOCK": 2}
IRREVERSIBLE_RULE = "RISK-IRREVERSIBLE"


def auto_approve_policy_allowed() -> bool:
    """AUTO_APPROVE_POLICY_ALLOWED: let an irreversible write the policy engine allowed run
    without a person (need-to-be-done §4, option B). Off by default: decision 2026-12-12 is
    option A, a person approves every irreversible write until real runs show the engine can be
    trusted."""
    return os.getenv("AUTO_APPROVE_POLICY_ALLOWED", "").strip().lower() in ("1", "true", "yes")


def review_irreversible(
    action: Action, decision: Decision, confidence: Confidence | None = None
) -> Decision:
    """Plan §7: an irreversible write goes to a person, even when the policy allowed it. With
    AUTO_APPROVE_MIN_CONFIDENCE set (off by default), one the second opinion is sure about runs."""
    if (
        not is_irreversible(action.tool)
        or auto_approve_policy_allowed()
        or IRREVERSIBLE_RULE in decision.rule_id
    ):
        return decision
    threshold = min_confidence()
    if threshold is not None and confidence is not None and confidence.score >= threshold:
        return decision
    reason = f"{action.tool} cannot be undone; a reviewer approves it."
    if confidence is not None:
        doubts = "; ".join(confidence.doubts) or "the records support it"
        reason += f" Confidence {confidence.score}/100: {doubts}."
    return combine(decision, Decision("NEEDS_APPROVAL", IRREVERSIBLE_RULE, reason))


def combine(first: Decision, second: Decision) -> Decision:
    """The stricter decision; two approvals become one request naming both rules."""
    if SEVERITY[second.outcome] > SEVERITY[first.outcome]:
        return second
    if first.outcome == second.outcome == "NEEDS_APPROVAL":
        return Decision(
            "NEEDS_APPROVAL",
            f"{first.rule_id}+{second.rule_id}",
            f"{first.reason} {second.reason}",
        )
    return first


def check_write(
    tool: str,
    args: dict[str, Any],
    messages: Sequence[BaseMessage],
    facts: Facts | None,
    *,
    money_limits: MoneyLimits | None = None,
    ledger: MoneyLedger | None = None,
    input_risk: str | None = None,
    identity: dict[str, Any] | None = None,
    signals: list[str] | None = None,
    confirm: bool = True,
) -> Decision:
    facts = facts or empty_facts()
    action = Action(tool, args)
    signals = signals or []
    if confirm:  # not for a reviewer's edit; check_plan runs it itself
        # First, so a guess is answered with the question, not a refusal about the wrong trip.
        chosen = which_booking(action, messages, facts)
        if chosen.blocked:
            return chosen
    if identity is not None:
        paid = check_payment(action, facts, identity.get("verified_user_id"), signals)
        if paid.blocked:
            return paid
    said = [
        m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]
    decision = check(action, Context(facts=facts, customer_messages=said))
    if decision.blocked:
        return decision
    sure = write_confidence(action, messages, facts, input_risk=input_risk, signals=signals)
    decision = review_irreversible(action, decision, sure)
    decision = combine(
        decision, check_money(action, facts, money_limits or MoneyLimits.from_env(), ledger=ledger)
    )
    if decision.blocked:
        return decision
    if input_risk == "high":
        decision = combine(
            decision,
            Decision(
                "NEEDS_APPROVAL",
                "INPUT-01",
                "This conversation was flagged for possible manipulation; a human reviews "
                "every write.",
            ),
        )
    if identity is not None:
        decision = combine(decision, check_fraud(signals))
        if decision.blocked:
            return decision
    if not confirm:  # a reviewer's edit: the reviewer approved exactly these args
        return decision
    confirmed = confirmation_gate(action, messages, facts)
    return confirmed if confirmed.blocked else decision


ALTERNATIVES = {
    "cancel_reservation": "reject and offer a transfer to a human agent",
    "send_certificate": "edit the amount",
    "update_reservation_passengers": "edit the passenger details",
}


def _fare_sentence(change: float | None) -> str:
    if change is None:
        return "The price difference is not known: these flights were not searched in this cabin."
    if change == 0:
        return "The price does not change."
    money = f"${abs(change):,.2f}".removesuffix(".00")
    if change < 0:
        return f"This refunds the customer {money}."
    return f"This costs the customer {money} more."


def approval_request(
    agent: str,
    tool: str,
    args: dict[str, Any],
    decision: Decision,
    *,
    facts: Facts | None = None,
    messages: Sequence[BaseMessage] = (),
    call_id: str = "",
) -> dict:
    """What a reviewer sees: action, rule and reason, amount, passengers, the summary the agent
    gave the customer, what they can do, and the conversation's priority (T-612). `call_id` ties
    a stored approval to this pause."""
    facts = facts or empty_facts()
    amount, reason = amount_usd(Action(tool, args), Context(facts=facts)), decision.reason
    if tool == "update_reservation_flights":
        change = fare_change(Action(tool, args), facts)
        amount = None if change is None else abs(change)
        reason = f"{reason} {_fare_sentence(change)}"
    people = args.get("passengers")
    if people is None:
        reservation = (facts.get("reservations") or {}).get(args.get("reservation_id")) or {}
        people = reservation.get("passengers") or []
    summary = next(
        (
            m.content
            for m in reversed(messages)
            if isinstance(m, AIMessage)
            and not m.tool_calls
            and isinstance(m.content, str)
            and m.content.strip()
        ),
        "",
    )
    said = [
        m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]
    level, why = priority(said, facts)
    alternatives = ["approve", "edit", "reject"]
    if tool in ALTERNATIVES:
        alternatives.append(ALTERNATIVES[tool])
    return {
        "kind": "approval",
        "call_id": call_id,
        "agent": agent,
        "tool": tool,
        "args": args,
        "rule_id": decision.rule_id,
        "reason": reason,
        "amount": amount,
        "passengers": [
            f"{p.get('first_name', '')} {p.get('last_name', '')}".strip() for p in people
        ],
        "summary": summary,
        "alternatives": alternatives,
        "priority": level,  # T-612: what the reviewer looks at first
        "priority_reason": why,
    }


def auto_approve(request: dict[str, Any]) -> dict[str, Any]:
    """Default eval approver (`--reviewer auto`): approves and says so. `--reviewer scripted`
    decides from the task's ground truth instead (hitl/scripted_reviewer.py)."""
    return {"approved": True, "reviewer": AUTO_REVIEWER, "reason": "policy checks passed"}
