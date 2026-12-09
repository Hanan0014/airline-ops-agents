"""The write-guardrail pipeline run by the tools node (docs/architecture.md §4).

    permission (T-203, already checked) → lookup-before-write + policy engine (P-01, P-1x..P-4x)
    → confirmation gate (P-02) → risk-tier default (NEEDS_APPROVAL)

The first BLOCK wins; otherwise the engine's outcome stands (ALLOW or NEEDS_APPROVAL). Identity,
payment, limits and fraud checks join here in T-205 / T-209.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from airline_agents.guardrails.confirmation import confirmation_gate
from airline_agents.guardrails.decision import Decision
from airline_agents.guardrails.facts import Facts, empty_facts
from airline_agents.guardrails.policy_engine import Action, Context, check

# Approval request -> {"approved": bool, "reviewer": str, "reason": str}
Approver = Callable[[dict[str, Any]], dict[str, Any]]
AUTO_REVIEWER = "auto (no reviewer until T-306)"


def check_write(
    tool: str, args: dict[str, Any], messages: Sequence[BaseMessage], facts: Facts | None
) -> Decision:
    facts = facts or empty_facts()
    action = Action(tool, args)
    said = [
        m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]
    decision = check(action, Context(facts=facts, customer_messages=said))
    if decision.blocked:
        return decision
    confirmed = confirmation_gate(action, messages, facts)
    return confirmed if confirmed.blocked else decision


def approval_request(agent: str, tool: str, args: dict[str, Any], decision: Decision) -> dict:
    return {
        "kind": "approval",
        "agent": agent,
        "tool": tool,
        "args": args,
        "rule_id": decision.rule_id,
        "reason": decision.reason,
    }


def auto_approve(request: dict[str, Any]) -> dict[str, Any]:
    """Eval runtime stand-in until the scripted reviewer (T-306): approves and says so."""
    return {"approved": True, "reviewer": AUTO_REVIEWER, "reason": "policy checks passed"}
