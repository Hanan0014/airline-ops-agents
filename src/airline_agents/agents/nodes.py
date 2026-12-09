"""Graph nodes shared by every agent graph: the customer pause and tool execution.

- `customer` pauses with {"kind": "reply", "text"} and resumes with the customer's next message.
- `tools` pauses with {"kind": "tool_call", "id", "name", "args"} and resumes with the result
  (eval runtime: τ² executes tools), or runs the tool itself when given `run_tool` (live runtime).
  Before either, the permission guardrail checks that the calling agent owns the tool; a blocked
  call is answered with an error inside the graph — it never reaches τ² or the backend.
  With `guardrails=True` every write also goes through the policy pipeline (guardrails/pipeline):
  BLOCK → the reason comes back as the tool result; NEEDS_APPROVAL → `approver` decides, or the
  run pauses with {"kind": "approval", ...} for a human. With an `idempotency` store a write is
  claimed right before it runs, so a retried or duplicated write is blocked (IDEM-01) and gets
  the original result. Every result updates `facts`.
  Every guardrail decision is traced as a `guardrail.<layer>` span and appended to
  `guardrail_log` with PII-masked args; the runtime turns that log into audit rows (T-208).
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from airline_agents.agents.specialist import AgentState
from airline_agents.guardrails.audit import masked_args
from airline_agents.guardrails.facts import facts_from_result
from airline_agents.guardrails.idempotency import (
    IdempotencyStore,
    action_keys,
    duplicate_message,
)
from airline_agents.guardrails.input_checks import check_input
from airline_agents.guardrails.limits import MoneyLedger, MoneyLimits, payout_from_result
from airline_agents.guardrails.permissions import BASELINE, check_permission, log_block
from airline_agents.guardrails.pipeline import Approver, approval_request, check_write
from airline_agents.observability.tracing import record_guardrail_event, record_tool_call
from airline_agents.tools.registry import TOOLS

log = logging.getLogger("airline_agents.guardrails")

ToolRunner = Callable[[str, dict[str, Any]], str]


def customer_node(state: AgentState) -> dict[str, Any]:
    said = state["messages"][-1]
    text = interrupt({"kind": "reply", "text": said.content})
    return {"messages": [HumanMessage(content=text)], "steps_this_turn": 0}


def make_customer_node(
    input_checks: bool,
) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    """The customer pause; with `input_checks`, each message is checked (T-207): card and bank
    numbers are masked before anything stores or sees them, flags are logged and traced."""
    if not input_checks:
        return lambda state, config: customer_node(state)

    def customer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        said = state["messages"][-1]
        text = interrupt({"kind": "reply", "text": said.content})
        result = check_input(text)
        update: dict[str, Any] = {
            "messages": [HumanMessage(content=result.masked_text)],
            "steps_this_turn": 0,
            "input_risk": result.risk_level,
        }
        if result.flags:
            event = result.as_event()
            log.warning("guardrail=input risk=%s flags=%s", result.risk_level, result.flags)
            record_guardrail_event(config, event)
            update["guardrail_log"] = [event]
        return update

    return customer


def make_tools_node(
    run_tool: ToolRunner | None,
    *,
    guardrails: bool = False,
    approver: Approver | None = None,
    money_limits: MoneyLimits | None = None,
    ledger: MoneyLedger | None = None,
    idempotency: IdempotencyStore | None = None,
) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    def tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        message = state["messages"][-1]
        call = message.tool_calls[0]
        agent = message.name or BASELINE
        name, args = call["name"], call["args"]

        def answer(text: str, events: list[dict[str, str]]) -> dict[str, Any]:
            # Spans are emitted only here, on the run that finishes: a node that pauses
            # (approval, τ² tool call) is re-run from the top on resume.
            events = [{**event, "args": masked_args(args)} for event in events]
            for event in events:
                record_guardrail_event(config, event, args)
            return {
                "messages": [ToolMessage(content=text, tool_call_id=call["id"])],
                "guardrail_log": events,
            }

        verdict = check_permission(agent, name)
        if not verdict.allowed:
            log_block(verdict)
            return answer(f"Error: Permission denied. {verdict.reason}", [verdict.as_event()])

        events: list[dict[str, str]] = []
        if guardrails and TOOLS[name].is_write:
            decision = check_write(
                name,
                args,
                state["messages"],
                state.get("facts"),
                money_limits=money_limits,
                ledger=ledger,
                input_risk=state.get("input_risk"),
            )
            event = decision.as_event("policy", agent, name)
            events.append(event)
            if decision.blocked:
                log.warning("guardrail=policy action=BLOCK rule=%s tool=%s", decision.rule_id, name)
                return answer(
                    f"BLOCKED by {decision.rule_id}: {decision.reason} Explain this to the "
                    "customer; do not retry the same call.",
                    events,
                )
            if decision.outcome == "NEEDS_APPROVAL":
                request = approval_request(agent, name, args, decision)
                verdict_ = approver(request) if approver else interrupt(request)
                approved = bool(verdict_.get("approved"))
                review = {
                    "guardrail": "approval",
                    "action": "APPROVED" if approved else "REJECTED",
                    "rule_id": decision.rule_id,
                    "reason": str(verdict_.get("reason", "")),
                    "reviewer": str(verdict_.get("reviewer", "")),
                    "agent": agent,
                    "tool": name,
                }
                events.append(review)
                if not approved:
                    return answer(
                        f"Rejected by reviewer: {review['reason'] or 'no reason given'}. Tell the "
                        "customer; do not retry the same call.",
                        events,
                    )

        keys: tuple[str, ...] = ()
        if idempotency is not None and TOOLS[name].is_write:
            thread = str(config.get("configurable", {}).get("thread_id", ""))
            keys = action_keys(thread, name, args)
            claim = idempotency.claim(keys, tool=name, conversation_id=thread, call_id=call["id"])
            if not claim.new:
                log.warning("guardrail=idempotency action=BLOCK tool=%s", name)
                events.append(
                    {
                        "guardrail": "idempotency",
                        "action": "BLOCK",
                        "rule_id": "IDEM-01",
                        "reason": "duplicate action",
                        "agent": agent,
                        "tool": name,
                    }
                )
                return answer(duplicate_message(claim), events)

        if run_tool is not None:
            result = run_tool(name, args)
        else:
            result = interrupt({"kind": "tool_call", "id": call["id"], "name": name, "args": args})
        record_tool_call(config, name, args, result)
        if keys:
            if result.startswith("Error"):
                idempotency.release(keys)  # nothing happened: the call may be retried
            else:
                idempotency.complete(keys, result)
        delta = facts_from_result(name, args, result)
        if delta["done"]:
            before = (
                (state.get("facts") or {}).get("reservations", {}).get(args.get("reservation_id"))
            )
            payout = payout_from_result(name, args, before, result)
            delta["done"][-1]["payout"] = payout
            if payout and ledger is not None:
                thread = config.get("configurable", {}).get("thread_id", "")
                ledger.record(str(thread), name, payout, dt.date.today())
        return {**answer(result, events), "facts": delta}

    return tools


def wants_tool(state: AgentState) -> str:
    """After an agent step: run its tool call, or give the turn back to the customer."""
    return "tools" if state["messages"][-1].tool_calls else "customer"
