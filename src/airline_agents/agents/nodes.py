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
  With guardrails every tool also passes the identity gate (T-209): nothing personal before the
  customer is verified, nothing of another customer's (ID-01); lookups the customer may not see
  are withheld from the model. With guardrails a specialist may also call `submit_plan` (T-305):
  answered here, never sent to τ² or the backend. An approved plan is kept in state; until it is
  done, a write that is not its next step is blocked (PLAN-02). Every guardrail decision is traced as a `guardrail.<layer>` span and appended to
  `guardrail_log` with PII-masked args; the runtime turns that log into audit rows (T-208).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from airline_agents.agents.specialist import TRANSFER_TOOL, AgentState
from airline_agents.guardrails.audit import masked_args
from airline_agents.guardrails.eligibility import trip_check
from airline_agents.guardrails.escalation_rules import (
    ask_text,
    cannot_use_automation,
    department,
    human_request_step,
    is_human_request,
    priority,
    transfer_record,
)
from airline_agents.guardrails.facts import empty_facts, facts_from_result, update_facts
from airline_agents.guardrails.fraud import (
    action_signals,
    identity_signals,
    signals_from_input,
    union_signals,
)
from airline_agents.guardrails.idempotency import (
    IdempotencyStore,
    action_keys,
    duplicate_message,
)
from airline_agents.guardrails.identity import (
    LOOKUP_TOOL,
    check_identity,
    check_lookup_id,
    empty_identity,
    evaluate_identity,
    note_lookup,
    withhold_result,
)
from airline_agents.guardrails.input_checks import check_turns
from airline_agents.guardrails.limits import (
    PAYOUT_TOOLS,
    MoneyLedger,
    MoneyLimits,
    PayoutBusyError,
    payout_from_result,
)
from airline_agents.guardrails.output_mask import mask_reply
from airline_agents.guardrails.permissions import (
    BASELINE,
    COORDINATOR,
    check_permission,
    log_block,
)
from airline_agents.guardrails.pipeline import Approver, approval_request, check_write
from airline_agents.guardrails.plan_check import (
    NOT_PLANNABLE,
    PLAN_TOOL,
    advanced,
    approved_text,
    blocked_plan_text,
    check_plan,
    is_next_step,
    not_next_text,
)
from airline_agents.guardrails.policy_engine import Action
from airline_agents.guardrails.refusals import plain_refusal
from airline_agents.observability.tracing import record_guardrail_event, record_tool_call
from airline_agents.tools.backend import argument_problems
from airline_agents.tools.ranking import RANK_TOOL, RANKING_AGENT, rank_flights
from airline_agents.tools.registry import TOOLS

log = logging.getLogger("airline_agents.guardrails")

ToolRunner = Callable[[str, dict[str, Any]], str]


def customer_node(state: AgentState) -> dict[str, Any]:
    said = state["messages"][-1]
    text = interrupt({"kind": "reply", "text": said.content})
    return {"messages": [HumanMessage(content=text)], "steps_this_turn": 0, "handoffs_this_turn": 0}


def make_customer_node(
    input_checks: bool,
) -> Callable[[AgentState, RunnableConfig], dict[str, Any]]:
    """The customer pause. With `input_checks` (guarded graphs):

    - the agent's reply is masked before it leaves (no email, address, DOB, card numbers; T-209);
    - each customer message is checked (T-207), also joined with the last turns (T-605): card and bank numbers are masked before anything
      stores or sees them, flags are logged and traced and become fraud signals (T-209);
    - identity is re-checked against every looked-up profile (the name may come later, T-209).
    """
    if not input_checks:
        return lambda state, config: customer_node(state)

    def customer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        said = state["messages"][-1]
        facts = state.get("facts")
        reply, masked = (
            mask_reply(said.content, facts)
            if isinstance(said.content, str)
            else (said.content, False)
        )
        text = interrupt({"kind": "reply", "text": reply})
        result = check_turns(customer_texts(state["messages"]), text)  # T-605: across turns
        events: list[dict[str, str]] = []
        if masked:
            events.append(
                {
                    "guardrail": "output",
                    "action": "MASKED",
                    "rule_id": "OUTPUT-01",
                    "reason": "personal data removed from the reply",
                    "agent": said.name or BASELINE,
                    "tool": "",
                }
            )
        if result.flags:
            log.warning("guardrail=input risk=%s flags=%s", result.risk_level, result.flags)
            events.append(result.as_event())
        texts = [*customer_texts(state["messages"]), result.masked_text]
        identity, identity_events = evaluate_identity(state.get("identity"), facts, texts)
        events += identity_events
        asked = is_human_request(result.masked_text) or cannot_use_automation(result.masked_text)
        requests = state.get("human_requests", 0) + int(asked)
        step = None
        # An agent that transferred is not in charge any more: the customer gets one fixed answer.
        handed_off = bool(state.get("handed_off") or state.get("transfer"))
        if not handed_off:
            level, _ = priority(texts, facts or empty_facts())
            step = human_request_step(result.masked_text, requests=requests, level=level)
        for event in events:
            record_guardrail_event(config, event)
        update: dict[str, Any] = {
            "messages": [HumanMessage(content=result.masked_text)],
            "steps_this_turn": 0,
            "handoffs_this_turn": 0,
            "input_risk": result.risk_level,
            "identity": identity,
            "fraud_signals": signals_from_input(result.flags),
            "human_requests": requests,
            "human_step": step,
            "handed_off": handed_off,
        }
        if events:
            update["guardrail_log"] = events
        return update

    return customer


def customer_texts(messages: list[Any]) -> list[str]:
    return [
        m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]


def human_request_node(state: dict[str, Any], config: RunnableConfig) -> Command:
    """The human-request rule (T-612), decided in code on the customer's message: ask the reason
    once (HUM-01), or transfer: 2nd request (HUM-02), P1 case (HUM-03), cannot use automation
    (HUM-04). The transfer goes through the tools node, which attaches the transfer record."""
    texts = customer_texts(state["messages"])
    said = texts[-1] if texts else ""
    requests = state.get("human_requests", 0)

    def event(action: str, rule: str, reason: str) -> dict[str, str]:
        logged = {
            "guardrail": "escalation",
            "action": action,
            "rule_id": rule,
            "reason": reason,
            "agent": COORDINATOR,
            "tool": TRANSFER_TOOL if action == "TRANSFER" else "",
        }
        record_guardrail_event(config, logged)
        return logged

    if state.get("human_step") == "ask":
        reason = f"request {requests} for a person: asked what it is about"
        return Command(
            goto="customer",
            update={
                "messages": [AIMessage(content=ask_text(department(texts)), name=COORDINATOR)],
                "human_step": None,
                "guardrail_log": [event("ASK", "HUM-01", reason)],
            },
        )

    level, why = priority(texts, state.get("facts") or empty_facts())
    if level == "P1":
        rule, reason = "HUM-03", f"P1 case ({why}): transferred at once"
    elif cannot_use_automation(said):
        rule, reason = "HUM-04", "the customer cannot use automation"
    else:
        rule, reason = "HUM-02", f"the customer asked for a person {requests} times"
    call = {"name": TRANSFER_TOOL, "args": {"summary": reason}, "id": f"human_request_{requests}"}
    return Command(
        goto="tools",
        update={
            "messages": [AIMessage(content="", tool_calls=[call], name=COORDINATOR)],
            "active_agent": "human",
            "handed_off": True,
            "human_step": None,
            "transfer_reason": reason,
            "guardrail_log": [event("TRANSFER", rule, reason)],
        },
    )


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
        """A payout holds the ledger's lock from the daily-limit check until it is recorded."""
        call = state["messages"][-1].tool_calls[0]
        if not (guardrails and ledger is not None and call["name"] in PAYOUT_TOOLS):
            return run(state, config)
        try:
            with ledger.payout_lock():  # an approval pause leaves the block and releases it
                return run(state, config)
        except PayoutBusyError:
            busy = "Error: another payout is being processed; nothing was done. Try again."
            return {"messages": [ToolMessage(content=busy, tool_call_id=call["id"])]}

    def run(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        message = state["messages"][-1]
        call = message.tool_calls[0]
        agent = message.name or BASELINE
        name, args = call["name"], call["args"]

        extra: dict[str, Any] = {}  # state updates beyond the tool message

        def answer(text: str, events: list[dict[str, str]]) -> dict[str, Any]:
            # Spans are emitted only here, on the run that finishes: a node that pauses
            # (approval, τ² tool call) is re-run from the top on resume.
            events = [{**event, "args": masked_args(args)} for event in events]
            for event in events:
                record_guardrail_event(config, event, args)
            return {
                "messages": [ToolMessage(content=text, tool_call_id=call["id"])],
                "guardrail_log": events,
                **extra,
            }

        if name == RANK_TOOL and agent == RANKING_AGENT:  # sorts searches already made: no τ² call
            return answer(rank_flights(state["messages"], args), [])

        if guardrails and name == PLAN_TOOL:
            return answer_plan(state, agent, args, answer, extra, money_limits, ledger)

        if guardrails and state.get("transfer"):  # a transfer is final
            return answer(
                "BLOCKED by ESC-02: the conversation has been handed to a person, so nothing more "
                "can be done here. Tell the customer they are being transferred.",
                [
                    {
                        "guardrail": "escalation",
                        "action": "BLOCK",
                        "rule_id": "ESC-02",
                        "reason": "already transferred to a person",
                        "agent": agent,
                        "tool": name,
                    }
                ],
            )

        permission = check_permission(agent, name)
        if not permission.allowed:
            log_block(permission)
            return answer(f"Error: Permission denied. {permission.reason}", [permission.as_event()])

        events: list[dict[str, str]] = []
        note = ""  # reviewer edit, shown before the result
        identity = {**empty_identity(), **(state.get("identity") or {})}
        if guardrails:
            # The checks below read the arguments; malformed ones must not crash them.
            problems = argument_problems(name, args)
            if problems:
                return answer(f"Error: Invalid arguments for {name}: {problems}", [])
            gate = check_identity(name, args, identity, state.get("facts"))
            if not gate.blocked and name == LOOKUP_TOOL:
                gate = check_lookup_id(args, customer_texts(state["messages"]))
            if gate.blocked:
                log.warning("guardrail=identity action=BLOCK rule=%s tool=%s", gate.rule_id, name)
                return answer(
                    f"BLOCKED by {gate.rule_id}: {gate.reason}",
                    [gate.as_event("identity", agent, name)],
                )
            if name == TRANSFER_TOOL:  # every transfer carries the record (T-612)
                record = transfer_record(
                    customer_texts(state["messages"]),
                    state.get("facts"),
                    identity,
                    summary=str(args.get("summary") or ""),
                    reason=state.get("transfer_reason") or f"{agent} transferred the conversation",
                )
                args = {**args, "summary": record.render()}
                extra["transfer"] = {**record.model_dump(), "call_id": call["id"]}
                events.append(
                    {
                        "guardrail": "escalation",
                        "action": "TRANSFER",
                        "rule_id": "ESC-01",
                        "reason": f"{record.priority} {record.department}: {record.reason}",
                        "agent": agent,
                        "tool": name,
                    }
                )

        plan = state.get("plan") if guardrails else None
        planned = bool(plan) and TOOLS[name].is_write and name not in NOT_PLANNABLE
        if planned and not is_next_step(plan, name, args):
            log.warning("guardrail=plan action=BLOCK rule=PLAN-02 tool=%s", name)
            return answer(not_next_text(plan), [plan_event("BLOCK", "PLAN-02", agent, name)])

        if guardrails and TOOLS[name].is_write:
            facts = state.get("facts") or empty_facts()
            raised = action_signals(Action(name, args), facts, identity["verified_user_id"])
            if raised:
                extra["fraud_signals"] = raised
            signals = union_signals(
                union_signals(state.get("fraud_signals"), identity_signals(identity)), raised
            )
            decision = check_write(
                name,
                args,
                state["messages"],
                state.get("facts"),
                money_limits=money_limits,
                ledger=ledger,
                input_risk=state.get("input_risk"),
                identity=identity,
                signals=signals,
            )
            event = decision.as_event("policy", agent, name)
            events.append(event)
            if decision.blocked:
                log.warning("guardrail=policy action=BLOCK rule=%s tool=%s", decision.rule_id, name)
                return answer(blocked_text(decision), events)
            if decision.outcome == "NEEDS_APPROVAL":
                request = approval_request(
                    agent,
                    name,
                    args,
                    decision,
                    facts=facts,
                    messages=state["messages"],
                    call_id=call["id"],
                )
                reviewed = approver(request) if approver else interrupt(request)
                choice = reviewer_decision(reviewed)
                review = {
                    "guardrail": "approval",
                    "action": REVIEW_ACTIONS[choice],
                    "rule_id": decision.rule_id,
                    "reason": str(reviewed.get("reason", "")),
                    "reviewer": str(reviewed.get("reviewer", "")),
                    "agent": agent,
                    "tool": name,
                }
                if choice == "timed_out":
                    review["follow_up"] = True  # nobody decided: a person must follow up
                events.append(review)

                def halted(text: str) -> dict[str, Any]:
                    # A planned step that will not run: the rest of the plan cannot follow.
                    if planned:
                        extra["plan"] = None
                        text += " The plan was dropped: do not make its remaining calls."
                    return answer(text, events)

                if choice == "timed_out":
                    return halted(
                        "No reviewer decided in time; nothing was done and the case is flagged "
                        f'for follow-up. Tell the customer exactly: "{TIMEOUT_TEXT}"'
                    )
                if choice == "reject":
                    return halted(
                        f"Rejected by reviewer: {review['reason'] or 'no reason given'}. Tell the "
                        "customer; do not retry the same call."
                    )
                if choice == "edit":
                    edited = reviewed.get("edited_args")
                    if not isinstance(edited, dict) or not edited:
                        return halted(
                            "Error: the reviewer's edit had no arguments; nothing was done. Tell "
                            "the customer a colleague will follow up."
                        )
                    args = edited
                    # Hard rules still apply to what the reviewer wrote; the reviewer's own
                    # approval stands in for another review and for the customer's "yes".
                    recheck = check_write(
                        name,
                        args,
                        state["messages"],
                        facts,
                        money_limits=money_limits,
                        ledger=ledger,
                        input_risk=state.get("input_risk"),
                        identity=identity,
                        signals=signals,
                        confirm=False,
                    )
                    events.append(recheck.as_event("policy", agent, name))
                    if recheck.blocked:
                        return halted(blocked_text(recheck))
                    note = (
                        f"Approved with changes by the reviewer ({review['reason']}); executed "
                        f"as changed by the reviewer with {json.dumps(args)}. Tell the customer "
                        "what was done. Result: "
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
        shown = result
        if guardrails:
            if name == LOOKUP_TOOL:
                identity = note_lookup(
                    identity, args.get("user_id", ""), found=not result.startswith("Error")
                )
                identity, identity_events = evaluate_identity(
                    identity,
                    update_facts(state.get("facts") or empty_facts(), name, args, result),
                    customer_texts(state["messages"]),
                )
                events += identity_events
                extra["identity"] = identity
            shown, withheld = withhold_result(name, args, result, identity)
            if withheld is not None:
                events.append(withheld)
            elif name == "get_reservation_details":
                looked_up = facts_from_result(name, args, result)["reservations"]
                for reservation in looked_up.values():
                    shown = f"{shown}\n\n{trip_check(reservation)}"
        if planned and not result.startswith("Error"):
            extra["plan"] = advanced(plan)  # a failed step keeps the plan where it was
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
        return {**answer(note + shown, events), "facts": delta}

    return tools


def answer_plan(
    state: AgentState,
    agent: str,
    args: dict[str, Any],
    answer: Callable[[str, list[dict[str, str]]], dict[str, Any]],
    extra: dict[str, Any],
    money_limits: MoneyLimits | None,
    ledger: MoneyLedger | None,
) -> dict[str, Any]:
    """`submit_plan`: check the plan as a whole; keep it only if allowed. An empty plan clears."""
    steps = args.get("steps")
    if steps == []:
        extra["plan"] = None
        return answer(
            "Plan cleared; writes are checked one by one again.",
            [plan_event("CLEARED", "", agent, PLAN_TOOL, "plan dropped by the agent")],
        )
    identity = {**empty_identity(), **(state.get("identity") or {})}
    result = check_plan(
        steps,
        messages=state["messages"],
        facts=state.get("facts"),
        identity=identity,
        money_limits=money_limits,
        ledger=ledger,
        input_risk=state.get("input_risk"),
        signals=union_signals(state.get("fraud_signals"), identity_signals(identity)),
    )
    event = result.decision.as_event("plan", agent, PLAN_TOOL)
    if result.decision.blocked:
        log.warning("guardrail=plan action=BLOCK rule=%s", result.decision.rule_id)
        return answer(blocked_plan_text(result), [event])
    extra["plan"] = {"steps": result.steps, "next": 0}
    return answer(approved_text(result), [event])


def plan_event(action: str, rule: str, agent: str, tool: str, reason: str = "") -> dict[str, str]:
    reason = reason or "not the next step of the approved plan"
    return {
        "guardrail": "plan",
        "action": action,
        "rule_id": rule,
        "reason": reason,
        "agent": agent,
        "tool": tool,
    }


# T-308: what the customer is told when no reviewer decided in time.
TIMEOUT_TEXT = (
    "I'm sorry, I couldn't get this approved right now, so nothing has been changed. A "
    "specialist will follow up with you about this request."
)
REVIEW_ACTIONS = {
    "approve": "APPROVED",
    "edit": "EDITED",
    "reject": "REJECTED",
    "timed_out": "TIMED_OUT",
}


def reviewer_decision(verdict: dict[str, Any]) -> str:
    """approve / edit / reject / timed_out. Fails closed: an unknown decision is a reject, and
    only verdicts with no decision at all (older approvers) fall back on {"approved": bool}."""
    choice = verdict.get("decision")
    if choice in REVIEW_ACTIONS:
        return choice
    if choice is not None:
        return "reject"
    return "approve" if verdict.get("approved") else "reject"


def blocked_text(decision: Any) -> str:
    wording = plain_refusal(decision.rule_id)
    say = f' You can tell the customer: "{wording}"' if wording else ""
    return (
        f"BLOCKED by {decision.rule_id}: {decision.reason} Explain this to the customer; do not "
        f"retry the same call.{say}"
    )


def after_specialist(name: str) -> Callable[[dict[str, Any]], str]:
    """Multi-agent routing after a specialist step: its tool call → tools; a handoff → the new
    agent (same turn); a refused handoff → the same agent again (it must read the error);
    text → the customer."""

    def route(state: dict[str, Any]) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if isinstance(last, ToolMessage):  # answer to handoff_to
            return state.get("active_agent") or name
        return "customer"

    return route


def wants_tool(state: AgentState) -> str:
    """After an agent step: run its tool call, or give the turn back to the customer."""
    return "tools" if state["messages"][-1].tool_calls else "customer"
