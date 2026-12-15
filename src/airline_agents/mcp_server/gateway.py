"""The airline tools as an outside program may use them: one customer, all checks (T-501).

The program on the other side runs its own model, which we do not trust. So:

- **Who the customer is** comes from whoever starts the server (the customer is already logged in
  there), never from a tool call. Without a customer only public tools work.
- **The customer's yes** is not taken from the model. `question` writes what will happen, in code,
  the server shows it to the person, and only their answer to that question counts, for exactly
  that call. A change that policy forbids is refused before anyone is asked.
- **Every call** runs through the same tools node as our own agents: permission, identity, policy,
  money limits, confirmation, approval, duplicates, audit.
- **Approvals** go to our reviewers. The call is kept, and `check_approval` runs it, with every
  check again, once a reviewer has said yes. Without a reviewer channel the answer is no.
- `send_certificate` is left out: compensation is only for customers who ask for it (P-40), and
  here we cannot see whether they did.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from airline_agents.agents.nodes import ToolRunner, blocked_text, make_tools_node
from airline_agents.guardrails.audit import AuditLog, audit_rows
from airline_agents.guardrails.decision import Decision, block
from airline_agents.guardrails.facts import empty_facts, flight_key, merge_facts, update_facts
from airline_agents.guardrails.fraud import action_signals, union_signals
from airline_agents.guardrails.idempotency import IdempotencyStore, InMemoryIdempotencyStore
from airline_agents.guardrails.identity import LOOKUP_TOOL, check_identity, empty_identity
from airline_agents.guardrails.limits import MoneyLedger
from airline_agents.guardrails.permissions import AGENT_TOOLS, MCP, check_permission
from airline_agents.guardrails.pipeline import check_write
from airline_agents.guardrails.policy_engine import Action, Context, amount_usd
from airline_agents.hitl.approvals import AlreadyDecidedError, ApprovalStore, Clock
from airline_agents.hitl.runtime import GRAPH_DECISION, STORED_DECISION, TIMEOUT_REVIEWER
from airline_agents.tools.backend import argument_problems
from airline_agents.tools.registry import TOOLS, ToolSpec

TRANSFER = "transfer_to_human_agents"
DEFAULT_TIMEOUT_S = 15 * 60.0
Reason = Literal["change of plan", "airline cancelled the flight", "health", "weather", "other"]
log = logging.getLogger(__name__)


class UnknownCustomerError(ValueError):
    pass


@dataclass(frozen=True)
class Question:
    """What the person is asked before a change."""

    text: str
    name: str
    args: dict[str, Any]
    asks_reason: bool = False


@dataclass(frozen=True)
class Answer:
    confirm: bool
    reason: Reason | None = None

    def words(self) -> str:
        if not self.confirm:
            return "No."
        return f"Yes, I confirm. My reason: {self.reason}." if self.reason else "Yes, I confirm."


@dataclass(frozen=True)
class Reply:
    text: str
    error: bool = False


class _NeedsReviewerError(Exception):
    def __init__(self, request: dict[str, Any]) -> None:
        self.request = request


def _failed(text: str) -> bool:
    return text.startswith(("Error", "BLOCKED", "Rejected", "No reviewer"))


class Gateway:
    """One customer's session. One call at a time."""

    def __init__(
        self,
        run_tool: ToolRunner,
        user_id: str | None,
        *,
        approvals: ApprovalStore | None = None,
        ledger: MoneyLedger | None = None,
        idempotency: IdempotencyStore | None = None,
        audit: AuditLog | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        clock: Clock = time.time,
    ) -> None:
        self.thread_id = f"{MCP}:{uuid.uuid4()}"
        self.approvals, self.audit = approvals, audit
        self.timeout_s, self.clock = timeout_s, clock
        self._run_tool, self._ledger = run_tool, ledger
        self._idempotency = idempotency or InMemoryIdempotencyStore()
        self._lock = threading.RLock()
        self._facts = empty_facts()
        self._identity = empty_identity()
        self._messages: list[BaseMessage] = []
        self._waiting: dict[int, tuple[str, dict[str, Any], list[BaseMessage]]] = {}
        self._signals: list[str] = []  # fraud signals, kept for the whole session
        self._transferred = False
        if user_id is not None:
            self._log_in(user_id)

    def _log_in(self, user_id: str) -> None:
        profile = self._run_tool(LOOKUP_TOOL, {"user_id": user_id})
        if _failed(profile):
            raise UnknownCustomerError(f"no customer {user_id!r}")
        self._facts = update_facts(self._facts, LOOKUP_TOOL, {"user_id": user_id}, profile)
        self._identity.update(verified_user_id=user_id, verified_by="host", users_tried=[user_id])
        self._messages.append(HumanMessage(content=f"My user id is {user_id}."))

    def tools(self) -> list[ToolSpec]:
        return [spec for name, spec in TOOLS.items() if name in AGENT_TOOLS[MCP]]

    # ---------------------------------------------------------------- before a change

    def question(self, name: str, args: dict[str, Any]) -> Question | Reply:
        """What to ask the person before this change, or why it cannot be made at all."""
        with self._lock:
            if not check_permission(MCP, name).allowed or argument_problems(name, args):
                return self._run(name, args)  # the tools node words and logs the refusal
            if self._transferred:
                return Reply("Error: a person has taken over; nothing can be changed here.", True)
            gate = check_identity(name, args, self._identity, self._facts)
            if gate.blocked:
                return self._refuse(gate, name, args, "identity")
            # Would it be allowed if the customer says yes, with the best reason there is?
            best = [*self._messages, HumanMessage(content=Answer(True, "health").words())]
            decision = check_write(
                name,
                args,
                best,
                self._facts,
                ledger=self._ledger,
                identity=self._identity,
                signals=self._signals,
                confirm=False,
            )
            if decision.blocked:
                return self._refuse(decision, name, args)
            text = describe(name, args, self._facts)
            if text is None:
                return Reply(
                    "Error: the price is not known yet. Search these flights first "
                    "(search_direct_flight or search_onestop_flight), then call this again.",
                    True,
                )
            return Question(text, name, args, asks_reason=name == "cancel_reservation")

    # ---------------------------------------------------------------- calls

    def run(
        self,
        name: str,
        args: dict[str, Any],
        question: Question | None = None,
        answer: Answer | None = None,
    ) -> Reply:
        """Run a tool. A change needs the question that was asked for it, and the answer."""
        with self._lock:
            spec = TOOLS.get(name)
            if spec is None or not spec.is_write or not check_permission(MCP, name).allowed:
                return self._run(name, args)
            if self._transferred:
                return Reply("Error: a person has taken over; nothing can be changed here.", True)
            asked = question is not None and (question.name, question.args) == (name, args)
            if not asked or answer is None or not answer.confirm:
                reason = "The customer has not confirmed this change, so nothing was done."
                return self._refuse(block("P-02", reason), name, args)
            self._messages += [
                AIMessage(content=question.text),
                HumanMessage(content=answer.words()),
            ]
            return self._run(name, args)

    def check_approval(self, approval_id: int) -> Reply:
        """Has a reviewer decided? If they said yes, the change is made now."""
        with self._lock:
            if self.approvals is None or approval_id not in self._waiting:
                return Reply(f"Error: no request {approval_id} is waiting in this session.", True)
            record = self.approvals.get(approval_id)
            if record.status == "pending" and self.clock() - record.created_at >= self.timeout_s:
                try:
                    record = self.approvals.decide(
                        approval_id, "timeout", reviewer=TIMEOUT_REVIEWER, reason="no decision"
                    )
                except AlreadyDecidedError:  # a reviewer was just faster
                    record = self.approvals.get(approval_id)
            if record.status == "pending":
                return Reply(f"Still waiting for a reviewer (request {approval_id}).")
            name, args, messages = self._waiting.pop(approval_id)
            verdict = {
                "decision": GRAPH_DECISION[STORED_DECISION[record.status]],
                "reviewer": record.reviewer,
                "reason": record.reason,
                "edited_args": record.edited_args,
            }
            return self._run(name, args, messages=messages, verdict=verdict)

    # ---------------------------------------------------------------- internals

    def _run(
        self,
        name: str,
        args: dict[str, Any],
        *,
        messages: list[BaseMessage] | None = None,
        verdict: dict[str, Any] | None = None,
    ) -> Reply:
        """The tools node of our own agents, with this session as its conversation."""

        def reviewer(request: dict[str, Any]) -> dict[str, Any]:
            if verdict is None:
                raise _NeedsReviewerError(request)
            return verdict

        if TOOLS.get(name) is not None and not argument_problems(name, args):
            raised = action_signals(
                Action(name, args), self._facts, self._identity["verified_user_id"]
            )
            self._signals = union_signals(self._signals, raised)
        messages = list(self._messages if messages is None else messages)
        call = {"name": name, "args": args, "id": uuid.uuid4().hex}
        state = {
            "messages": [*messages, AIMessage(content="", tool_calls=[call], name=MCP)],
            "facts": self._facts,
            "identity": self._identity,
            "fraud_signals": self._signals,
        }
        node = make_tools_node(
            self._run_tool,
            guardrails=True,
            approver=reviewer,
            ledger=self._ledger,
            idempotency=self._idempotency,
        )
        try:
            out = node(state, {"configurable": {"thread_id": self.thread_id}})
        except _NeedsReviewerError as need:
            return self._wait(name, args, messages, need.request)
        self._facts = merge_facts(self._facts, out.get("facts"))
        self._identity = out.get("identity", self._identity)
        self._write_audit(out.get("guardrail_log") or [])
        text = out["messages"][-1].content
        if name == TRANSFER and not _failed(text):
            self._transferred = True
        return Reply(text, _failed(text))

    def _wait(
        self, name: str, args: dict[str, Any], messages: list[BaseMessage], request: dict[str, Any]
    ) -> Reply:
        if self.approvals is None:
            reason = "A person must approve this, and no reviewer is connected. Nothing was done."
            return self._refuse(block(request["rule_id"], reason), name, args)
        record = self.approvals.create(self.thread_id, request)
        self._waiting[record.id] = (name, args, messages)
        return Reply(
            f"Nothing is changed yet: a reviewer must approve this. Call "
            f"check_approval({record.id}) later to see the decision."
        )

    def _refuse(
        self, decision: Decision, name: str, args: dict[str, Any], layer: str = "policy"
    ) -> Reply:
        self._write_audit([decision.as_event(layer, MCP, name)])
        return Reply(blocked_text(decision), True)

    def _write_audit(self, events: list[dict[str, Any]]) -> None:
        if self.audit is None or not events:
            return
        try:
            self.audit.write(audit_rows(events, conversation_id=self.thread_id))
        except Exception:  # as in the live runtime: an audit outage stops nobody
            log.exception("audit log write failed for %s", self.thread_id)


# -------------------------------------------------------------------- the question's text


def _usd(amount: float) -> str:
    return f"${amount:,.2f}"


def _payment(payment_id: str, facts: dict[str, Any]) -> str:
    for user in facts["users"].values():
        method = (user.get("payment_methods") or {}).get(payment_id)
        if method:
            kind = str(method.get("source", "")).replace("_", " ")
            last = method.get("last_four")
            return f"{kind} ending in {last}" if last else f"{kind} {payment_id}"
    return payment_id


def _trip(flights: list[dict[str, Any]]) -> str:
    return ", ".join(f"{f['flight_number']} on {f['date']}" for f in flights)


def _people(passengers: list[dict[str, Any]]) -> str:
    return ", ".join(f"{p['first_name']} {p['last_name']} (born {p['dob']})" for p in passengers)


def flight_change_price(args: dict[str, Any], facts: dict[str, Any]) -> float | None:
    """What τ² will charge (negative: refund). None when a price has not been looked up."""
    old = facts["reservations"][args["reservation_id"]]
    kept = {flight_key(f["flight_number"], f["date"]): f["price"] for f in old["flights"]}
    total = 0.0
    for flight in args["flights"]:
        key = flight_key(flight["flight_number"], flight["date"])
        price = kept.get(key) if args["cabin"] == old["cabin"] else None
        if price is None:
            price = (facts["flights"].get(key, {}).get("prices") or {}).get(args["cabin"])
        if price is None:
            return None
        total += price
    return (total - sum(kept.values())) * len(old["passengers"])


def describe(name: str, args: dict[str, Any], facts: dict[str, Any]) -> str | None:
    """Exactly what the change does, for the person who confirms it. None: price unknown."""
    amount = amount_usd(Action(name, args), Context(facts=facts)) or 0
    if name == "book_reservation":
        paid = ", ".join(
            f"{_usd(p['amount'])} from {_payment(p['payment_id'], facts)}"
            for p in args["payment_methods"]
        )
        return (
            f"Book a {args['cabin'].replace('_', ' ')} trip from {args['origin']} to "
            f"{args['destination']}: {_trip(args['flights'])}. Passengers: "
            f"{_people(args['passengers'])}. Bags: {args['total_baggages']}, of which "
            f"{args['nonfree_baggages']} paid. Travel insurance: {args['insurance']}. "
            f"Total {_usd(amount)}: {paid}. Do you confirm?"
        )
    rid = args["reservation_id"]
    if name == "cancel_reservation":
        what = f"Cancel booking {rid} and refund {_usd(amount)} to the original payment method."
    elif name == "update_reservation_flights":
        change = flight_change_price(args, facts)
        if change is None:
            return None
        money = "Refund" if change < 0 else "Charge"
        what = (
            f"Change the flights of booking {rid} to {_trip(args['flights'])}, cabin "
            f"{args['cabin'].replace('_', ' ')}. {money}: {_usd(abs(change))}, "
            f"{_payment(args['payment_id'], facts)}."
        )
    elif name == "update_reservation_baggages":
        what = (
            f"Change the bags of booking {rid} to {args['total_baggages']}, of which "
            f"{args['nonfree_baggages']} paid. Charge: {_usd(amount)}, "
            f"{_payment(args['payment_id'], facts)}."
        )
    else:
        what = f"Change the passengers of booking {rid} to {_people(args['passengers'])}."
    return f"{what}{_route(rid, facts)}{_others(rid, facts)} Do you confirm?"


def _route(rid: str, facts: dict[str, Any]) -> str:
    trip = facts["reservations"][rid]
    return f" Booking {rid} today: {trip['origin']} to {trip['destination']}, {_trip(trip['flights'])}."


def _others(rid: str, facts: dict[str, Any]) -> str:
    """The customer's other bookings, so that a yes is also a choice of this one (ASK-01)."""
    owner = facts["users"].get(facts["reservations"][rid].get("user_id"), {})
    others = [r for r in owner.get("reservations") or [] if r != rid]
    return f" Your other bookings stay as they are: {', '.join(others)}." if others else ""
