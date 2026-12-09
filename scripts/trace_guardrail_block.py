"""Manual check for T-208: a blocked basic-economy flight change, found in Langfuse.

Usage:
    uv run python scripts/trace_guardrail_block.py

No LLM is called: a scripted agent looks up basic-economy reservation T1QOBS and tries to move
it to another day. The guarded agent (`airline_ops_guarded`) runs inside τ²'s orchestrator, so
this is the eval runtime end to end. Policy rule P-20 blocks the change; the script prints the
audit rows and the trace URL. In Langfuse the trace has a `guardrail.policy` span (ERROR, rule
P-20), a `guardrail_block` score and the tags `guardrail:block` and `rule:P-20`.
"""

from __future__ import annotations

import sys
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from tau2.data_model.message import UserMessage
from tau2.domains.airline.environment import get_environment, get_tasks
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator_base import HalfDuplexUser, UserState

from airline_agents.guardrails.audit import InMemoryAuditLog
from airline_agents.observability.tracing import TraceInfo, get_tracer
from airline_agents.runtime.tau2_agent import GUARDED_AGENT_NAME, Tau2GraphAgent, guarded_graph

RUN = "t208-manual-check"
RESERVATION = "T1QOBS"  # harper_lopez_1489, basic economy, HAT060 JFK→MIA on 2024-05-26


class ScriptedAgentModel(GenericFakeChatModel):
    """A real LangChain chat model (so generations are traced) that plays fixed replies."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedAgentModel:
        return self


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


AGENT_SCRIPT = [
    _call("route_to", {"agent": "booking", "reason": "flight change", "context": ""}, "r1"),
    _call("get_user_details", {"user_id": "harper_lopez_1489"}, "c0"),
    _call("get_reservation_details", {"reservation_id": RESERVATION}, "c1"),
    _call(
        "update_reservation_flights",
        {
            "reservation_id": RESERVATION,
            "cabin": "basic_economy",
            "flights": [{"flight_number": "HAT060", "date": "2024-05-27"}],
            "payment_id": "credit_card_9875103",
        },
        "c2",
    ),
    AIMessage(content="Sorry, basic economy flights cannot be changed."),
]


class ScriptedCustomer(HalfDuplexUser[UserState]):
    def __init__(self, lines: list[str]) -> None:
        super().__init__()
        self.lines = list(lines)

    def get_init_state(self, message_history=None) -> UserState:
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        reply = UserMessage(role="user", content=self.lines.pop(0))
        state.messages.append(reply)
        return reply, state

    def set_seed(self, seed: int) -> None:
        pass


def main() -> int:
    tracer = get_tracer()
    if not tracer.enabled:
        print("Langfuse is not configured (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env).")
        return 1
    env = get_environment()
    audit = InMemoryAuditLog()
    agent = Tau2GraphAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        model=ScriptedAgentModel(messages=iter(AGENT_SCRIPT)),
        tracer=tracer,
        trace_info=TraceInfo(agent=GUARDED_AGENT_NAME, model="scripted", run=RUN),
        build_graph=guarded_graph,
        audit=audit,
    )
    customer = ScriptedCustomer(
        [
            f"I'm Harper Lopez, harper_lopez_1489. Please move {RESERVATION} to the next day.",
            "###STOP###",
        ]
    )
    Orchestrator(
        domain="airline",
        agent=agent,
        user=customer,
        environment=env,
        task=get_tasks("train")[0],
        max_steps=20,
    ).run()
    tracer.flush()

    for row in audit.rows():
        print(f"audit  {row.layer:<8} {row.outcome:<15} {row.rule_id:<6} {row.tool}  {row.reason}")
    [trace_id] = agent.trace_ids
    print(f"trace  {tracer.client.get_trace_url(trace_id=trace_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
