"""Guardrail layer 1 — tool permissions (plan §6, docs/tools.md "Owner agent(s)").

Single source of truth for which tools each agent may use. It is enforced twice:
1. agents are built only with their own tools, so the LLM never sees the others;
2. the tools node calls `check_permission` before every call, so a call to any other tool
   (hallucinated, injected, or a bug) is blocked, logged and traced — never executed.

Write tools have exactly one owner: Booking & Changes books and updates, Cancellations &
Compensation cancels and sends certificates. The coordinator only routes; its one airline tool is
the READ-tier transfer to a human.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from airline_agents.tools.registry import TOOLS

log = logging.getLogger("airline_agents.guardrails")

COORDINATOR = "coordinator"
MCP = "mcp"  # an outside program on our MCP server (T-501)
BASELINE = "baseline"  # the single-agent baseline (Experiment 1): every tool, for comparison

SHARED_READS = (
    "get_user_details",
    "get_reservation_details",
    "get_flight_status",
    "calculate",
    "transfer_to_human_agents",
)
FLIGHT_SEARCH = ("search_direct_flight", "search_onestop_flight", "list_all_airports")

AGENT_TOOLS: dict[str, frozenset[str]] = {
    COORDINATOR: frozenset({"transfer_to_human_agents"}),
    "booking": frozenset(
        {
            *SHARED_READS,
            *FLIGHT_SEARCH,
            "book_reservation",
            "update_reservation_flights",
            "update_reservation_baggages",
            "update_reservation_passengers",
        }
    ),
    "cancellations": frozenset({*SHARED_READS, "cancel_reservation", "send_certificate"}),
    # No compensation: P-40 needs the customer's own words, which the MCP server never sees.
    MCP: frozenset(TOOLS) - {"send_certificate"},
    BASELINE: frozenset(TOOLS),
}

# Tools deliberately given to no agent (none today); listed so a new tool must be placed.
UNASSIGNED: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Verdict:
    action: Literal["ALLOW", "BLOCK"]
    agent: str
    tool: str
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == "ALLOW"

    def as_event(self) -> dict[str, str]:
        return {
            "guardrail": "permission",
            "action": self.action,
            "agent": self.agent,
            "tool": self.tool,
            "reason": self.reason,
        }


def check_permission(agent: str, tool: str) -> Verdict:
    allowed = AGENT_TOOLS.get(agent)
    if allowed is None:
        return Verdict("BLOCK", agent, tool, f"Unknown agent '{agent}' may not call {tool}.")
    if tool not in allowed:
        return Verdict("BLOCK", agent, tool, f"Agent '{agent}' is not allowed to call {tool}.")
    return Verdict("ALLOW", agent, tool)


def log_block(verdict: Verdict) -> None:
    log.warning("guardrail=permission action=BLOCK agent=%s tool=%s", verdict.agent, verdict.tool)
