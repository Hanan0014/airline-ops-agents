"""Which airline tools each specialist is built with (docs/architecture.md §2).

Derived from the permission table in `guardrails/permissions.py` (the single source of truth),
which also blocks any other call at execution time. Write tools are split so that no specialist
can do another's job: Booking & Changes can never cancel or send money as compensation,
Cancellations & Compensation can never book or change. The coordinator only routes.
"""

from __future__ import annotations

from airline_agents.guardrails import permissions
from airline_agents.tools.registry import TOOLS, ToolSpec

SPECIALISTS = ["booking", "cancellations"]
SHARED_READS = list(permissions.SHARED_READS)
AGENT_TOOLS: dict[str, list[str]] = {
    agent: [name for name in TOOLS if name in permissions.AGENT_TOOLS[agent]]
    for agent in SPECIALISTS
}


def tools_for(agent: str) -> list[ToolSpec]:
    allowed = permissions.AGENT_TOOLS[agent]
    return [spec for name, spec in TOOLS.items() if name in allowed]
