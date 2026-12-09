"""Shared conversation state for the multi-agent graph (docs/architecture.md §3).

One state per conversation. `messages` is the full record; each specialist reads a filtered
view of it (`agent_view`): the customer transcript plus only its own tool calls. Later tickets
add guardrail fields (pending/confirmed action, fraud signals) here; the guardrail log lives in
`AgentState` so the baseline records it too.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from airline_agents.agents.specialist import AgentState


class Handoff(TypedDict):
    source: str  # "coordinator" or a specialist
    target: str  # "booking" | "cancellations" | "human"
    reason: str
    context: str  # what the next agent needs: user id, reservation ids, the open request


class SharedState(AgentState, total=False):
    active_agent: str  # "coordinator" until routed, then the specialist (or "human")
    handoff_history: Annotated[list[Handoff], operator.add]
    verified_user_id: str | None  # set by identity checks (T-209)
    reservations_in_focus: list[str]  # reservation ids the conversation is about
