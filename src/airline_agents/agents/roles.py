"""Which airline tools each specialist may call (docs/architecture.md §2).

Write tools are split so that no specialist can do another's job: Booking & Changes can never
cancel or send money as compensation, Cancellations & Compensation can never book or change.
The coordinator has no airline tools at all — it only routes.
"""

from __future__ import annotations

from airline_agents.tools.registry import TOOLS, ToolSpec

SHARED_READS = [
    "get_user_details",
    "get_reservation_details",
    "get_flight_status",
    "search_direct_flight",
    "search_onestop_flight",
    "list_all_airports",
    "calculate",
    "transfer_to_human_agents",
]

AGENT_TOOLS: dict[str, list[str]] = {
    "booking": [
        *SHARED_READS,
        "book_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
    ],
    "cancellations": [*SHARED_READS, "cancel_reservation", "send_certificate"],
}

SPECIALISTS = list(AGENT_TOOLS)


def tools_for(agent: str) -> list[ToolSpec]:
    allowed = set(AGENT_TOOLS[agent])
    return [spec for name, spec in TOOLS.items() if name in allowed]
