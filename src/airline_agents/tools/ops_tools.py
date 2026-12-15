"""Tools of the disruption agent (T-302). They are not in `TOOLS`: no customer agent gets them.

`update_reservation_flights` is the customer's own change: it charges the price difference, and
P-20 forbids it for basic economy. When the airline cancels the flight neither is right, so there
is a separate tool that is free, keeps the cabin, and works only for a real cancellation or delay.
The checks are in `agents/disruption_desk.py`.
"""

from __future__ import annotations

from pydantic import Field

from airline_agents.tools.models import FlightInfo, NoArgs, ToolInput
from airline_agents.tools.registry import ToolSpec
from airline_agents.tools.risk import RiskTier

_BOOKING = Field(description="Reservation id, such as '42J4Y4'")


class BookingIn(ToolInput):
    reservation_id: str = _BOOKING


class RebookDisruptedIn(ToolInput):
    reservation_id: str = _BOOKING
    flights: list[FlightInfo] = Field(
        description="The whole new trip, copied from find_alternatives, unchanged flights included"
    )


class EscalateBookingIn(ToolInput):
    reservation_id: str = _BOOKING
    summary: str = Field(description="What happened, what was tried and what is still needed")


_SPECS = [
    ToolSpec(
        "list_affected_bookings",
        "List every booking on the disrupted flight, in the order they must be handled.",
        NoArgs,
        RiskTier.READ,
    ),
    ToolSpec(
        "find_alternatives",
        "What one booking needs (rebook, escalate or notify) and the best new trips, best first.",
        BookingIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "rebook_disrupted",
        "Move a booking to new flights at no cost, because the airline cancelled or delayed its "
        "flight. Propose the first alternative. A person approves it.",
        RebookDisruptedIn,
        RiskTier.WRITE_IRREVERSIBLE,
        irreversible=True,
    ),
    ToolSpec(
        "notify_customer",
        "Send the customer the standard message about what happened to their booking.",
        BookingIn,
        RiskTier.WRITE_REVERSIBLE,
    ),
    ToolSpec(
        "escalate_booking",
        "Give a booking to a human colleague, when there is no alternative or a person said no.",
        EscalateBookingIn,
        RiskTier.WRITE_REVERSIBLE,
        escalation=True,
    ),
]

OPS_TOOLS: dict[str, ToolSpec] = {spec.name: spec for spec in _SPECS}
