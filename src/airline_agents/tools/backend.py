"""The airline backend interface: one method per tool, typed with the tool-layer models.

Agents never call a backend directly — they propose tool calls that pass the guardrails first.
`Tau2Adapter` (T-102) implements this against τ²-bench; a real airline API would be another
implementation. Each method takes the tool's validated input model.
"""

# No `from __future__ import annotations`: tests read these annotations as real types.
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from airline_agents.tools.errors import ToolError
from airline_agents.tools.models import (
    AirportCode,
    BookReservationIn,
    CalculateIn,
    CancelReservationIn,
    DirectFlight,
    GetFlightStatusIn,
    GetReservationDetailsIn,
    GetUserDetailsIn,
    NoArgs,
    Reservation,
    SearchFlightIn,
    SendCertificateIn,
    TransferToHumanIn,
    UpdateReservationBaggagesIn,
    UpdateReservationFlightsIn,
    UpdateReservationPassengersIn,
    User,
)


@runtime_checkable
class AirlineBackend(Protocol):
    # READ
    def get_user_details(self, args: GetUserDetailsIn) -> User: ...
    def get_reservation_details(self, args: GetReservationDetailsIn) -> Reservation: ...
    def list_all_airports(self, args: NoArgs) -> list[AirportCode]: ...
    def search_direct_flight(self, args: SearchFlightIn) -> list[DirectFlight]: ...
    def search_onestop_flight(
        self, args: SearchFlightIn
    ) -> list[tuple[DirectFlight, DirectFlight]]: ...
    def get_flight_status(self, args: GetFlightStatusIn) -> str: ...
    def calculate(self, args: CalculateIn) -> str: ...
    def transfer_to_human_agents(self, args: TransferToHumanIn) -> str: ...

    # WRITE
    def update_reservation_passengers(self, args: UpdateReservationPassengersIn) -> Reservation: ...
    def update_reservation_baggages(self, args: UpdateReservationBaggagesIn) -> Reservation: ...
    def update_reservation_flights(self, args: UpdateReservationFlightsIn) -> Reservation: ...
    def book_reservation(self, args: BookReservationIn) -> Reservation: ...
    def cancel_reservation(self, args: CancelReservationIn) -> Reservation: ...
    def send_certificate(self, args: SendCertificateIn) -> str: ...


def call_tool(backend: AirlineBackend, name: str, raw_args: dict[str, Any]) -> Any:
    """Validate raw (LLM-produced) arguments with the tool's input model, then run it by name."""
    from airline_agents.tools.registry import TOOLS  # registry imports models only; avoid a cycle

    spec = TOOLS.get(name)
    if spec is None:
        raise ToolError(name, f"Unknown tool: {name}")
    try:
        args = spec.input_model.model_validate(raw_args)
    except ValidationError as exc:
        raise ToolError(name, f"Invalid arguments: {exc}") from exc
    return getattr(backend, name)(args)


def argument_problems(name: str, raw_args: Any) -> str:
    """Why these arguments do not fit the tool's input model ("" when they do), in a short form
    the model can act on. Values are left out: they may hold personal data."""
    from airline_agents.tools.registry import TOOLS

    spec = TOOLS.get(name)
    if spec is None:
        return f"unknown tool {name}"
    try:
        spec.input_model.model_validate(raw_args)
    except ValidationError as exc:
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'args'}: {error['msg']}"
            for error in exc.errors()
        )
    return ""
