"""The airline backend interface: one method per tool, typed with the tool-layer models.

Agents never call a backend directly — they propose tool calls that pass the guardrails first.
`Tau2Adapter` (T-102) implements this against τ²-bench; a real airline API would be another
implementation. Each method takes the tool's validated input model.
"""

# No `from __future__ import annotations`: tests read these annotations as real types.
from typing import Protocol, runtime_checkable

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
