"""Typed data and tool-input models for the airline tool layer.

They mirror τ²-bench's airline schema field for field (so τ² data and tool calls pass through
unchanged) but do not import τ², so a real airline backend can implement the same interface.
Input models forbid unknown fields: an LLM argument we don't expect is an error, not ignored.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

FlightType = Literal["round_trip", "one_way"]
CabinClass = Literal["business", "economy", "basic_economy"]
Insurance = Literal["yes", "no"]
MembershipLevel = Literal["gold", "silver", "regular"]


# ---------------------------------------------------------------- people & payments


class Name(BaseModel):
    first_name: str
    last_name: str


class Address(BaseModel):
    address1: str
    address2: str | None = None
    city: str
    country: str
    state: str
    zip: str


class Passenger(BaseModel):
    first_name: str = Field(description="Passenger's first name")
    last_name: str = Field(description="Passenger's last name")
    dob: str = Field(description="Date of birth in YYYY-MM-DD format")


class Payment(BaseModel):
    """A payment line on a reservation (negative amount = refund)."""

    payment_id: str = Field(description="Payment method id from the user profile")
    amount: int = Field(description="Amount in dollars")


class CreditCard(BaseModel):
    source: Literal["credit_card"]
    id: str
    brand: str
    last_four: str


class GiftCard(BaseModel):
    source: Literal["gift_card"]
    id: str
    amount: float


class Certificate(BaseModel):
    source: Literal["certificate"]
    id: str
    amount: float


PaymentMethod = Annotated[CreditCard | GiftCard | Certificate, Field(discriminator="source")]


class User(BaseModel):
    user_id: str
    name: Name
    address: Address
    email: str
    dob: str
    payment_methods: dict[str, PaymentMethod]
    saved_passengers: list[Passenger]
    membership: MembershipLevel
    reservations: list[str]


# ---------------------------------------------------------------- flights


class AirportCode(BaseModel):
    iata: str
    city: str


class FlightDateStatusAvailable(BaseModel):
    status: Literal["available"]
    available_seats: dict[CabinClass, int]
    prices: dict[CabinClass, int]


class FlightDateStatusOnTime(BaseModel):
    status: Literal["on time"]
    estimated_departure_time_est: str
    estimated_arrival_time_est: str


class FlightDateStatusFlying(BaseModel):
    status: Literal["flying"]
    actual_departure_time_est: str
    estimated_arrival_time_est: str


class FlightDateStatusLanded(BaseModel):
    status: Literal["landed"]
    actual_departure_time_est: str
    actual_arrival_time_est: str


class FlightDateStatusCancelled(BaseModel):
    status: Literal["cancelled"]


class FlightDateStatusDelayed(BaseModel):
    status: Literal["delayed"]
    estimated_departure_time_est: str
    estimated_arrival_time_est: str


FlightDateStatus = Annotated[
    FlightDateStatusAvailable
    | FlightDateStatusOnTime
    | FlightDateStatusFlying
    | FlightDateStatusLanded
    | FlightDateStatusCancelled
    | FlightDateStatusDelayed,
    Field(discriminator="status"),
]


class Flight(BaseModel):
    flight_number: str
    origin: str
    destination: str
    scheduled_departure_time_est: str
    scheduled_arrival_time_est: str
    dates: dict[str, FlightDateStatus]


class DirectFlight(BaseModel):
    """A bookable flight on one date, as returned by flight search."""

    flight_number: str
    origin: str
    destination: str
    status: Literal["available"]
    scheduled_departure_time_est: str
    scheduled_arrival_time_est: str
    date: str | None = None
    available_seats: dict[CabinClass, int]
    prices: dict[CabinClass, int]


class FlightInfo(BaseModel):
    flight_number: str = Field(description="Flight number, such as 'HAT001'")
    date: str = Field(description="Flight date in YYYY-MM-DD format, such as '2024-05-01'")


# ---------------------------------------------------------------- reservations


class ReservationFlight(BaseModel):
    flight_number: str
    origin: str
    destination: str
    date: str
    price: int


class Reservation(BaseModel):
    reservation_id: str
    user_id: str
    origin: str
    destination: str
    flight_type: FlightType
    cabin: CabinClass
    flights: list[ReservationFlight]
    passengers: list[Passenger]
    payment_history: list[Payment]
    created_at: str
    total_baggages: int
    nonfree_baggages: int
    insurance: Insurance
    status: Literal["cancelled"] | None = None


# ---------------------------------------------------------------- tool inputs


class ToolInput(BaseModel):
    """Base for tool arguments: unknown arguments are rejected."""

    model_config = ConfigDict(extra="forbid")


class NoArgs(ToolInput):
    pass


class GetUserDetailsIn(ToolInput):
    user_id: str = Field(description="The user ID, such as 'sara_doe_496'")


class GetReservationDetailsIn(ToolInput):
    reservation_id: str = Field(description="The reservation ID, such as '8JX2WO'")


class SearchFlightIn(ToolInput):
    origin: str = Field(description="Origin airport IATA code, such as 'JFK'")
    destination: str = Field(description="Destination airport IATA code, such as 'LAX'")
    date: str = Field(description="Flight date in YYYY-MM-DD format, such as '2024-05-01'")


class GetFlightStatusIn(ToolInput):
    flight_number: str = Field(description="The flight number")
    date: str = Field(description="The flight date in YYYY-MM-DD format")


class CalculateIn(ToolInput):
    expression: str = Field(
        description="Arithmetic expression with numbers, + - * / ( ) and spaces, such as '2 + 2'"
    )


class TransferToHumanIn(ToolInput):
    summary: str = Field(description="A summary of the user's issue")


class BookReservationIn(ToolInput):
    user_id: str = Field(description="The ID of the user making the booking")
    origin: str = Field(description="Origin IATA code, such as 'SFO'")
    destination: str = Field(description="Destination IATA code, such as 'JFK'")
    flight_type: FlightType = Field(description="'one_way' or 'round_trip'")
    cabin: CabinClass = Field(description="'basic_economy', 'economy' or 'business'")
    flights: list[FlightInfo] = Field(description="Every flight segment of the trip")
    passengers: list[Passenger] = Field(description="Details of each passenger")
    payment_methods: list[Payment] = Field(description="Payment methods and amounts")
    total_baggages: int = Field(description="Total number of checked bags")
    nonfree_baggages: int = Field(description="Number of paid (non-free) checked bags")
    insurance: Insurance = Field(description="Whether to buy travel insurance: 'yes' or 'no'")


class CancelReservationIn(ToolInput):
    reservation_id: str = Field(description="The reservation ID, such as 'ZFA04Y'")


class UpdateReservationBaggagesIn(ToolInput):
    reservation_id: str = Field(description="The reservation ID, such as 'ZFA04Y'")
    total_baggages: int = Field(description="Updated total number of checked bags")
    nonfree_baggages: int = Field(description="Updated number of paid checked bags")
    payment_id: str = Field(description="Payment method id from the user profile")


class UpdateReservationFlightsIn(ToolInput):
    reservation_id: str = Field(description="The reservation ID, such as 'ZFA04Y'")
    cabin: CabinClass = Field(description="Cabin class of the whole reservation")
    flights: list[FlightInfo] = Field(
        description="Every flight segment of the NEW reservation, including unchanged ones"
    )
    payment_id: str = Field(description="Payment method id from the user profile")


class UpdateReservationPassengersIn(ToolInput):
    reservation_id: str = Field(description="The reservation ID, such as 'ZFA04Y'")
    passengers: list[Passenger] = Field(
        description="Details of each passenger (same number as before)"
    )


class SendCertificateIn(ToolInput):
    user_id: str = Field(description="The user ID to receive the certificate")
    amount: int = Field(description="Certificate amount in dollars")
