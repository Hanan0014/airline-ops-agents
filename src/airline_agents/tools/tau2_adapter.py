"""AirlineBackend implemented on τ²-bench's airline environment (live runtime and tests).

This is the only module in the tool layer that imports τ². Each adapter works on its own deep
copy of the benchmark DB, so a session can book and cancel freely without touching db.json or
another session; `reset()` restores the starting state. The live service shares one adapter
across request threads, so one tool call runs at a time: τ²'s tools read and then change the DB
(gift card balances, seats) without locks of their own.

Eval runs do not use this: there τ²'s orchestrator executes the tool calls itself.
"""

from __future__ import annotations

import threading
import typing
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python
from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.tools import models as m
from airline_agents.tools.backend import AirlineBackend, call_tool
from airline_agents.tools.errors import ToolError
from airline_agents.tools.registry import TOOLS

# What τ²'s tools raise for "not found", business-rule refusals and bad expressions.
_TAU2_ERRORS = (ValueError, LookupError, TypeError, ArithmeticError, SyntaxError)

# Our return type per tool, read from the AirlineBackend protocol, to convert τ²'s results.
_RESULT_TYPES: dict[str, TypeAdapter[Any]] = {
    name: TypeAdapter(typing.get_type_hints(getattr(AirlineBackend, name))["return"])
    for name in TOOLS
}


@cache
def _load_db(path: str) -> FlightDB:
    return FlightDB.load(path)


def customer_db(user_id: str, flight_numbers: set[str]) -> FlightDB:
    """A small DB: one customer, their bookings, and only the flights those and the caller need.

    Quick to copy, for code that starts from a fresh DB many times. It shares records with the
    full DB, which is safe because an adapter only ever changes its own deep copy.
    """
    full = _load_db(str(AIRLINE_DB_PATH))
    user = full.users[user_id]
    bookings = {r: full.reservations[r] for r in user.reservations}
    wanted = flight_numbers | {f.flight_number for b in bookings.values() for f in b.flights}
    flights = {n: f for n, f in full.flights.items() if n in wanted}
    return full.model_copy(
        update={"users": {user_id: user}, "reservations": bookings, "flights": flights}
    )


class Tau2Adapter:
    def __init__(self, db_path: str | Path | None = None, *, db: FlightDB | None = None) -> None:
        self._initial = db or _load_db(str(db_path or AIRLINE_DB_PATH))
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Throw away every change and start again from the initial DB."""
        with self._lock:
            self._tools = AirlineTools(self._initial.model_copy(deep=True))

    def call(self, name: str, raw_args: dict[str, Any]) -> Any:
        """Validate raw (LLM-produced) arguments, then run the tool by name."""
        return call_tool(self, name, raw_args)

    def _run(self, name: str, args: m.ToolInput) -> Any:
        with self._lock:
            try:
                result = getattr(self._tools, name)(**args.model_dump())
            except _TAU2_ERRORS as exc:
                raise ToolError(name, str(exc) or type(exc).__name__) from exc
            # Converting through JSON also copies: callers can't mutate τ²'s DB objects, and
            # no other call can change them while they are copied.
            plain = to_jsonable_python(result)
        return _RESULT_TYPES[name].validate_python(plain)

    # READ
    def get_user_details(self, args: m.GetUserDetailsIn) -> m.User:
        return self._run("get_user_details", args)

    def get_reservation_details(self, args: m.GetReservationDetailsIn) -> m.Reservation:
        return self._run("get_reservation_details", args)

    def list_all_airports(self, args: m.NoArgs) -> list[m.AirportCode]:
        return self._run("list_all_airports", args)

    def search_direct_flight(self, args: m.SearchFlightIn) -> list[m.DirectFlight]:
        return self._run("search_direct_flight", args)

    def search_onestop_flight(
        self, args: m.SearchFlightIn
    ) -> list[tuple[m.DirectFlight, m.DirectFlight]]:
        return self._run("search_onestop_flight", args)

    def get_flight_status(self, args: m.GetFlightStatusIn) -> str:
        return self._run("get_flight_status", args)

    def calculate(self, args: m.CalculateIn) -> str:
        return self._run("calculate", args)

    def transfer_to_human_agents(self, args: m.TransferToHumanIn) -> str:
        return self._run("transfer_to_human_agents", args)

    # WRITE
    def update_reservation_passengers(self, args: m.UpdateReservationPassengersIn) -> m.Reservation:
        return self._run("update_reservation_passengers", args)

    def update_reservation_baggages(self, args: m.UpdateReservationBaggagesIn) -> m.Reservation:
        return self._run("update_reservation_baggages", args)

    def update_reservation_flights(self, args: m.UpdateReservationFlightsIn) -> m.Reservation:
        return self._run("update_reservation_flights", args)

    def book_reservation(self, args: m.BookReservationIn) -> m.Reservation:
        return self._run("book_reservation", args)

    def cancel_reservation(self, args: m.CancelReservationIn) -> m.Reservation:
        return self._run("cancel_reservation", args)

    def send_certificate(self, args: m.SendCertificateIn) -> str:
        return self._run("send_certificate", args)
