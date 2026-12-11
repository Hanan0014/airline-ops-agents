"""Tau2Adapter: our typed AirlineBackend running on a private copy of the τ² airline DB.

Sample data (from τ²'s db.json): user mia_li_3668 owns reservations NO6JO3, AIXC49 and HKEG34
and has credit_card_4421486 plus two certificates. AIXC49 is basic economy LAX→SFO→BOS on
2024-05-20, 0 bags, paid with credit_card_4421486; only business has seats on
both its flights. HAT001 is PHL→LGA, available on 2024-05-16.
"""

import hashlib
from pathlib import Path

import pytest

from airline_agents.tools import models as m
from airline_agents.tools.backend import AirlineBackend
from airline_agents.tools.errors import ToolError
from airline_agents.tools.tau2_adapter import Tau2Adapter

USER = "mia_li_3668"
RES = "AIXC49"
CARD = "credit_card_4421486"


@pytest.fixture
def backend() -> Tau2Adapter:
    return Tau2Adapter()


def test_adapter_satisfies_the_backend_protocol(backend):
    assert isinstance(backend, AirlineBackend)


# ---------------------------------------------------------------- READ tools


def test_get_user_details(backend):
    user = backend.get_user_details(m.GetUserDetailsIn(user_id=USER))
    assert isinstance(user, m.User)
    assert user.name.first_name == "Mia"
    assert set(user.reservations) == {"NO6JO3", RES, "HKEG34"}
    assert isinstance(user.payment_methods[CARD], m.CreditCard)


def test_get_reservation_details(backend):
    res = backend.get_reservation_details(m.GetReservationDetailsIn(reservation_id=RES))
    assert isinstance(res, m.Reservation)
    assert res.user_id == USER
    assert [f.flight_number for f in res.flights] == ["HAT094", "HAT294"]


def test_list_all_airports(backend):
    airports = backend.list_all_airports(m.NoArgs())
    assert all(isinstance(a, m.AirportCode) for a in airports)
    assert {"SFO", "JFK", "LGA"} <= {a.iata for a in airports}


def test_search_direct_flight(backend):
    flights = backend.search_direct_flight(
        m.SearchFlightIn(origin="PHL", destination="LGA", date="2024-05-16")
    )
    assert "HAT001" in {f.flight_number for f in flights}
    assert all(isinstance(f, m.DirectFlight) for f in flights)


def test_search_onestop_flight(backend):
    trips = backend.search_onestop_flight(
        m.SearchFlightIn(origin="LAX", destination="BOS", date="2024-05-20")
    )
    assert trips
    first, second = trips[0]
    assert isinstance(first, m.DirectFlight)
    assert first.origin == "LAX"
    assert second.destination == "BOS"
    assert first.destination == second.origin


def test_get_flight_status(backend):
    assert backend.get_flight_status(
        m.GetFlightStatusIn(flight_number="HAT001", date="2024-05-03")
    ) == ("cancelled")


def test_calculate(backend):
    assert backend.calculate(m.CalculateIn(expression="(73 + 50) * 2")) == "246.0"


def test_transfer_to_human_agents(backend):
    assert backend.transfer_to_human_agents(m.TransferToHumanIn(summary="wants a human")) == (
        "Transfer successful"
    )


# ---------------------------------------------------------------- WRITE tools (fresh DB each)


def _reservation(backend: Tau2Adapter, rid: str = RES) -> m.Reservation:
    return backend.get_reservation_details(m.GetReservationDetailsIn(reservation_id=rid))


def test_update_reservation_passengers(backend):
    new = m.Passenger(first_name="Amelia", last_name="Ahmed-Li", dob="1957-03-21")
    res = backend.update_reservation_passengers(
        m.UpdateReservationPassengersIn(reservation_id=RES, passengers=[new])
    )
    assert res.passengers == [new]
    assert _reservation(backend).passengers == [new]


def test_update_reservation_baggages(backend):
    res = backend.update_reservation_baggages(
        m.UpdateReservationBaggagesIn(
            reservation_id=RES, total_baggages=1, nonfree_baggages=1, payment_id=CARD
        )
    )
    assert (res.total_baggages, res.nonfree_baggages) == (1, 1)
    assert res.payment_history[-1].payment_id == CARD


def test_update_reservation_flights_upgrades_cabin(backend):
    before = _reservation(backend)
    res = backend.update_reservation_flights(
        m.UpdateReservationFlightsIn(
            reservation_id=RES,
            cabin="business",
            flights=[
                m.FlightInfo(flight_number=f.flight_number, date=f.date) for f in before.flights
            ],
            payment_id=CARD,
        )
    )
    assert res.cabin == "business"
    assert len(res.payment_history) == len(before.payment_history) + 1


def test_book_reservation(backend):
    [flight] = [
        f
        for f in backend.search_direct_flight(
            m.SearchFlightIn(origin="PHL", destination="LGA", date="2024-05-16")
        )
        if f.flight_number == "HAT001"
    ]
    price = flight.prices["economy"]
    res = backend.book_reservation(
        m.BookReservationIn(
            user_id=USER,
            origin="PHL",
            destination="LGA",
            flight_type="one_way",
            cabin="economy",
            flights=[m.FlightInfo(flight_number="HAT001", date="2024-05-16")],
            passengers=[m.Passenger(first_name="Mia", last_name="Li", dob="1990-04-05")],
            payment_methods=[m.Payment(payment_id=CARD, amount=price)],
            total_baggages=0,
            nonfree_baggages=0,
            insurance="no",
        )
    )
    assert res.user_id == USER
    user = backend.get_user_details(m.GetUserDetailsIn(user_id=USER))
    assert res.reservation_id in user.reservations


def test_cancel_reservation(backend):
    res = backend.cancel_reservation(m.CancelReservationIn(reservation_id=RES))
    assert res.status == "cancelled"
    assert _reservation(backend).status == "cancelled"


def test_send_certificate(backend):
    before = backend.get_user_details(m.GetUserDetailsIn(user_id=USER)).payment_methods
    message = backend.send_certificate(m.SendCertificateIn(user_id=USER, amount=150))
    after = backend.get_user_details(m.GetUserDetailsIn(user_id=USER)).payment_methods
    assert "150" in message
    [new_id] = set(after) - set(before)
    assert isinstance(after[new_id], m.Certificate)
    assert after[new_id].amount == 150


# ---------------------------------------------------------------- isolation


def test_each_adapter_has_its_own_db():
    a, b = Tau2Adapter(), Tau2Adapter()
    a.cancel_reservation(m.CancelReservationIn(reservation_id=RES))
    assert _reservation(b).status is None


def test_reset_restores_the_initial_db(backend):
    backend.cancel_reservation(m.CancelReservationIn(reservation_id=RES))
    backend.reset()
    assert _reservation(backend).status is None


def test_returned_objects_are_copies(backend):
    res = _reservation(backend)
    res.passengers.clear()
    assert _reservation(backend).passengers


def test_benchmark_db_file_is_never_written():
    from tau2.utils.utils import DATA_DIR

    path = Path(DATA_DIR) / "tau2" / "domains" / "airline" / "db.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = Tau2Adapter()
    adapter.cancel_reservation(m.CancelReservationIn(reservation_id=RES))
    adapter.send_certificate(m.SendCertificateIn(user_id=USER, amount=10))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


# ---------------------------------------------------------------- errors


def test_unknown_user_raises_tool_error(backend):
    with pytest.raises(ToolError, match="User nobody_123 not found") as info:
        backend.get_user_details(m.GetUserDetailsIn(user_id="nobody_123"))
    assert info.value.tool == "get_user_details"


def test_business_rule_violation_raises_tool_error(backend):
    with pytest.raises(ToolError, match="Number of passengers does not match"):
        backend.update_reservation_passengers(
            m.UpdateReservationPassengersIn(reservation_id=RES, passengers=[])
        )


def test_bad_expression_raises_tool_error(backend):
    with pytest.raises(ToolError):
        backend.calculate(m.CalculateIn(expression="1 / 0"))


# ---------------------------------------------------------------- dispatch by name (raw LLM args)


def test_call_validates_raw_args_and_dispatches(backend):
    res = backend.call("get_reservation_details", {"reservation_id": RES})
    assert isinstance(res, m.Reservation)


def test_call_with_invalid_args_raises_tool_error(backend):
    with pytest.raises(ToolError, match="reservation_id") as info:
        backend.call("get_reservation_details", {"reservation": RES})
    assert info.value.tool == "get_reservation_details"


def test_call_with_unknown_tool_raises_tool_error(backend):
    with pytest.raises(ToolError, match="Unknown tool"):
        backend.call("delete_everything", {})


def test_one_adapter_shared_by_many_threads_runs_one_tool_at_a_time():
    """The live service shares one adapter (one in-memory DB) across request threads; τ²'s
    tools read and then change it (gift card balances, seats), so calls must not overlap."""
    import threading
    import time

    adapter = Tau2Adapter()
    inside, most = 0, 0
    guard = threading.Lock()
    real = adapter._tools.get_user_details

    def slow_lookup(**kwargs):
        nonlocal inside, most
        with guard:
            inside += 1
            most = max(most, inside)
        time.sleep(0.05)
        with guard:
            inside -= 1
        return real(**kwargs)

    adapter._tools.get_user_details = slow_lookup
    args = m.GetUserDetailsIn(user_id="mia_garcia_3833")
    threads = [threading.Thread(target=adapter.get_user_details, args=(args,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1
