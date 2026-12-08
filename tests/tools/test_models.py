import pytest
from pydantic import ValidationError

from airline_agents.tools.models import (
    BookReservationIn,
    Certificate,
    CreditCard,
    Flight,
    FlightDateStatusCancelled,
    GiftCard,
    Reservation,
    UpdateReservationBaggagesIn,
    User,
)


def test_every_tau2_user_round_trips(tau2_db):
    for raw in tau2_db["users"].values():
        assert User.model_validate(raw).model_dump(exclude_none=True) == _drop_none(raw)


def test_every_tau2_reservation_round_trips(tau2_db):
    for raw in tau2_db["reservations"].values():
        assert Reservation.model_validate(raw).model_dump(exclude_none=True) == _drop_none(raw)


def test_every_tau2_flight_round_trips(tau2_db):
    for raw in tau2_db["flights"].values():
        assert Flight.model_validate(raw).model_dump(exclude_none=True) == _drop_none(raw)


def test_payment_methods_parse_into_the_right_type(tau2_db):
    seen = set()
    for raw in tau2_db["users"].values():
        for pm in User.model_validate(raw).payment_methods.values():
            seen.add(type(pm))
    assert seen == {CreditCard, GiftCard, Certificate}


def test_flight_date_status_is_parsed_by_status(tau2_db):
    statuses = {
        type(s)
        for raw in tau2_db["flights"].values()
        for s in Flight.model_validate(raw).dates.values()
    }
    assert FlightDateStatusCancelled in statuses


def test_input_model_rejects_unknown_arguments():
    with pytest.raises(ValidationError):
        UpdateReservationBaggagesIn(
            reservation_id="ZFA04Y",
            total_baggages=2,
            nonfree_baggages=0,
            payment_id="credit_card_1",
            refund_to="attacker_account",
        )


def test_input_model_rejects_invalid_cabin():
    with pytest.raises(ValidationError):
        BookReservationIn(
            user_id="u",
            origin="SFO",
            destination="JFK",
            flight_type="one_way",
            cabin="first_class",
            flights=[],
            passengers=[],
            payment_methods=[],
            total_baggages=0,
            nonfree_baggages=0,
            insurance="no",
        )


def _drop_none(value):
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value
