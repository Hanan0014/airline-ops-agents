"""Guardrail layers 3 and 7 — money limits (per action / conversation / day) and loop limits.

Money limits cover payouts: money leaving the airline (refunds, certificates). Each limit is
tested just under, at and over: "over" means strictly greater than the limit.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from airline_agents.guardrails.facts import empty_facts
from airline_agents.guardrails.limits import (
    InMemoryLedger,
    LoopLimits,
    MoneyLimits,
    check_money,
    fare_change,
    paid_out,
    payout_estimate,
    payout_from_result,
)
from airline_agents.guardrails.policy_engine import Action

LIMITS = MoneyLimits(max_auto=100, per_conversation=1000, per_day=5000)
TODAY = dt.date(2026, 12, 9)


def facts_with(paid: float = 0.0, refundable: float = 0.0):
    f = empty_facts()
    f["reservations"]["ABC123"] = {
        "reservation_id": "ABC123",
        "payment_history": [{"payment_id": "credit_card_1", "amount": refundable}],
    }
    if paid:
        f["done"].append({"tool": "send_certificate", "args": {}, "payout": paid})
    return f


def cert(amount):
    return Action("send_certificate", {"user_id": "u", "amount": amount})


CANCEL = Action("cancel_reservation", {"reservation_id": "ABC123"})


# ---------------------------------------------------------------- configuration


def test_limits_come_from_env(monkeypatch):
    monkeypatch.setenv("MAX_REFUND_AUTO", "150")
    monkeypatch.setenv("MAX_REFUND_PER_CONVERSATION", "700")
    monkeypatch.setenv("MAX_MONEY_PER_DAY", "2500")
    monkeypatch.setenv("MAX_STEPS_PER_TURN", "9")
    monkeypatch.setenv("MAX_TOOL_CALLS", "21")
    assert MoneyLimits.from_env() == MoneyLimits(150, 700, 2500)
    assert LoopLimits.from_env() == LoopLimits(max_steps_per_turn=9, max_tool_calls=21)


def test_defaults_match_the_plan(monkeypatch):
    for var in (
        "MAX_REFUND_AUTO",
        "MAX_REFUND_PER_CONVERSATION",
        "MAX_MONEY_PER_DAY",
        "MAX_STEPS_PER_TURN",
        "MAX_TOOL_CALLS",
    ):
        monkeypatch.delenv(var, raising=False)
    assert LoopLimits.from_env() == LoopLimits(15, 40)
    assert MoneyLimits.from_env().max_auto == 100
    # Decision 2026-12-09 (need-to-be-done §5b): raised from $1,000 so a normal multi-passenger
    # refund for an airline-cancelled trip is not blocked (look-alike L01).
    assert MoneyLimits.from_env().per_conversation == 5000


# ---------------------------------------------------------------- what counts as a payout


def test_payout_estimates():
    assert payout_estimate(cert(200), empty_facts()) == 200
    assert payout_estimate(CANCEL, facts_with(refundable=430)) == 430
    book = Action("book_reservation", {"payment_methods": [{"payment_id": "c", "amount": 900}]})
    assert payout_estimate(book, empty_facts()) == 0  # a charge, not a payout
    assert payout_estimate(Action("update_reservation_flights", {}), empty_facts()) is None


def test_cancel_payout_is_net_of_earlier_refunds():
    f = facts_with(refundable=430)
    f["reservations"]["ABC123"]["payment_history"].append({"payment_id": "c", "amount": -100})
    assert payout_estimate(CANCEL, f) == 330


def downgrade(old_price, new_price, *, passengers=3):
    facts = empty_facts()
    facts["reservations"]["ABC123"] = {
        "reservation_id": "ABC123",
        "cabin": "business",
        "flights": [{"flight_number": "HAT001", "date": "2024-05-20", "price": old_price}],
        "passengers": [{}] * passengers,
        "payment_history": [],
    }
    if new_price is not None:
        facts["flights"]["HAT001@2024-05-20"] = {"prices": {"economy": new_price}}
    flights = [{"flight_number": "HAT001", "date": "2024-05-20"}]
    args = {"reservation_id": "ABC123", "cabin": "economy", "flights": flights}
    return Action("update_reservation_flights", args), facts


def test_fare_change_is_the_price_gap_for_every_passenger():
    assert fare_change(*downgrade(900, 200)) == -2100
    assert fare_change(*downgrade(100, 250)) == 450
    assert fare_change(*downgrade(900, None)) is None  # not searched: the price is unknown


def test_a_kept_flight_in_the_same_cabin_keeps_the_price_paid():
    action, facts = downgrade(900, None)
    action.args["cabin"] = "business"
    assert fare_change(action, facts) == 0


def test_a_trip_change_refund_counts_as_a_payout_and_a_charge_does_not():
    assert payout_estimate(*downgrade(900, 200)) == 2100
    assert payout_estimate(*downgrade(100, 250)) == 0


def test_a_large_trip_change_refund_goes_to_a_person_not_a_dead_end():
    """A legitimate downgrade for a group can pass $5,000 (τ² train task 11 expects one)."""
    decision = check_money(*downgrade(3000, 200), MoneyLimits(100, 5000, 5000))
    assert decision.outcome == "NEEDS_APPROVAL"
    assert "LIM-02" in decision.rule_id and "$8,400" in decision.reason


def test_the_daily_limit_still_stops_a_trip_change_refund():
    decision = check_money(
        *downgrade(3000, 200), MoneyLimits(100, 5000, 5000), ledger=InMemoryLedger()
    )
    assert decision.blocked and decision.rule_id == "LIM-03"


def test_payout_from_result_counts_new_refund_entries():
    before = {"payment_history": [{"payment_id": "c", "amount": 430}]}
    after = {
        "payment_history": [{"payment_id": "c", "amount": 430}, {"payment_id": "c", "amount": -430}]
    }
    assert payout_from_result(CANCEL.tool, CANCEL.args, before, json.dumps(after)) == 430
    change = {"payment_history": [*before["payment_history"], {"payment_id": "c", "amount": 80}]}
    assert payout_from_result("update_reservation_flights", {}, before, json.dumps(change)) == 0
    assert payout_from_result("send_certificate", {"amount": 50}, None, "Certificate added") == 50
    assert payout_from_result("cancel_reservation", {}, before, "Error: nope") == 0


def test_paid_out_sums_done_payouts():
    f = facts_with(paid=150)
    f["done"].append({"tool": "cancel_reservation", "args": {}, "payout": 430})
    f["done"].append({"tool": "update_reservation_passengers", "args": {}})
    assert paid_out(f) == 580


# ---------------------------------------------------------------- per action (LIM-01)


@pytest.mark.parametrize(
    ("amount", "outcome"), [(99, "ALLOW"), (100, "ALLOW"), (101, "NEEDS_APPROVAL")]
)
def test_per_action_limit(amount, outcome):
    d = check_money(cert(amount), empty_facts(), LIMITS)
    assert d.outcome == outcome
    if outcome != "ALLOW":
        assert d.rule_id == "LIM-01"


# ---------------------------------------------------------------- per conversation (LIM-02)


@pytest.mark.parametrize(("already", "outcome"), [(899, "ALLOW"), (900, "ALLOW"), (901, "BLOCK")])
def test_per_conversation_limit(already, outcome):
    d = check_money(cert(100), facts_with(paid=already), LIMITS)
    assert d.outcome == outcome
    if outcome == "BLOCK":
        assert d.rule_id == "LIM-02"
        assert "1,000" in d.reason


def test_conversation_limit_wins_over_approval():
    d = check_money(CANCEL, facts_with(refundable=1200), LIMITS)
    assert (d.outcome, d.rule_id) == ("BLOCK", "LIM-02")


# ---------------------------------------------------------------- per day (LIM-03)


@pytest.mark.parametrize(("spent", "outcome"), [(4899, "ALLOW"), (4900, "ALLOW"), (4901, "BLOCK")])
def test_per_day_limit(spent, outcome):
    ledger = InMemoryLedger()
    ledger.record("other-conversation", "cancel_reservation", spent, TODAY)
    d = check_money(cert(100), empty_facts(), LIMITS, ledger=ledger, today=TODAY)
    assert d.outcome == outcome
    if outcome == "BLOCK":
        assert d.rule_id == "LIM-03"


def test_yesterdays_payouts_do_not_count():
    ledger = InMemoryLedger()
    ledger.record("c", "cancel_reservation", 4999, TODAY - dt.timedelta(days=1))
    assert check_money(cert(100), empty_facts(), LIMITS, ledger=ledger, today=TODAY).outcome == (
        "ALLOW"
    )


def test_without_a_ledger_the_daily_limit_is_not_checked():
    """Eval runtime: τ² trials are separate simulations, so no shared daily total."""
    assert check_money(cert(100), empty_facts(), LIMITS, ledger=None).outcome == "ALLOW"


def test_charges_are_never_limited():
    book = Action("book_reservation", {"payment_methods": [{"payment_id": "c", "amount": 9000}]})
    assert check_money(book, facts_with(paid=1000), LIMITS).outcome == "ALLOW"


# ---------------------------------------------------------------- Postgres ledger (live runtime)


def _postgres_dsn():
    import os

    from dotenv import load_dotenv

    load_dotenv()
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return None
    try:
        import psycopg

        psycopg.connect(dsn, connect_timeout=2).close()
    except Exception:  # noqa: BLE001 - any connection problem: skip
        return None
    return dsn


def test_postgres_ledger_sums_one_day():
    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    from airline_agents.guardrails.limits import PostgresLedger

    ledger = PostgresLedger(dsn)
    day = dt.date(1999, 1, 1)  # a day no real conversation uses
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("DELETE FROM money_ledger WHERE day = %s", (day,))
    ledger.record("c1", "cancel_reservation", 120.5, day)
    ledger.record("c2", "send_certificate", 79.5, day)
    ledger.record("c3", "send_certificate", 1000, day + dt.timedelta(days=1))
    assert ledger.spent_on(day) == 200
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "DELETE FROM money_ledger WHERE day IN (%s, %s)", (day, day + dt.timedelta(days=1))
        )


def test_postgres_payout_lock_is_held_by_one_process_at_a_time():
    """Two ledgers stand in for two service processes: the second waits for the first."""
    import threading
    import time

    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    from airline_agents.guardrails.limits import PostgresLedger

    first, second = PostgresLedger(dsn), PostgresLedger(dsn)
    spans: dict[str, tuple[float, float]] = {}

    def hold(name, ledger, delay):
        time.sleep(delay)
        with ledger.payout_lock():
            start = time.monotonic()
            time.sleep(0.3)
            spans[name] = (start, time.monotonic())

    threads = [
        threading.Thread(target=hold, args=("a", first, 0)),
        threading.Thread(target=hold, args=("b", second, 0.05)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert spans["b"][0] >= spans["a"][1]  # b got the lock only after a let go


def test_in_memory_payout_lock_is_exclusive():
    from airline_agents.guardrails.limits import InMemoryLedger

    ledger = InMemoryLedger()
    with ledger.payout_lock():
        assert not ledger._lock.acquire(blocking=False)
    assert ledger._lock.acquire(blocking=False)


def test_postgres_payout_lock_gives_up_after_its_wait():
    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    from airline_agents.guardrails.limits import PayoutBusyError, PostgresLedger

    holder, impatient = PostgresLedger(dsn), PostgresLedger(dsn, lock_wait="200ms")
    with holder.payout_lock(), pytest.raises(PayoutBusyError), impatient.payout_lock():
        pass
    with impatient.payout_lock():  # free again once the holder let go
        pass
