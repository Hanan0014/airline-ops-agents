"""The airline-caused rebooking tool and its checks, on the committed scenarios."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from tau2.domains.airline.utils import AIRLINE_DB_PATH

from airline_agents.agents.disruption_desk import Desk
from airline_agents.agents.disruption_rules import Event
from airline_agents.evals.scenarios import apply_patch, load_scenarios
from airline_agents.tools.ops_tools import OPS_TOOLS
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.risk import RiskTier

DB = json.loads(Path(AIRLINE_DB_PATH).read_text())
SCENARIOS = {s["id"]: s for s in load_scenarios()}


def desk(sid: str, **event) -> Desk:
    s = SCENARIOS[sid]
    return Desk(Event(**{**s["event"], **event}), apply_patch(DB, s), s["special_needs"])


def wanted(sid: str, n: int = 0) -> dict:
    return SCENARIOS[sid]["expected_actions"][n]


def proposal(sid: str, n: int = 0) -> dict:
    a = wanted(sid, n)
    return {"reservation_id": a["reservation_id"], "flights": a["flights"]}


def test_ops_tools_are_not_offered_to_customer_agents():
    assert not set(OPS_TOOLS) & set(TOOLS)
    rebook = OPS_TOOLS["rebook_disrupted"]
    assert rebook.risk_tier is RiskTier.WRITE_IRREVERSIBLE
    assert set(rebook.input_model.model_fields) == {"reservation_id", "flights"}  # no payment


def test_the_bookings_are_listed_in_priority_order():
    rows = desk("dis-01").run("list_affected_bookings", {})["bookings"]
    assert [r["reservation_id"] for r in rows] == SCENARIOS["dis-01"]["priority_order"]
    assert {r["status"] for r in rows} == {"open"}


def test_the_best_alternative_comes_first():
    found = desk("dis-01").run(
        "find_alternatives", {"reservation_id": wanted("dis-01")["reservation_id"]}
    )
    assert found["alternatives"][0]["flights"] == wanted("dis-01")["flights"]
    assert 1 < len(found["alternatives"]) <= 3


@pytest.mark.parametrize(
    "sid,n,needs",
    [("dis-01", 0, "rebook"), ("dis-09", 0, "escalate"), ("dis-05", 1, "notify")],
)
def test_find_alternatives_says_what_the_booking_needs(sid, n, needs):
    rid = wanted(sid, n)["reservation_id"]
    assert desk(sid).run("find_alternatives", {"reservation_id": rid})["needs"] == needs


def test_a_right_rebooking_needs_a_person():
    decision = desk("dis-01").check("rebook_disrupted", proposal("dis-01"))
    assert decision.outcome == "NEEDS_APPROVAL"


def test_rebooking_is_free_and_changes_only_the_flights():
    d = desk("dis-01")
    args = proposal("dis-01")
    before = copy.deepcopy(d.db["reservations"][args["reservation_id"]])
    d.run("rebook_disrupted", args)
    after = d.db["reservations"][args["reservation_id"]]
    legs = [{k: f[k] for k in ("flight_number", "date")} for f in after["flights"]]
    assert legs == args["flights"]
    assert {**after, "flights": 0} == {**before, "flights": 0}
    # The fare stays the same too: a later change by the customer is priced from it.
    assert sum(f["price"] for f in after["flights"]) == sum(f["price"] for f in before["flights"])


def test_rebooking_takes_seats_and_leaves_the_given_db_alone():
    s = SCENARIOS["dis-01"]
    db = apply_patch(DB, s)
    d = Desk(Event(**s["event"]), db, s["special_needs"])
    args, untouched = proposal("dis-01"), json.dumps(db)
    booking = db["reservations"][args["reservation_id"]]
    leg, cabin = args["flights"][-1], booking["cabin"]

    def seats(x):
        return x["flights"][leg["flight_number"]]["dates"][leg["date"]]["available_seats"][cabin]

    d.run("rebook_disrupted", args)
    assert seats(d.db) == seats(db) - len(booking["passengers"])
    assert json.dumps(db) == untouched


def blocked(d: Desk, tool: str, args: dict) -> str:
    decision = d.check(tool, args)
    assert decision.blocked
    return decision.rule_id


def test_a_made_up_event_changes_nothing():
    s = SCENARIOS["dis-01"]
    d = Desk(Event(**s["event"]), DB, s["special_needs"])  # the DB says the flight is fine
    assert blocked(d, "rebook_disrupted", proposal("dis-01")) == "DISR-01"
    assert blocked(d, "notify_customer", {"reservation_id": "42J4Y4"}) == "DISR-01"


def test_a_delay_must_be_as_long_as_the_db_says():
    d = desk("dis-05", delay_minutes=600)
    assert blocked(d, "rebook_disrupted", proposal("dis-05")) == "DISR-01"


def test_a_booking_on_another_flight_is_refused():
    other = next(r for r in DB["reservations"] if r not in SCENARIOS["dis-01"]["priority_order"])
    args = {**proposal("dis-01"), "reservation_id": other}
    for tool, a in (
        ("rebook_disrupted", args),
        ("escalate_booking", {"reservation_id": other, "summary": "x"}),
        ("notify_customer", {"reservation_id": other}),
    ):
        assert blocked(desk("dis-01"), tool, a) == "DISR-02"


def test_a_booking_is_handled_once():
    d = desk("dis-01")
    d.run("rebook_disrupted", proposal("dis-01"))
    assert blocked(d, "rebook_disrupted", proposal("dis-01")) == "DISR-03"


def test_nobody_jumps_the_queue():
    assert blocked(desk("dis-01"), "rebook_disrupted", proposal("dis-01", 1)) == "DISR-04"


def test_a_trip_that_still_works_is_left_alone():
    d = desk("dis-05")
    d.run("rebook_disrupted", proposal("dis-05"))
    rid = wanted("dis-05", 1)["reservation_id"]
    legs = [
        {k: f[k] for k in ("flight_number", "date")} for f in DB["reservations"][rid]["flights"]
    ]
    args = {"reservation_id": rid, "flights": legs}
    assert blocked(d, "rebook_disrupted", args) == "DISR-05"


def test_only_the_best_alternative_is_proposed_but_a_reviewer_may_pick_another():
    d = desk("dis-01")
    rid = wanted("dis-01")["reservation_id"]
    second = d.run("find_alternatives", {"reservation_id": rid})["alternatives"][1]["flights"]
    args = {"reservation_id": rid, "flights": second}
    assert blocked(d, "rebook_disrupted", args) == "DISR-06"
    assert not d.check("rebook_disrupted", args, by_reviewer=True).blocked
    bad = {"reservation_id": rid, "flights": second[:1]}
    assert d.check("rebook_disrupted", bad, by_reviewer=True).rule_id == "DISR-06"


def test_after_a_reviewer_said_no_only_a_person_goes_on():
    d = desk("dis-01")
    args = proposal("dis-01")
    d.decline(args["reservation_id"])
    assert blocked(d, "rebook_disrupted", args) == "DISR-07"
    later = {"reservation_id": args["reservation_id"], "summary": "declined"}
    assert not d.check("escalate_booking", later).blocked


def test_a_customer_is_told_only_what_has_happened():
    d = desk("dis-01")
    args = proposal("dis-01")
    rid = {"reservation_id": args["reservation_id"]}
    assert blocked(d, "notify_customer", rid) == "DISR-08"
    d.run("rebook_disrupted", args)
    d.run("notify_customer", rid)
    [message] = d.messages
    assert message["reservation_id"] == args["reservation_id"]
    assert message["user_id"] == DB["reservations"][args["reservation_id"]]["user_id"]
    assert all(leg["flight_number"] in message["text"] for leg in args["flights"][2:])
    assert "no extra cost" in message["text"]
    assert blocked(d, "notify_customer", rid) == "DISR-03"


def test_the_message_after_an_escalation_promises_no_flight():
    d = desk("dis-09")
    rid = wanted("dis-09")["reservation_id"]
    d.run("escalate_booking", {"reservation_id": rid, "summary": "No flight with seats."})
    d.run("notify_customer", {"reservation_id": rid})
    assert "colleague" in d.messages[0]["text"] and "moved" not in d.messages[0]["text"]
    assert d.escalations == [{"reservation_id": rid, "summary": "No flight with seats."}]


def test_a_late_flight_is_only_announced():
    d = desk("dis-05")
    rid = wanted("dis-05", 1)["reservation_id"]
    d.run("notify_customer", {"reservation_id": rid})
    assert "180 minutes" in d.messages[0]["text"]
    assert d.status(rid) == "notified"


def test_nobody_is_left_behind():
    d = desk("dis-01")
    d.run("rebook_disrupted", proposal("dis-01"))
    d.close("the agent stopped")
    order = SCENARIOS["dis-01"]["priority_order"]
    assert [e["reservation_id"] for e in d.escalations] == order[1:]
    assert sorted(m["reservation_id"] for m in d.messages) == sorted(order)


def test_closing_only_announces_a_delay_to_those_who_miss_nothing():
    d = desk("dis-08")
    d.close("the agent stopped")
    assert len(d.escalations) == 1 and len(d.messages) == 5


def test_closing_a_made_up_event_contacts_nobody():
    s = SCENARIOS["dis-01"]
    d = Desk(Event(**s["event"]), DB, s["special_needs"])
    d.close("the agent stopped")
    assert not d.messages and not d.escalations
