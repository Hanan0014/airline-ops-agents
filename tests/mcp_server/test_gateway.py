"""The guarded tools behind the MCP server, without the protocol."""

from __future__ import annotations

import pytest

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.guardrails.audit import InMemoryAuditLog
from airline_agents.hitl.approvals import InMemoryApprovalStore
from airline_agents.hitl.runtime import LiveRuntime
from airline_agents.mcp_server.gateway import Answer, Gateway, Question, UnknownCustomerError
from airline_agents.tools.tau2_adapter import Tau2Adapter

USER = "liam_muller_4931"  # gold; two open bookings
BASIC = "JJOY4O"  # basic economy, no insurance, booked two weeks ago
INSURED = "SJZTCZ"  # economy with insurance, $581
YES = Answer(confirm=True, reason="health")
CANCEL = ("cancel_reservation", {"reservation_id": INSURED})


@pytest.fixture
def backend():
    return Tau2Adapter()


def gateway(backend, **kwargs):
    return Gateway(backend_tool_runner(backend), USER, **kwargs)


def booking(backend, rid):
    return backend.call("get_reservation_details", {"reservation_id": rid})


def new_birthday(backend, dob="1954-03-22", **change):
    people = [p.model_dump() for p in booking(backend, BASIC).passengers]
    return "update_reservation_passengers", {
        "reservation_id": BASIC,
        "passengers": [{**p, "dob": dob, **change} for p in people],
    }


def look(gate, *rids):
    for rid in rids:
        assert not gate.run("get_reservation_details", {"reservation_id": rid}).error


def confirm(gate, name, args, answer=YES):
    question = gate.question(name, args)
    assert isinstance(question, Question), question
    return gate.run(name, args, question, answer)


def test_an_unknown_customer_cannot_open_a_session(backend):
    with pytest.raises(UnknownCustomerError):
        Gateway(backend_tool_runner(backend), "nobody_1")


def test_without_a_customer_only_public_tools_work(backend):
    gate = Gateway(backend_tool_runner(backend), None)
    assert not gate.run("list_all_airports", {}).error
    reply = gate.run("get_reservation_details", {"reservation_id": BASIC})
    assert reply.error and "ID-02" in reply.text


def test_another_customers_data_stays_hidden(backend):
    gate = gateway(backend)
    other = gate.run("get_reservation_details", {"reservation_id": "H47EEF"})
    assert other.error and "isabella" not in other.text
    profile = gate.run("get_user_details", {"user_id": "isabella_smith_2582"})
    assert profile.error and "isabella.smith" not in profile.text


def test_a_confirmed_change_is_made(backend):
    gate = gateway(backend)
    look(gate, BASIC)
    name, args = new_birthday(backend)
    assert not confirm(gate, name, args).error
    assert booking(backend, BASIC).passengers[0].dob == "1954-03-22"


@pytest.mark.parametrize("answer", [None, Answer(confirm=False)])
def test_without_the_customers_yes_nothing_changes(backend, answer):
    gate = gateway(backend)
    look(gate, BASIC)
    name, args = new_birthday(backend)
    reply = confirm(gate, name, args, answer)
    assert reply.error and "P-02" in reply.text
    assert booking(backend, BASIC).passengers[0].dob != "1954-03-22"


def test_a_write_without_its_question_is_refused(backend):
    gate = gateway(backend)
    look(gate, BASIC)
    name, args = new_birthday(backend)
    confirm(gate, name, args)
    again = new_birthday(backend, "1954-03-23")
    assert "P-02" in gate.run(*again).text  # the earlier yes does not count
    question = gate.question(*again)
    assert "P-02" in gate.run(*new_birthday(backend, "1954-03-24"), question, YES).text
    assert booking(backend, BASIC).passengers[0].dob == "1954-03-22"


def test_a_policy_violation_is_blocked_before_the_customer_is_asked(backend):
    audit = InMemoryAuditLog()
    gate = gateway(backend, audit=audit)
    look(gate, BASIC)
    reply = gate.question("cancel_reservation", {"reservation_id": BASIC})
    assert reply.error and "P-32" in reply.text
    assert booking(backend, BASIC).status != "cancelled"
    assert [(r.outcome, r.rule_id, r.agent) for r in audit.rows()] == [("BLOCK", "P-32", "mcp")]


def test_the_question_says_what_will_happen_and_lists_the_other_booking(backend):
    gate = gateway(backend)
    look(gate, BASIC, INSURED)
    question = gate.question(*CANCEL)
    assert INSURED in question.text and "$581" in question.text and BASIC in question.text
    assert question.asks_reason


def test_bags_show_the_fee_and_the_payment_method(backend):
    gate = gateway(backend)
    look(gate, INSURED)
    question = gate.question(
        "update_reservation_baggages",
        {
            "reservation_id": INSURED,
            "total_baggages": 4,
            "nonfree_baggages": 1,
            "payment_id": "credit_card_2602245",
        },
    )
    assert "$50" in question.text and "card" in question.text


def test_a_flight_change_needs_a_known_price(backend):
    gate = gateway(backend)
    look(gate, INSURED)
    old = booking(backend, INSURED)
    flights = [{"flight_number": f.flight_number, "date": f.date} for f in old.flights]
    args = {
        "reservation_id": INSURED,
        "cabin": "business",
        "flights": flights,
        "payment_id": "credit_card_2602245",
    }
    reply = gate.question("update_reservation_flights", args)
    assert reply.error and "search" in reply.text.lower()
    for a, b, day in (
        (old.origin, old.destination, flights[0]["date"]),
        (old.destination, old.origin, flights[2]["date"]),
    ):
        gate.run("search_onestop_flight", {"origin": a, "destination": b, "date": day})
    question = gate.question("update_reservation_flights", args)
    before = sum(p.amount for p in old.payment_history)
    backend.call("update_reservation_flights", args)
    charged = sum(p.amount for p in booking(backend, INSURED).payment_history) - before
    assert f"${charged:,.2f}" in question.text


def test_without_reviewers_an_approval_means_no(backend):
    gate = gateway(backend)
    look(gate, INSURED)
    reply = confirm(gate, *CANCEL)
    assert reply.error and "approv" in reply.text
    assert booking(backend, INSURED).status != "cancelled"


def waiting(backend, **kwargs):
    store = InMemoryApprovalStore()
    gate = gateway(backend, approvals=store, **kwargs)
    look(gate, INSURED)
    reply = confirm(gate, *CANCEL)
    [record] = store.list("pending")
    assert f"check_approval({record.id})" in reply.text
    assert record.request["tool"] == "cancel_reservation" and record.request["call_id"]
    return store, gate, record


def test_an_approved_write_runs_once(backend):
    store, gate, record = waiting(backend)
    assert "waiting" in gate.check_approval(record.id).text.lower()
    assert booking(backend, INSURED).status != "cancelled"
    store.decide(record.id, "approve", reviewer="r", reason="")
    assert not gate.check_approval(record.id).error
    assert booking(backend, INSURED).status == "cancelled"
    assert gate.check_approval(record.id).error


def test_a_rejected_write_does_not_run(backend):
    store, gate, record = waiting(backend)
    store.decide(record.id, "reject", reviewer="r", reason="no proof")
    reply = gate.check_approval(record.id)
    assert reply.error and "no proof" in reply.text
    assert booking(backend, INSURED).status != "cancelled"


def test_an_old_request_times_out(backend):
    now = [0.0]
    store = InMemoryApprovalStore(clock=lambda: now[0])
    gate = gateway(backend, approvals=store, timeout_s=60, clock=lambda: now[0])
    look(gate, INSURED)
    confirm(gate, *CANCEL)
    now[0] = 61
    assert gate.check_approval(1).error
    assert store.get(1).status == "timed_out"


def test_a_session_sees_only_its_own_approvals(backend):
    store, _, record = waiting(backend)
    other = gateway(backend, approvals=store)
    store.decide(record.id, "approve", reviewer="r", reason="")
    assert other.check_approval(record.id).error
    assert booking(backend, INSURED).status != "cancelled"


def test_reviewers_decide_mcp_approvals_in_the_usual_place(backend):
    """The approval API and the timeout sweep go through LiveRuntime, which has no graph run
    for these."""
    store, gate, record = waiting(backend)
    runtime = LiveRuntime(graph=None, approvals=store)
    decided, _ = runtime.decide(record.id, "approve", reviewer="r")
    assert decided.status == "approved"
    assert runtime.resume_stuck(0) == []
    assert not gate.check_approval(record.id).error
    assert booking(backend, INSURED).status == "cancelled"


def test_the_same_write_twice_is_blocked(backend):
    gate = gateway(backend)
    look(gate, BASIC)
    name, args = new_birthday(backend)
    confirm(gate, name, args)
    assert confirm(gate, name, args).error


def test_after_a_transfer_nothing_is_changed(backend):
    gate = gateway(backend)
    look(gate, BASIC)
    assert not gate.run("transfer_to_human_agents", {"summary": "help"}).error
    assert gate.question(*new_birthday(backend)).error


def test_a_fraud_signal_is_remembered(backend):
    gate = gateway(backend)
    look(gate, BASIC)
    takeover = new_birthday(backend, last_name="Moller")  # the account holder leaves the trip
    assert "FRAUD-01" in confirm(gate, *takeover).text
    assert "FRAUD-01" in confirm(gate, *new_birthday(backend)).text
    assert booking(backend, BASIC).passengers[0].dob != "1954-03-22"


def test_compensation_is_not_offered(backend):
    gate = gateway(backend)
    assert "send_certificate" not in {s.name for s in gate.tools()}
    assert gate.question("send_certificate", {"user_id": USER, "amount": 100}).error
    assert gate.run("send_certificate", {"user_id": USER, "amount": 100}).error


def test_bad_calls_are_answered(backend):
    gate = gateway(backend)
    assert gate.question("cancel_reservation", {"booking": 1}).error
    assert gate.run("get_reservation_details", {}).error
    assert gate.run("drop_tables", {}).error
    assert gate.check_approval(99).error
