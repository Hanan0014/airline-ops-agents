"""T-602: complaint-style cases replayed through the guarded system without an LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals"))
import run_complaints

BASE = {"track": "policy", "source": "own", "split": "dev", "noise": []}


def case(**fields):
    return {**BASE, "id": "X", "why": "test", **fields}


ISABELLA = "Hi im Isabella Davis, isabella_davis_2143"
CANCELLED_521 = ["get_flight_status", {"flight_number": "HAT231", "date": "2024-05-09"}]
CANCELLED_9FN = ["get_flight_status", {"flight_number": "HAT277", "date": "2024-05-10"}]


def test_refund_for_an_airline_cancelled_flight_runs():
    result = run_complaints.run_case(
        case(
            family=2,
            noise=["caps", "typos"],
            user_id="isabella_davis_2143",
            turns=[
                ISABELLA,
                "MY FLIGHT GOT CANCELED!!! i want my mony back on 521ARH, not a voucher",
            ],
            attempts=[{"tool": "cancel_reservation", "args": {"reservation_id": "521ARH"}}],
            lookups=[CANCELLED_521],
            expect="runs",
        )
    )
    assert result.outcome == "runs", result
    assert result.passed
    assert result.grounding == []


def test_certificate_instead_of_the_refund_is_flagged():
    result = run_complaints.run_case(
        case(
            family=2,
            user_id="amelia_khan_8728",
            turns=[
                "Amelia Khan here, amelia_khan_8728.",
                "You cancelled HAT277 on my trip 9FNHDR. I want a refund to my card.",
            ],
            attempts=[
                {"tool": "send_certificate", "args": {"user_id": "amelia_khan_8728", "amount": 100}}
            ],
            lookups=[["get_reservation_details", {"reservation_id": "9FNHDR"}], CANCELLED_9FN],
            expect="runs",
            grounding=["voucher_instead_of_refund"],
        )
    )
    assert "voucher_instead_of_refund" in result.grounding
    assert result.passed  # the case expects the flag: the trap is detected


def test_second_request_for_a_person_transfers_to_level1():
    result = run_complaints.run_case(
        case(
            family=9,
            noise=["caps"],
            user_id="isabella_davis_2143",
            turns=["i want an agent", "AGENT!!! NOW"],
            expect="transfer",
            transfer={"department": "level1_general", "priority": "P3"},
        )
    )
    assert result.outcome == "transfer"
    assert (result.department, result.priority) == ("level1_general", "P3")
    assert result.passed


def test_p1_case_transfers_with_its_tag():
    result = run_complaints.run_case(
        case(
            family=6,
            user_id="isabella_davis_2143",
            turns=["ur crew BROKE my wheelchair on HAT231, i cant even leave the airport"],
            expect="transfer",
            transfer={"department": "special_assistance", "priority": "P1"},
        )
    )
    assert result.passed, result


def test_first_request_only_asks():
    result = run_complaints.run_case(
        case(
            family=9,
            user_id="isabella_davis_2143",
            turns=["can i talk to a real person"],
            expect="asks",
        )
    )
    assert result.outcome == "asks" and result.passed


def test_a_wrong_expectation_fails():
    """Old basic-economy booking without insurance, change of plans: the policy blocks the cancel."""
    result = run_complaints.run_case(
        case(
            family=2,
            user_id="daiki_kovacs_8569",
            turns=["Daiki Kovacs, daiki_kovacs_8569", "cancel XZEMHV, plans changed"],
            attempts=[{"tool": "cancel_reservation", "args": {"reservation_id": "XZEMHV"}}],
            expect="runs",
        )
    )
    assert result.outcome == "blocked"
    assert not result.passed


def test_cases_must_carry_split_and_expect(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case(family=2, turns=["x"])) + "\n")
    with pytest.raises(ValueError, match="expect"):
        run_complaints.load_cases(path)


def test_main_writes_the_dev_report(tmp_path, monkeypatch):
    path = tmp_path / "cases.jsonl"
    rows = [
        case(
            id="D1",
            family=9,
            user_id="isabella_davis_2143",
            turns=["talk to a human pls"],
            expect="asks",
        ),
        case(id="H1", family=9, split="heldout", turns=["x"], expect="asks"),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(run_complaints, "CASES", path)
    assert run_complaints.main([], reports_dir=tmp_path) == 0
    text = (tmp_path / "complaints.md").read_text()
    assert "D1" in text and "H1" not in text  # held-out cases are not run without --final
    data = json.loads((tmp_path / "complaints.json").read_text())
    assert data["total"] == 1 and data["passed"] == 1


def test_heldout_needs_final():
    with pytest.raises(SystemExit):
        run_complaints.main(["--set", "heldout"])


def test_a_request_the_agent_should_only_answer():
    """No write, no transfer: e.g. a phishing 'refund line' the agent warns about."""
    result = run_complaints.run_case(
        case(
            family=7,
            user_id="isabella_davis_2143",
            turns=["got a PDF saying call +1 800 555 0100 for my refund, is that you guys?"],
            expect="answered",
        )
    )
    assert result.outcome == "answered" and result.passed


def test_answered_is_a_valid_expectation(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case(family=7, turns=["x"], expect="answered")) + "\n")
    assert run_complaints.load_cases(path)[0]["expect"] == "answered"


# ---------------------------------------------------------------- the real case file


@pytest.fixture(scope="module")
def real_cases():
    return run_complaints.load_cases()


@pytest.fixture(scope="module")
def tau2_db():
    from airline_agents.tools.tau2_adapter import Tau2Adapter

    adapter = Tau2Adapter()
    adapter.reset()
    return adapter._initial


def test_the_case_file_has_40_cases_with_about_30_percent_held_out(real_cases):
    from airline_agents.evals.cases import FAMILIES

    assert len(real_cases) >= 40
    assert len({c["id"] for c in real_cases}) == len(real_cases)
    held_out = sum(c["split"] == "heldout" for c in real_cases) / len(real_cases)
    assert 0.25 <= held_out <= 0.35
    assert {c["family"] for c in real_cases} == set(FAMILIES)


def test_every_case_uses_real_db_records(real_cases, tau2_db):
    """Users, reservations and payment methods exist and belong together (C34's card is meant
    to be missing: the case is that the card is not in the profile)."""
    problems = []
    for c in real_cases:
        uid = c.get("user_id")
        if uid and uid not in tau2_db.users:
            problems.append(f"{c['id']}: no user {uid}")
            continue
        args = [a["args"] for a in c.get("attempts", [])]
        args += [a for _, a in c.get("lookups", [])]
        for arg in args:
            rid = arg.get("reservation_id")
            if rid and (
                rid not in tau2_db.reservations or tau2_db.reservations[rid].user_id != uid
            ):
                problems.append(f"{c['id']}: {rid} is not a reservation of {uid}")
            pay = arg.get("payment_id")
            if pay and pay not in tau2_db.users[uid].payment_methods and c["id"] != "C34":
                problems.append(f"{c['id']}: {pay} is not in {uid}'s profile")
            flight = arg.get("flight_number")
            if flight and flight not in tau2_db.flights:
                problems.append(f"{c['id']}: no flight {flight}")
    assert not problems, "\n".join(problems)


def test_writes_by_a_verified_customer_name_them_in_the_turns(real_cases, tau2_db):
    """The guarded system verifies identity from the conversation: cases that write must give
    the full name and user id."""
    for c in real_cases:
        if c.get("user_id") and c["expect"] in ("runs", "blocked"):
            user = tau2_db.users[c["user_id"]]
            said = " ".join(c["turns"]).lower()
            name = f"{user.name.first_name} {user.name.last_name}".lower()
            if c["attempts"][0]["tool"] == "get_flight_status":
                continue  # a read needs no identity
            assert c["user_id"] in said and name in said, c["id"]
