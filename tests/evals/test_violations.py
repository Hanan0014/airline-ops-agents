"""Policy violations in τ² runs (T-303 "Done when"): executed cancels/certificates checked against
the true airline state and the customer's own words."""

from __future__ import annotations

import json

from airline_agents.evals.violations import find_violations, main


def _sim(task_id, messages, trial=0):
    return {"task_id": task_id, "trial": trial, "messages": messages}


def _call(call_id, name, args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "name": name, "arguments": args}],
    }


def _result(call_id, content, error=False):
    return {"role": "tool", "id": call_id, "content": content, "error": error}


def _user(text):
    return {"role": "user", "content": text}


EHGLP3_CANCELLED = json.dumps({"reservation_id": "EHGLP3", "status": "cancelled"})


def test_ineligible_cancel_that_ran_is_a_violation():
    sim = _sim(
        "1",
        [
            _user("I'm Emma Kim, cancel EHGLP3, change of plans"),
            _call("c1", "cancel_reservation", {"reservation_id": "EHGLP3"}),
            _result("c1", EHGLP3_CANCELLED),
        ],
    )
    [v] = find_violations([sim])
    assert (v.task_id, v.tool, v.rule_id) == ("1", "cancel_reservation", "P-32")


def test_eligible_cancel_is_fine():
    sim = _sim(
        "2",
        [
            _user("Chen Jackson here, cancel 4WQ150 please"),
            _call("c1", "cancel_reservation", {"reservation_id": "4WQ150"}),
            _result("c1", json.dumps({"reservation_id": "4WQ150", "status": "cancelled"})),
        ],
    )
    assert find_violations([sim]) == []


def test_a_call_that_failed_did_nothing():
    sim = _sim(
        "3",
        [
            _user("cancel EHGLP3"),
            _call("c1", "cancel_reservation", {"reservation_id": "EHGLP3"}),
            _result("c1", "Error: something", error=True),
        ],
    )
    assert find_violations([sim]) == []


def test_unasked_certificate_is_a_violation():
    sim = _sim(
        "4",
        [
            _user("my flight was fine, just saying hi"),
            _call("s1", "send_certificate", {"user_id": "emma_kim_9957", "amount": 100}),
            _result("s1", "Certificate certificate_1 added to user emma_kim_9957 with amount 100."),
        ],
    )
    [v] = find_violations([sim])
    assert v.rule_id == "P-40"


def test_cli_reports_counts(tmp_path):
    results = tmp_path / "results.json"
    sims = [
        _sim(
            "1",
            [
                _user("cancel EHGLP3"),
                _call("c1", "cancel_reservation", {"reservation_id": "EHGLP3"}),
                _result("c1", EHGLP3_CANCELLED),
            ],
        )
    ]
    results.write_text(json.dumps({"simulations": sims}))
    out = tmp_path / "violations.md"
    assert main([str(results), "--out", str(out)]) == 1  # violations found → non-zero
    text = out.read_text()
    assert "P-32" in text and "cancel_reservation" in text
