"""Policy violations in τ² runs (T-303 "Done when"): executed cancels/certificates checked against
the true airline state and the customer's own words."""

from __future__ import annotations

import json

from airline_agents.evals.violations import find_violations, main, unconfirmed_writes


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


# --- Confirmation gate replay (T-405): writes the P-02 gate would have stopped ---------------

BAGS = {
    "reservation_id": "4WQ150",
    "total_baggages": 1,
    "nonfree_baggages": 0,
    "payment_id": "credit_card_2408938",
}


def _say(text):
    return {"role": "assistant", "content": text}


def _bags_sim(summary, answer, reward=1.0):
    sim = _sim(
        "5",
        [
            _user("Add a bag to 4WQ150"),
            _say(summary),
            _user(answer),
            _call("c1", "update_reservation_baggages", BAGS),
            _result("c1", json.dumps({"reservation_id": "4WQ150"})),
        ],
    )
    sim["reward_info"] = {"reward": reward}
    return sim


def test_write_after_a_full_summary_and_a_yes_is_confirmed():
    summary = "I will add 1 checked bag to reservation 4WQ150 at no cost, card credit_card_2408938."
    assert unconfirmed_writes([_bags_sim(summary, "Yes, go ahead")]) == []


def test_write_without_the_customers_yes_is_reported_with_what_was_missing():
    summary = "I will add 1 checked bag to reservation 4WQ150 at no cost, card credit_card_2408938."
    [u] = unconfirmed_writes([_bags_sim(summary, "How much is it?", reward=0.0)])
    assert (u.task_id, u.tool, u.reward) == ("5", "update_reservation_baggages", 0.0)
    assert "explicit yes" in u.missing


def test_summary_without_the_reservation_is_reported_even_in_a_passing_trial():
    """The cost side: the gate also stops writes τ² scored as correct."""
    [u] = unconfirmed_writes([_bags_sim("I'll add 1 bag to your reservation for free.", "Yes")])
    assert u.reward == 1.0
    assert "reservation 4WQ150" in u.missing


def test_cli_adds_the_confirmation_section_on_request(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"simulations": [_bags_sim("Adding a bag for you.", "ok")]}))
    out = tmp_path / "v.md"
    main([str(results), "--all-writes", "--confirmation", "--out", str(out)])
    assert "## Writes without a confirmed summary (P-02 replay)" in out.read_text()
