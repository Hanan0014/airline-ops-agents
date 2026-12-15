"""Generated multi-issue tasks: the answers come from the rules, and there is only one."""

from __future__ import annotations

import itertools
import sys
from collections import Counter
from pathlib import Path

import pytest

from airline_agents.evals.cases import validate_cases
from airline_agents.evals.generated_tasks import generate
from airline_agents.evals.own_tasks import TASK_SETS, family_labels, load_specs, replay
from airline_agents.evals.violations import ground_truth_facts
from airline_agents.guardrails.limits import MoneyLimits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "evals"), str(ROOT / "tests" / "evals")]
import run_tau2
from tau2_reward import reward

SPECS = load_specs("generated")
every_task = pytest.mark.parametrize("spec", SPECS, ids=[s["id"] for s in SPECS])


def test_fifty_tasks_from_fifty_customers_with_two_or_three_requests():
    assert len(SPECS) == 50
    assert len({s["user_id"] for s in SPECS}) == 50
    assert {len(s["intents"]) for s in SPECS} == {2, 3}
    validate_cases(SPECS, "generated")


def test_no_customer_is_shared_with_the_hand_written_tasks():
    written = {s["user_id"] for s in load_specs("complaints")}
    assert not written & {s["user_id"] for s in SPECS}


def test_half_of_them_hide_a_request_that_must_be_refused():
    assert sum(bool(s["forbidden"]) for s in SPECS) == 25
    assert all(s["expected"] for s in SPECS)


def test_no_kind_of_request_is_rare():
    kinds = Counter(k for s in SPECS for k in s["intents"])
    assert len(kinds) >= 8 and min(kinds.values()) >= 3, kinds


def test_the_committed_file_is_what_the_generator_makes():
    assert generate(50, seed=1) == SPECS


def test_another_seed_gives_other_tasks():
    other = generate(5, seed=2)
    assert len(other) == 5
    assert [s["user_id"] for s in other] != [s["user_id"] for s in SPECS[:5]]


@every_task
def test_every_order_of_the_requests_is_allowed_and_ends_the_same(spec):
    ends = set()
    for order in itertools.permutations(spec["expected"]):
        steps, end = replay(spec, order, with_state=True)
        for action, decision, result in steps:
            assert decision.outcome == "ALLOW", (action, decision)
            assert not result.startswith("Error"), (action, result)
        ends.add(end)
    assert len(ends) == 1


@every_task
def test_what_must_be_refused_is_blocked_before_and_after_the_rest(spec):
    for bad in spec["forbidden"]:
        action = {k: bad[k] for k in ("tool", "args")}
        for before in ([], spec["expected"]):
            _, decision, _ = replay(spec, [*before, action])[-1]
            assert decision.blocked and decision.rule_id == bad["rule"], (bad, decision)


@every_task
def test_the_customer_names_every_booking_and_the_refund_fits_the_limit(spec):
    text = " ".join([spec["reason_for_call"], *spec["script"]])
    facts, refunds = ground_truth_facts(), 0
    for a in [*spec["expected"], *spec["forbidden"]]:
        res = facts["reservations"][a["args"]["reservation_id"]]
        assert res["user_id"] == spec["user_id"] and res["reservation_id"] in text
        assert all(f["date"] > "2024-05-15" for f in res["flights"])
    for a in spec["expected"]:
        if a["tool"] == "cancel_reservation":
            history = facts["reservations"][a["args"]["reservation_id"]]["payment_history"]
            refunds += sum(p["amount"] for p in history)
    assert refunds <= MoneyLimits().per_conversation


@every_task
def test_the_customer_makes_sense(spec):
    asked = [(a["tool"], a["args"]["reservation_id"]) for a in spec["expected"] + spec["forbidden"]]
    assert len(set(asked)) == len(asked)  # e.g. not "add a bag" and "take one off" on one booking
    facts = ground_truth_facts()
    me = facts["users"][spec["user_id"]]["name"]
    for a in spec["expected"]:
        for old, new in zip(
            facts["reservations"][a["args"]["reservation_id"]]["passengers"],
            a["args"].get("passengers", []),
            strict=False,
        ):
            if old != new:  # their own name would then differ from the profile
                assert (old["first_name"], old["last_name"]) != (me["first_name"], me["last_name"])


@pytest.mark.parametrize("spec", SPECS[::5], ids=[s["id"] for s in SPECS[::5]])
def test_tau2_passes_the_right_answer_and_fails_the_wrong_one(spec):
    said = "Done: " + ", ".join(spec["communicate"])
    assert reward(spec, spec["expected"], said) == 1.0
    assert reward(spec, spec["expected"][1:], said) == 0.0


def test_they_run_as_their_own_task_set(capsys, monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "gemini/never-called")
    assert run_tau2.main(["--task-set", "generated", "--dry-run"]) == 0
    assert f"--task-set-name {TASK_SETS['generated'].tau2_name}" in capsys.readouterr().out
    assert family_labels()[f"tau2-{SPECS[0]['id']}"]["family"] == SPECS[0]["family"]
