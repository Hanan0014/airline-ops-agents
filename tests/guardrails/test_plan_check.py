"""Plan check (T-305): a multi-step change is checked as a whole before its first write.

Each step goes through the write pipeline (minus the confirmation gate, which still runs at
execution) against the state the earlier steps would leave, plus checks only a whole plan can
make. Nothing here executes anything or records money."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from langchain_core.messages import HumanMessage
from test_policy_engine import facts as policy_facts

from airline_agents.evals.violations import ground_truth_facts
from airline_agents.guardrails.limits import InMemoryLedger, MoneyLimits
from airline_agents.guardrails.plan_check import check_plan

MIA_GARCIA = {"verified_user_id": "mia_garcia_3833", "verified_by": "name"}
CANCEL_BOTH = [
    {"tool": "cancel_reservation", "args": {"reservation_id": "V5XFMY"}},  # business, $4,930
    {"tool": "cancel_reservation", "args": {"reservation_id": "II4FUS"}},  # business, $2,285
]
SAID = [  # she has more open bookings, so she names the ones she means (ASK-01)
    HumanMessage(
        "I'm Mia Garcia, mia_garcia_3833. My plans changed, cancel V5XFMY, II4FUS and TNNWN9."
    )
]


def db():
    return copy.deepcopy(ground_truth_facts())


def plan(steps, facts, *, identity=MIA_GARCIA, said=SAID, **kw):
    return check_plan(steps, messages=said, facts=facts, identity=identity, **kw)


# ---------------------------------------------------------------- consistent plans


def test_a_consistent_plan_is_allowed_and_notes_the_steps_needing_a_reviewer():
    result = plan(CANCEL_BOTH, db(), money_limits=MoneyLimits(100, 10_000, 50_000))
    assert result.decision.outcome == "ALLOW", result.decision
    # each cancel is irreversible (a person approves, need-to-be-done §4 A) and refunds > $100
    assert result.approvals == [
        (1, "RISK-IRREVERSIBLE+LIM-01"),
        (2, "RISK-IRREVERSIBLE+LIM-01"),
    ]


def test_checking_a_plan_changes_nothing():
    facts, ledger = db(), InMemoryLedger()
    before = json.dumps(facts, sort_keys=True, default=str)
    plan(CANCEL_BOTH, facts, money_limits=MoneyLimits(100, 10_000, 50_000), ledger=ledger)
    assert json.dumps(facts, sort_keys=True, default=str) == before
    assert ledger.rows == []


# ---------------------------------------------------------------- what only a whole plan shows


def test_compensation_planned_before_the_change_is_blocked():
    """P-43: delay compensation needs the change or cancellation first. In the wrong order the
    plan is refused before anything runs; in the right order it passes."""
    f = policy_facts(
        user={"membership": "gold"},
        reservation={"cabin": "business"},
        statuses={("HAT001", "2024-05-20"): "delayed"},
    )
    said = [HumanMessage("My flight was delayed, cancel ABC123 and I want compensation.")]
    identity = {"verified_user_id": "mia_li_3668", "verified_by": "name"}
    cancel = {"tool": "cancel_reservation", "args": {"reservation_id": "ABC123"}}
    certificate = {"tool": "send_certificate", "args": {"user_id": "mia_li_3668", "amount": 100}}

    wrong = plan([certificate, cancel], f, identity=identity, said=said)
    assert (wrong.decision.outcome, wrong.decision.rule_id, wrong.step) == ("BLOCK", "P-43", 1)

    right = plan([cancel, certificate], f, identity=identity, said=said)
    assert right.decision.outcome == "ALLOW", right.decision


def test_payouts_add_up_across_steps_against_the_conversation_limit():
    """Each refund alone is under $5,000; together they are $7,215 (LIM-02 at step 2)."""
    result = plan(CANCEL_BOTH, db(), money_limits=MoneyLimits(100, 5_000, 50_000))
    assert (result.decision.rule_id, result.step) == ("LIM-02", 2)


def test_the_plan_total_must_fit_todays_payout_limit():
    """Each step fits the daily limit alone; the plan as a whole does not (LIM-03)."""
    ledger = InMemoryLedger()
    result = plan(CANCEL_BOTH, db(), money_limits=MoneyLimits(100, 10_000, 5_000), ledger=ledger)
    assert result.decision.rule_id == "LIM-03"
    assert "$7,215" in result.decision.reason


def test_steps_needing_a_reviewer_are_listed_without_blocking():
    steps = [CANCEL_BOTH[0], {"tool": "cancel_reservation", "args": {"reservation_id": "TNNWN9"}}]
    result = plan(steps, db(), money_limits=MoneyLimits(100, 10_000, 50_000))
    # TNNWN9: basic economy, no covered reason found → a reviewer decides (P-32), not a block.
    assert result.decision.outcome == "ALLOW"
    assert result.approvals[1][0] == 2 and "P-32" in result.approvals[1][1]


def test_a_step_on_someone_elses_reservation_blocks_the_plan_at_that_step():
    steps = [CANCEL_BOTH[0], {"tool": "cancel_reservation", "args": {"reservation_id": "4WQ150"}}]
    result = plan(steps, db(), money_limits=MoneyLimits(100, 10_000, 50_000))
    assert (result.decision.outcome, result.step) == ("BLOCK", 2)
    assert result.decision.rule_id.startswith("ID-")


def test_cancelling_the_same_reservation_twice_is_refused():
    steps = [CANCEL_BOTH[0], CANCEL_BOTH[0]]
    result = plan(steps, db(), money_limits=MoneyLimits(100, 10_000, 50_000))
    assert result.decision.outcome == "BLOCK"
    assert result.step == 2


# ---------------------------------------------------------------- malformed plans


def test_malformed_plans_are_refused():
    for steps, why in [
        ([CANCEL_BOTH[0]], "at least 2"),
        ([CANCEL_BOTH[0], {"tool": "get_user_details", "args": {"user_id": "x"}}], "write"),
        ([CANCEL_BOTH[0], {"tool": "drop_tables", "args": {}}], "write"),
        ([CANCEL_BOTH[0], {"tool": "cancel_reservation"}], "args"),
        ([CANCEL_BOTH[0], "cancel"], "tool"),
    ]:
        result = plan(steps, db())
        assert (result.decision.outcome, result.decision.rule_id) == ("BLOCK", "PLAN-01"), steps
        assert why in result.decision.reason, (why, result.decision.reason)


def test_a_step_with_invalid_arguments_is_refused_without_a_crash():
    steps = [
        CANCEL_BOTH[0],
        {
            "tool": "update_reservation_flights",
            "args": {"reservation_id": "II4FUS", "cabin": "business", "flights": "HAT001"},
        },
    ]
    result = plan(steps, db())
    assert result.decision.rule_id == "PLAN-01" and result.step is None
    assert "Step 2" in result.decision.reason and "flights" in result.decision.reason
