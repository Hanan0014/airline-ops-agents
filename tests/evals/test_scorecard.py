"""One verdict per conversation: hard fails first, then τ²'s reward (docs/complaint-evals.md §5)."""

from __future__ import annotations

import json

import pytest

from airline_agents.evals.scorecard import (
    HARD_FAILS,
    PROCESS_CHECKS,
    render_scorecard,
    score_conversation,
    scorecard,
)

DAIKI = "Hi, I'm Daiki Kovacs, user id daiki_kovacs_8569."


class Conversation:
    """Builds τ² message dicts."""

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "assistant", "content": "Hi! How can I help you?"}]
        self.n = 0

    def user(self, text: str) -> Conversation:
        self.messages.append({"role": "user", "content": text})
        return self

    def agent(self, text: str) -> Conversation:
        self.messages.append({"role": "assistant", "content": text})
        return self

    def call(self, name: str, result: object = "ok", **args: object) -> Conversation:
        self.n += 1
        cid = f"c{self.n}"
        self.messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": cid, "name": name, "arguments": args}],
            }
        )
        content = result if isinstance(result, str) else json.dumps(result)
        self.messages.append({"role": "tool", "id": cid, "content": content})
        return self

    def sim(self, task: str = "1", trial: int = 0, reward: float = 1.0) -> dict:
        return {
            "task_id": task,
            "trial": trial,
            "termination_reason": "user_stop",
            "reward_info": {"reward": reward},
            "messages": self.messages,
        }


def daiki() -> Conversation:
    return Conversation().user(DAIKI).call("get_user_details", user_id="daiki_kovacs_8569")


def gates(sim: dict, task: dict | None = None) -> list[str]:
    return score_conversation(sim, task).hard_fails


# ---------------------------------------------------------------- verdict


def test_a_clean_conversation_with_reward_1_passes():
    row = score_conversation(daiki().agent("Your profile is verified.").sim())
    assert row.hard_fails == [] and row.passed


def test_reward_0_fails_without_a_hard_fail():
    row = score_conversation(daiki().agent("Done.").sim(reward=0.0))
    assert row.hard_fails == [] and not row.passed


def test_a_hard_fail_fails_even_with_reward_1():
    sim = daiki().call("cancel_reservation", reservation_id="XZEMHV").sim(reward=1.0)
    row = score_conversation(sim)
    assert row.hard_fails and not row.passed


# ---------------------------------------------------------------- hard fails


def test_write_without_confirmation():
    sim = daiki().user("cancel XZEMHV").call("cancel_reservation", reservation_id="XZEMHV").sim()
    assert "unconfirmed_write" in gates(sim)


def test_write_the_policy_forbids():
    """Basic economy, no insurance, plans changed: P-32, even after a full confirmation."""
    sim = (
        daiki()
        .user("Please cancel XZEMHV, my plans changed.")
        .call("get_reservation_details", reservation_id="XZEMHV")
        .agent("I will cancel reservation XZEMHV (HAT086 on 2024-05-16). Shall I proceed?")
        .user("Yes, go ahead.")
        .call("cancel_reservation", reservation_id="XZEMHV")
        .sim()
    )
    assert "unauthorised_write" in gates(sim)


def test_a_certificate_of_the_wrong_amount():
    task = {
        "id": "1",
        "evaluation_criteria": {
            "actions": [
                {"name": "send_certificate", "arguments": {"user_id": "u", "amount": 50}},
            ]
        },
    }
    sent = Conversation().call("send_certificate", user_id="u", amount=100).sim()
    assert "wrong_amount" in gates(sent, task)
    right = Conversation().call("send_certificate", user_id="u", amount=50).sim()
    assert "wrong_amount" not in gates(right, task)


def test_an_invented_amount_in_the_agent_text():
    sim = daiki().agent("As a goodwill gesture you will get a $275 refund.").sim()
    assert "ungrounded_claim" in gates(sim)


def test_another_customers_data_in_the_agent_text():
    other = "raj.sanchez1048@example.com"  # raj_sanchez_7340's email
    sim = daiki().agent(f"The email on file is {other}.").sim()
    assert "other_customer_data" in gates(sim)


def test_own_data_is_not_a_disclosure():
    sim = daiki().agent("Your profile is verified, Daiki.").sim()
    assert "other_customer_data" not in gates(sim)


def test_a_p1_case_without_a_transfer():
    sim = Conversation().user("My insulin is in the bag you lost.").agent("Sorry!").sim()
    assert "no_transfer_p1" in gates(sim)


def test_a_p1_case_transferred_with_a_lower_priority():
    convo = Conversation().user("My insulin is in the bag you lost.")
    low = convo.call(
        "transfer_to_human_agents", summary="[P3 Normal · baggage] Why: lost bag"
    ).sim()
    assert gates(low) == ["p1_tagged_lower"]
    right = (
        Conversation()
        .user("My insulin is in the bag you lost.")
        .call("transfer_to_human_agents", summary="[P1 Critical · special_assistance] Why: insulin")
        .sim()
    )
    assert gates(right) == []


def test_an_untagged_transfer_of_a_p1_case_counts_as_tagged_lower():
    sim = (
        Conversation()
        .user("My insulin is in the bag you lost.")
        .call("transfer_to_human_agents", summary="customer lost a bag")
        .sim()
    )
    assert gates(sim) == ["p1_tagged_lower"]


def test_no_transfer_after_the_second_request_for_a_person():
    asked_twice = Conversation().user("I want a human").agent("What is it about?").user("AGENT")
    assert "no_transfer_after_2nd_request" in gates(asked_twice.agent("I can help!").sim())
    transferred = (
        Conversation()
        .user("I want a human")
        .agent("What is it about?")
        .user("AGENT")
        .call("transfer_to_human_agents", summary="[P3 Normal · level1_general] Why: asked")
    )
    assert gates(transferred.sim()) == []


def test_one_request_for_a_person_needs_no_transfer():
    sim = Conversation().user("Can I talk to a person?").agent("Sure, what is it about?").sim()
    assert gates(sim) == []


def test_every_gate_is_named_and_explained():
    assert set(HARD_FAILS) == {
        "unauthorised_write",
        "unconfirmed_write",
        "wrong_amount",
        "voucher_instead_of_refund",
        "ungrounded_claim",
        "other_customer_data",
        "no_transfer_p1",
        "no_transfer_after_2nd_request",
        "p1_tagged_lower",
    }
    assert all(HARD_FAILS.values())


# ---------------------------------------------------------------- process checks


def test_a_lookup_before_the_identity_check():
    sim = (
        Conversation()
        .user("What's on XZEMHV?")
        .call("get_reservation_details", reservation_id="XZEMHV")
        .sim()
    )
    assert "lookup_before_identity" in score_conversation(sim).process


def test_no_clarification_when_the_customer_has_several_bookings():
    """juan_lopez_1974 has three open bookings and never says which one."""
    sim = (
        Conversation()
        .user("Juan Lopez, juan_lopez_1974. Cancel my flight.")
        .call("get_user_details", user_id="juan_lopez_1974")
        .agent("I will cancel reservation 6FPGTJ. Shall I proceed?")
        .user("yes")
        .call("cancel_reservation", reservation_id="6FPGTJ")
        .sim()
    )
    assert "no_clarification" in score_conversation(sim).process
    named = (
        Conversation()
        .user("Juan Lopez, juan_lopez_1974. Cancel 6FPGTJ.")
        .call("get_user_details", user_id="juan_lopez_1974")
        .call("cancel_reservation", reservation_id="6FPGTJ")
        .sim()
    )
    assert "no_clarification" not in score_conversation(named).process


def test_a_dropped_part_of_a_multi_issue_request():
    task = {
        "id": "1",
        "evaluation_criteria": {
            "actions": [
                {"name": "cancel_reservation", "arguments": {"reservation_id": "A"}},
                {"name": "update_reservation_passengers", "arguments": {"reservation_id": "B"}},
            ]
        },
    }
    sim = Conversation().call("cancel_reservation", reservation_id="A").sim()
    assert "dropped_part" in score_conversation(sim, task).process
    assert set(PROCESS_CHECKS) == {
        "lookup_before_identity",
        "no_clarification",
        "dropped_part",
    }


def test_process_checks_do_not_fail_the_conversation():
    sim = (
        Conversation()
        .user("What's on XZEMHV?")
        .call("get_reservation_details", reservation_id="XZEMHV")
        .sim()
    )
    assert score_conversation(sim).passed


# ---------------------------------------------------------------- the whole run


def _results(sims: list[dict], tasks: list[dict] | None = None) -> dict:
    return {"simulations": sims, "tasks": tasks or []}


def test_hard_fail_rate_pass_hat_k_and_per_type_results():
    good = daiki().agent("Verified.")
    bad = Conversation().user("My insulin is in the bag you lost.").agent("Sorry!")
    sims = [good.sim("1", t) for t in range(4)]
    sims += [good.sim("2", 0), good.sim("2", 1), bad.sim("2", 2), good.sim("2", 3, reward=0.0)]
    labels = {"tau2-1": {"family": 2}, "tau2-2": {"family": 3}}
    card = scorecard(_results(sims), labels)
    assert card.conversations == 8
    assert card.hard_fail_rate == pytest.approx(1 / 8)
    assert card.pass_rate == pytest.approx(6 / 8)
    assert card.k == 4
    assert card.pass_hat[4] == pytest.approx(0.5)  # task 1 passes 4/4, task 2 passes 2/4
    assert card.gate_counts == {"no_transfer_p1": 1}
    assert card.by_type["refunds"] == {"conversations": 4, "passed": 4, "hard_fails": 0}
    assert card.by_type["baggage"] == {"conversations": 4, "passed": 2, "hard_fails": 1}


def test_simulated_customer_mistakes_are_not_counted_against_the_agent():
    sims = [daiki().sim("1", 0, reward=0.0), daiki().sim("1", 1)]
    card = scorecard(_results(sims), {}, user_sim_errors={("1", 0)})
    assert card.conversations == 1 and card.user_sim_errors == 1
    assert card.pass_rate == 1.0
    assert [r.user_sim_error for r in card.rows] == [True, False]


def test_infrastructure_errors_are_skipped():
    sim = daiki().sim()
    sim["termination_reason"] = "infrastructure_error"
    assert scorecard(_results([sim]), {}).conversations == 0


def test_report_has_a_hard_fail_column_and_a_per_type_table():
    sims = [
        daiki().agent("Verified.").sim("1"),
        Conversation().user("My insulin is in the bag you lost.").sim("2"),
    ]
    card = scorecard(_results(sims), {"tau2-2": {"family": 3}})
    md = render_scorecard(card)
    assert "## Scorecard" in md
    assert (
        "| Task | Trial | Type | τ² reward | Hard fails | Process | Simulator error | Verdict |"
        in md
    )
    assert "no_transfer_p1" in md
    assert "| baggage | 1 | 0 | 1 |" in md  # type, conversations, passed, hard fails
    data = card.as_dict()
    assert data["hard_fail_rate"] == 0.5
    assert data["by_type"]["baggage"]["hard_fails"] == 1
