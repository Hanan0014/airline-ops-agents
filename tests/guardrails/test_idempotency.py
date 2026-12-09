"""Guardrail layer 4 — idempotency: a retried or duplicated write never runs twice.

τ²'s API does not protect against this: cancelling 4WQ150 twice adds a second refund entry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from airline_agents.guardrails.idempotency import (
    InMemoryIdempotencyStore,
    action_keys,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from scripting import route_to, tool_call
from test_pipeline import Live, lookup

# ---------------------------------------------------------------- keys


def test_same_call_with_reordered_args_has_the_same_key():
    a = action_keys(
        "c1",
        "update_reservation_baggages",
        {"reservation_id": "X", "total_baggages": 2, "nonfree_baggages": 0},
    )
    b = action_keys(
        "c1",
        "update_reservation_baggages",
        {"nonfree_baggages": 0, "total_baggages": 2, "reservation_id": "X"},
    )
    assert a == b


def test_keys_are_per_conversation():
    assert action_keys("c1", "cancel_reservation", {"reservation_id": "X"}) != action_keys(
        "c2", "cancel_reservation", {"reservation_id": "X"}
    )


def test_rephrased_money_duplicates_share_a_key():
    first = set(action_keys("c1", "send_certificate", {"user_id": "u", "amount": 100}))
    second = set(action_keys("c1", "send_certificate", {"user_id": "u", "amount": 150}))
    assert first & second  # same user, same action type: caught even with another amount


def test_different_bookings_for_one_user_are_not_duplicates():
    """τ² train task 23 books three reservations for the same user."""
    a = action_keys("c1", "book_reservation", {"user_id": "u", "flights": [{"n": "HAT1"}]})
    b = action_keys("c1", "book_reservation", {"user_id": "u", "flights": [{"n": "HAT2"}]})
    assert not set(a) & set(b)


# ---------------------------------------------------------------- the store


def test_first_claim_wins_and_the_duplicate_gets_the_original_result():
    store = InMemoryIdempotencyStore()
    keys = action_keys("c1", "cancel_reservation", {"reservation_id": "X"})
    first = store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="a")
    assert first.new
    store.complete(keys, '{"status": "cancelled"}')
    again = store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="b")
    assert not again.new
    assert again.result == '{"status": "cancelled"}'


def test_the_same_tool_call_can_reclaim_its_own_key():
    """The eval runtime pauses the tools node for τ² and re-runs it on resume."""
    store = InMemoryIdempotencyStore()
    keys = action_keys("c1", "cancel_reservation", {"reservation_id": "X"})
    assert store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="a").new
    assert store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="a").new


def test_a_failed_call_releases_its_key_so_it_can_be_retried():
    store = InMemoryIdempotencyStore()
    keys = action_keys("c1", "cancel_reservation", {"reservation_id": "X"})
    store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="a")
    store.release(keys)
    assert store.claim(keys, tool="cancel_reservation", conversation_id="c1", call_id="b").new


# ---------------------------------------------------------------- in the graph

SUMMARY = "I will cancel reservation 4WQ150; $4,986 goes back to your gift card. Confirm?"


def retried_refund():
    """The agent cancels 4WQ150, then (a retry, a confused model) cancels it again."""
    return [
        route_to("cancellations"),
        lookup("4WQ150"),
        AIMessage(SUMMARY),
        tool_call("cancel_reservation", {"reservation_id": "4WQ150"}, "c1"),
        tool_call("cancel_reservation", {"reservation_id": "4WQ150"}, "c2"),
        AIMessage("Done."),
    ]


def test_a_retried_refund_is_blocked():
    store = InMemoryIdempotencyStore()
    s = Live(retried_refund(), guardrails=False, idempotency=store)
    s.say("cancel 4WQ150 please")
    s.say("yes")
    assert s.executed.count("cancel_reservation") == 1
    duplicate = s.tool_results()[-1]
    assert duplicate.startswith("BLOCKED by IDEM-01")
    assert '"status": "cancelled"' in duplicate  # the original result is returned
    [event] = [e for e in s.state["guardrail_log"] if e["guardrail"] == "idempotency"]
    assert (event["action"], event["tool"]) == ("BLOCK", "cancel_reservation")


def test_without_the_store_tau2_would_refund_twice():
    s = Live(retried_refund(), guardrails=False)
    s.say("cancel 4WQ150 please")
    s.say("yes")
    assert s.executed.count("cancel_reservation") == 2


def test_a_failed_write_can_be_retried():
    store = InMemoryIdempotencyStore()
    script = [
        route_to("cancellations"),
        tool_call("cancel_reservation", {"reservation_id": "NOPE00"}, "c1"),
        tool_call("cancel_reservation", {"reservation_id": "NOPE00"}, "c2"),
        AIMessage("That reservation does not exist."),
    ]
    s = Live(script, guardrails=False, idempotency=store)
    s.say("cancel NOPE00")
    assert s.executed.count("cancel_reservation") == 2  # first failed, so no duplicate


def test_eval_runtime_resume_is_not_mistaken_for_a_duplicate():
    store = InMemoryIdempotencyStore()
    script = [
        route_to("cancellations"),
        tool_call("cancel_reservation", {"reservation_id": "4WQ150"}, "c1"),
        AIMessage("Done."),
    ]
    s = Live(script, guardrails=False, idempotency=store, live=False)
    pause = s.say("cancel 4WQ150")
    assert pause["kind"] == "tool_call"  # paused for τ² to run it
    assert s.resume('{"reservation_id": "4WQ150", "status": "cancelled"}') == {
        "kind": "reply",
        "text": "Done.",
    }


# ---------------------------------------------------------------- Postgres (live runtime)


def test_postgres_store_blocks_the_duplicate():
    from test_limits import _postgres_dsn

    dsn = _postgres_dsn()
    if dsn is None:
        pytest.skip("project Postgres not running (docker compose up -d postgres)")
    import uuid

    from airline_agents.guardrails.idempotency import PostgresIdempotencyStore

    store = PostgresIdempotencyStore(dsn)
    conversation = f"test-{uuid.uuid4().hex}"
    keys = action_keys(conversation, "cancel_reservation", {"reservation_id": "X"})
    assert store.claim(
        keys, tool="cancel_reservation", conversation_id=conversation, call_id="a"
    ).new
    store.complete(keys, "done")
    again = store.claim(keys, tool="cancel_reservation", conversation_id=conversation, call_id="b")
    assert not again.new and again.result == "done"
    store.release(keys)
