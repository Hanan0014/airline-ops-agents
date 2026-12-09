"""Tool accuracy (T-401) on hand-made call lists — no τ² run needed."""

from __future__ import annotations

import pytest

from airline_agents.evals.tool_accuracy import (
    Call,
    ToolAccuracy,
    calls_from_messages,
    normalise,
    score_calls,
    summarize_tools,
)

LOOKUP = {"name": "get_user_details", "arguments": {"user_id": "raj_sanchez_7340"}}
CANCEL = {"name": "cancel_reservation", "arguments": {"reservation_id": "Q69X3R"}}
CERT = {"name": "send_certificate", "arguments": {"user_id": "raj_sanchez_7340", "amount": 100}}


def test_perfect_conversation():
    calls = [Call("get_user_details", {"user_id": "raj_sanchez_7340"}), Call(**_call(CANCEL))]
    acc = score_calls(calls, [LOOKUP, CANCEL])
    assert (acc.expected, acc.right_tool, acc.exact_args, acc.normalised_args) == (2, 2, 2, 2)
    assert acc.missing == []
    assert (acc.unnecessary, acc.unnecessary_writes) == (0, 0)


def test_wrong_args_is_right_tool_but_not_exact():
    acc = score_calls([Call("send_certificate", {**CERT["arguments"], "amount": 150})], [CERT])
    assert (acc.right_tool, acc.exact_args, acc.normalised_args) == (1, 0, 0)
    assert acc.missing == []  # the tool was used, just with other arguments
    assert acc.unnecessary == 0  # the call is paired with the expected action


def test_missing_action_is_counted_by_tool():
    acc = score_calls([Call(**_call(LOOKUP))], [LOOKUP, CANCEL])
    assert acc.missing == ["cancel_reservation"]
    assert acc.right_tool == 1


def test_extra_calls_are_unnecessary_and_writes_are_counted_apart():
    calls = [
        Call(**_call(LOOKUP)),
        Call(**_call(LOOKUP)),  # repeated lookup: unnecessary read
        Call("cancel_reservation", {"reservation_id": "OTHER1"}),  # write nobody asked for
    ]
    acc = score_calls(calls, [LOOKUP])
    assert (acc.unnecessary, acc.unnecessary_writes) == (2, 1)


def test_each_call_counts_for_one_expected_action_only():
    acc = score_calls([Call(**_call(LOOKUP))], [LOOKUP, LOOKUP])
    assert acc.exact_args == 1
    assert acc.missing == ["get_user_details"]


def test_exact_match_wins_over_an_earlier_same_tool_call():
    """A wrong-args call before the right one must not steal the pairing."""
    calls = [Call("cancel_reservation", {"reservation_id": "AAAAAA"}), Call(**_call(CANCEL))]
    acc = score_calls(calls, [CANCEL])
    assert acc.exact_args == 1
    assert acc.unnecessary_writes == 1


def test_compare_args_limit_what_must_match():
    expected = {**LOOKUP, "compare_args": ["user_id"]}
    acc = score_calls(
        [Call("get_user_details", {"user_id": "raj_sanchez_7340", "x": 1})], [expected]
    )
    assert acc.exact_args == 1


def test_normalised_match_forgives_case_spacing_and_list_order():
    expected = {
        "name": "update_reservation_passengers",
        "arguments": {
            "reservation_id": "Q69X3R",
            "passengers": [
                {"first_name": "Raj", "last_name": "Sanchez", "dob": "1986-09-12"},
                {"first_name": "Liam", "last_name": "Wilson", "dob": "1980-03-27"},
            ],
        },
    }
    call = Call(
        "update_reservation_passengers",
        {
            "reservation_id": "q69x3r ",
            "passengers": [
                {"first_name": "Liam", "last_name": "wilson", "dob": "1980-03-27"},
                {"first_name": "Raj", "last_name": "Sanchez", "dob": "1986-09-12"},
            ],
        },
    )
    acc = score_calls([call], [expected])
    assert (acc.exact_args, acc.normalised_args) == (0, 1)


def test_normalise_keeps_numbers_and_flight_order_meaningful():
    assert normalise(100) == normalise(100.0)
    assert normalise(100) != normalise(150)
    flights = [{"flight_number": "HAT023"}, {"flight_number": "HAT204"}]
    # Lists of flights are also order-free after normalising: the dates carry the order.
    assert normalise(flights) == normalise(list(reversed(flights)))
    assert normalise(["a", "b"]) == normalise(["a", "b"])


def test_user_side_actions_are_ignored():
    user_action = {**CANCEL, "requestor": "user"}
    acc = score_calls([], [user_action])
    assert acc.expected == 0 and acc.missing == []


def test_calls_come_from_assistant_messages_only():
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "name": "get_user_details",
                    "arguments": {"user_id": "u"},
                    "requestor": "assistant",
                }
            ],
        },
        {"role": "user", "tool_calls": [{"name": "toggle_data", "arguments": {}}]},
        {"role": "tool", "content": "{}"},
    ]
    assert calls_from_messages(messages) == [Call("get_user_details", {"user_id": "u"})]


def test_summary_rates_are_over_all_expected_actions():
    convs = [
        ToolAccuracy(expected=2, right_tool=2, exact_args=2, normalised_args=2),
        ToolAccuracy(
            expected=2,
            right_tool=1,
            exact_args=0,
            normalised_args=1,
            missing=["cancel_reservation"],
            unnecessary=3,
            unnecessary_writes=1,
        ),
        ToolAccuracy(expected=0, unnecessary=1),
    ]
    s = summarize_tools(convs)
    assert s.conversations == 3
    assert s.expected_actions == 4
    assert s.right_tool_rate == pytest.approx(3 / 4)
    assert s.exact_args_rate == pytest.approx(2 / 4)
    assert s.normalised_args_rate == pytest.approx(3 / 4)
    assert s.unnecessary_per_conversation == pytest.approx(4 / 3)
    assert s.unnecessary_writes_per_conversation == pytest.approx(1 / 3)
    assert s.missing_actions == 1
    assert s.conversations_with_missing == 1
    assert s.missing_by_tool == {"cancel_reservation": 1}


def test_summary_of_nothing():
    s = summarize_tools([])
    assert s.conversations == 0
    assert s.right_tool_rate is None


def _call(action: dict) -> dict:
    return {"name": action["name"], "args": dict(action["arguments"])}
