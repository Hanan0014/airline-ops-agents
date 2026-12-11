"""The Telegram Bot API client (T-307) over httpx, with a mock transport: no network. The bot
token is part of every URL, so it must never reach logs or error messages."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from airline_agents.hitl.telegram import TelegramBotApi, TelegramError

TOKEN = "123456:SECRET-token_value"


def client(handler):
    calls: list[tuple[str, dict]] = []

    def record(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        calls.append((request.url.path.rsplit("/", 1)[-1], body))
        return handler(request, body)

    api = TelegramBotApi(TOKEN, transport=httpx.MockTransport(record))
    return api, calls


def ok(result):
    return lambda request, body: httpx.Response(200, json={"ok": True, "result": result})


def test_send_message_with_buttons_returns_the_message_id():
    api, calls = client(ok({"message_id": 55}))
    assert api.send_message(42, "card", [[("Approve", "approve:1"), ("Reject", "reject:1")]]) == 55
    [(method, body)] = calls
    assert method == "sendMessage"
    assert body["chat_id"] == 42 and body["text"] == "card"
    assert body["reply_markup"] == {
        "inline_keyboard": [
            [
                {"text": "Approve", "callback_data": "approve:1"},
                {"text": "Reject", "callback_data": "reject:1"},
            ]
        ]
    }


def test_edit_removes_the_buttons_and_answer_stops_the_spinner():
    api, calls = client(ok(True))
    api.edit_message(42, 55, "decided")
    api.answer_callback("cb1", "Approved")
    assert calls == [
        ("editMessageText", {"chat_id": 42, "message_id": 55, "text": "decided"}),
        ("answerCallbackQuery", {"callback_query_id": "cb1", "text": "Approved"}),
    ]


def test_get_updates_long_polls_from_the_offset():
    api, calls = client(ok([{"update_id": 9}]))
    assert api.get_updates(offset=9, timeout=25) == [{"update_id": 9}]
    assert calls == [
        ("getUpdates", {"offset": 9, "timeout": 25, "allowed_updates": ["callback_query"]})
    ]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"ok": False, "description": "Bad Request: chat not found"}),
        httpx.Response(401, json={"ok": False, "description": "Unauthorized"}),
    ],
)
def test_errors_name_the_method_but_never_the_token(response):
    api, _ = client(lambda request, body: response)
    with pytest.raises(TelegramError) as error:
        api.send_message(42, "card")
    assert "sendMessage" in str(error.value)
    assert TOKEN not in str(error.value) and "SECRET" not in repr(error.value)


def test_network_errors_never_carry_the_token():
    def down(request, body):
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    api, _ = client(down)
    with pytest.raises(TelegramError) as error:
        api.answer_callback("cb1", "x")
    assert TOKEN not in str(error.value)
    assert error.value.__cause__ is None  # the original (with the URL) is not chained


def test_the_token_never_reaches_the_logs(caplog):
    api, _ = client(ok(True))
    # Some imported library sets the httpx logger to WARNING; the client must not rely on that.
    with caplog.at_level(logging.DEBUG, logger="httpx"):
        api.answer_callback("cb1", "x")
    assert caplog.records  # httpx did log the request
    assert TOKEN not in caplog.text and "SECRET" not in caplog.text
