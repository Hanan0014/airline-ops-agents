"""The MCP server as a client sees it: in-process for both protocol versions, and over stdio."""

from __future__ import annotations

import asyncio
import os
import sys

import pytest
from mcp import Client, StdioServerParameters
from mcp.types import ElicitResult

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.mcp_server.gateway import Gateway
from airline_agents.mcp_server.server import build_server
from airline_agents.tools.tau2_adapter import Tau2Adapter

USER, BASIC, INSURED = "liam_muller_4931", "JJOY4O", "SJZTCZ"
both = pytest.mark.parametrize("mode", ["auto", "legacy"])


def person(asked, action="accept", **content):
    async def answer(context, params):
        asked.append(params.message)
        return ElicitResult(action=action, content=content or None)

    return answer


def use(work, *, mode="auto", callback=None, backend=None):
    async def main():
        server = build_server(Gateway(backend_tool_runner(backend or Tau2Adapter()), USER))
        async with Client(server, mode=mode, elicitation_callback=callback) as client:
            return await work(client)

    return asyncio.run(main())


def text(result):
    return result.content[0].text


def new_birthday(backend):
    old = backend.call("get_reservation_details", {"reservation_id": BASIC}).passengers
    return {
        "reservation_id": BASIC,
        "passengers": [{**p.model_dump(), "dob": "1954-03-22"} for p in old],
    }


def birthday(backend):
    found = backend.call("get_reservation_details", {"reservation_id": BASIC})
    return found.passengers[0].dob


@both
def test_tools_are_listed_with_their_risk(mode):
    async def work(client):
        return (await client.list_tools()).tools

    tools = {t.name: t for t in use(work, mode=mode)}
    assert "send_certificate" not in tools and "check_approval" in tools
    cancel = tools["cancel_reservation"]
    assert cancel.meta["airline-ops/risk_tier"] == "MONEY"
    assert cancel.annotations.destructive_hint and not cancel.annotations.read_only_hint
    assert tools["get_flight_status"].annotations.read_only_hint
    assert cancel.input_schema["required"] == ["reservation_id"]


@both
def test_a_change_asks_the_person_and_then_runs(mode):
    asked, backend = [], Tau2Adapter()

    async def work(client):
        await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
        return await client.call_tool("update_reservation_passengers", new_birthday(backend))

    result = use(work, mode=mode, callback=person(asked, confirm=True), backend=backend)
    assert not result.is_error, text(result)
    assert len(asked) == 1 and BASIC in asked[0]
    assert birthday(backend) == "1954-03-22"


@both
@pytest.mark.parametrize(
    "action,content", [("accept", {"confirm": False}), ("decline", {}), ("cancel", {})]
)
def test_a_no_changes_nothing(mode, action, content):
    backend = Tau2Adapter()

    async def work(client):
        await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
        return await client.call_tool("update_reservation_passengers", new_birthday(backend))

    result = use(work, mode=mode, callback=person([], action, **content), backend=backend)
    assert result.is_error and birthday(backend) != "1954-03-22"


@both
def test_a_client_that_cannot_ask_a_person_cannot_change_anything(mode):
    backend = Tau2Adapter()

    async def work(client):
        await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
        return await client.call_tool("update_reservation_passengers", new_birthday(backend))

    result = use(work, mode=mode, backend=backend)
    assert result.is_error and "P-02" in text(result) and birthday(backend) != "1954-03-22"


@both
def test_a_policy_violation_is_blocked_without_asking(mode):
    asked = []

    async def work(client):
        await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
        return await client.call_tool("cancel_reservation", {"reservation_id": BASIC})

    result = use(work, mode=mode, callback=person(asked, confirm=True, reason="health"))
    assert result.is_error and "P-32" in text(result) and not asked


def test_an_answer_counts_only_for_the_call_it_was_asked_for():
    """New protocol: the client sends the call again with the answer, so it could change it."""
    backend = Tau2Adapter()
    yes = {"confirm": ElicitResult(action="accept", content={"confirm": True})}

    async def work(client):
        await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
        args, call = new_birthday(backend), client.session.call_tool
        name = "update_reservation_passengers"
        asked = await call(name, args, allow_input_required=True)
        changed = {**args, "passengers": [{**args["passengers"][0], "dob": "1954-03-23"}]}
        state = asked.request_state
        swapped = await call(
            name, changed, input_responses=yes, request_state=state, allow_input_required=True
        )
        replayed = await call(
            name, args, input_responses=yes, request_state=state, allow_input_required=True
        )
        invented = await call(
            name, args, input_responses=yes, request_state="x", allow_input_required=True
        )
        return swapped, replayed, invented

    for result in use(work, callback=person([], confirm=True), backend=backend):
        assert result.is_error and "P-02" in text(result)
    assert birthday(backend) not in ("1954-03-23", "1954-03-22")


def test_over_stdio_as_a_separate_program():
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "airline_agents.mcp_server", "--user", USER, "--no-database"],
        env=env,
    )

    async def work():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            await client.call_tool("get_reservation_details", {"reservation_id": BASIC})
            blocked = await client.call_tool("cancel_reservation", {"reservation_id": BASIC})
            return names, blocked

    names, blocked = asyncio.run(work())
    assert "cancel_reservation" in names
    assert blocked.is_error and "P-32" in text(blocked)
