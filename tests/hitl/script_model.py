"""A scripted chat model whose reply depends on the conversation, not on a call counter.

After a restart the new process has a fresh model object; a counter-based script would start
over. Here each agent's reply is picked by how many messages that agent has already written,
which is in the (checkpointed) conversation itself.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage


def call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


SWAP = {
    "reservation_id": "66EEUA",
    "passengers": [
        {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
        {"first_name": "Jane", "last_name": "Smith", "dob": "1991-02-02"},
    ],
}
FIXED = {
    "reservation_id": "66EEUA",
    "passengers": [
        {"first_name": "Emma", "last_name": "Kim", "dob": "1977-09-23"},
        {"first_name": "John", "last_name": "Smith", "dob": "1990-01-01"},
    ],
}
INTRO = "Emma Kim, emma_kim_9957. On 66EEUA, replace both passengers with John and Jane Smith."
FINAL = "Here is the outcome of your request."
BOOKING = [
    call("get_user_details", {"user_id": "emma_kim_9957"}, "u1"),
    call("get_reservation_details", {"reservation_id": "66EEUA"}, "l1"),
    AIMessage(
        "I will update the passengers on reservation 66EEUA to John Smith and Jane Smith. Confirm?"
    ),
    call("update_reservation_passengers", SWAP, "p1"),
    AIMessage(FINAL),
]
ROUTE = call("route_to", {"agent": "booking", "reason": "passenger change", "context": ""}, "r1")


class ConversationScript:
    def bind_tools(self, tools: list[dict[str, Any]], **_: Any) -> _Bound:
        return _Bound([t["function"]["name"] for t in tools])


class _Bound:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def invoke(self, messages: list[Any], *_: Any, **__: Any) -> AIMessage:
        if "route_to" in self.names:
            return ROUTE.model_copy()
        mine = sum(1 for m in messages if isinstance(m, AIMessage) and m.name == "booking")
        return BOOKING[min(mine, len(BOOKING) - 1)].model_copy()
