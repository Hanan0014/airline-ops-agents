"""Facts: what tools have returned in this conversation — the only input guardrails trust (P-01).

Built in the tools node from each successful tool result. Customer statements ("I'm gold",
"I have insurance") never become facts; only database answers do.

    users         user_id -> get_user_details result
    reservations  reservation_id -> latest reservation (lookup or write result)
    flights       "HAT001@2024-05-20" -> {origin, destination, status, ...} from searches/status
    done          successful writes so far: [{"tool", "args"}]
"""

from __future__ import annotations

import json
from typing import Any

from airline_agents.tools.registry import TOOLS

Facts = dict[str, Any]

RESERVATION_RESULTS = {
    "get_reservation_details",
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "cancel_reservation",
}


def empty_facts() -> Facts:
    return {"users": {}, "reservations": {}, "flights": {}, "done": []}


def flight_key(number: str, date: str | None) -> str:
    return f"{number}@{date}"


def merge_facts(old: Facts | None, new: Facts | None) -> Facts:
    """LangGraph reducer: later results win; `done` accumulates."""
    merged = empty_facts()
    for part in (old or {}, new or {}):
        for key in ("users", "reservations", "flights"):
            for item, value in (part.get(key) or {}).items():
                merged[key][item] = {**merged[key].get(item, {}), **value}
        merged["done"] = merged["done"] + list(part.get("done") or [])
    return merged


def facts_from_result(tool: str, args: dict[str, Any], result: str) -> Facts:
    """The facts one tool result adds (empty for errors and tools that return nothing useful)."""
    delta = empty_facts()
    if result.startswith("Error"):
        return delta
    data = _parse(result)
    if tool == "get_user_details" and isinstance(data, dict):
        delta["users"][data.get("user_id", args.get("user_id"))] = data
    elif tool in RESERVATION_RESULTS and isinstance(data, dict) and "reservation_id" in data:
        delta["reservations"][data["reservation_id"]] = data
    elif tool == "get_flight_status":
        status = data if isinstance(data, str) else result.strip()
        delta["flights"][flight_key(args["flight_number"], args["date"])] = {"status": status}
    elif tool in ("search_direct_flight", "search_onestop_flight") and isinstance(data, list):
        for entry in data:
            for flight in entry if isinstance(entry, list) else [entry]:
                date = flight.get("date") or args.get("date")
                delta["flights"][flight_key(flight["flight_number"], date)] = {
                    **flight,
                    "date": date,
                }
    spec = TOOLS.get(tool)
    if spec is not None and spec.is_write:
        delta["done"].append({"tool": tool, "args": args})
    return delta


def update_facts(facts: Facts, tool: str, args: dict[str, Any], result: str) -> Facts:
    return merge_facts(facts, facts_from_result(tool, args, result))


def actions_taken(facts: Facts) -> list[str]:
    """Each successful write so far, as "tool subject" (the reservation or user it touched)."""
    actions = []
    for done in facts.get("done") or []:
        args = done.get("args") or {}
        subject = args.get("reservation_id") or args.get("user_id") or ""
        actions.append(f"{done['tool']} {subject}".strip())
    return actions


def _parse(result: str) -> Any:
    try:
        return json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return result
