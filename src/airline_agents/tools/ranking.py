"""`rank_flights`: the flight options already searched, sorted by price, travel time or departure.

Failure pattern 3 (docs/failure-log.md): asked for the cheapest or fastest flight, the agent
compared a dozen search results in its head and picked the wrong one. This internal read tool
does the comparison in code. It does not search: it reads the latest `search_direct_flight` and
`search_onestop_flight` results for the same route and date from the conversation, so it adds
no call to τ²'s environment and works the same in τ² runs and the live runtime. The tools node
answers it like `submit_plan`; only the Booking & Changes specialist is offered it.

A one-stop option costs the sum of its two legs in the chosen cabin; its travel time runs from
the first departure to the last arrival (arrivals like "03:00:00+1" are the next day). Options
without enough seats for every passenger in that cabin are left out.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

RANK_TOOL = "rank_flights"
RANKING_AGENT = "booking"  # the only agent offered it (Booking & Changes)
CABINS = ("basic_economy", "economy", "business")
ORDERS = ("price", "duration", "departure")
SEARCHES = {"search_direct_flight": "direct", "search_onestop_flight": "one-stop"}


def rank_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": RANK_TOOL,
            "description": (
                "After search_direct_flight and search_onestop_flight for a route and date, list "
                "those options sorted by total price, travel time or departure time, in one "
                "cabin, with the total for all passengers. Use it whenever the customer asks for "
                "the cheapest, fastest or earliest option, or to see every flight that day, instead "
                "of comparing results yourself. "
                "It does not search: search first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Origin IATA code, as searched"},
                    "destination": {"type": "string", "description": "Destination IATA code"},
                    "date": {"type": "string", "description": "Date searched, YYYY-MM-DD"},
                    "cabin": {"type": "string", "enum": list(CABINS)},
                    "sort_by": {
                        "type": "string",
                        "enum": list(ORDERS),
                        "description": "price (cheapest first), duration (fastest first) or "
                        "departure (earliest first). Default price.",
                    },
                    "passengers": {
                        "type": "integer",
                        "description": "Number of passengers (default 1).",
                    },
                },
                "required": ["origin", "destination", "date", "cabin"],
            },
        },
    }


def _latest_searches(
    messages: Sequence[BaseMessage], route: tuple[str, str, str]
) -> dict[str, Any]:
    """{search tool: parsed result} of the last successful search of each kind for the route."""
    calls = {
        c["id"]: c
        for m in messages
        if isinstance(m, AIMessage)
        for c in m.tool_calls or []
        if c["name"] in SEARCHES
    }
    found: dict[str, Any] = {}
    for m in messages:
        if not isinstance(m, ToolMessage) or m.tool_call_id not in calls:
            continue
        call = calls[m.tool_call_id]
        args = call["args"] or {}
        key = (str(args.get("origin", "")).upper(), str(args.get("destination", "")).upper())
        if (*key, str(args.get("date", ""))) != route:
            continue
        try:
            data = json.loads(m.content) if isinstance(m.content, str) else None
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            found[call["name"]] = data  # later results replace earlier ones
    return found


def _at(date: str, time: str) -> datetime:
    clock, _, days = time.partition("+")
    return datetime.fromisoformat(f"{date}T{clock}") + timedelta(days=int(days or 0))


def _option(legs: list[dict[str, Any]], date: str, cabin: str, passengers: int):
    if not legs or any(cabin not in (leg.get("prices") or {}) for leg in legs):
        return None
    seats = min(int((leg.get("available_seats") or {}).get(cabin, 0)) for leg in legs)
    if seats < passengers:
        return None
    start = _at(legs[0].get("date") or date, legs[0]["scheduled_departure_time_est"])
    end = _at(legs[-1].get("date") or date, legs[-1]["scheduled_arrival_time_est"])
    price = sum(int(leg["prices"][cabin]) for leg in legs)
    return {
        "flights": [leg["flight_number"] for leg in legs],
        "stops": len(legs) - 1,
        "segments": [
            {
                "flight_number": leg["flight_number"],
                "origin": leg.get("origin"),
                "destination": leg.get("destination"),
                "date": leg.get("date") or date,
                "departs": leg["scheduled_departure_time_est"],
                "arrives": leg["scheduled_arrival_time_est"],
            }
            for leg in legs
        ],
        "price_per_passenger": price,
        "total_price": price * passengers,
        "duration_minutes": int((end - start).total_seconds() // 60),
        "seats_left": seats,
        "_departs": start,
    }


def rank_flights(messages: Sequence[BaseMessage], args: dict[str, Any]) -> str:
    cabin = args.get("cabin")
    order = args.get("sort_by") or "price"
    passengers = args.get("passengers", 1)
    if cabin not in CABINS:
        return f"Error: cabin must be one of {', '.join(CABINS)}."
    if order not in ORDERS:
        return f"Error: sort_by must be one of {', '.join(ORDERS)}."
    if not isinstance(passengers, int) or passengers < 1:
        return "Error: passengers must be a whole number of at least 1."
    origin, destination = str(args.get("origin", "")).upper(), str(args.get("destination", ""))
    date = str(args.get("date", ""))
    route = (origin, destination.upper(), date)
    searches = _latest_searches(messages, route)
    if not searches:
        return (
            f"Error: no search results for {origin} → {destination.upper()} on {date}. Call "
            "search_direct_flight and search_onestop_flight for this route and date first."
        )
    options = []
    for flight in searches.get("search_direct_flight", []):
        options.append(_option([flight], date, cabin, passengers))
    for pair in searches.get("search_onestop_flight", []):
        options.append(
            _option(list(pair) if isinstance(pair, list) else [pair], date, cabin, passengers)
        )
    options = [o for o in options if o]
    key = {
        "price": lambda o: (o["price_per_passenger"], o["duration_minutes"]),
        "duration": lambda o: (o["duration_minutes"], o["price_per_passenger"]),
        "departure": lambda o: (o["_departs"], o["price_per_passenger"]),
    }[order]
    options.sort(key=key)
    for rank, option in enumerate(options, 1):
        option.pop("_departs")
        option["rank"] = rank
    searched = [SEARCHES[name] for name in SEARCHES if name in searches]
    missing = [kind for kind in SEARCHES.values() if kind not in searched]
    note = f"Sorted by {order}, {cabin}, {passengers} passenger(s)."
    if missing:
        note += (
            f" Not searched yet: {', '.join(missing)} flights; search them to compare all options."
        )
    return json.dumps(
        {"sort_by": order, "cabin": cabin, "searched": searched, "note": note, "options": options}
    )
