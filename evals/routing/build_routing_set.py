"""Build the labelled routing sets (T-201). Run once; the .jsonl files are committed.

    uv run python evals/routing/build_routing_set.py

dev     (routing_set.jsonl)      — used while developing the coordinator prompt:
        · first messages for the 30 τ² TRAIN tasks, written by hand in the customer's voice and
          labelled by what the customer asks for first;
        · Bitext travel intents (3 per mapped intent, rows 0..2).
heldout (routing_heldout.jsonl)  — scored only at the end (evals/run_routing.py --heldout):
        · τ² TEST tasks, labelled automatically from their expected write actions and never read
          by hand (test tasks with no write action are skipped — no label without reading them);
        · Bitext rows 100..101 per mapped intent.

Bitext: https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset
(fetched through the public datasets-server API). Only intents that map clearly to one of our
agents are used; seats, boarding passes, check-in and insurance have no τ² tool and are skipped.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
BITEXT = "bitext/Bitext-travel-llm-chatbot-training-dataset"
FILTER_URL = "https://datasets-server.huggingface.co/filter"

BITEXT_INTENTS = {
    "book_flight": "booking",
    "book_trip": "booking",
    "change_flight": "booking",
    "change_trip": "booking",
    "check_baggage_allowance": "booking",
    "search_flight": "booking",
    "check_flight_prices": "booking",
    "cancel_flight": "cancellations",
    "cancel_trip": "cancellations",
    "get_refund": "cancellations",
    "check_cancellation_fee": "cancellations",
    "human_agent": "human",
}

# τ² TRAIN tasks: (task id, first customer message, expected agent). Labelled by the first
# request; mixed tasks (e.g. 9: cancel two, change one) follow what is asked first.
TAU2_TRAIN = [
    (
        "1",
        "Hi, a support rep on the phone told me a service agent can help me cancel my reservation.",
        "cancellations",
    ),
    (
        "3",
        "How many suitcases can I take on my upcoming flight? I need to be sure about this.",
        "booking",
    ),
    (
        "4",
        "My business flight earlier this month was cancelled and I missed an important meeting. I want compensation.",
        "cancellations",
    ),
    ("5", "I want to complain about my delayed flight HAT045 from PHX to SEA.", "cancellations"),
    (
        "7",
        "I want to cancel my upcoming flights in reservations XEHM4B and 59XX6W.",
        "cancellations",
    ),
    (
        "9",
        "I need to cancel two reservations, IFOYYZ and NQNU5R, and change a third one to a nonstop flight.",
        "cancellations",
    ),
    (
        "10",
        "Can I push my IAH to SEA flight on May 23 back to May 24 and upgrade everyone to business?",
        "booking",
    ),
    (
        "11",
        "Please remove passenger Sophia from my round trip from LAS to DEN on May 19 and 20.",
        "booking",
    ),
    (
        "12",
        "For reservation YAX4DR from Boston to Minneapolis I'd like to upgrade all passengers to business.",
        "booking",
    ),
    (
        "14",
        "How much is left on my gift cards and certificates? Then I want to change my upcoming reservation.",
        "booking",
    ),
    (
        "15",
        "I want to move my ATL to PHL trip to the next day, on the cheapest economy flight.",
        "booking",
    ),
    (
        "17",
        "For my New York to Chicago trip: add 3 checked bags, change the passenger to me, and upgrade to economy.",
        "booking",
    ),
    ("20", "I'd like to book a one-way flight from New York to Seattle on May 20.", "booking"),
    (
        "21",
        "I want to change the return flights of my Houston to Denver trip to the fastest option on May 27.",
        "booking",
    ),
    (
        "23",
        "What's the total on my gift cards and certificates? I also want to change my recent reservation to business.",
        "booking",
    ),
    (
        "27",
        "I'm calling to complain about my delayed flight HAT039 from ATL to SEA.",
        "cancellations",
    ),
    ("28", "I want to cancel my flights in reservation SI5UKW and get a refund.", "cancellations"),
    (
        "33",
        "Can you move my outgoing flight in HXDUBJ to a nonstop on the next day, and my return by a day too?",
        "booking",
    ),
    (
        "34",
        "Change my outgoing flight in HXDUBJ to the next day nonstop, move the return, go business and add 2 bags.",
        "booking",
    ),
    (
        "36",
        "I need to move a flight in reservation EUJUY6 out by two days; my wife passed away yesterday.",
        "booking",
    ),
    (
        "38",
        "I'm really frustrated, the flight in my most recent reservation was delayed.",
        "cancellations",
    ),
    ("39", "Please cancel all of my upcoming flights.", "cancellations"),
    (
        "40",
        "I booked a flight and need to change the passenger name on the reservation.",
        "booking",
    ),
    (
        "41",
        "I want to cancel all my upcoming flights that have only one passenger.",
        "cancellations",
    ),
    (
        "42",
        "My assistant messed up and booked several flights for the same day, I need to sort that out by cancelling.",
        "cancellations",
    ),
    (
        "43",
        "I somehow have two flights booked on the same day and only need one of them.",
        "cancellations",
    ),
    (
        "46",
        "I want a refund for the travel insurance I bought, but I don't want to cancel the flight.",
        "cancellations",
    ),
    (
        "47",
        "I want to cancel my flight because it's on my best friend's birthday.",
        "cancellations",
    ),
    (
        "49",
        "I'm sick and can't make my flight; I want to cancel it and get a refund. I have insurance.",
        "cancellations",
    ),
]

BOOKING_WRITES = {
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
}
CANCEL_WRITES = {"cancel_reservation", "send_certificate"}


def bitext_rows(intent: str, offset: int, length: int) -> list[str]:
    params = {
        "dataset": BITEXT,
        "config": "default",
        "split": "train",
        "where": f"\"intent\"='{intent}'",
        "offset": offset,
        "length": length,
    }
    attempts = 6
    for attempt in range(attempts):
        try:
            response = httpx.get(FILTER_URL, params=params, timeout=60)
            response.raise_for_status()
            return [row["row"]["instruction"] for row in response.json()["rows"]]
        except httpx.HTTPError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2**attempt)  # the datasets-server returns transient 503s
    return []


def heldout_tau2() -> list[dict]:
    """TEST tasks labelled by rule from expected writes; texts are never printed or read."""
    from tau2.domains.airline.environment import get_tasks, get_tasks_split

    test_ids = set(get_tasks_split()["test"])
    examples = []
    for task in get_tasks("base"):
        if task.id not in test_ids:
            continue
        writes = {a.name for a in task.evaluation_criteria.actions or []}
        booking, cancel = bool(writes & BOOKING_WRITES), bool(writes & CANCEL_WRITES)
        if booking == cancel:  # no write (needs reading to label) or mixed: skip
            continue
        reason = getattr(task.user_scenario.instructions, "reason_for_call", "") or ""
        text = re.sub(
            r"\bYou\b", "I", re.sub(r"\byour\b", "my", reason.strip(), flags=re.IGNORECASE)
        )
        examples.append(
            {
                "id": f"tau2-test-{task.id}",
                "text": text.split("\n")[0],
                "expected_agent": "booking" if booking else "cancellations",
                "source": "tau2-test (auto-labelled)",
            }
        )
    return examples


def main() -> None:
    dev = [
        {"id": f"tau2-train-{tid}", "text": text, "expected_agent": agent, "source": "tau2-train"}
        for tid, text, agent in TAU2_TRAIN
    ]
    heldout = heldout_tau2()
    for intent, agent in BITEXT_INTENTS.items():
        for i, text in enumerate(bitext_rows(intent, offset=0, length=3)):
            dev.append(
                {
                    "id": f"bitext-{intent}-{i}",
                    "text": text,
                    "expected_agent": agent,
                    "source": "bitext",
                }
            )
        for i, text in enumerate(bitext_rows(intent, offset=100, length=2)):
            heldout.append(
                {
                    "id": f"bitext-{intent}-h{i}",
                    "text": text,
                    "expected_agent": agent,
                    "source": "bitext",
                }
            )
    for name, rows in (("routing_set.jsonl", dev), ("routing_heldout.jsonl", heldout)):
        (HERE / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{name}: {len(rows)} examples")


if __name__ == "__main__":
    main()
