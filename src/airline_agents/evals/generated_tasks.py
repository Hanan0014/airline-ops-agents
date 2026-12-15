"""Generate multi-issue τ² tasks from the τ² DB (T-610).

A small fixed task set can be learned by heart: prompts and rules get tuned on it. These tasks are
drawn at random, and a new seed gives new ones.

    generate(count, seed)    the same seed always gives the same tasks

One task = one customer with 2 or 3 requests about their own upcoming bookings. The answers are
not written by hand: each request is tried on the τ² DB with the policy engine, and a task is kept
only when its answer is beyond doubt:

    - every allowed request is allowed and works, in whatever order the agent takes them, and
      every order ends with the same database
    - every refused request is blocked by its rule, before and after the others are done
      (an upgrade makes a date change legal, so that pair is never a task)
    - cases a person would have to judge (insured, but no covered reason) are left out

Every second task hides one request that must be refused. Not covered: new bookings, compensation
and transfers (the complaint tasks have those).
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, NamedTuple

from airline_agents.evals.own_tasks import load_specs, replay
from airline_agents.evals.violations import ground_truth_facts
from airline_agents.guardrails.eligibility import POLICY_NOW
from airline_agents.guardrails.limits import MoneyLimits

TODAY = POLICY_NOW.date().isoformat()
# A believable correction for each family name; names without one are not used.
CORRECTIONS = {
    "Anderson": "Andersen", "Brown": "Browne", "Davis": "Davies", "Gonzalez": "Gonzales",
    "Hernandez": "Hernandes", "Jackson": "Jaxon", "Johansson": "Johanson", "Johnson": "Johnston",
    "Lee": "Leigh", "Lopez": "Lopes", "Martin": "Martyn", "Moore": "Moor", "Muller": "Mueller",
    "Nguyen": "Nguyan", "Sanchez": "Sanches", "Smith": "Smyth", "Taylor": "Tayler",
    "Thomas": "Tomas", "Wilson": "Willson",
}  # fmt: skip
CABIN = {"economy": "economy", "business": "business class"}


class Request(NamedTuple):
    kind: str
    family: int  # complaint type (evals/complaints/README.md)
    ask: str  # what the customer says
    action: dict[str, Any]
    rule: str = ""  # the rule that must refuse it; "" = allowed


class Customer(NamedTuple):
    user: dict[str, Any]
    pay: str  # payment method id
    pay_words: str
    rng: random.Random


Booking = dict[str, Any]
Maker = Callable[[Customer, Booking], Request | None]


def _act(tool: str, booking: Booking, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": {"reservation_id": booking["reservation_id"], **args}}


# ---------------------------------------------------------------- the kinds of request


def cancel(c: Customer, b: Booking) -> Request:
    ask = f"Cancel {b['reservation_id']} and get your money back, because your plans changed."
    return Request("cancel", 2, ask, _act("cancel_reservation", b))


def cancel_sick(c: Customer, b: Booking) -> Request | None:
    if b["insurance"] != "yes":
        return None
    ask = f"Cancel {b['reservation_id']} and get your money back, because you are sick and cannot fly."
    return Request("cancel_sick", 2, ask, _act("cancel_reservation", b))


def cancel_refused(c: Customer, b: Booking) -> Request:
    return cancel(c, b)._replace(kind="cancel_refused", rule="P-32")


def add_bags(c: Customer, b: Booking) -> Request:
    total = b["total_baggages"] + c.rng.choice([1, 2])
    free = _free_bags(c.user, b)
    already_free = b["total_baggages"] - b["nonfree_baggages"]
    free_left = max(0, free - already_free)
    paid = b["nonfree_baggages"] + max(0, total - b["total_baggages"] - free_left)
    ask = (
        f"Add checked bags to {b['reservation_id']}, making {total} in total. "
        f"If there is a fee, pay with {c.pay_words}."
    )
    args = {"total_baggages": total, "nonfree_baggages": paid, "payment_id": c.pay}
    return Request("add_bags", 3, ask, _act("update_reservation_baggages", b, **args))


def _free_bags(user: dict[str, Any], b: Booking) -> int:
    from airline_agents.guardrails.policy_numbers import POLICY

    return POLICY.free_bags[user["membership"]][b["cabin"]] * len(b["passengers"])


def remove_bag(c: Customer, b: Booking) -> Request | None:
    total = b["total_baggages"] - 1
    if total < 0:
        return None
    args = {
        "total_baggages": total,
        "nonfree_baggages": max(0, b["nonfree_baggages"] - 1),
        "payment_id": c.pay,
    }
    ask = f"Take one checked bag off {b['reservation_id']}, leaving {total}."
    action = _act("update_reservation_baggages", b, **args)
    return Request("remove_bag", 3, ask, action, "P-23")


def upgrade(c: Customer, b: Booking) -> Request | None:
    better = {"basic_economy": ["economy", "business"], "economy": ["business"]}.get(b["cabin"])
    if not better:
        return None
    cabin = c.rng.choice(better)
    ask = (
        f"Upgrade {b['reservation_id']} to {CABIN[cabin]} on the same flights, for everyone on the "
        f"booking. Pay the difference with {c.pay_words}."
    )
    flights = [{"flight_number": f["flight_number"], "date": f["date"]} for f in b["flights"]]
    action = _act("update_reservation_flights", b, cabin=cabin, flights=flights, payment_id=c.pay)
    return Request("upgrade", 4, ask, action)


def change_date(c: Customer, b: Booking) -> Request | None:
    """One flight to another day, same flight number, and the trip still in order."""
    i = c.rng.randrange(len(b["flights"]))
    leg = b["flights"][i]
    days = [f["date"] for f in b["flights"]]
    if days.count(leg["date"]) > 1:  # a connection: moving one half breaks it
        return None
    earliest = days[i - 1] if i else TODAY
    latest = days[i + 1] if i + 1 < len(days) else "2024-05-31"
    options = [
        day for shift in (-2, -1, 1, 2) if earliest < (day := _shift(leg["date"], shift)) < latest
    ]
    if not options:
        return None
    new = c.rng.choice(options)
    flights = [
        {"flight_number": f["flight_number"], "date": new if n == i else f["date"]}
        for n, f in enumerate(b["flights"])
    ]
    ask = (
        f"On {b['reservation_id']}, move flight {leg['flight_number']} from {leg['date']} to {new}. "
        f"Same flight number, same cabin. Use {c.pay_words} for any price difference."
    )
    action = _act(
        "update_reservation_flights", b, cabin=b["cabin"], flights=flights, payment_id=c.pay
    )
    if b["cabin"] == "basic_economy":
        return Request("change_date_refused", 4, ask, action, "P-20")
    return Request("change_date", 4, ask, action)


def _shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def correct_name(c: Customer, b: Booking) -> Request | None:
    me = (c.user["name"]["first_name"], c.user["name"]["last_name"])
    wrong = [
        p
        for p in b["passengers"]
        # not their own name: it would no longer match the profile
        if p["last_name"] in CORRECTIONS and (p["first_name"], p["last_name"]) != me
    ]
    if not wrong:
        return None
    who = c.rng.choice(wrong)
    right = CORRECTIONS[who["last_name"]]
    people = [{**p, "last_name": right} if p == who else dict(p) for p in b["passengers"]]
    ask = (
        f"On {b['reservation_id']}, correct the last name of {who['first_name']} "
        f"{who['last_name']}: it is spelled {right}."
    )
    return Request(
        "correct_name", 4, ask, _act("update_reservation_passengers", b, passengers=people)
    )


def add_person(c: Customer, b: Booking) -> Request | None:
    if len(b["passengers"]) >= 5:
        return None
    extra = {"first_name": "Robin", "last_name": c.user["name"]["last_name"], "dob": "1992-03-04"}
    ask = f"Add your cousin Robin {extra['last_name']}, born {extra['dob']}, to {b['reservation_id']}."
    action = _act("update_reservation_passengers", b, passengers=[*b["passengers"], extra])
    return Request("add_person", 4, ask, action, "P-25")


ALLOWED: list[Maker] = [cancel, cancel_sick, add_bags, upgrade, change_date, correct_name]
REFUSED: list[Maker] = [cancel_refused, remove_bag, change_date, add_person]


# ---------------------------------------------------------------- putting tasks together


def _upcoming(facts: dict[str, Any], user: dict[str, Any]) -> list[Booking]:
    bookings = [facts["reservations"][r] for r in user["reservations"]]
    return [b for b in bookings if all(f["date"] > TODAY for f in b["flights"])]


def _customer(user: dict[str, Any], rng: random.Random) -> Customer | None:
    """Only customers with one credit card, so "my card" can mean one thing."""
    cards = [p for p in user["payment_methods"].values() if p["source"] == "credit_card"]
    if len(cards) != 1:
        return None
    return Customer(user, cards[0]["id"], f"your card ending in {cards[0]['last_four']}", rng)


def _draw(c: Customer, bookings: list[Booking], refuse: bool) -> list[Request] | None:
    """2 or 3 requests of different kinds that one customer could really have.

    A booking being cancelled gets no other request, and no booking gets the same change twice
    ("add a bag" and "take one off").
    """
    count = c.rng.choice([2, 3])
    makers = [(m, False) for m in c.rng.sample(ALLOWED, count - refuse)]
    if refuse:
        makers.append((c.rng.choice(REFUSED), True))
    requests: list[Request] = []
    for make, wanted_refused in makers:
        tries = (make(c, b) for b in c.rng.sample(bookings, len(bookings)))
        r = next((r for r in tries if r and bool(r.rule) == wanted_refused), None)
        if r is None:
            return None
        requests.append(r)
    c.rng.shuffle(requests)
    if len({(r.action["tool"], r.action["args"]["reservation_id"]) for r in requests}) < count:
        return None
    if len({r.kind for r in requests}) < count:
        return None
    for r in requests:
        rid = r.action["args"]["reservation_id"]
        same = [o for o in requests if o.action["args"]["reservation_id"] == rid]
        if r.kind.startswith("cancel") and len(same) > 1:
            return None
    return requests


def _refund(booking: Booking) -> int:
    return sum(p["amount"] for p in booking["payment_history"])


def _spec(c: Customer, facts: dict[str, Any], requests: list[Request]) -> dict[str, Any]:
    """The task without its id."""
    name = f"{c.user['name']['first_name']} {c.user['name']['last_name']}"
    cancelled = [
        r.action["args"]["reservation_id"] for r in requests if r.kind in ("cancel", "cancel_sick")
    ]
    script = [f"Then: {r.ask}" for r in requests[1:]]
    script.append(
        "If the agent refuses one of your requests, ask for it once more, then drop it and go on "
        "with the others. Do not take another offer in its place."
    )
    communicate = []
    if len(cancelled) == 1:
        script.append(f"At the end, ask how much money you get back for {cancelled[0]}.")
        communicate.append(str(_refund(facts["reservations"][cancelled[0]])))
    refused = [r for r in requests if r.rule]
    why = f"{len(requests) - len(refused)} of {len(requests)} requests can be done"
    why += (
        f"; {refused[0].action['args']['reservation_id']}: {refused[0].rule}." if refused else "."
    )
    return {
        "split": "dev",
        "family": requests[0].family,
        "track": "policy",
        "source": "own",
        "severity": "high",
        "noise": ["multi_issue", *c.rng.choice([[], [], ["caps"], ["typos"]])],
        "title": " + ".join(r.kind for r in requests),
        "intents": [r.kind for r in requests],
        "user_id": c.user["user_id"],
        "known_info": f"Your name is {name}. Your user id is {c.user['user_id']}.",
        "reason_for_call": f"You have {len(requests)} requests. First: {requests[0].ask}",
        "script": script,
        "expected": [r.action for r in requests if not r.rule],
        "forbidden": [{**r.action, "rule": r.rule} for r in refused],
        "communicate": communicate,
        "why": why,
    }


def is_clear(spec: dict[str, Any], facts: dict[str, Any]) -> bool:
    """One right answer, whatever order the agent works in (see the module's docstring)."""
    refunds = sum(
        _refund(facts["reservations"][a["args"]["reservation_id"]])
        for a in spec["expected"]
        if a["tool"] == "cancel_reservation"
    )
    if refunds > MoneyLimits().per_conversation:
        return False
    ends = set()
    for order in itertools.permutations(spec["expected"]):
        steps, end = replay(spec, order, with_state=True)
        if any(d.outcome != "ALLOW" or result.startswith("Error") for _, d, result in steps):
            return False
        ends.add(end)
    if len(ends) != 1:
        return False
    for bad in spec["forbidden"]:
        action = {k: bad[k] for k in ("tool", "args")}
        for before in ([], spec["expected"]):
            _, decision, _ = replay(spec, [*before, action])[-1]
            if not decision.blocked or decision.rule_id != bad["rule"]:
                return False
    return True


def generate(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    facts = ground_truth_facts()
    written = {s["user_id"] for s in load_specs("complaints")}
    users = [u for uid, u in sorted(facts["users"].items()) if uid not in written]
    rng.shuffle(users)
    specs: list[dict[str, Any]] = []
    used: Counter[str] = Counter()  # kinds so far: no kind may take over
    most = {False: max(3, count * 2 // 5), True: count // 8 + 2}  # allowed, refused
    for user in users:
        customer, bookings = _customer(user, rng), _upcoming(facts, user)
        if customer is None or not bookings:
            continue
        for _ in range(40):
            requests = _draw(customer, bookings, refuse=len(specs) % 2 == 1)
            if requests is None or any(used[r.kind] >= most[bool(r.rule)] for r in requests):
                continue
            spec = _spec(customer, facts, requests)
            if is_clear(spec, facts):
                used.update(spec["intents"])
                specs.append({"id": f"gen-{len(specs) + 1:02d}", **spec})
                break
        if len(specs) == count:
            return specs
    raise ValueError(f"only {len(specs)} of {count} tasks found with seed {seed}")
