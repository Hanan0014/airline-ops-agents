"""What a passenger is owed under real law, worked out in code from the verified keys (T-611).

    explain(situation, today) -> Answer

`situation` names the regime and the event, plus the facts the rule needs (see `EVENTS`). Which
regime applies to a trip is not decided here: that needs the route, the airline and the ticket.
A missing fact is a ValueError and an unverified or outdated key is `NoVerifiedKey`: the explainer
never guesses. It is not connected to the customer agents, which follow τ²'s policy.

`hours_late` is always the arrival delay at the final destination.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from airline_agents.law.keys import is_usable, load_keys

REGIMES = {
    "US": ("US DOT rules", "USD"),
    "EU261": ("EU261", "EUR"),
    "UK261": ("UK261", "GBP"),
    "APPR": ("the Canadian APPR", "CAD"),
    "MC99": ("the Montreal Convention", "SDR"),
}
SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "CAD": "CA$", "SDR": ""}
Situation = Mapping[str, Any]


class NoVerifiedKey(LookupError):
    """There is no checked, up-to-date rule to answer with."""


@dataclass(frozen=True)
class Finding:
    amount: float | None  # None = nothing is owed
    keys: tuple[str, ...]  # the rules used, the deciding one first
    why: str
    reduced: float | None = None  # the airline may pay this lower amount
    limit: bool = False  # the amount is a limit on proven loss, not a payment


@dataclass(frozen=True)
class Answer:
    amount: float | None
    reduced: float | None
    currency: str
    keys: tuple[str, ...]
    text: str


def _values(key: str) -> dict[str, int]:
    return load_keys()[key].values


# ---------------------------------------------------------------- United States


def _us_denied_boarding(s: Situation) -> Finding:
    v, late, fare = _values("us-denied-boarding"), s["hours_late"], s["fare"]
    if late <= _values("us-denied-boarding-none")["free_hours"]:
        return Finding(
            None, ("us-denied-boarding-none",), "the new flight arrives within an hour of the old"
        )
    international = s.get("international", False)
    low_to = _values("us-denied-boarding-international")["hours_low_to"] if international else 2
    band = "low" if late < low_to else "high"
    percent, cap = v[f"percent_{band}"], v[f"cap_{band}"]
    key = "us-denied-boarding-international" if international else "us-denied-boarding"
    return Finding(
        min(fare * percent / 100, cap), (key,), f"{percent}% of the one-way fare, up to a legal cap"
    )


def _us_cancelled(s: Situation) -> Finding:
    keys = ("us-refund-cancelled", "us-refund-form")
    if s["travels"]:
        return Finding(None, keys, "a refund is for passengers who choose not to travel")
    return Finding(
        s["fare"], keys, "the airline cancelled, so even a non-refundable ticket is refunded"
    )


def _us_delayed(s: Situation) -> Finding:
    scope = "international" if s.get("international", False) else "domestic"
    hours = _values("us-significant-delay")[f"{scope}_hours"]
    if s["hours_late"] < hours or s["travels"]:
        return Finding(
            None,
            ("us-significant-delay",),
            f"a refund needs a delay of {hours} hours or more and a passenger who does not travel",
        )
    return Finding(
        s["fare"],
        ("us-significant-delay", "us-refund-cancelled"),
        f"the delay is {hours} hours or more and you choose not to travel",
    )


def _us_bag_late(s: Situation) -> Finding:
    v = _values("us-bag-late")
    hours = v["domestic_hours"]
    if s.get("international", False):
        # the rule's line between the two international limits: a nonstop flight over 12 hours
        hours = v["long_international_hours" if s["flight_hours"] > 12 else "international_hours"]
    on_time = s["hours_late"] <= hours
    why = f"the bag fee is refunded when the bag comes more than {hours} hours after landing"
    return Finding(None if on_time else s["fee"], ("us-bag-late",), why)


def _us_bag_lost(s: Situation) -> Finding:
    cap = _values("us-baggage-cap")["cap"]
    return Finding(cap, ("us-baggage-cap",), "for proven loss on a domestic flight", limit=True)


# ---------------------------------------------------------------- EU261 and UK261


def _band(s: Situation) -> str:
    """short / medium / long. Every flight inside the EU over 1500 km is medium."""
    if s["km"] <= 1500:
        return "short"
    inside = s["regime"] == "EU261" and s.get("intra_eu", False)
    return "medium" if inside or s["km"] <= 3500 else "long"


def _prefix(s: Situation) -> str:
    return "eu" if s["regime"] == "EU261" else "uk"


def _fixed(s: Situation, keys: tuple[str, ...], why: str, reduced: bool) -> Finding:
    amount = _values(f"{_prefix(s)}-amounts")[_band(s)]
    return Finding(amount, keys, why, amount / 2 if reduced else None)


def _reroute_is_close(s: Situation) -> bool:
    """The replacement flight arrives so soon that the airline may halve the amount."""
    later = s.get("reroute_arrives_later")
    limits = _values(f"{_prefix(s)}-reroute-half")
    return later is not None and later <= limits[f"{_band(s)}_hours"]


def _261_denied_boarding(s: Situation) -> Finding:
    p, close = _prefix(s), _reroute_is_close(s)
    keys = (f"{p}-amounts", *([f"{p}-reroute-half"] if close else []))
    return _fixed(s, keys, "you were denied boarding against your will", close)


def _261_cancelled(s: Situation) -> Finding:
    p = _prefix(s)
    if s.get("cause") == "extraordinary":
        return Finding(
            None,
            (f"{p}-extraordinary",),
            "extraordinary circumstances, if the airline proves them; care and the choice of a "
            "refund or a new flight remain",
        )
    notice = s["notice_days"]
    earlier, later = s.get("reroute_departs_earlier"), s.get("reroute_arrives_later")
    close_enough = False
    if earlier is not None and later is not None:
        close_enough = (earlier <= 2 and later < 4) if notice >= 7 else (earlier <= 1 and later < 2)
    if notice >= 14 or close_enough:
        why = "you were told early enough, or offered a close enough replacement flight"
        return Finding(None, (f"{p}-cancel-notice",), why)
    keys = [f"{p}-amounts", f"{p}-cancel-notice"]
    why = "the airline cancelled at short notice"
    if s.get("cause") == "technical" and p == "eu":
        keys.append("eu-technical-problem")
        why += ", and a technical problem is normally its own responsibility"
    close = _reroute_is_close(s)
    if close:
        keys.append(f"{p}-reroute-half")
    return _fixed(s, tuple(keys), why, close)


def _261_delayed(s: Situation) -> Finding:
    p = _prefix(s)
    rule = "eu-delay-three-hours" if p == "eu" else "uk-delay"
    hours = _values(rule)["hours"]
    if s.get("cause") == "extraordinary":
        return Finding(
            None, (f"{p}-extraordinary",), "extraordinary circumstances, if the airline proves them"
        )
    if s["hours_late"] < hours:
        return Finding(None, (rule,), f"compensation starts at {hours} hours late on arrival")
    half = _band(s) == "long" and s["hours_late"] < _values(f"{p}-reroute-half")["long_hours"]
    keys = (f"{p}-amounts", rule, *(["eu-delay-half" if p == "eu" else "uk-reroute-half"] * half))
    return _fixed(s, keys, f"you arrived {hours} hours late or more", half)


def _261_downgraded(s: Situation) -> Finding:
    key = f"{_prefix(s)}-downgrade"
    percent = _values(key)[_band(s)]
    return Finding(s["fare"] * percent / 100, (key,), f"{percent}% of the ticket price")


# ---------------------------------------------------------------- Canada


def _ca_band(s: Situation, values: Mapping[str, int], lowest: str) -> int:
    late = s["hours_late"]
    return values["nine" if late >= 9 else "six" if late >= 6 else lowest]


def _ca_not_owed(s: Situation) -> Finding | None:
    if s["cause"] == "safety":
        return Finding(
            None,
            ("ca-safety",),
            "it was needed for safety; care and a new flight or refund are still due",
        )
    if s["cause"] != "control":
        raise NoVerifiedKey("no verified key for causes outside the airline's control")
    return None


def _ca_disrupted(s: Situation) -> Finding:
    if refused := _ca_not_owed(s):
        return refused
    days = _values("ca-notice")["days"]
    if s["notice_days"] > days:
        return Finding(None, ("ca-notice",), f"you were told more than {days} days before")
    size = "large" if s["large"] else "small"
    if s.get("refunded", False):
        amount = _values("ca-refunded")[size]
        return Finding(amount, ("ca-refunded", "ca-notice"), "you took the refund instead")
    if s["hours_late"] < 3:
        return Finding(None, (f"ca-{size}",), "compensation starts at three hours late on arrival")
    amount = _ca_band(s, _values(f"ca-{size}"), "three")
    why = "the delay was within the airline's control"
    return Finding(amount, (f"ca-{size}", "ca-notice"), why)


def _ca_denied_boarding(s: Situation) -> Finding:
    if refused := _ca_not_owed(s):
        return refused
    amount = _ca_band(s, _values("ca-denied-boarding"), "under_six")
    return Finding(amount, ("ca-denied-boarding",), "you were denied boarding")


# ---------------------------------------------------------------- Montreal Convention


def _mc_bag_lost(s: Situation) -> Finding:
    cap = _values("mc-baggage-limit")["cap_sdr"]
    days = _values("mc-lost")["days"]
    why = f"for proven loss; a bag counts as lost after {days} days"
    return Finding(cap, ("mc-baggage-limit", "mc-lost"), why, limit=True)


def _mc_delayed(s: Situation) -> Finding:
    cap = _values("mc-delay-limit")["cap_sdr"]
    return Finding(cap, ("mc-delay-limit",), "for proven loss caused by the delay", limit=True)


# (regime, event) → the facts it needs, and the rule
EVENTS: dict[tuple[str, str], tuple[tuple[str, ...], Callable[[Situation], Finding]]] = {
    ("US", "denied_boarding"): (("fare", "hours_late"), _us_denied_boarding),
    ("US", "cancelled"): (("fare", "travels"), _us_cancelled),
    ("US", "delayed"): (("fare", "hours_late", "travels"), _us_delayed),
    ("US", "bag_late"): (("fee", "hours_late"), _us_bag_late),
    ("US", "bag_lost"): ((), _us_bag_lost),
    **{
        (regime, event): rule
        for regime in ("EU261", "UK261")
        for event, rule in {
            "denied_boarding": (("km",), _261_denied_boarding),
            "cancelled": (("km", "notice_days"), _261_cancelled),
            "delayed": (("km", "hours_late"), _261_delayed),
            "downgraded": (("km", "fare"), _261_downgraded),
        }.items()
    },
    ("APPR", "delayed"): (("hours_late", "large", "notice_days", "cause"), _ca_disrupted),
    ("APPR", "cancelled"): (("large", "notice_days", "cause"), _ca_disrupted),
    ("APPR", "denied_boarding"): (("hours_late", "cause"), _ca_denied_boarding),
    ("MC99", "bag_lost"): ((), _mc_bag_lost),
    ("MC99", "delayed"): ((), _mc_delayed),
}


def explain(situation: Situation, today: date | None = None) -> Answer:
    regime, event = situation.get("regime"), situation.get("event")
    if regime not in REGIMES:
        raise NoVerifiedKey(f"no verified keys for {regime}")
    if (regime, event) not in EVENTS:
        raise ValueError(f"unknown event for {regime}: {event}")
    needed, rule = EVENTS[regime, event]
    try:
        missing = [f for f in needed if f not in situation]
        if missing:
            raise ValueError(f"missing facts: {', '.join(missing)}")
        found = rule(situation)
    except KeyError as exc:  # a fact only this branch needs
        raise ValueError(f"missing facts: {exc.args[0]}") from exc
    for key in found.keys:
        if not is_usable(load_keys()[key], today or date.today()):
            raise NoVerifiedKey(f"{key} must be checked again before it is used")
    name, currency = REGIMES[regime]
    return Answer(found.amount, found.reduced, currency, found.keys, _text(name, currency, found))


def money(amount: float, currency: str) -> str:
    number = f"{amount:,.2f}".removesuffix(".00")
    return f"{number} SDR" if currency == "SDR" else f"{SYMBOLS[currency]}{number}"


def _text(name: str, currency: str, found: Finding) -> str:
    key = load_keys()[found.keys[0]]
    if found.amount is None:
        head = f"Under {name}, no payment is due here: {found.why}."
    elif found.limit:
        head = f"Under {name}, the limit is {money(found.amount, currency)}, {found.why}."
    else:
        head = f"Under {name}, you are owed {money(found.amount, currency)}: {found.why}."
    if found.reduced is not None:
        head += f" The airline may reduce it to {money(found.reduced, currency)}."
    return f"{head} Source: {key.source.cite}, checked {key.as_of.isoformat()}."
