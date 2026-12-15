"""The airline policy's numbers, in one place (T-608).

The policy is used twice: as text in the prompt and as rules in code. `POLICY` holds every number
both need. The policy engine, the refusal wording and the evals read it; the prompt builder writes
it into the policy text (`with_numbers`), which changes nothing while the two agree.

    read_numbers(text)          the numbers the policy text states
    mismatches(text, numbers)   what differs or can no longer be found; a test keeps this empty
    with_numbers(text, numbers) the policy text with these numbers in it

To change a number: edit `POLICY` and raise `POLICY_VERSION`. The drift test then fails until τ²'s
policy text says the same, so a one-sided change is always a visible decision.

The project's own limits (MAX_REFUND_AUTO, ...) are not airline policy: guardrails/limits.py.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

POLICY_VERSION = 1
TIERS = ("regular", "silver", "gold")
CABINS = ("basic_economy", "economy", "business")


def _free_bags() -> dict[str, dict[str, int]]:
    return {
        "regular": {"basic_economy": 0, "economy": 1, "business": 2},
        "silver": {"basic_economy": 1, "economy": 2, "business": 3},
        "gold": {"basic_economy": 2, "economy": 3, "business": 4},
    }


@dataclass(frozen=True)
class PolicyNumbers:
    now: datetime = datetime(2024, 5, 15, 15, 0, 0)  # the policy's clock (EST)
    max_passengers: int = 5
    max_certificates: int = 1
    max_credit_cards: int = 1
    max_gift_cards: int = 3
    bag_fee: int = 50
    insurance_fee: int = 30  # per passenger
    cancel_window_hours: int = 24
    certificate_cancelled: int = 100  # per passenger
    certificate_delayed: int = 50  # per passenger
    # per passenger, by the booking user's tier and the cabin (P-15)
    free_bags: dict[str, dict[str, int]] = field(default_factory=_free_bags)

    @property
    def payment_limits(self) -> dict[str, int]:
        return {
            "certificate": self.max_certificates,
            "credit_card": self.max_credit_cards,
            "gift_card": self.max_gift_cards,
        }


POLICY = PolicyNumbers()

# ---------------------------------------------------------------- where the text states them

_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_N = r"(\d+|" + "|".join(_WORDS) + r")"
# Each pattern's one group is the number (or the clock) in τ²'s wording.
_PATTERNS = {
    "now": r"current time is (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
    "max_passengers": rf"at most {_N} passengers",
    "max_certificates": rf"at most {_N} travel certificate",
    "max_credit_cards": rf"at most {_N} credit card",
    "max_gift_cards": rf"at most {_N} gift card",
    "bag_fee": rf"extra baggage is {_N} dollars",
    "insurance_fee": rf"travel insurance is {_N} dollars per passenger",
    "cancel_window_hours": rf"within the last {_N} (?:hrs|hours)",
    "certificate_cancelled": rf"complains about cancelled flights[^\n]*?\${_N} times",
    "certificate_delayed": rf"complains about delayed flights[^\n]*?\${_N} times",
}
_TIER_BLOCK = r"booking user is a {tier} member:\n((?:[ \t]+-[^\n]*(?:\n|$))+)"
_FREE = rf"{_N} free checked bags? for each {{cabin}} passenger"


def _spans(text: str) -> Iterator[tuple[str, tuple[str, str] | None, int, int]]:
    """(name, (tier, cabin) for bags, start, end) of every number found in the text."""
    for name, pattern in _PATTERNS.items():
        for match in re.finditer(pattern, text):
            yield name, None, *match.span(1)
    for tier in TIERS:
        for block in re.finditer(_TIER_BLOCK.format(tier=tier), text):
            for cabin in CABINS:
                pattern = _FREE.format(cabin=cabin.replace("_", " "))
                for match in re.finditer(pattern, block.group(1)):
                    start, end = match.span(1)
                    yield "free_bags", (tier, cabin), block.start(1) + start, block.start(1) + end


def _value(name: str, raw: str) -> Any:
    if name == "now":
        return datetime.fromisoformat(raw)
    return int(raw) if raw.isdigit() else _WORDS.index(raw)


def _all_values(text: str) -> dict[str, list[Any]]:
    """Every value stated for each number; a number stated twice must agree with itself."""
    found: dict[str, list[Any]] = {}
    for name, key, start, end in _spans(text):
        value = _value(name, text[start:end])
        label = name if key is None else f"free_bags[{key[0]}][{key[1]}]"
        found.setdefault(label, []).append(value)
    return found


def _expected(numbers: PolicyNumbers) -> dict[str, Any]:
    flat = asdict(numbers)
    bags = flat.pop("free_bags")
    return flat | {f"free_bags[{t}][{c}]": bags[t][c] for t in TIERS for c in CABINS}


def read_numbers(text: str) -> dict[str, Any]:
    """The numbers the text states, shaped like `asdict(PolicyNumbers)`; missing ones left out."""
    values: dict[str, Any] = {}
    for name, key, start, end in _spans(text):
        value = _value(name, text[start:end])
        if key is None:
            values[name] = value
        else:
            values.setdefault("free_bags", {}).setdefault(key[0], {})[key[1]] = value
    return values


def mismatches(text: str, numbers: PolicyNumbers | None = None) -> list[str]:
    found = _all_values(text)
    problems = []
    for name, expected in _expected(numbers or POLICY).items():
        stated = found.get(name)
        if not stated:
            problems.append(f"{name}: not found in the policy text (code says {expected})")
        elif any(value != expected for value in stated):
            listed = ", ".join(str(value) for value in stated)
            problems.append(f"{name}: the policy text says {listed}, code says {expected}")
    return problems


def with_numbers(text: str, numbers: PolicyNumbers | None = None) -> str:
    """The text with these numbers; a number that already agrees keeps its exact wording."""
    numbers = numbers or POLICY
    for name, key, start, end in sorted(_spans(text), key=lambda s: s[2], reverse=True):
        wanted = numbers.free_bags[key[0]][key[1]] if key else getattr(numbers, name)
        raw = text[start:end]
        if _value(name, raw) != wanted:
            text = text[:start] + _written(wanted, like=raw) + text[end:]
    return text


def _written(value: Any, *, like: str) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    spelled = not like.isdigit() and 0 <= value < len(_WORDS)
    return _WORDS[value] if spelled else str(value)
