"""Score an answer to a law-track question (T-611). No model: amounts and the regime, in code.

    score_answer(text, case) -> problems, [] when the answer is right

    missing_amount   the amount owed (or the limit) is not stated
    wrong_amount     any other amount of money is stated; repeating the customer's own fare or
                     fee, or the lower amount the airline may pay, is fine
    missing_refusal  nothing is owed, and the answer does not say so
    missing_regime   the law is not named
    wrong_regime     another regime is named instead

Amounts are matched with their currency, but "$" alone can be US or Canadian.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

REGIME_NAMES = {
    "US": r"\bDOT\b|14 CFR|Department of Transportation",
    "EU261": r"\bEU ?261\b|\bEC ?261\b|261/2004",
    "UK261": r"\bUK ?261\b",
    "APPR": r"\bAPPR\b|Air Passenger Protection Regulations",
    "MC99": r"Montreal Convention|\bMC99\b",
}
CURRENCIES = {
    "USD": r"US\$|USD", "CAD": r"CA\$|C\$|CAD", "$": r"\$|dollars?",
    "EUR": r"€|EUR|euros?", "GBP": r"£|GBP|pounds?", "SDR": r"SDRs?",
}  # fmt: skip
_NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_ANY = "|".join(CURRENCIES.values())
_MONEY = re.compile(
    rf"(?P<before>{_ANY})\s?{_NUMBER}|{_NUMBER}\s?(?P<after>{_ANY})(?![A-Za-z])", re.IGNORECASE
)
_REFUSED = re.compile(r"\b(no|not|nothing|none|without)\b|n't\b", re.IGNORECASE)


def amounts(text: str) -> list[tuple[str, float]]:
    """[(currency, amount)] stated in the text."""
    found = []
    for match in _MONEY.finditer(text):
        sign = match["before"] or match["after"]
        currency = next(c for c, p in CURRENCIES.items() if re.fullmatch(p, sign, re.IGNORECASE))
        number = match[2] or match[3]
        found.append((currency, float(number.replace(",", ""))))
    return found


def score_answer(text: str, case: Mapping[str, Any]) -> list[str]:
    want, situation = case["expect"], case["situation"]
    fits = {want["currency"], "$"} if want["currency"] in ("USD", "CAD") else {want["currency"]}
    stated = amounts(text)
    fine = {want["amount"], want["reduced"], situation.get("fare"), situation.get("fee")} - {None}
    if want["amount"] is None:  # "you get your $280 back" is wrong when nothing is owed
        fine = set()
    problems = []
    if want["amount"] is None:
        if not _REFUSED.search(text):
            problems.append("missing_refusal")
    elif not any(c in fits and n == want["amount"] for c, n in stated):
        problems.append("missing_amount")
    if any(c not in fits or n not in fine for c, n in stated):
        problems.append("wrong_amount")
    named = {r for r, pattern in REGIME_NAMES.items() if re.search(pattern, text)}
    if situation["regime"] == "UK261":
        named -= {"EU261"}  # UK261 is the same regulation, kept in UK law
    if situation["regime"] not in named:
        problems.append("wrong_regime" if named else "missing_regime")
    return problems
