"""Mask secrets and customer PII before text leaves the process (traces, logs, later replies).

Plan §6 layer 8 and docs/identity-and-fraud.md: API keys, card numbers, emails, birth dates and
passport-like numbers are masked; airline ids (user ids, reservation ids, flight numbers, payment
method ids) and travel dates are kept, because debugging needs them.

Birth dates vs travel dates: in structured data the key decides (`dob`); in free text, dates
before 2020 are treated as birth dates (τ²'s travel dates are all in 2024).
"""

from __future__ import annotations

import os
import re
from typing import Any

_SECRETS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(key=)[^&\s\"']+"), r"\1<redacted>"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "<redacted>"),
    (re.compile(r"AQ\.[0-9A-Za-z_\-]{20,}"), "<redacted>"),
    (re.compile(r"[sp]k-lf-[0-9A-Za-z_\-]+"), "<redacted>"),
    (re.compile(r"sk-[0-9A-Za-z_\-]{10,}"), "<redacted>"),
    (re.compile(r"bot\d+:[0-9A-Za-z_\-]+"), "<redacted>"),
]
_SECRET_ENV_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
_PASSPORT = re.compile(r"\b[A-Z]{1,2}\d{6,9}\b")
_BIRTH_DATE = re.compile(r"\b(?:19\d{2}|20[01]\d)-\d{2}-\d{2}\b")

_KEY_RULES = {"email": "<email>", "dob": "<date>"}


def mask_text(text: str) -> str:
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    for name, value in os.environ.items():
        if len(value) > 12 and any(word in name.upper() for word in _SECRET_ENV_WORDS):
            text = text.replace(value, "<redacted>")
    text = _EMAIL.sub("<email>", text)
    text = _CARD.sub(lambda m: "****" + re.sub(r"\D", "", m.group())[-4:], text)
    text = _PASSPORT.sub("<passport>", text)
    return _BIRTH_DATE.sub("<date>", text)


def mask_data(value: Any, key: str | None = None) -> Any:
    """Mask a JSON-like structure (returns a copy). Keys like `email`/`dob` are masked outright."""
    if isinstance(value, dict):
        return {k: mask_data(v, k if isinstance(k, str) else None) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(mask_data(item) for item in value)
    if isinstance(value, str):
        rule = _KEY_RULES.get(key or "")
        return rule if rule and value else mask_text(value)
    return value
