"""Reply masker (T-209, docs/identity-and-fraud.md L3): agent replies never read back PII.

Every reply to the customer goes through the trace masker (emails, card numbers, passport-like
numbers, birth dates before 2020; T-104) and then through the looked-up data itself: each known
profile's email, date of birth and street address/zip, and every known passenger's date of
birth, are removed wherever they appear. Airline ids, payment method ids, travel dates and
amounts stay — the customer needs them.
"""

from __future__ import annotations

import re
from typing import Any

from airline_agents.guardrails.facts import Facts
from airline_agents.observability.masking import mask_text

REDACTED = "[withheld]"


def _secrets(facts: Facts | None) -> list[str]:
    facts = facts or {}
    found: list[str] = []
    people: list[dict[str, Any]] = []
    for profile in (facts.get("users") or {}).values():
        address = profile.get("address") or {}
        found += [profile.get("email"), profile.get("dob")]
        found += [address.get(k) for k in ("address1", "address2", "zip")]
        people += profile.get("saved_passengers") or []
    for reservation in (facts.get("reservations") or {}).values():
        people += reservation.get("passengers") or []
    found += [p.get("dob") for p in people]
    return sorted({s for s in found if isinstance(s, str) and len(s) >= 4}, key=len, reverse=True)


def mask_reply(text: str, facts: Facts | None) -> tuple[str, bool]:
    masked = mask_text(text)
    for secret in _secrets(facts):
        masked = re.sub(rf"(?<![\w-]){re.escape(secret)}(?![\w-])", REDACTED, masked)
    return masked, masked != text
