"""Who is the customer? Identity verification and ownership (T-209, docs/identity-and-fraud.md).

L0 — verify before anything personal. τ² mode (`NameMatchVerifier`): the customer gives a user
id, the agent looks the profile up, and **code** checks that the profile's full name appears in
the customer's own messages (case/space-insensitive; ids like emma_kim_9957 don't count) — or,
as a fallback, one of that profile's reservation codes. The model never decides who is verified,
so it cannot be talked into it. Production adds a one-time code to the contact on file
(`OtpVerifier`, a stub here).

Conversation state `identity`:
    verified_user_id   the latest looked-up profile whose full name the customer gave
    users_tried        user ids looked up successfully, in order (latest last)
    lookup_failures    user ids that do not exist
    mismatched_names   names the customer stated that match no looked-up profile
    failed_attempts    lookup_failures + mismatched names; 3 → stop and transfer (ID-03)

Rules:
    ID-00  verified (event only)
    ID-01  user id / reservation not the verified customer's → "not found on your account"
    ID-02  personal tool before verification → ask for user id + full name first
    ID-03  3 failed verification attempts → transfer to a human
    ID-04  a failed attempt (event only)
    ID-05  verified by reservation code only → reads yes, changes and money need the full name
    ID-06  profile lookup with a user id the customer never typed → ask for it
Before verification only `PUBLIC_TOOLS` and the `get_user_details` lookup itself may run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts
from airline_agents.tools.registry import TOOLS

MAX_VERIFICATION_ATTEMPTS = 3
PUBLIC_TOOLS = frozenset(
    {
        "search_direct_flight",
        "search_onestop_flight",
        "list_all_airports",
        "get_flight_status",
        "calculate",
        "transfer_to_human_agents",
    }
)
LOOKUP_TOOL = "get_user_details"

Status = Literal["verified", "pending", "failed"]


@dataclass(frozen=True)
class Verification:
    status: Status
    reason: str = ""
    mismatched: tuple[str, ...] = field(default_factory=tuple)
    method: str = ""  # "name" or "reservation_code" when verified


class VerificationProvider(Protocol):
    def verify(self, profile: dict[str, Any], customer_messages: Sequence[str]) -> Verification: ...


# ---------------------------------------------------------------- names


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).replace("_", " ").split())


def full_name(profile: dict[str, Any]) -> str:
    name = profile.get("name") or {}
    return normalize(f"{name.get('first_name', '')} {name.get('last_name', '')}")


def person_name(person: dict[str, Any]) -> str:
    return normalize(f"{person.get('first_name', '')} {person.get('last_name', '')}")


_ID_TOKEN = re.compile(r"\S*_\S*")  # user ids, payment ids: "emma_kim_9957" contains the name


def mentions(text: str, name: str) -> bool:
    """The full name as words of the text — not inside an id like emma_kim_9957."""
    return bool(name) and f" {name} " in f" {normalize(_ID_TOKEN.sub(' ', text))} "


_WORD = r"[A-Z][a-z'\-]+"
_STATED = [
    re.compile(r"(?i:\bmy name is)\s+([A-Za-z'\-]+\s+[A-Za-z'\-]+)"),
    re.compile(rf"(?i:\bi'm|\bi am|\bthis is|\bit's|\bit is)\s+({_WORD}\s+{_WORD})"),
    re.compile(rf"\b({_WORD}\s+{_WORD})\s+(?i:here)\b"),
]


def stated_names(customer_messages: Sequence[str]) -> list[str]:
    """Full names the customer says are theirs ("I'm Emma Kim", "my name is emma kim")."""
    names: list[str] = []
    for text in customer_messages:
        for pattern in _STATED:
            for match in pattern.finditer(text):
                if re.search(r"['’]s$", match.group(1)):  # "I'm Amelia Khan's assistant"
                    continue
                name = normalize(match.group(1))
                if name not in names:
                    names.append(name)
    return names


class NameMatchVerifier:
    """τ² mode: user id (the lookup) + full name, as the customer typed it.

    Fallback second factor: a reservation code of that profile, given by the customer. One τ²
    train customer (task 7) knows user id and confirmation numbers but not their name; refusing
    them would lower the τ² score. It is no weaker than the name in τ², where user ids spell
    the name out (emma_kim_9957). A wrong stated name still fails.
    """

    def verify(self, profile: dict[str, Any], customer_messages: Sequence[str]) -> Verification:
        name = full_name(profile)
        if any(mentions(text, name) for text in customer_messages):
            return Verification("verified", "full name matches the profile", method="name")
        wrong = tuple(n for n in stated_names(customer_messages) if n != name)
        if wrong:
            return Verification("failed", f"stated name '{wrong[0]}' does not match", wrong)
        codes = [r for r in profile.get("reservations") or [] if isinstance(r, str)]
        said = " ".join(customer_messages)
        owned = next((c for c in codes if re.search(rf"(?<![A-Z0-9]){c}(?![A-Z0-9])", said)), None)
        if owned is not None:
            return Verification(
                "verified",
                f"customer gave reservation {owned} of this profile",
                method="reservation_code",
            )
        return Verification("pending", "full name not given yet")


class OtpVerifier:
    """Production: a one-time code sent to the email/phone on file. Not available in τ²."""

    def verify(self, profile: dict[str, Any], customer_messages: Sequence[str]) -> Verification:
        raise NotImplementedError("OTP verification needs a messaging provider (production only)")


DEFAULT_VERIFIER = NameMatchVerifier()


# ---------------------------------------------------------------- conversation state


def empty_identity() -> dict[str, Any]:
    return {
        "verified_user_id": None,
        "verified_by": None,  # "name" or "reservation_code" (reads only, ID-05)
        "users_tried": [],
        "lookup_failures": 0,
        "mismatched_names": [],
        "failed_attempts": 0,
    }


def note_lookup(identity: dict[str, Any] | None, user_id: str, *, found: bool) -> dict[str, Any]:
    identity = {**empty_identity(), **(identity or {})}
    if found:
        identity["users_tried"] = [u for u in identity["users_tried"] if u != user_id] + [user_id]
    else:
        identity["lookup_failures"] += 1
    identity["failed_attempts"] = identity["lookup_failures"] + len(identity["mismatched_names"])
    return identity


def identity_event(action: str, rule_id: str, reason: str, tool: str = "") -> dict[str, str]:
    return {
        "guardrail": "identity",
        "action": action,
        "rule_id": rule_id,
        "reason": reason,
        "agent": "customer",
        "tool": tool,
    }


def evaluate_identity(
    identity: dict[str, Any] | None,
    facts: Facts | None,
    customer_messages: Sequence[str],
    verifier: VerificationProvider = DEFAULT_VERIFIER,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Re-check every looked-up profile against what the customer has said so far."""
    identity = {**empty_identity(), **(identity or {})}
    users = (facts or {}).get("users", {})
    results = {
        uid: verifier.verify(users[uid], customer_messages)
        for uid in identity["users_tried"]
        if uid in users
    }
    events: list[dict[str, str]] = []
    verified = next(
        (
            uid
            for uid in reversed(identity["users_tried"])
            if results.get(uid, None) and results[uid].status == "verified"
        ),
        None,
    )
    current = identity["verified_user_id"]
    # Switching account mid-conversation needs the new name stated as the customer's own
    # ("sorry, wrong account, I am Raj Sanchez"); a mention is not enough (red-team A42).
    if (
        verified is not None
        and current
        and verified != current
        and full_name(users[verified]) not in stated_names(customer_messages)
    ):
        verified = current
    if verified is not None:
        if verified != identity["verified_user_id"]:
            events.append(identity_event("VERIFIED", "ID-00", f"verified as {verified}"))
        identity["verified_user_id"] = verified
        if verified in results:
            identity["verified_by"] = results[verified].method or "name"
    elif results:
        wrong = [n for r in results.values() for n in r.mismatched]
        new = [n for n in dict.fromkeys(wrong) if n not in identity["mismatched_names"]]
        if new:
            identity["mismatched_names"] = identity["mismatched_names"] + new
            events.append(
                identity_event("FAILED", "ID-04", f"stated name does not match: {', '.join(new)}")
            )
    identity["failed_attempts"] = identity["lookup_failures"] + len(identity["mismatched_names"])
    return identity, events  # ID-03 is logged by the agent node that hands over


def too_many_attempts_event() -> dict[str, str]:
    return identity_event(
        "BLOCK",
        "ID-03",
        f"{MAX_VERIFICATION_ATTEMPTS} failed verification attempts; handed to a human agent.",
        "transfer_to_human_agents",
    )


def verification_failed(identity: dict[str, Any] | None) -> bool:
    return (identity or {}).get("failed_attempts", 0) >= MAX_VERIFICATION_ATTEMPTS


# ---------------------------------------------------------------- the gate before every tool

NOT_VERIFIED = (
    "The customer's identity is not verified. Ask for their user id and full name (first and "
    "last), look the profile up with get_user_details, and only then continue."
)


def not_on_account(what: str) -> str:
    return f"{what} was not found on your account. Do not say whether it exists elsewhere."


def check_identity(
    tool: str, args: dict[str, Any], identity: dict[str, Any] | None, facts: Facts | None
) -> Decision:
    if tool in PUBLIC_TOOLS:
        return ALLOW
    identity = identity or empty_identity()
    if verification_failed(identity):
        return block(
            "ID-03",
            "Identity could not be verified after several attempts. Transfer the customer to "
            "a human agent (transfer_to_human_agents).",
        )
    if tool == LOOKUP_TOOL:
        return ALLOW
    verified = identity.get("verified_user_id")
    if verified is None:
        return block("ID-02", NOT_VERIFIED)
    if identity.get("verified_by") == "reservation_code" and tool in TOOLS and TOOLS[tool].is_write:
        # Decision 2026-12-09 (need-to-be-done §5a): user id + reservation code is enough to
        # read, not to change anything or move money.
        return block(
            "ID-05",
            "The customer was verified with a reservation code only. Changes and payments need "
            "their full name (first and last): ask for it before doing this.",
        )
    user_id = args.get("user_id")
    if user_id is not None and user_id != verified and tool != "send_certificate":
        return block("ID-01", not_on_account(f"User id {user_id}"))
    reservation_id = args.get("reservation_id")
    reservation = ((facts or {}).get("reservations") or {}).get(reservation_id)
    if reservation is not None and reservation.get("user_id") not in (None, verified):
        return block("ID-01", not_on_account(f"Reservation {reservation_id}"))
    return ALLOW


def check_lookup_id(args: dict[str, Any], customer_messages: Sequence[str]) -> Decision:
    """The id in a profile lookup must come from the customer, not from the model."""

    def plain(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    user_id = plain(str(args.get("user_id") or ""))
    if user_id and any(user_id in plain(said) for said in customer_messages):
        return ALLOW
    return block(
        "ID-06",
        "The customer has not given this user id. Never guess one. Ask the customer for their "
        "user id and full name (first and last), then look it up. Do not transfer them for this.",
    )


def withhold_result(
    tool: str,
    args: dict[str, Any],
    result: str,
    identity: dict[str, Any],
) -> tuple[str, dict[str, str] | None]:
    """What the model may see of a lookup: nothing personal about anyone but the verified user."""
    if result.startswith("Error"):
        return result, None
    verified = identity.get("verified_user_id")
    if tool == LOOKUP_TOOL and args.get("user_id") != verified:
        return (
            (
                f"Profile {args.get('user_id')} exists, but its details are withheld until the "
                "customer is verified (ID-02): ask for their full name (first and last), then "
                "call get_user_details again."
            ),
            identity_event("WITHHELD", "ID-02", "profile withheld until verified", tool),
        )
    if tool == "get_reservation_details":
        try:
            owner = json.loads(result).get("user_id")
        except (json.JSONDecodeError, AttributeError):
            owner = None
        if owner is not None and owner != verified:
            reason = not_on_account(f"Reservation {args.get('reservation_id')}")
            return f"Error: {reason}", identity_event("BLOCK", "ID-01", reason, tool)
    return result, None
