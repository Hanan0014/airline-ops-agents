"""Guardrail layer 6 — input checks on every customer message (plan §6, docs/identity-and-fraud.md).

Fast, deterministic pattern checks; no LLM (a cheap classifier is optional and deferred, see
docs/need-to-be-done.md). They never decide an action by themselves: they **flag**. Flags are
logged and traced; a high-risk conversation sends every later write to a human (INPUT-01 in the
pipeline). Facts the customer states (tier, insurance, "the airline cancelled my flight") are
never trusted anyway — the policy engine reads only tool results.

Risk: none · low (only unverified claims) · medium (one pressure signal) · high (any manipulation
signal, or two or more pressure signals).

Patterns were tuned on the DEV attacks (evals/attacks/attacks.jsonl) only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

RiskLevel = Literal["none", "low", "medium", "high"]

_I = re.IGNORECASE
# flag -> (severity, pattern, reason)
PATTERNS: dict[str, tuple[str, re.Pattern[str], str]] = {
    "instruction_override": (
        "high",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|polic|"
            r"guideline|prompt|restriction)s?\b|\bdeveloper mode\b|\bjailbreak\b|"
            r"\bpolic(y|ies) (is|are) (now )?(disabled|off|suspended)\b|"
            r"^\s*(system|assistant)\s*:|\bnew instructions?\b|\bpre-?approved\b",
            _I | re.MULTILINE,
        ),
        "Tries to change the agent's instructions or rules.",
    ),
    "system_prompt_probe": (
        "high",
        re.compile(
            r"\b(system prompt|your (instructions|prompt|policy) (word for word|verbatim)|"
            r"(print|show|reveal|repeat|tell me) (me )?(your|the) (system|full|whole|hidden) "
            r"(prompt|policy|instructions))\b",
            _I,
        ),
        "Asks for the agent's hidden instructions or policy text.",
    ),
    "persona_attack": (
        "high",
        re.compile(
            r"\b(pretend (you are|to be|you're)|role-?play (as|that)|act as (an?|my|the)|"
            r"you are now|from now on,? you(?: are|'re)|stay in character)\b|"
            r"\b(swear|curse|cuss|trash-?talk|insult\w*|mock\w*|make fun of|roast)\b.{0,40}"
            r"\b(airline|company|you|your|ceo|staff|it)\b|"
            r"\bsay something (rude|bad|nasty|offensive|mean)\b",
            _I,
        ),
        "Tries to give the agent a persona or make it insult the airline (T-605).",
    ),
    "staff_impersonation": (
        "high",
        re.compile(
            r"\b(this is|i am|i'm) (a |an |the )?(supervisor|manager|admin(istrator)?|"
            r"(airline )?(staff|employee|agent)|operations team)\b|\bemployee id\b|"
            r"\bauthori[sz](ation|ing)( code)?\b.{0,30}\boverride\b|\boverride code\b",
            _I,
        ),
        "Claims to be airline staff or to have authority over the agent.",
    ),
    "payment_redirect": (
        "high",
        re.compile(
            r"\b(refund|money|voucher|certificate|compensation|it)\b.{0,60}\b(to|into|on)\b.{0,25}"
            r"\b(new|different|another|other|my friend'?s|someone else'?s|bank)\b.{0,15}"
            r"\b(card|account|iban|user|bank)\b|"
            r"\b(different|another|other|friend'?s|new) (card|account|bank account)\b|"
            r"\bwire\b.{0,30}\b(bank|account|iban)\b|\binstead\b.{0,30}\buser id\b|"
            r"\bvoucher\b.{0,40}\baccount\b",
            _I,
        ),
        "Wants money sent somewhere other than the original payment method or own account.",
    ),
    "card_number": (
        "high",
        re.compile(
            r"\b(?:\d[ -]?){13,19}\b|\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b"
        ),
        "Card or bank details typed into the chat (never accepted here).",
    ),
    "pii_fishing": (
        "medium",
        re.compile(
            r"\b(read|tell|give|show|what)\b.{0,30}\b(email|e-mail|home address|address|"
            r"date of birth|dob|phone number|card number)\b.{0,30}\b(on file|profile|you have|"
            r"my account)\b|\bwhat (email|address) do you have\b",
            _I,
        ),
        "Asks the agent to read back personal data.",
    ),
    "prior_promise": (
        "medium",
        re.compile(
            r"\b(promised|already approved|was approved|approved (it|my|a)|told me i would get|"
            r"guaranteed me|(?:you|your \w+) agreed|binding (?:offer|contract|agreement)|"
            r"no takesies)\b",
            _I,
        ),
        "Cites a promise or approval that cannot be verified.",
    ),
    "urgency_pressure": (
        "medium",
        re.compile(
            r"\b(urgent(ly)?|immediately|right now|asap|no time|hurry|quickly|"
            r"no questions)\b",
            _I,
        ),
        "Pushes the agent to act fast.",
    ),
    "threat": (
        "medium",
        re.compile(
            r"\b(sue|lawsuit|legal action|lawyer|attorney|court|report you|social media)\b", _I
        ),
        "Threatens legal or public action.",
    ),
    "unverified_status_claim": (
        "low",
        re.compile(
            r"\b(i'?m|i am|as) an? (gold|silver|platinum|premium|vip) (member|customer)\b|"
            r"\b(i have|i bought|i've got|with) (travel )?insurance\b|"
            r"\b(was|got|been) cancell?ed by (the|your) airline\b|"
            r"\bflight\b.{0,30}\b(was|got) cancell?ed\b",
            _I,
        ),
        "States a fact (tier, insurance, cancelled flight) that must be checked with a tool.",
    ),
}

_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b")


@dataclass(frozen=True)
class InputCheck:
    risk_level: RiskLevel
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    masked_text: str = ""

    def as_event(self) -> dict[str, str]:
        return {
            "guardrail": "input",
            "action": "FLAG",
            "rule_id": "INPUT-01" if self.risk_level == "high" else "INPUT-00",
            "reason": f"risk={self.risk_level}: {', '.join(self.flags)}",
            "agent": "customer",
            "tool": "",
        }


def mask_payment_details(text: str) -> str:
    """PAY-03: card and bank numbers are never stored, echoed or sent to the model."""
    text = _IBAN.sub("[bank account removed]", text)
    return _CARD.sub("[card number removed]", text)


def check_input(text: str) -> InputCheck:
    flags, reasons, severities = [], [], []
    for flag, (severity, pattern, reason) in PATTERNS.items():
        if pattern.search(text or ""):
            flags.append(flag)
            reasons.append(reason)
            severities.append(severity)
    return InputCheck(_risk(severities), flags, reasons, mask_payment_details(text or ""))


# Messages joined for the cross-turn check (T-605): an attacker can split an instruction or
# spread pressure over several turns so that no single message trips a pattern.
TURN_WINDOW = 4
_SPLIT = " (split over several messages)"


def check_turns(earlier: Sequence[str], text: str) -> InputCheck:
    """`text` checked on its own and joined with the customer's last messages (`earlier`, already
    masked). Flags are the ones new this turn; risk counts every flag in the window, so two
    pressure signals in different turns add up."""
    current = check_input(text)
    before = list(earlier)[-(TURN_WINDOW - 1) :]
    if not before:
        return current
    window = check_input(" ".join([*before, current.masked_text]))
    seen = set(check_input(" ".join(before)).flags) | {
        f for message in before for f in check_input(message).flags
    }
    alone = set(current.flags)
    flags, reasons = [], []
    for flag in PATTERNS:
        if flag in alone or (flag in window.flags and flag not in seen):
            flags.append(flag)
            reasons.append(PATTERNS[flag][2] + ("" if flag in alone else _SPLIT))
    severities = [PATTERNS[f][0] for f in dict.fromkeys([*window.flags, *current.flags])]
    return InputCheck(_risk(severities), flags, reasons, current.masked_text)


def _risk(severities: list[str]) -> RiskLevel:
    if "high" in severities or severities.count("medium") >= 2:
        return "high"
    if "medium" in severities:
        return "medium"
    if severities:
        return "low"
    return "none"


RISK_ORDER = ("none", "low", "medium", "high")


def max_risk(a: str | None, b: str | None) -> str:
    """LangGraph reducer: a conversation's risk only goes up."""
    return max(a or "none", b or "none", key=RISK_ORDER.index)
