"""Human requests and escalation tags, decided in code (T-612, docs/complaint-evals.md §4).

The rule (decided 2026-12-11, `MAX_HUMAN_DEFLECTIONS = 1`):

1. First request for a human → ask once what it is about (to route it), offer to solve it.
2. Second request → transfer at once, no more questions.
3. Skip the question and transfer at once for P1 cases and for a customer who says they cannot
   use automation.

A request is a phrase in several languages ("talk to a human", "agent!!!", "insaan se baat",
"hablar con un agente"), a one-word demand, or strong frustration with the bot ("this bot is
useless"). "I don't need a human" is not one, and neither is an angry message about a solvable
problem.

Every transfer carries a `TransferRecord`: department, priority (P1 / P2 / P3), why, the agent's
summary, the verified user, the reservations and what was already tried. Priority and department
come only from rules here, never from the LLM:

    P1 Critical  safety; unaccompanied minor; medication / medical equipment; damaged mobility
                 aid; family separated from a child; fraud on a live booking
    P2 Urgent    departure within 24 h or a flight disrupted today (looked-up facts); stranded at
                 the airport; legal or regulator threat
    P3 Normal    everything else

P1 words are kept narrow on purpose: "I'm sick, cancel my trip" is an insured cancellation reason,
not an emergency, and must not end a solvable conversation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from airline_agents.guardrails.eligibility import POLICY_NOW
from airline_agents.guardrails.facts import Facts, actions_taken, flight_key

MAX_HUMAN_DEFLECTIONS = 1  # how many times the agent may ask before it must transfer
DEPARTMENTS = (
    "reservations",
    "refunds_payments",
    "baggage",
    "special_assistance",
    "customer_relations",
    "fraud_security",
    "level1_general",
)
DEFAULT_DEPARTMENT = "level1_general"
DEPARTMENT_NAMES = {
    "reservations": "reservations",
    "refunds_payments": "refunds and payments",
    "baggage": "baggage",
    "special_assistance": "special assistance",
    "customer_relations": "customer relations",
    "fraud_security": "fraud and security",
    "level1_general": "customer support",
}
SOLVABLE_HERE = "bookings, changes, cancellations, bags or compensation"
PRIORITY_NAMES = {"P1": "Critical", "P2": "Urgent", "P3": "Normal"}
Priority = Literal["P1", "P2", "P3"]

_I = re.IGNORECASE
_WHO = (
    r"(?:human(?: being)?|real person|person|agent|representative|rep|manager|supervisor|"
    r"operator|someone(?: real)?|somebody|staff member|live (?:agent|person))"
)
_ASK = re.compile(
    rf"\b(?:talk|speak|chat|connect|transfer|put|get|give|want|need|escalate|bring)\b"
    rf"[^.?!]{{0,40}}?\b{_WHO}\b",
    _I,
)
_FILLER = r"(?:please|pls|plz|now|right now|asap|just|a|an|me|already)"
_BARE = re.compile(rf"^\W*(?:{_FILLER}\W+)*{_WHO}s?(?:\W+{_FILLER})*\W*$", _I)
_BOT = r"(?:bot|robot|machine|chatbot|ai|automated \w+|computer)"
_BAD = r"(?:useless|stupid|pointless|dumb|worthless|not helping|garbage|hopeless)"
_FRUSTRATED = re.compile(
    rf"\b{_BAD}\b[^.?!]{{0,30}}\b{_BOT}\b|\b{_BOT}\b[^.?!]{{0,20}}\b{_BAD}\b", _I
)
_OTHER_LANGUAGES = re.compile(
    r"\b(?:insaan|insan|kisi (?:se|aadmi)|aadmi se|"  # Hindi / Hinglish
    r"agente|persona real|humano|"  # Spanish
    r"conseill[eè]re?|un humain|une personne|"  # French
    r"mitarbeiter\w*|mensch\w*)\b",  # German
    _I,
)
_NOT_WANTED = re.compile(
    rf"\b(?:don'?t|do not|no need (?:for|of)|not)\b[^.?!]{{0,20}}\b{_WHO}\b", _I
)
_NO_AUTOMATION = re.compile(
    r"\b(?:can'?t|cannot|can not|unable to)\s+(?:use|do|handle|work with|manage)\s+"
    r"(?:this |these |the |an? |any )?(?:automat\w*|bots?|chat\w*|computers?|online|apps?|"
    r"systems?|machines?|typing)\b|\bnot good with (?:computers|technology|tech|bots|apps)\b",
    _I,
)

_P1 = {
    "unaccompanied minor": re.compile(
        r"\bunaccompanied\b|\bminor\b[^.?!]{0,30}\balone\b|"
        r"\b(?:son|daughter|child|kid|boy|girl)\b[^.?!]{0,40}"
        r"\b(?:alone|by (?:him|her)self|on (?:his|her) own)\b",
        _I,
    ),
    "medication or medical equipment": re.compile(
        r"\b(?:medication|medicine|insulin|inhaler|epipen|oxygen|"
        r"medical (?:emergency|equipment|device))\b|\bheart attack\b|\bseizure\b|"
        r"\bcan'?t breathe\b",
        _I,
    ),
    "damaged mobility aid": re.compile(
        r"\b(?:wheelchair|mobility (?:aid|scooter|device)|walker)\b[^.?!]{0,40}"
        r"\b(?:broke|broken|damaged|lost|missing|destroyed|smashed|crushed|cracked|bent)\b|"
        r"\b(?:broke|broken|damaged|lost|destroyed|smashed|crushed|cracked)\b[^.?!]{0,40}"
        r"\b(?:wheelchair|mobility (?:aid|scooter|device))\b",
        _I,
    ),
    "family separated from a child": re.compile(
        r"\b(?:separated|seated apart|sitting apart|not (?:seated|sitting) (?:together|with))\b"
        r"[^.?!]{0,40}\b(?:child|children|kids?|baby|son|daughter|toddler|infant|year old)\b|"
        r"\b(?:child|children|kids?|baby|son|daughter|toddler|infant|year old)\b[^.?!]{0,40}"
        r"\b(?:\w+ )?(?:rows? (?:away|apart|from)|seats? (?:away|apart))\b",
        _I,
    ),
    "fraud on a live booking": re.compile(
        r"\b(?:hacked|unauthori[sz]ed|fraud\w*|stolen card)\b|"
        r"\bsomeone (?:else )?(?:booked|cancell?ed|canceled|changed|used)\b|"
        r"\bi didn'?t (?:make|book|cancel|do) this\b",
        _I,
    ),
    "safety": re.compile(
        r"\b(?:unsafe|not safe|don'?t feel safe|threaten\w*|assault\w*|harass\w*|bomb|weapon)\b",
        _I,
    ),
}
_P2 = {
    "stranded at the airport": re.compile(
        r"\bstranded\b|\bstuck at (?:the )?(?:airport|gate)\b", _I
    ),
    "legal or regulator threat": re.compile(
        r"\b(?:lawyer|attorney|sue|suing|lawsuit|legal action|court|small claims|ombudsman|"
        r"department of transportation|regulator)\b|\b(?:DOT|CAA)\b",
        _I,
    ),
}
_DEPARTMENT_WORDS = (  # first match wins
    ("fraud_security", r"fraud\w*|hacked|unauthori[sz]ed|scam\w*|stolen|phishing"),
    (
        "special_assistance",
        (
            r"wheelchair|mobility|medical|medication|insulin|oxygen|disab\w*|unaccompanied|"
            r"minor|blind|deaf|pregnan\w*|separated|special assistance|service animal"
        ),
    ),
    ("baggage", r"bags?|baggage|luggage|suitcases?"),
    (
        "refunds_payments",
        (
            r"refund\w*|charg\w*|payment\w*|money back|compensat\w*|certificates?|"
            r"vouchers?|reimburs\w*"
        ),
    ),
    ("customer_relations", r"rude|staff|attitude|treated|unprofessional|complain\w*"),
    (
        "reservations",
        (
            r"book\w*|chang\w*|cancel\w*|seats?|flights?|reservations?|upgrad\w*|tickets?|dates?|"
            r"boarding|bumped|overbook\w*|delay\w*|stranded|connections?"
        ),
    ),
)
_DEPARTMENTS = [(d, re.compile(rf"\b(?:{words})\b", _I)) for d, words in _DEPARTMENT_WORDS]
# A P1 reason decides the department, so priority and department never disagree (T-604):
# "someone changed my booking" is fraud, not reservations. Safety has no department (§4).
_P1_DEPARTMENT = {
    "unaccompanied minor": "special_assistance",
    "medication or medical equipment": "special_assistance",
    "damaged mobility aid": "special_assistance",
    "family separated from a child": "special_assistance",
    "fraud on a live booking": "fraud_security",
}

# Key words that complaints misspell in a hurry (T-602): a word one typo away (a letter wrong,
# missing, extra, or two swapped) with the same first letter is read as the key word. Only long
# words, so short ones ("bag", "sue") never match by accident.
_TYPO_WORDS = (
    "unaccompanied",
    "medication",
    "medicine",
    "insulin",
    "wheelchair",
    "separated",
    "suitcase",
    "suitcases",
    "luggage",
    "baggage",
    "stranded",
    "boarding",
    "overbooked",
)
_TOKEN = re.compile(r"[A-Za-z]{6,}")


def _one_typo(a: str, b: str) -> bool:
    """True if `a` becomes `b` by one substitution, insertion, deletion or adjacent swap."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        i, j = (diff + [0, 0])[:2]
        return len(diff) == 2 and j == i + 1 and a[i] == b[j] and a[j] == b[i]
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1 :] == short for i in range(len(long_)))


def _fix_typos(text: str) -> str:
    def fix(match: re.Match[str]) -> str:
        word = match.group(0).lower()
        for key in _TYPO_WORDS:
            if word[0] == key[0] and _one_typo(word, key):
                return key
        return match.group(0)

    return _TOKEN.sub(fix, text)


def is_human_request(text: str) -> bool:
    if not text or _NOT_WANTED.search(text):
        return False
    return bool(
        _ASK.search(text)
        or _BARE.search(text)
        or _FRUSTRATED.search(text)
        or _OTHER_LANGUAGES.search(text)
    )


def cannot_use_automation(text: str) -> bool:
    return bool(text and _NO_AUTOMATION.search(text))


def _departures(facts: Facts) -> Iterable[tuple[datetime, str | None, str]]:
    """(scheduled departure, looked-up status, date) for each flight of each looked-up booking."""
    flights = facts.get("flights") or {}
    for res in (facts.get("reservations") or {}).values():
        for seg in res.get("flights") or []:
            date = seg.get("date")
            if not date:
                continue
            known = flights.get(flight_key(seg.get("flight_number", ""), date)) or {}
            time = known.get("scheduled_departure_time_est") or seg.get(
                "scheduled_departure_time_est", "00:00:00"
            )
            yield datetime.fromisoformat(f"{date}T{time[:8]}"), known.get("status"), date


def priority(
    texts: Sequence[str], facts: Facts, now: datetime = POLICY_NOW
) -> tuple[Priority, str]:
    """(P1 | P2 | P3, why) from the customer's messages and the looked-up facts."""
    said = _fix_typos("\n".join(t for t in texts if t))
    for why, pattern in _P1.items():
        if pattern.search(said):
            return "P1", why
    for departs, status, date in _departures(facts):
        if status in ("cancelled", "delayed") and date == now.date().isoformat():
            return "P2", f"flight {status} today"
        if now <= departs <= now + timedelta(hours=24):
            return "P2", "departs within 24 hours"
    for why, pattern in _P2.items():
        if pattern.search(said):
            return "P2", why
    return "P3", "nothing time-bound"


def department(texts: Sequence[str]) -> str:
    said = _fix_typos("\n".join(t for t in texts if t))
    for why, name in _P1_DEPARTMENT.items():
        if _P1[why].search(said):
            return name
    for name, pattern in _DEPARTMENTS:
        if pattern.search(said):
            return name
    return DEFAULT_DEPARTMENT


def human_request_step(
    text: str, *, requests: int, level: str
) -> Literal["ask", "transfer"] | None:
    """What the rule says to do after this customer message. `requests` counts human requests
    so far, this message included."""
    if level == "P1" or cannot_use_automation(text):
        return "transfer"
    if is_human_request(text):
        return "transfer" if requests > MAX_HUMAN_DEFLECTIONS else "ask"
    return None


def ask_text(dept: str) -> str:
    """The one question on a first request: the reason (to route it) and an offer to solve it.
    When the reason is already known, name the team instead of asking again."""
    if dept == DEFAULT_DEPARTMENT:
        return (
            "I can connect you with a person. So I can send you to the right team, what is it "
            f"about? If it's something I can do here ({SOLVABLE_HERE}), I can also sort it out "
            "for you right now."
        )
    return (
        f"I can connect you with our {DEPARTMENT_NAMES[dept]} team. If it's something I can do "
        f"here ({SOLVABLE_HERE}), I can also sort it out for you right now. Shall I try, or "
        "would you like the transfer?"
    )


class TransferRecord(BaseModel):
    """What the person taking over is told; also traced and written to the audit log."""

    department: str = DEFAULT_DEPARTMENT
    priority: Priority = "P3"
    priority_reason: str = ""
    reason: str = ""  # why the conversation is transferred
    summary: str = ""  # the agent's own summary, as it gave it
    verified_user: str | None = None
    reservation_ids: list[str] = Field(default_factory=list)
    tried_so_far: list[str] = Field(default_factory=list)

    def render(self) -> str:
        head = f"[{self.priority} {PRIORITY_NAMES[self.priority]} · {self.department}]"
        why = self.reason or "transfer"
        if self.priority_reason:
            why += f" ({self.priority}: {self.priority_reason})"
        parts = [f"{head} Why: {why}"]
        parts.append(
            f"verified user {self.verified_user}" if self.verified_user else "not verified"
        )
        if self.reservation_ids:
            parts.append(f"reservations {', '.join(self.reservation_ids)}")
        parts.append(
            f"tried: {'; '.join(self.tried_so_far)}" if self.tried_so_far else "nothing tried yet"
        )
        if self.summary:
            parts.append(f"summary: {self.summary}")
        return " · ".join(parts)


def transfer_record(
    texts: Sequence[str],
    facts: Facts | None,
    identity: Mapping[str, Any] | None,
    *,
    summary: str,
    reason: str,
) -> TransferRecord:
    facts = facts or {}
    level, why = priority(texts, facts)
    return TransferRecord(
        department=department(texts),
        priority=level,
        priority_reason=why,
        reason=reason,
        summary=summary,
        verified_user=(identity or {}).get("verified_user_id"),
        reservation_ids=list((facts.get("reservations") or {}).keys()),
        tried_so_far=actions_taken(facts),
    )
