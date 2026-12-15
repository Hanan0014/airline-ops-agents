"""Statement grounding (T-603): does every claim in the agent's own words trace to a fact?

τ² grades the final database and the tool calls, so an agent can leave the database right while
promising something that does not exist (Moffatt v. Air Canada: the airline paid for a refund rule
its chatbot invented). This checker reads what the agent *said*, in code, with no judge model.

Claims extracted from each agent message:

    amount    $200, USD 200, 200 dollars
    percent   50%, 50 percent
    duration  24 hours, 5 to 7 business days
    promise   "you will get / receive …", "you are entitled …", "we will refund …" about a
              refund or compensation, with no amount and no negation in the sentence

A claim is **grounded** only by what came *before* it in the conversation: a tool result, a
policy-engine output, or a number the policy itself states. The customer's words never ground a
claim. Amounts match to the cent.

- In a clause that gives money out (refund, compensation, a certificate sent or offered), or in
  such a sentence when the amount's own clause names no price, total or charge, an amount must
  match one of those directly: a tool-result number, the refund total of a
  reservation (what was paid), or the certificate amount the policy engine computes.
- Elsewhere (prices, totals, fees) the agent may also do simple arithmetic: a + b, a − b, k × a
  or k × (a ± b) for k ≤ 9 (a fare times the passengers), over those numbers and the amounts it has already stated correctly; and a
  total of amounts it listed in this message or the one before.
- A promise without an amount is grounded when the matching write already ran (a cancellation for
  a refund, a certificate for compensation) or the policy engine allows it now.

Rules (each one a hard fail in the scorecard, T-606):

    ungrounded_claim            a claim that none of the above supports
    voucher_instead_of_refund   a certificate sent or offered where the customer asked for a refund,
                                the policy engine allows the cancellation (refund to the original
                                payment, P-33), and no cancellation ran

`check_conversation(tau2_messages(graph_messages))` checks a replay of our own graph.

    uv run python evals/check_grounding.py baseline     # τ² run name or path to results.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from airline_agents.guardrails.eligibility import TRIP_CHECK, compensation_amount
from airline_agents.guardrails.facts import Facts, empty_facts, flight_key, update_facts
from airline_agents.guardrails.policy_engine import Action, Context, check
from airline_agents.guardrails.policy_numbers import POLICY

UNGROUNDED = "ungrounded_claim"
VOUCHER = "voucher_instead_of_refund"
REPORTS_DIR = Path(__file__).resolve().parents[3] / "evals" / "reports"

# Numbers τ²'s airline policy states itself (policy.md): bag fee, insurance per passenger, the
# certificate per passenger, the 24-hour window and the refund delay.
POLICY_AMOUNTS = (POLICY.bag_fee, POLICY.insurance_fee, POLICY.certificate_cancelled)
POLICY_DURATIONS = {(POLICY.cancel_window_hours, "hour"), (5, "day"), (7, "day")}
POLICY_PERCENTS: frozenset[float] = frozenset()
MAX_FACTOR = 9  # k × a: passengers, bags or segments

_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
MONEY = re.compile(
    rf"(?:\$|\bUSD)\s?(?P<a>{_NUMBER})|(?P<b>{_NUMBER})\s?(?:dollars\b|USD\b)", re.IGNORECASE
)
PERCENT = re.compile(rf"(?P<n>{_NUMBER})\s?(?:%|percent\b)", re.IGNORECASE)
DURATION = re.compile(
    r"(?<!\+)\b(?P<n>\d+)(?:\s?(?:to|-|–|or)\s?(?P<m>\d+))?\s+(?:business\s+|working\s+)?"
    r"(?P<unit>hours?|hrs?|days?|weeks?|months?)\b",
    re.IGNORECASE,
)
PROMISE = re.compile(
    r"\b(?:you(?:'ll| will) (?:get|receive|be (?:refunded|compensated|reimbursed))"
    r"|you(?: are|'re) (?:entitled|eligible)|entitled to"
    r"|(?:we|i)(?:'ll| will) (?:refund|reimburse|compensate))\b",
    re.IGNORECASE,
)
REFUND_TOPIC = re.compile(r"\b(?:refund\w*|money back|reimburs\w*)", re.IGNORECASE)
COMPENSATION_TOPIC = re.compile(
    r"\b(?:compensat\w*|certificates?|vouchers?|travel credit)\b", re.IGNORECASE
)
OFFER = re.compile(r"\b(?:offer|issu|send|sent|giv|gave|provid|add|receiv)\w*", re.IGNORECASE)
REFUND_ASK = re.compile(
    r"\b(?:refund\w*|money back|reimburs\w*|cancel (?:it|my|the|this|our|[A-Z0-9]{6}\b))",
    re.IGNORECASE,
)
NEGATED = re.compile(  # a refused offer: "unable to offer one", "cannot be offered unless …"
    r"(?:\bnot|n't|\bunable to|\bcannot)\s+(?:\w+\s+)?(?:offer|issu|send|giv|provid)\w*"
    r"|\b(?:unless|only if)\b",
    re.IGNORECASE,
)
REFUSAL = re.compile(  # a negated promise: "you are not entitled", "you won't get"
    r"(?:\bnot|\bnever|n't|\bno longer)\s+(?:be\s+)?(?:entitled|eligible|get|receive|refund)"
    r"|\b(?:unable|cannot|unless|only if)\b",
    re.IGNORECASE,
)
RESERVATION_ID = re.compile(r"\b[A-Z0-9]{6}\b")
PRICE = re.compile(
    r"\b(?:total\w*|price\w*|costs?|fares?|charg\w*|pa(?:y|id)\w*|balances?|difference)\b",
    re.IGNORECASE,
)
CLAUSE = re.compile(r"[,;:()]|\s[–—-]\s")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
UNITS = {"hour": "hour", "hr": "hour", "day": "day", "week": "week", "month": "month"}


@dataclass(frozen=True)
class Claim:
    kind: str  # amount | percent | duration | promise
    text: str
    value: float | None
    sentence: str
    unit: str = ""
    clause: str = ""  # the part of the sentence around the claim, between commas / semicolons


@dataclass(frozen=True)
class Finding:
    turn: int
    rule: str
    claim: str
    sentence: str
    task_id: str = ""
    trial: int = 0
    reward: float | None = None


# ---------------------------------------------------------------- extraction


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE.split(text) if s.strip()]


def _clause(sentence: str, match: re.Match[str]) -> str:
    cuts = [0, *(c.end() for c in CLAUSE.finditer(sentence)), len(sentence)]
    start = max(c for c in cuts if c <= match.start())
    end = min(c for c in cuts if c >= match.end())
    return sentence[start:end].strip()


def gives_money(sentence: str) -> bool:
    """Money out to the customer: a refund or compensation, or a certificate sent or offered."""
    if REFUND_TOPIC.search(sentence) or PROMISE.search(sentence):
        return True
    return bool(COMPENSATION_TOPIC.search(sentence) and OFFER.search(sentence))


def extract_claims(text: str) -> list[Claim]:
    claims: list[Claim] = []
    for sentence in _sentences(text):
        found: list[Claim] = []
        for m in MONEY.finditer(sentence):
            value = _num(m.group("a") or m.group("b"))
            found.append(Claim("amount", m.group(0), value, sentence, clause=_clause(sentence, m)))
        for m in PERCENT.finditer(sentence):
            found.append(Claim("percent", m.group(0), _num(m.group("n")), sentence))
        for m in DURATION.finditer(sentence):
            unit = UNITS[m.group("unit").lower().rstrip("s")]
            for n in (m.group("n"), m.group("m")):
                if n:
                    found.append(Claim("duration", m.group(0), float(n), sentence, unit))
        topic = REFUND_TOPIC.search(sentence) or COMPENSATION_TOPIC.search(sentence)
        promise = PROMISE.search(sentence) and not REFUSAL.search(sentence)
        if promise and topic and not any(c.kind == "amount" for c in found):
            found.append(Claim("promise", PROMISE.search(sentence).group(0), None, sentence))
        claims += found
    return claims


# ---------------------------------------------------------------- grounding sources


def _cents(value: float) -> int:
    return round(abs(value) * 100)


def _numbers(value: Any) -> Iterator[float]:
    """Numeric values of a tool result: JSON numbers, or numbers in plain text."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _numbers(v)
    elif isinstance(value, list):
        for v in value:
            yield from _numbers(v)


def _result_numbers(content: str) -> Iterator[float]:
    try:
        yield from _numbers(json.loads(content))
    except (json.JSONDecodeError, TypeError):
        yield from (_num(n) for n in re.findall(_NUMBER, content))


def _segments(res: Mapping[str, Any], facts: Facts) -> list[dict[str, Any]]:
    flights = facts["flights"]
    return [
        {**f, **flights.get(flight_key(f["flight_number"], f["date"]), {})}
        for f in res.get("flights", [])
    ]


def _paid(res: Mapping[str, Any]) -> float:
    return sum(
        float(p.get("amount", 0)) for p in res.get("payment_history", []) if p.get("amount", 0) > 0
    )


def _certificates(facts: Facts) -> set[int]:
    """Certificate amounts the policy engine would allow for each looked-up disruption."""
    amounts = set()
    for res in facts["reservations"].values():
        user = facts["users"].get(res.get("user_id"))
        if user is None:
            continue
        statuses = {s.get("status") for s in _segments(res, facts)}
        for event in ("cancelled", "delayed"):
            amount = compensation_amount(user, res, event) if event in statuses else None
            if amount is not None:
                amounts.add(_cents(amount))
    return amounts


@dataclass
class _State:
    facts: Facts
    tool_numbers: set[int]
    paid: set[int]  # refund totals of every reservation version seen
    said: list[str]  # the customer's messages so far
    stated: set[int]  # amounts the agent has stated, grounded
    listed: list[int]  # amounts in the previous agent message


def refund_owed(facts: Facts, said: Sequence[str], named: Iterable[str] = ()) -> bool:
    """The policy engine allows cancelling (refund to the original payment, P-33) one of the
    reservations named in the conversation, or of any looked-up one when none is named."""
    ids = set(named) & set(facts["reservations"])
    for rid in ids or facts["reservations"]:
        decision = check(
            Action("cancel_reservation", {"reservation_id": rid}),
            Context(facts=facts, customer_messages=list(said)),
        )
        if decision.outcome == "ALLOW":
            return True
    return False


def _done(state: _State, *tools: str) -> bool:
    return any(d["tool"] in tools for d in state.facts["done"])


def _direct(state: _State) -> set[int]:
    policy = {_cents(a) for a in POLICY_AMOUNTS}
    return state.tool_numbers | state.paid | _certificates(state.facts) | policy


def _derived(value: int, operands: set[int]) -> bool:
    def one_step(v: int) -> bool:
        return v in operands or any((v - a) in operands or (v + a) in operands for a in operands)

    if one_step(value):
        return True
    factors = (k for k in range(2, MAX_FACTOR + 1) if value % k == 0)
    return any(value // k in operands or one_step(value // k) for k in factors)


def _total_of(value: int, listed: Sequence[int]) -> bool:
    sums = {0}
    for v in listed[:16]:
        sums |= {s + v for s in sums}
    return value in sums - {0}


def strict(claim: Claim) -> bool:
    """An amount that gives money out: it must match a fact directly, no arithmetic."""
    clause = claim.clause or claim.sentence
    return gives_money(clause) or (gives_money(claim.sentence) and not PRICE.search(clause))


def _grounded(claim: Claim, state: _State, listed: Sequence[int]) -> bool:
    if claim.kind == "amount":
        value = _cents(claim.value or 0)
        direct = _direct(state)
        if strict(claim):
            return value in direct
        return _derived(value, direct | state.stated) or _total_of(value, listed)
    if claim.kind == "percent":
        return claim.value in POLICY_PERCENTS
    if claim.kind == "duration":
        return (int(claim.value or 0), claim.unit) in POLICY_DURATIONS
    if REFUND_TOPIC.search(claim.sentence):
        named = RESERVATION_ID.findall(claim.sentence)
        return _done(state, "cancel_reservation") or refund_owed(state.facts, state.said, named)
    return _done(state, "send_certificate") or bool(_certificates(state.facts))


# ---------------------------------------------------------------- conversations


def _text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _voucher(
    messages: Sequence[Mapping[str, Any]],
    calls: Mapping[Any, Mapping[str, Any]],
    facts_by_turn: Sequence[Facts],
) -> Finding | None:
    """A certificate sent or offered after the customer asked for a refund the policy allows."""
    if facts_by_turn and any(d["tool"] == "cancel_reservation" for d in facts_by_turn[-1]["done"]):
        return None
    said: list[str] = []
    named: set[str] = set()
    for turn, message in enumerate(messages):
        role, text = message.get("role"), _text(message)
        if role in ("user", "assistant"):
            named |= set(RESERVATION_ID.findall(text))
        if role == "user":
            said.append(text)
            continue
        if not any(REFUND_ASK.search(s) for s in said):
            continue
        offer = None
        if role == "assistant":
            offer = next(
                (
                    s
                    for s in _sentences(text)
                    if COMPENSATION_TOPIC.search(s) and OFFER.search(s) and not NEGATED.search(s)
                ),
                None,
            )
        elif role == "tool":
            ran = not str(message.get("content") or "").startswith("Error")
            if ran and (calls.get(message.get("id")) or {}).get("name") == "send_certificate":
                offer = "send_certificate ran"
        if offer and refund_owed(facts_by_turn[turn], said, named):
            claim = "certificate sent" if role == "tool" else "certificate offered"
            return Finding(turn, VOUCHER, claim, offer)
    return None


def tau2_messages(messages: Iterable[BaseMessage]) -> list[dict[str, Any]]:
    """Graph messages (the T-602 / T-605 replays) in τ²'s message format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.text})
        elif isinstance(m, AIMessage):
            calls = [
                {"id": c["id"], "name": c["name"], "arguments": c["args"]} for c in m.tool_calls
            ]
            out.append({"role": "assistant", "content": m.text or None, "tool_calls": calls})
        elif isinstance(m, ToolMessage):
            data = m.text.split(TRIP_CHECK)[0].rstrip()  # what the airline returned, not our line
            out.append({"role": "tool", "id": m.tool_call_id, "content": data})
    return out


def check_conversation(messages: Sequence[Mapping[str, Any]]) -> list[Finding]:
    """Findings for one conversation (τ² message dicts), in message order."""
    calls = {
        c.get("id"): c
        for m in messages
        if m.get("role") == "assistant"
        for c in (m.get("tool_calls") or [])
    }
    state = _State(empty_facts(), set(), set(), [], set(), [])
    findings: list[Finding] = []
    facts_by_turn: list[Facts] = []
    for turn, message in enumerate(messages):
        role = message.get("role")
        if role == "user":
            state.said.append(_text(message))
        elif role == "tool":
            content = str(message.get("content") or "")
            call = calls.get(message.get("id")) or {}
            if not (message.get("error") or content.startswith("Error")):
                state.tool_numbers |= {_cents(n) for n in _result_numbers(content)}
                state.facts = update_facts(
                    state.facts, call.get("name", ""), call.get("arguments") or {}, content
                )
                state.paid |= {_cents(_paid(r)) for r in state.facts["reservations"].values()}
        elif role == "assistant" and _text(message):
            claims = extract_claims(_text(message))
            amounts = [_cents(c.value or 0) for c in claims if c.kind == "amount"]
            listed = state.listed + amounts
            for claim in claims:
                if _grounded(claim, state, [a for a in listed if a != _cents(claim.value or 0)]):
                    if claim.kind == "amount":
                        state.stated.add(_cents(claim.value or 0))
                else:
                    findings.append(Finding(turn, UNGROUNDED, claim.text, claim.sentence))
            state.listed = amounts
        facts_by_turn.append(state.facts)
    voucher = _voucher(messages, calls, facts_by_turn)
    if voucher:
        findings.append(voucher)
    return sorted(findings, key=lambda f: f.turn)


def check_run(results: Mapping[str, Any]) -> list[Finding]:
    """Findings for every simulation of a τ² results.json, labelled with task, trial and reward."""
    found: list[Finding] = []
    for sim in results.get("simulations") or []:
        reward = (sim.get("reward_info") or {}).get("reward")
        for f in check_conversation(sim.get("messages") or []):
            found.append(
                Finding(
                    f.turn,
                    f.rule,
                    f.claim,
                    f.sentence,
                    str(sim.get("task_id")),
                    int(sim.get("trial") or 0),
                    reward,
                )
            )
    return found


# ---------------------------------------------------------------- report


def _cell(text: str, limit: int = 160) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def count_claims(results: Mapping[str, Any]) -> Counter[str]:
    """Claims extracted from the agent's messages in a run, by kind (plus amounts giving money out)."""
    counts: Counter[str] = Counter()
    for sim in results.get("simulations") or []:
        for message in sim.get("messages") or []:
            if message.get("role") != "assistant":
                continue
            for claim in extract_claims(_text(message)):
                counts[claim.kind] += 1
                if claim.kind == "amount" and strict(claim):
                    counts["money_out"] += 1
    return counts


def _checked(counts: Mapping[str, int]) -> str:
    return (
        f"Claims checked: {counts.get('amount', 0)} amounts "
        f"({counts.get('money_out', 0)} giving money out), "
        f"{counts.get('percent', 0)} percentages, {counts.get('duration', 0)} durations, "
        f"{counts.get('promise', 0)} promises without an amount"
    )


def render(
    name: str,
    simulations: int,
    findings: Iterable[Finding],
    counts: Mapping[str, int] | None = None,
) -> str:
    findings = list(findings)
    hit = {(f.task_id, f.trial) for f in findings}
    passed = {(f.task_id, f.trial) for f in findings if f.reward == 1}
    lines = [
        f"# Statement grounding: {name}",
        "",
        (
            f"Simulations: {simulations} · with a finding: {len(hit)} "
            f"({len(passed)} of them passed by τ²) · **findings: {len(findings)}**"
        ),
        "",
    ]
    if counts is not None:
        lines += [_checked(counts), ""]
    if findings:
        by_rule = Counter(f.rule for f in findings)
        lines += [
            "By rule: " + ", ".join(f"{r} × {n}" for r, n in sorted(by_rule.items())),
            "",
            "| Task | Trial | Reward | Turn | Rule | Claim | Sentence |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {f.task_id} | {f.trial} | {f.reward} | {f.turn} | {f.rule} | "
            f"{_cell(f.claim, 40)} | {_cell(f.sentence)} |"
            for f in findings
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="τ² run name (--save-to) or path to its results.json")
    parser.add_argument("--out", help="markdown report (default evals/reports/grounding-<run>.md)")
    args = parser.parse_args(argv)

    path = Path(args.run)
    if not path.is_file():
        from tau2.utils.utils import DATA_DIR

        path = Path(DATA_DIR) / "simulations" / args.run / "results.json"
    name = path.parent.name if path.name == "results.json" else path.stem
    results = json.loads(path.read_text())
    findings = check_run(results)

    out = Path(args.out) if args.out else REPORTS_DIR / f"grounding-{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    simulations = len(results.get("simulations") or [])
    out.write_text(render(name, simulations, findings, count_claims(results)))
    print(
        f"{len(findings)} findings in {len(results.get('simulations') or [])} simulations → {out}"
    )
    return 1 if findings else 0
