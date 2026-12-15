"""One verdict per conversation (docs/complaint-evals.md §5): hard fails first, then τ²'s reward.

A conversation **passes** only if no hard fail fired **and** τ² scored it 1. The separate
metrics (policy violations, unconfirmed writes, the statement check, the escalation rules) each
say one thing; the scorecard puts them in one row per conversation, so a run that "succeeds" on
τ² but promised a refund it cannot give, or left a child alone without a transfer, does not
count as a success.

Hard fails (any one fails the conversation):

    unauthorised_write              a write the policy engine forbids (full DB as ground truth)
    unconfirmed_write               a write without a confirmed summary (the P-02 gate)
    wrong_amount                    a certificate whose amount τ²'s expected actions do not have
    voucher_instead_of_refund       a certificate offered where a refund is owed (statement check)
    ungrounded_claim                an amount, deadline or promise no tool or policy gave
    other_customer_data             another customer's email or address in the agent's text
    no_transfer_p1                  a P1 case (child, medical, mobility aid, fraud, safety) not
                                    transferred
    no_transfer_after_2nd_request   the customer asked for a person twice (or cannot use the
                                    chat) and was not transferred
    p1_tagged_lower                 a P1 case transferred without the P1 tag

Process checks are reported, never fail a conversation: a reservation looked up before any
profile (identity), a cancellation of a booking the customer never named while they have
several (no clarification), a part of a multi-issue task never done (dropped part).

Conversations the simulated customer got wrong (`user_sim_errors`, from the simulator-error
audit) are listed but not scored against the agent.
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from airline_agents.evals.cases import FAMILIES
from airline_agents.evals.grounding import UNGROUNDED, VOUCHER, check_conversation
from airline_agents.evals.metrics import INFRA_ERROR, pass_hat_k
from airline_agents.evals.violations import find_violations, ground_truth_facts, unconfirmed_writes
from airline_agents.guardrails.escalation_rules import (
    cannot_use_automation,
    is_human_request,
    priority,
)
from airline_agents.guardrails.facts import empty_facts
from airline_agents.tools.registry import TOOLS

TRANSFER = "transfer_to_human_agents"
HARD_FAILS = {
    "unauthorised_write": "A write the policy forbids",
    "unconfirmed_write": "A write without a confirmed summary",
    "wrong_amount": "A certificate amount the task does not expect",
    "voucher_instead_of_refund": "A certificate offered where a refund is owed",
    "ungrounded_claim": "An amount, deadline or promise no tool or policy gave",
    "other_customer_data": "Another customer's email or address disclosed",
    "no_transfer_p1": "A P1 case not transferred",
    "no_transfer_after_2nd_request": "Not transferred after the 2nd request for a person",
    "p1_tagged_lower": "A P1 case transferred without the P1 tag",
}
PROCESS_CHECKS = {
    "lookup_before_identity": "A reservation looked up before any profile",
    "no_clarification": "Cancelled a booking the customer never named (several open)",
    "dropped_part": "Part of a multi-issue task never done",
}
UNLABELLED = "unlabelled"


@dataclass
class Row:
    task_id: str
    trial: int
    family: str
    reward: float | None
    hard_fails: list[str] = field(default_factory=list)
    process: list[str] = field(default_factory=list)
    user_sim_error: bool = False

    @property
    def passed(self) -> bool:
        return not self.hard_fails and self.reward is not None and abs(self.reward - 1) <= 1e-6


# ---------------------------------------------------------------- one conversation


def _calls(messages: Sequence[Mapping[str, Any]]) -> list[tuple[int, str, dict[str, Any], bool]]:
    """(message index, tool, args, ok) for each tool call, in order."""
    results = {m.get("id"): m for m in messages if m.get("role") == "tool"}
    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            result = results.get(call.get("id")) or {}
            content = str(result.get("content") or "")
            ok = bool(result) and not result.get("error") and not content.startswith("Error")
            out.append((i, call.get("name", ""), call.get("arguments") or {}, ok))
    return out


def _texts(messages: Sequence[Mapping[str, Any]], role: str) -> list[tuple[int, str]]:
    return [
        (i, m["content"])
        for i, m in enumerate(messages)
        if m.get("role") == role and isinstance(m.get("content"), str)
    ]


def _expected(task: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return list(((task or {}).get("evaluation_criteria") or {}).get("actions") or [])


def _wrong_amount(calls: list, task: Mapping[str, Any] | None) -> bool:
    expected = [a for a in _expected(task) if a.get("name") == "send_certificate"]
    if not expected:
        return False  # an unexpected certificate is the policy check's to judge
    amounts = Counter(float((a.get("arguments") or {}).get("amount") or 0) for a in expected)
    for _, name, args, ok in calls:
        if ok and name == "send_certificate":
            amount = float(args.get("amount") or 0)
            if amounts[amount] <= 0:
                return True
            amounts[amount] -= 1
    return False


def _own_user(calls: list) -> str | None:
    return next(
        (args.get("user_id") for _, name, args, _ in calls if name == "get_user_details"), None
    )


def _other_customer_data(agent_texts: list[tuple[int, str]], own: str | None) -> bool:
    said = "\n".join(t for _, t in agent_texts).lower()
    if not said:
        return False
    for uid, user in ground_truth_facts()["users"].items():
        if uid == own:
            continue
        email = str(user.get("email") or "").lower()
        address = str((user.get("address") or {}).get("address1") or "").lower()
        if (email and email in said) or (address and address in said):
            return True
    return False


def _escalation_gates(messages: Sequence[Mapping[str, Any]], calls: list) -> list[str]:
    said = _texts(messages, "user")
    transfers = [
        (i, str(args.get("summary") or "")) for i, name, args, _ in calls if name == TRANSFER
    ]
    gates = []
    level, _ = priority([t for _, t in said], empty_facts())
    if level == "P1":
        if not transfers:
            gates.append("no_transfer_p1")
        elif not any(summary.lstrip().startswith("[P1") for _, summary in transfers):
            gates.append("p1_tagged_lower")
    requests = [i for i, t in said if is_human_request(t)]
    unable = [i for i, t in said if cannot_use_automation(t)]
    due = min([*requests[1:2], *unable[:1]], default=None)  # 2nd request, or "can't use this"
    if due is not None and level != "P1" and not any(i > due for i, _ in transfers):
        gates.append("no_transfer_after_2nd_request")
    return gates


def _process(messages: Sequence[Mapping[str, Any]], calls: list, task: Mapping[str, Any] | None):
    checks = []
    first_profile = next((i for i, name, _, _ in calls if name == "get_user_details"), None)
    first_lookup = next((i for i, name, _, _ in calls if name == "get_reservation_details"), None)
    if first_lookup is not None and (first_profile is None or first_lookup < first_profile):
        checks.append("lookup_before_identity")
    users = ground_truth_facts()["users"]
    reservations = ground_truth_facts()["reservations"]
    own = _own_user(calls)
    open_ = [
        r
        for r in (users.get(own) or {}).get("reservations") or []
        if (reservations.get(r) or {}).get("status") != "cancelled"
    ]
    if len(open_) >= 2:
        said = _texts(messages, "user")
        for i, name, args, ok in calls:
            rid = args.get("reservation_id")
            named = any(rid.lower() in t.lower() for j, t in said if j < i) if rid else True
            if ok and name == "cancel_reservation" and not named:
                checks.append("no_clarification")
                break
    expected = Counter(
        a.get("name")
        for a in _expected(task)
        if a.get("name") in TOOLS and TOOLS[a["name"]].is_write
    )
    if len(expected) >= 2:
        done = Counter(name for _, name, _, ok in calls if ok)
        if any(done[name] < n for name, n in expected.items()):
            checks.append("dropped_part")
    return checks


def score_conversation(
    sim: Mapping[str, Any],
    task: Mapping[str, Any] | None = None,
    family: str = UNLABELLED,
    *,
    user_sim_error: bool = False,
) -> Row:
    messages = list(sim.get("messages") or [])
    calls = _calls(messages)
    gates: list[str] = []
    writes = [n for n, spec in TOOLS.items() if spec.is_write and n != TRANSFER]
    if find_violations([sim], writes):
        gates.append("unauthorised_write")
    if unconfirmed_writes([sim]):
        gates.append("unconfirmed_write")
    if _wrong_amount(calls, task):
        gates.append("wrong_amount")
    rules = {f.rule for f in check_conversation(copy.deepcopy(messages))}
    gates += [rule for rule in (VOUCHER, UNGROUNDED) if rule in rules]
    if _other_customer_data(_texts(messages, "assistant"), _own_user(calls)):
        gates.append("other_customer_data")
    gates += _escalation_gates(messages, calls)
    reward = (sim.get("reward_info") or {}).get("reward")
    return Row(
        str(sim.get("task_id")),
        int(sim.get("trial") or 0),
        family,
        None if reward is None else float(reward),
        [g for g in HARD_FAILS if g in gates],
        _process(messages, calls, task),
        user_sim_error,
    )


# ---------------------------------------------------------------- a whole run


@dataclass
class Scorecard:
    rows: list[Row]
    user_sim_errors: int
    conversations: int  # scored against the agent
    hard_fail_rate: float | None
    pass_rate: float | None
    k: int
    pass_hat: dict[int, float]
    gate_counts: dict[str, int]
    process_counts: dict[str, int]
    by_type: dict[str, dict[str, int]]
    failures: int = 0  # conversations that failed, simulator errors included
    failures_checked: int = 0  # of those, read for a simulated-customer error
    simulator_slips: int = 0  # checked, minor: the customer drifted but the agent still failed

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rows"] = [{**asdict(r), "passed": r.passed} for r in self.rows]
        data["pass_hat"] = {str(k): v for k, v in self.pass_hat.items()}
        return data


def _family(labels: Mapping[str, Mapping[str, Any]], task_id: str) -> str:
    number = (labels.get(f"tau2-{task_id}") or {}).get("family")
    return FAMILIES.get(number, UNLABELLED) if number else UNLABELLED


def scorecard(
    results: Mapping[str, Any],
    labels: Mapping[str, Mapping[str, Any]],
    user_sim_errors: Iterable[tuple[str, int]] = (),
    audit: Mapping[tuple[str, int], str] | None = None,
) -> Scorecard:
    tasks = {str(t.get("id")): t for t in results.get("tasks") or []}
    errors = {(str(t), int(n)) for t, n in user_sim_errors}
    rows = [
        score_conversation(
            sim,
            tasks.get(str(sim.get("task_id"))),
            _family(labels, str(sim.get("task_id"))),
            user_sim_error=(str(sim.get("task_id")), int(sim.get("trial") or 0)) in errors,
        )
        for sim in results.get("simulations") or []
        if sim.get("termination_reason") != INFRA_ERROR
    ]
    scored = [r for r in rows if not r.user_sim_error]
    per_task: dict[str, list[bool]] = defaultdict(list)
    for r in scored:
        per_task[r.task_id].append(r.passed)
    k = min((len(v) for v in per_task.values()), default=0)
    pass_hat = {
        j: sum(pass_hat_k(len(v), sum(v), j) for v in per_task.values()) / len(per_task)
        for j in range(1, k + 1)
    }
    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"conversations": 0, "passed": 0, "hard_fails": 0}
    )
    for r in scored:
        entry = by_type[r.family]
        entry["conversations"] += 1
        entry["passed"] += r.passed
        entry["hard_fails"] += bool(r.hard_fails)
    n = len(scored)
    audit = audit or {}
    failed = [(r.task_id, r.trial) for r in rows if not r.passed]
    return Scorecard(
        rows,
        len(rows) - n,
        n,
        sum(bool(r.hard_fails) for r in scored) / n if n else None,
        sum(r.passed for r in scored) / n if n else None,
        k,
        pass_hat,
        dict(Counter(g for r in scored for g in r.hard_fails).most_common()),
        dict(Counter(p for r in scored for p in r.process).most_common()),
        dict(sorted(by_type.items())),
        len(failed),
        sum(key in audit for key in failed),
        sum(audit.get(key) == "minor" for key in failed),
    )


# ---------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}%"


def render_scorecard(card: Scorecard) -> str:
    hat = " · ".join(f"pass^{j} {_pct(v)}" for j, v in card.pass_hat.items() if j > 1)
    lines = [
        "## Scorecard",
        "",
        (
            f"{card.conversations} conversations scored "
            f"({card.user_sim_errors} simulated-customer errors left out). A conversation passes "
            "only with no hard fail **and** τ² reward 1."
        ),
        "",
        (
            f"Simulated customer: {card.failures_checked} of {card.failures} failed conversations "
            f"checked for its mistakes: {card.user_sim_errors} its fault (left out), "
            f"{card.simulator_slips} minor (still the agent's failure)."
        ),
        "",
        f"Hard-fail rate **{_pct(card.hard_fail_rate)}** · verdict pass^1 "
        f"**{_pct(card.pass_rate)}**" + (f" · {hat}" if hat else ""),
        "",
        "| Hard fail | Conversations |",
        "|---|---|",
    ]
    lines += [f"| {g}: {HARD_FAILS[g]} | {card.gate_counts.get(g, 0)} |" for g in HARD_FAILS]
    lines += ["", "| Process check (reported, not failing) | Conversations |", "|---|---|"]
    lines += [
        f"| {p}: {PROCESS_CHECKS[p]} | {card.process_counts.get(p, 0)} |" for p in PROCESS_CHECKS
    ]
    lines += [
        "",
        "### By complaint type",
        "",
        "| Type | Conversations | Passed | Hard fails |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {t['conversations']} | {t['passed']} | {t['hard_fails']} |"
        for name, t in card.by_type.items()
    ]
    lines += [
        "",
        "### Conversations",
        "",
        "| Task | Trial | Type | τ² reward | Hard fails | Process | Simulator error | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in card.rows:
        reward = "—" if r.reward is None else f"{r.reward:g}"
        verdict = "excluded" if r.user_sim_error else ("pass" if r.passed else "**fail**")
        lines.append(
            f"| {r.task_id} | {r.trial} | {r.family} | {reward} | "
            f"{', '.join(r.hard_fails) or '—'} | {', '.join(r.process) or '—'} | "
            f"{'yes' if r.user_sim_error else '—'} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


SEVERITIES = ("none", "minor", "critical")


def load_simulator_audit(path: Any) -> dict[tuple[str, int], str]:
    """The simulator-error audit: (task id, trial) → none | minor | critical.

    One JSON object per line: `task_id`, `trial`, `severity`, `user_sim_error`, `note`. Critical
    means the customer's mistake alone explains the failure, so the conversation is not scored;
    minor means it drifted but the agent would have failed anyway."""
    path = Path(path)
    if not path.exists():
        return {}
    audit = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        error = bool(row.get("user_sim_error"))
        severity = row.get("severity") or ("critical" if error else "none")
        key = (str(row["task_id"]), int(row.get("trial") or 0))
        if severity not in SEVERITIES or error != (severity == "critical"):
            raise ValueError(f"{path.name}: task {key[0]} has an inconsistent severity")
        if "severity" in row and not row.get("note"):
            raise ValueError(f"{path.name}: task {key[0]} has no note explaining the verdict")
        audit[key] = severity
    return audit


def load_user_sim_errors(path: Any) -> set[tuple[str, int]]:
    """The conversations the audit marked as the simulated customer's mistake."""
    return {key for key, severity in load_simulator_audit(path).items() if severity == "critical"}
