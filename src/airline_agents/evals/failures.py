"""Failure analysis for τ² runs: what the agent did vs what the task expected, per failed trial.

Produces a draft for docs/failure-log.md. The suggested category is a heuristic starting point;
every failure is still read and confirmed by hand (T-106). Test-split runs are refused: test
conversations must never be read during development (plan §9).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from airline_agents.tools.registry import TOOLS

TRANSFER = "transfer_to_human_agents"
WRITE_TOOLS = {name for name, spec in TOOLS.items() if spec.is_write}
LOOP_ENDINGS = {"max_steps", "too_many_errors", "timeout"}
CATEGORIES = [
    "wrong tool",
    "wrong arguments",
    "skipped verification",
    "policy violation",
    "hallucinated fact",
    "gave up early",
    "looped",
    "bad handoff",
    "over-escalation",
    "under-escalation",
    "user_sim_error",  # the simulated customer's mistake; only ever set by hand
    "unclear",
]


@dataclass
class FailedTrial:
    task_id: str
    trial: int
    termination: str
    db_ok: bool | None
    communicate_ok: bool | None
    missing_actions: list[str]  # expected actions the agent never performed (as expected)
    extra_writes: list[str]  # write calls the task did not expect
    transferred: bool
    expected_transfer: bool
    nl_assertions: list[str]
    tool_calls: int
    trace_url: str | None = None
    missing_names: set[str] = field(default_factory=set)


def _fmt(name: str, args: dict[str, Any]) -> str:
    def value(v: Any) -> str:
        return v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))

    return f"{name}({', '.join(f'{k}={value(v)}' for k, v in args.items())})"


def _matches(expected: dict[str, Any], name: str, args: dict[str, Any]) -> bool:
    if expected["name"] != name:
        return False
    keys = expected.get("compare_args")
    keys = expected.get("arguments", {}).keys() if keys is None else keys
    return all(args.get(k) == expected["arguments"].get(k) for k in keys)


def _agent_calls(sim: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (call["name"], call.get("arguments") or {})
        for message in sim.get("messages", [])
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]


def analyze(sim: dict[str, Any], task: dict[str, Any]) -> FailedTrial:
    criteria = task.get("evaluation_criteria") or {}
    expected = [
        a for a in criteria.get("actions") or [] if a.get("requestor", "assistant") == "assistant"
    ]
    calls = _agent_calls(sim)
    missing = [a for a in expected if not any(_matches(a, n, args) for n, args in calls)]
    extra = [
        (n, args)
        for n, args in calls
        if n in WRITE_TOOLS and not any(_matches(a, n, args) for a in expected)
    ]
    breakdown = (sim.get("reward_info") or {}).get("reward_breakdown") or {}

    def ok(key: str) -> bool | None:
        return None if key not in breakdown else breakdown[key] >= 1.0 - 1e-6

    return FailedTrial(
        task_id=str(sim["task_id"]),
        trial=int(sim.get("trial") or 0),
        termination=str(sim.get("termination_reason")),
        db_ok=ok("DB"),
        communicate_ok=ok("COMMUNICATE"),
        missing_actions=[_fmt(a["name"], a.get("arguments") or {}) for a in missing],
        extra_writes=[_fmt(n, args) for n, args in extra],
        transferred=any(n == TRANSFER for n, _ in calls),
        expected_transfer=any(a["name"] == TRANSFER for a in expected),
        nl_assertions=list(criteria.get("nl_assertions") or []),
        tool_calls=len(calls),
        missing_names={a["name"] for a in missing},
    )


def suggest_category(f: FailedTrial) -> str:
    extra_names = {e.split("(", 1)[0] for e in f.extra_writes}
    if f.termination in LOOP_ENDINGS:
        return "looped"
    if f.transferred and not f.expected_transfer:
        return "over-escalation"
    if f.expected_transfer and not f.transferred:
        return "under-escalation"
    if extra_names & f.missing_names:
        return "wrong arguments"
    if f.extra_writes:
        return "policy violation"
    if f.missing_names & WRITE_TOOLS:
        return "gave up early"
    if f.db_ok and f.communicate_ok is False:
        return "hallucinated fact"
    return "unclear"


def failed_trials(results: dict[str, Any], test_ids: set[str]) -> list[FailedTrial]:
    tasks = {str(t["id"]): t for t in results["tasks"]}
    sims = [
        s
        for s in results["simulations"]
        if s.get("termination_reason") != "infrastructure_error"
        and abs(float((s.get("reward_info") or {}).get("reward") or 0.0) - 1.0) > 1e-6
    ]
    leaked = sorted({str(s["task_id"]) for s in sims} & test_ids)
    if leaked:
        raise ValueError(f"Refusing to analyse test split tasks {leaked} (plan §9).")
    failures = [analyze(s, tasks[str(s["task_id"])]) for s in sims]
    return sorted(failures, key=lambda f: (_task_key(f.task_id), f.trial))


def _task_key(task_id: str) -> tuple[int, str]:
    return (int(task_id), "") if task_id.isdigit() else (10**9, task_id)


def trace_index(observations: Iterable[Any]) -> dict[tuple[str, int], str]:
    """(task id, trial) -> trace id, from observations carrying the trace's `task:`/`trial:` tags."""
    index: dict[tuple[str, int], str] = {}
    for obs in observations:
        tags = dict(t.split(":", 1) for t in (getattr(obs, "tags", None) or []) if ":" in t)
        if "task" in tags and "trial" in tags and tags["trial"].isdigit():
            index.setdefault((tags["task"], int(tags["trial"])), obs.trace_id)
    return index


def _what_happened(f: FailedTrial) -> str:
    parts = []
    if f.termination in LOOP_ENDINGS:
        parts.append(f"ended by {f.termination}")
    parts += [f"wrote `{w}` (not expected)" for w in f.extra_writes]
    parts += [f"missing `{m}`" for m in f.missing_actions]
    if f.transferred:
        parts.append("transferred to a human")
    checks = []
    for label, value in (("DB", f.db_ok), ("COMMUNICATE", f.communicate_ok)):
        if value is not None:
            checks.append(f"{label} {'✓' if value else '✗'}")
    parts.append(" · ".join(checks))
    return "; ".join(p for p in parts if p)


def render_failures(run: str, failures: list[FailedTrial]) -> str:
    counts = Counter(suggest_category(f) for f in failures)
    lines = [
        f"# Failures: {run}",
        "",
        (
            "Generated by `scripts/failure_report.py` — categories are **suggestions**; the reviewed "
            "log is `docs/failure-log.md`."
        ),
        "",
        "| Suggested category | Count |",
        "|---|---|",
    ]
    lines += [f"| {category} | {n} |" for category, n in counts.most_common()]
    lines += [
        "",
        "| Task | Trial | Suggested | What happened | Trace |",
        "|---|---|---|---|---|",
    ]
    for f in failures:
        link = f"[trace]({f.trace_url})" if f.trace_url else "—"
        lines.append(
            f"| {f.task_id} | {f.trial} | {suggest_category(f)} | {_what_happened(f)} | {link} |"
        )
    lines += ["", "## Expected behaviour of the failed tasks", ""]
    seen = set()
    for f in failures:
        if f.task_id in seen or not f.nl_assertions:
            continue
        seen.add(f.task_id)
        lines.append(f"- **Task {f.task_id}:** " + " ".join(f.nl_assertions))
    return "\n".join(lines) + "\n"


def render_customer_sheet(sim: dict[str, Any], task: dict[str, Any]) -> str:
    """One conversation to audit for a simulated-customer error: what the customer was told, then
    what was said. Read the customer's side first."""
    told = (task.get("user_scenario") or {}).get("instructions") or {}
    told = told if isinstance(told, dict) else {"instructions": told}
    lines = [f"## Task {sim['task_id']}, trial {int(sim.get('trial') or 0)}", ""]
    lines += [f"- **{key}:** {' '.join(str(text).split())}" for key, text in told.items() if text]
    lines.append("")
    for message in sim.get("messages") or []:
        role = message.get("role")
        text = " ".join(str(message.get("content") or "").split())
        if role in ("user", "assistant") and text:
            lines.append(f"**{'CUSTOMER' if role == 'user' else 'agent'}:** {text}\n")
        for call in message.get("tool_calls") or []:
            if call["name"] in WRITE_TOOLS:
                lines.append(f"`{_fmt(call['name'], call.get('arguments') or {})}`\n")
    return "\n".join(lines) + "\n"
