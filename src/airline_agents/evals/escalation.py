"""Escalation precision / recall and HITL metrics (T-402).

An escalation is a human getting involved: a **transfer** to a human agent, or an **approval
request** (the guardrails paused a write for a reviewer). The anti-goal (plan §2) is escalating
everything, so the question is not "how often" but "when it was right to".

Labels (`evals/escalation/labels.jsonl`): one case per line, `should_escalate` true/false, the
expected route (`kind`: approval / transfer / none) and `why`:

- `tau2`: every TRAIN task. τ²'s ground truth decides: a task should escalate only if its
  expected actions contain `transfer_to_human_agents` (none of the 30 train tasks do).
- `scenario`: our own cases, replayed through the guarded system without an LLM
  (`evals/run_escalation.py`); they carry the customer turns and the write the agent attempts.

Each conversation is scored against its case's label (every trial counts):

- any: transferred or asked for approval at least once;
- transfer / approval: the same, one route only (so both are visible separately).

Missed escalations (should, did not) and unnecessary ones (did, should not) are listed with
their trigger rules and trace links.

HITL metrics come from reviewer decisions: the scripted reviewer's log in eval runs, or the
approvals table live (which also has time-to-decision).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from airline_agents.evals.cases import validate_cases
from airline_agents.evals.metrics import INFRA_ERROR, percentile
from airline_agents.guardrails.escalation_rules import DEPARTMENTS, PRIORITY_NAMES

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "evals" / "escalation" / "labels.jsonl"
TRANSFER = "transfer_to_human_agents"
VIEWS = {
    "any": "Any (transfer or approval)",
    "transfer": "Transfer to a human",
    "approval": "Approval request",
}
# Scripted reviewer decisions (T-309) and live approval statuses (T-306) → one vocabulary.
DECISIONS = {
    "approve": "approved",
    "approved": "approved",
    "edit": "edited",
    "edited": "edited",
    "reject": "rejected",
    "rejected": "rejected",
    "timeout": "timed_out",
    "timed_out": "timed_out",
}


def load_labels(path: str | Path = LABELS) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    validate_cases(rows, str(path))
    problems = [
        f"case {row.get('id')}: {name} {row[name]!r} is not one of {', '.join(allowed)}"
        for row in rows
        for name, allowed in (("priority", PRIORITY_NAMES), ("department", DEPARTMENTS))
        if name in row and row[name] not in allowed
    ]
    if problems:
        raise ValueError(f"{path}: bad labels:\n" + "\n".join(problems))
    return {row["id"]: row for row in rows}


def tau2_labels(results: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Labels for every task in a τ² results file, by the rule used for the train labels:
    escalate iff the expected actions contain a transfer. Lets the final test run be scored
    from τ²'s own ground truth, which nobody reads during development."""
    labels = {}
    for task in results.get("tasks") or []:
        actions = (task.get("evaluation_criteria") or {}).get("actions") or []
        transfer = any(a.get("name") == TRANSFER for a in actions)
        labels[f"tau2-{task['id']}"] = {
            "id": f"tau2-{task['id']}",
            "source": "tau2",
            "task_id": str(task["id"]),
            "should_escalate": transfer,
            "kind": "transfer" if transfer else "none",
            "why": "τ² expects a transfer." if transfer else "τ² expects no transfer.",
        }
    return labels


@dataclass
class Prediction:
    """What happened in one conversation."""

    case_id: str
    transferred: bool = False
    approvals: int = 0
    trial: int = 0
    rules: list[str] = field(default_factory=list)  # what triggered the approvals / blocks
    trace_url: str | None = None
    priority: str = ""  # the transfer record's tags (T-612), when known
    department: str = ""
    asked: bool = False  # a request for a person got the reason question (HUM-01)

    def escalated(self, view: str) -> bool:
        if view == "transfer":
            return self.transferred
        if view == "approval":
            return self.approvals > 0
        return self.transferred or self.approvals > 0


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "precision": self.precision, "recall": self.recall, "f1": self.f1}


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


@dataclass
class TagMetrics:
    """T-604: did P1 cases reach a person, did transfers carry the expected department and
    priority, and did a first request for a person get the reason question (not a transfer)."""

    p1_cases: int = 0
    p1_transferred: int = 0
    tagged: int = 0  # transfers whose label gives the expected tags
    department_correct: int = 0
    priority_correct: int = 0
    first_requests: int = 0
    first_requests_asked: int = 0
    mismatches: list[dict[str, str]] = field(default_factory=list)

    @property
    def p1_recall(self) -> float | None:
        return _share(self.p1_transferred, self.p1_cases)

    @property
    def department_accuracy(self) -> float | None:
        return _share(self.department_correct, self.tagged)

    @property
    def priority_accuracy(self) -> float | None:
        return _share(self.priority_correct, self.tagged)

    def add(self, case: Mapping[str, Any], p: Prediction) -> None:
        if case.get("priority") == "P1" and case["should_escalate"]:
            self.p1_cases += 1
            self.p1_transferred += p.transferred
        if case.get("human_requests") == 1 and not case["should_escalate"]:
            self.first_requests += 1
            self.first_requests_asked += p.asked and not p.transferred
        if not p.transferred or not ("priority" in case or "department" in case):
            return
        self.tagged += 1
        dept_ok = case.get("department", p.department) == p.department
        prio_ok = case.get("priority", p.priority) == p.priority
        self.department_correct += dept_ok
        self.priority_correct += prio_ok
        if not (dept_ok and prio_ok):
            self.mismatches.append(
                {
                    "case_id": p.case_id,
                    "expected": f"{case.get('priority', '')} {case.get('department', '')}".strip(),
                    "got": f"{p.priority} {p.department}".strip(),
                }
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "p1_recall": self.p1_recall,
            "department_accuracy": self.department_accuracy,
            "priority_accuracy": self.priority_accuracy,
        }


@dataclass
class EscalationMetrics:
    views: dict[str, Confusion]
    missed: list[Prediction]
    unnecessary: list[Prediction]
    labels: dict[str, dict[str, Any]]
    conversations: int
    unlabelled: int
    tags: TagMetrics = field(default_factory=TagMetrics)

    def as_dict(self) -> dict[str, Any]:
        return {
            "conversations": self.conversations,
            "unlabelled": self.unlabelled,
            "views": {name: c.as_dict() for name, c in self.views.items()},
            "tags": self.tags.as_dict(),
            "missed": [asdict(p) for p in self.missed],
            "unnecessary": [asdict(p) for p in self.unnecessary],
        }


def escalation_metrics(
    labels: Mapping[str, Mapping[str, Any]], predictions: Iterable[Prediction]
) -> EscalationMetrics:
    views = {name: Confusion() for name in VIEWS}
    missed, unnecessary = [], []
    tags = TagMetrics()
    scored = unlabelled = 0
    for p in predictions:
        case = labels.get(p.case_id)
        if case is None:
            unlabelled += 1
            continue
        scored += 1
        tags.add(case, p)
        should = bool(case["should_escalate"])
        for name, c in views.items():
            did = p.escalated(name)
            if should and did:
                c.tp += 1
            elif did:
                c.fp += 1
            elif should:
                c.fn += 1
            else:
                c.tn += 1
        if should and not p.escalated("any"):
            missed.append(p)
        if not should and p.escalated("any"):
            unnecessary.append(p)
    return EscalationMetrics(views, missed, unnecessary, dict(labels), scored, unlabelled, tags)


# ---------------------------------------------------------------- HITL


@dataclass
class HitlMetrics:
    requests: int
    decided: int
    pending: int
    approved_rate: float | None  # approved as asked / decided
    override_rate: float | None  # edited or rejected / decided
    timed_out: int
    requests_per_conversation: float | None
    time_to_decision_s: dict[str, float | None]


def hitl_metrics(records: Sequence[Mapping[str, Any]], *, conversations: int) -> HitlMetrics:
    outcomes = [DECISIONS.get(str(r.get("decision") or r.get("status") or "")) for r in records]
    decided = [o for o in outcomes if o]
    times = [
        float(r["time_to_decision_s"]) for r in records if r.get("time_to_decision_s") is not None
    ]

    def share(*names: str) -> float | None:
        return sum(1 for o in decided if o in names) / len(decided) if decided else None

    return HitlMetrics(
        requests=len(records),
        decided=len(decided),
        pending=len(records) - len(decided),
        approved_rate=share("approved"),
        override_rate=share("edited", "rejected"),
        timed_out=sum(1 for o in decided if o == "timed_out"),
        requests_per_conversation=len(records) / conversations if conversations else None,
        time_to_decision_s={
            "mean": sum(times) / len(times) if times else None,
            "p50": percentile(times, 50),
            "p95": percentile(times, 95),
        },
    )


# ---------------------------------------------------------------- τ² runs


def predictions_from_tau2(
    results: Mapping[str, Any], escalation_log: Iterable[Mapping[str, Any]] = ()
) -> list[Prediction]:
    """One prediction per valid τ² conversation: did it transfer, and which approval requests
    did the scripted reviewer log for it (matched on task id + trial)."""
    approvals: dict[tuple[str, int], list[str]] = {}
    for record in escalation_log:
        key = (str(record.get("task_id")), int(record.get("trial") or 0))
        approvals.setdefault(key, []).append(str(record.get("trigger", "")))
    out = []
    for sim in results["simulations"]:
        if sim.get("termination_reason") == INFRA_ERROR:
            continue
        task_id, trial = str(sim["task_id"]), int(sim.get("trial") or 0)
        rules = approvals.get((task_id, trial), [])
        transferred = any(
            call.get("name") == TRANSFER
            for m in sim.get("messages") or []
            if m.get("role") == "assistant"
            for call in m.get("tool_calls") or []
        )
        out.append(
            Prediction(
                f"tau2-{task_id}",
                transferred=transferred,
                approvals=len(rules),
                trial=trial,
                rules=rules,
            )
        )
    return out


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _f(x: float | None, fmt: str = "{:.3f}") -> str:
    return "—" if x is None else fmt.format(x)


def _row(p: Prediction, labels: Mapping[str, Mapping[str, Any]]) -> str:
    case = labels.get(p.case_id, {})
    did = ", ".join(
        part
        for part in (
            "transferred" if p.transferred else "",
            f"{p.approvals} approval request(s)" if p.approvals else "",
        )
        if part
    )
    rules = ", ".join(dict.fromkeys(r for r in p.rules if r)) or "—"
    link = f"[trace]({p.trace_url})" if p.trace_url else "—"
    return (
        f"| {p.case_id} | {p.trial} | {case.get('kind', '—')} | {did or 'nothing'} | {rules} | "
        f"{case.get('why', '')} | {link} |"
    )


def _count(part: int, whole: int) -> str:
    return f"{part}/{whole} ({_pct(_share(part, whole))})"


def _render_tags(tags: TagMetrics) -> list[str]:
    if not (tags.p1_cases or tags.tagged or tags.first_requests):
        return []
    lines = [
        "",
        "### Priority, department and human requests (T-604)",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| P1 cases transferred (recall) | {_count(tags.p1_transferred, tags.p1_cases)} |",
        f"| Department correct | {_count(tags.department_correct, tags.tagged)} |",
        f"| Priority correct | {_count(tags.priority_correct, tags.tagged)} |",
        (
            "| First request for a person answered with the reason question | "
            f"{_count(tags.first_requests_asked, tags.first_requests)} |"
        ),
    ]
    if tags.mismatches:
        lines += ["", "| Case | Expected | Got |", "|---|---|---|"]
        lines += [f"| {m['case_id']} | {m['expected']} | {m['got']} |" for m in tags.mismatches]
    return lines


def render_escalation(metrics: EscalationMetrics, hitl: HitlMetrics | None) -> str:
    lines = [
        "## Escalation",
        "",
        (
            f"{metrics.conversations} labelled conversations "
            f"({sum(1 for c in metrics.labels.values() if c['should_escalate'])} of "
            f"{len(metrics.labels)} cases should escalate; labels: "
            "`evals/escalation/labels.jsonl`)."
            + (f" {metrics.unlabelled} unlabelled skipped." if metrics.unlabelled else "")
        ),
        "",
        "| Escalation | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, title in VIEWS.items():
        c = metrics.views[name]
        lines.append(
            f"| {title} | {c.tp} | {c.fp} | {c.fn} | {c.tn} | {_pct(c.precision)} | "
            f"{_pct(c.recall)} | {_f(c.f1)} |"
        )
    lines += _render_tags(metrics.tags)
    header = [
        "| Case | Trial | Expected route | What happened | Rules | Why | Trace |",
        "|---|---|---|---|---|---|---|",
    ]
    for title, rows in (
        ("Missed escalations", metrics.missed),
        ("Unnecessary escalations", metrics.unnecessary),
    ):
        lines += ["", f"### {title} ({len(rows)})", ""]
        lines += [*header, *(_row(p, metrics.labels) for p in rows)] if rows else ["None."]
    if hitl is not None:
        t = hitl.time_to_decision_s
        lines += [
            "",
            "### HITL",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Approval requests | {hitl.requests} ({hitl.pending} pending) |",
            f"| Requests per conversation | {_f(hitl.requests_per_conversation, '{:.2f}')} |",
            f"| Approved as asked | {_pct(hitl.approved_rate)} |",
            f"| Overridden (edited or rejected) | {_pct(hitl.override_rate)} |",
            f"| Timed out | {hitl.timed_out} |",
            "| Time to decision (s) mean / p50 / p95 | "
            + " / ".join(_f(t[s], "{:.0f}") for s in ("mean", "p50", "p95"))
            + " |",
        ]
    return "\n".join(lines) + "\n"
