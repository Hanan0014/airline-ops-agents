"""Scripted reviewer for eval runs (T-309): approvals resolved from the task's ground truth.

Eval runs must never wait on a person. In τ² every task carries the reference actions
(`task.evaluation_criteria.actions`), so the reviewer answers an approval request like a
reviewer who knows the right outcome:

- the requested call is one of the reference actions (τ²'s own matching: name + `compare_args`,
  or every argument) → approve;
- the same tool on the same reservation / user, with other arguments → edit to the reference;
- anything else → reject.

Every request is logged (task id, trigger rule, decision, whether the ground truth needed the
reviewer to step in) for the escalation metric (plan §7).

Eval only: enabled by `scripts/run_tau2.py --reviewer scripted`; the live runtime has no ground
truth and always asks a person (hitl/runtime.py).
"""

from __future__ import annotations

import copy
import json
import os
import threading
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from airline_agents.observability.masking import mask_data

SCRIPTED_REVIEWER = "scripted-reviewer"
REVIEWER_ENV = "AIRLINE_OPS_REVIEWER"  # "scripted" turns the reviewer on (eval only)
ESCALATION_LOG_ENV = "AIRLINE_OPS_ESCALATION_LOG"  # JSONL path; unset → kept in memory
TRANSFER_TOOL = "transfer_to_human_agents"
ANCHOR_ARGS = ("reservation_id", "user_id")  # what an edit may not change
_WRITE_LOCK = threading.Lock()  # one agent per conversation, all appending to the same file


class EscalationLog(Protocol):
    def write(self, record: dict[str, Any]) -> None: ...


class InMemoryEscalationLog:
    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def write(self, record: dict[str, Any]) -> None:
        self._records.append(record)

    def records(self) -> list[dict[str, Any]]:
        return list(self._records)


class JsonlEscalationLog:
    """One JSON line per approval request; τ² may run conversations in threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK, self.path.open("a") as out:
            out.write(json.dumps(record, default=str) + "\n")


def escalation_log_from_env() -> EscalationLog:
    path = os.getenv(ESCALATION_LOG_ENV)
    return JsonlEscalationLog(path) if path else InMemoryEscalationLog()


def scripted_reviewer_enabled() -> bool:
    return os.getenv(REVIEWER_ENV, "").strip().lower() == "scripted"


def _as_dict(action: Any) -> dict[str, Any]:
    if isinstance(action, Mapping):
        return dict(action)
    return action.model_dump()  # τ² Action


def matches(expected: Mapping[str, Any], tool: str, args: Mapping[str, Any]) -> bool:
    """τ²'s Action.compare_with_tool_call: name, then `compare_args` (or every call argument)."""
    if expected["name"] != tool:
        return False
    keys = expected.get("compare_args")
    keys = list(args) if keys is None else keys
    reference = expected.get("arguments") or {}
    return {k: v for k, v in args.items() if k in keys} == {
        k: v for k, v in reference.items() if k in keys
    }


def _same_target(expected: Mapping[str, Any], tool: str, args: Mapping[str, Any]) -> bool:
    if expected["name"] != tool:
        return False
    reference = expected.get("arguments") or {}
    anchors = [k for k in ANCHOR_ARGS if k in reference]
    return bool(anchors) and all(args.get(k) == reference[k] for k in anchors)


class ScriptedReviewer:
    """An `Approver` (agents/nodes.py) for one τ² task."""

    def __init__(
        self, task_id: str, expected_actions: Iterable[Any], *, log: EscalationLog
    ) -> None:
        self.task_id = task_id
        actions = [_as_dict(a) for a in expected_actions]
        self.expected = [a for a in actions if a.get("requestor", "assistant") == "assistant"]
        self.expects_transfer = any(a["name"] == TRANSFER_TOOL for a in self.expected)
        self.log = log
        self.trial: int | None = None  # set by the τ² agent when the conversation starts

    @classmethod
    def from_task(cls, task: Any, *, log: EscalationLog) -> ScriptedReviewer:
        criteria = getattr(task, "evaluation_criteria", None)
        return cls(str(task.id), (criteria.actions or []) if criteria else [], log=log)

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        tool = request.get("tool", "")
        args = request.get("args") or {}
        match = next((a for a in self.expected if matches(a, tool, args)), None)
        target = (
            None if match else next((a for a in self.expected if _same_target(a, tool, args)), None)
        )
        if match:
            verdict = {"decision": "approve", "reason": "the expected outcome for this task"}
        elif target:
            verdict = {
                "decision": "edit",
                "edited_args": copy.deepcopy(target["arguments"]),
                "reason": "changed to the expected arguments for this task",
            }
        else:
            verdict = {
                "decision": "reject",
                "reason": "this action is not part of the expected outcome for this task",
            }
        verdict["reviewer"] = SCRIPTED_REVIEWER
        self.log.write(
            {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "task_id": self.task_id,
                "trial": self.trial,
                "agent": request.get("agent", ""),
                "tool": tool,
                "args": mask_data(args),
                "trigger": request.get("rule_id", ""),
                "reason": request.get("reason", ""),
                "decision": verdict["decision"],
                "matched_action": (match or target or {}).get("action_id"),
                "in_ground_truth": match is not None,
                # The agent asked for something the ground truth does not do as asked, so a
                # person really was needed (an approve means the escalation was not needed).
                "escalation_needed": match is None,
                "task_expects_transfer": self.expects_transfer,
            }
        )
        return verdict
