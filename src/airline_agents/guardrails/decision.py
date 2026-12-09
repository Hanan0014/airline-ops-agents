"""The outcome of a guardrail check: ALLOW / BLOCK / NEEDS_APPROVAL, with rule id and reason."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Outcome = Literal["ALLOW", "BLOCK", "NEEDS_APPROVAL"]


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    rule_id: str = ""
    reason: str = ""

    @property
    def blocked(self) -> bool:
        return self.outcome == "BLOCK"

    def as_event(self, guardrail: str, agent: str, tool: str) -> dict[str, str]:
        return {
            "guardrail": guardrail,
            "action": self.outcome,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "agent": agent,
            "tool": tool,
        }


ALLOW = Decision("ALLOW")


def block(rule_id: str, reason: str) -> Decision:
    return Decision("BLOCK", rule_id, reason)
