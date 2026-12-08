"""Risk tiers for tools (plan §5). Higher rank = more dangerous; guardrails and HITL key off this."""

from __future__ import annotations

from enum import StrEnum


class RiskTier(StrEnum):
    READ = "READ"  # lookups, searches — no state change
    WRITE_REVERSIBLE = "WRITE_REVERSIBLE"  # changes that can be put back (e.g. passenger names)
    WRITE_IRREVERSIBLE = "WRITE_IRREVERSIBLE"  # changes that cannot be undone
    MONEY = "MONEY"  # moves money: charges, refunds, certificates

    @property
    def rank(self) -> int:
        return _RANK[self]

    @property
    def is_write(self) -> bool:
        return self is not RiskTier.READ


_RANK = {
    RiskTier.READ: 0,
    RiskTier.WRITE_REVERSIBLE: 1,
    RiskTier.WRITE_IRREVERSIBLE: 2,
    RiskTier.MONEY: 3,
}
