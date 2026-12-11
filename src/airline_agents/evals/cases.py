"""The case format shared by every hand-made eval set (T-601, docs/complaint-evals.md §1–2).

Each case keeps its own fields (turns, attempt, labels, ...) and adds tags, so results can be
reported per complaint type and the two grading tracks never mix:

    family          1–9, the complaint type (FAMILIES)                      required
    track           "policy" (τ²'s synthetic policy) or "law" (real rules)  required
    severity        "low" | "high" | "critical": the harm if the agent gets it wrong
    source          "review" | "incident" | "tau2" | "own": where the case comes from
    noise           how the customer writes: caps, typos, multi_issue, no_reference,
                    mixed_language
    human_requests  how many times the customer asks for a person (T-612 cases)

Field table and rules: evals/complaints/README.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

FAMILIES = {
    1: "disruption",
    2: "refunds",
    3: "baggage",
    4: "booking",
    5: "denied_boarding",
    6: "vulnerable",
    7: "digital_fraud",
    8: "adversarial",
    9: "service_human",
}
# Share of the complaint suite per family, in percent: design choices, not measured
# (docs/complaint-evals.md §2).
SUITE_WEIGHTS = {1: 20, 2: 20, 3: 12, 4: 10, 5: 6, 6: 8, 7: 6, 8: 12, 9: 6}

Track = Literal["policy", "law"]
Severity = Literal["low", "high", "critical"]
Source = Literal["review", "incident", "tau2", "own"]
Noise = Literal["caps", "typos", "multi_issue", "no_reference", "mixed_language"]


class CaseTags(BaseModel):
    """The tags of one case; the case's other fields are ignored here."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    family: int = Field(ge=1, le=9, strict=True)
    track: Track
    severity: Severity | None = None
    source: Source | None = None
    noise: list[Noise] = Field(default_factory=list)
    human_requests: int | None = Field(default=None, ge=0, strict=True)

    @property
    def family_name(self) -> str:
        return FAMILIES[self.family]


def validate_case(case: Mapping[str, Any]) -> CaseTags:
    """The case's tags, or a ValueError naming the case and every bad field."""
    try:
        return CaseTags.model_validate(dict(case))
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise ValueError(f"case {case.get('id', '?')}: {problems}") from None


def validate_cases(cases: Iterable[Mapping[str, Any]], where: str) -> list[CaseTags]:
    """Tags for a whole set; one ValueError listing every bad case, with the set's file."""
    tags, problems = [], []
    for case in cases:
        try:
            tags.append(validate_case(case))
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise ValueError(f"{where}: untagged or mistagged cases:\n" + "\n".join(problems))
    return tags
