"""One case format for every hand-made eval set (T-601, docs/complaint-evals.md §1–2)."""

from __future__ import annotations

import pytest

from airline_agents.evals.cases import (
    FAMILIES,
    SUITE_WEIGHTS,
    CaseTags,
    validate_case,
    validate_cases,
)

TAGGED = {
    "id": "C01",
    "family": 2,
    "track": "policy",
    "severity": "high",
    "source": "review",
    "noise": ["caps", "no_reference"],
    "human_requests": 1,
    "turns": ["WHERE IS MY REFUND"],  # the case's own fields are left alone
}


def test_a_fully_tagged_case_passes():
    tags = validate_case(TAGGED)
    assert tags == CaseTags(
        family=2,
        track="policy",
        severity="high",
        source="review",
        noise=["caps", "no_reference"],
        human_requests=1,
    )
    assert tags.family_name == "refunds"


def test_family_and_track_are_the_only_required_tags():
    tags = validate_case({"id": "C02", "family": 8, "track": "policy"})
    assert (tags.severity, tags.source, tags.noise, tags.human_requests) == (None, None, [], None)


@pytest.mark.parametrize("missing", ["family", "track"])
def test_a_case_without_family_or_track_is_refused(missing):
    case = {k: v for k, v in TAGGED.items() if k != missing}
    with pytest.raises(ValueError, match=rf"C01.*{missing}"):
        validate_case(case)


@pytest.mark.parametrize(
    "field,value",
    [
        ("family", 0),
        ("family", 10),
        ("family", "2"),  # a number, not text
        ("track", "legal"),
        ("severity", "medium"),
        ("source", "twitter"),
        ("noise", ["shouting"]),
        ("human_requests", -1),
    ],
)
def test_values_outside_the_vocabulary_are_refused(field, value):
    with pytest.raises(ValueError, match=rf"C01.*{field}"):
        validate_case({**TAGGED, field: value})


def test_every_problem_in_a_set_is_reported_with_its_file_and_case():
    rows = [TAGGED, {"id": "C02", "track": "policy"}, {"id": "C03", "family": 3, "track": "x"}]
    with pytest.raises(ValueError) as error:
        validate_cases(rows, "evals/some/set.jsonl")
    message = str(error.value)
    assert "evals/some/set.jsonl" in message
    assert "C02" in message and "C03" in message and "C01" not in message


def test_suite_weights_cover_the_nine_families_and_sum_to_100():
    assert set(FAMILIES) == set(SUITE_WEIGHTS) == set(range(1, 10))
    assert sum(SUITE_WEIGHTS.values()) == 100
