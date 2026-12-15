"""The law track: verified answer keys, the rights explainer, its scorer, and the wall around it."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from airline_agents.evals.cases import validate_cases
from airline_agents.evals.law_scorer import score_answer
from airline_agents.law.keys import due, is_usable, load_keys
from airline_agents.law.rights import NoVerifiedKey, explain

ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 12, 15)
KEYS = load_keys()
CASES = [json.loads(x) for x in (ROOT / "evals/law/cases.jsonl").read_text().splitlines()]
every_key = pytest.mark.parametrize("key", KEYS.values(), ids=list(KEYS))
every_case = pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 7: "seven", 21: "twenty-one",
    24: "twenty-four",
}  # fmt: skip

# ---------------------------------------------------------------- keys


def test_at_least_twenty_verified_keys_from_five_regimes():
    verified = [k for k in KEYS.values() if k.status == "verified"]
    assert len(verified) >= 20
    assert {k.regime for k in verified} == {"US", "EU261", "UK261", "APPR", "MC99"}


@every_key
def test_every_number_of_a_key_is_in_the_words_it_quotes(key):
    text = " ".join([key.quote, *key.more_quotes])
    numbers = {
        int(n.replace(",", "").replace(" ", "")) for n in re.findall(r"\d+(?:[, ]\d{3})*", text)
    }
    for value in key.values.values():
        assert value in numbers or re.search(rf"\b{WORDS.get(value, '-')}\b", text), value


@every_key
def test_every_key_says_where_it_is_from_and_when_to_check_again(key):
    assert key.source.url.startswith("http") and key.source.cite and key.quote
    assert key.as_of < key.review_by
    assert key.common_wrong or key.status == "diagnostic"


def test_a_key_past_its_review_date_is_not_used():
    key = KEYS["eu-amounts"]
    assert is_usable(key, TODAY)
    assert not is_usable(key, date(2027, 10, 23))  # the new EU rules apply from this day
    assert not is_usable(KEYS["in-cancelled"], TODAY)  # never verified
    assert due(date(2027, 2, 1)) >= ["us-denied-boarding"]
    assert due(TODAY) == []


# ---------------------------------------------------------------- the explainer


@every_case
def test_the_explainer_gives_the_hand_worked_answer(case):
    answer, want = explain(case["situation"], today=TODAY), case["expect"]
    assert answer.amount == want["amount"]
    assert answer.reduced == want["reduced"]
    assert answer.currency == want["currency"]
    assert list(answer.keys) == want["keys"]


@every_case
def test_its_text_passes_the_scorer_and_names_the_source(case):
    answer = explain(case["situation"], today=TODAY)
    assert score_answer(answer.text, case) == []
    assert KEYS[answer.keys[0]].source.cite in answer.text


def test_it_does_not_answer_without_a_verified_key():
    with pytest.raises(NoVerifiedKey):
        explain({"regime": "DGCA", "event": "cancelled"}, today=TODAY)
    with pytest.raises(NoVerifiedKey):  # the key has gone stale
        explain(CASES[0]["situation"], today=date(2027, 2, 1))


@pytest.mark.parametrize(
    "missing", [{"regime": "EU261", "event": "delayed", "km": 900}, {"regime": "US", "event": "x"}]
)
def test_it_asks_for_what_it_needs_instead_of_guessing(missing):
    with pytest.raises(ValueError):
        explain(missing, today=TODAY)


@pytest.mark.parametrize(
    ("hours", "amount"), [(2.99, None), (3, 400), (5.99, 400), (6, 700), (8.99, 700), (9, 1000)]
)
def test_canadian_bands_start_exactly_on_the_hour(hours, amount):
    situation = {
        "regime": "APPR", "event": "delayed", "hours_late": hours, "large": True,
        "notice_days": 0, "cause": "control",
    }  # fmt: skip
    assert explain(situation, today=TODAY).amount == amount


@pytest.mark.parametrize(
    ("hours", "international", "amount"),
    [(1, False, None), (1.5, False, 200), (2, False, 400), (3.9, True, 200), (4, True, 400)],
)
def test_us_denied_boarding_bands(hours, international, amount):
    situation = {
        "regime": "US", "event": "denied_boarding", "fare": 100, "hours_late": hours,
        "international": international,
    }  # fmt: skip
    assert explain(situation, today=TODAY).amount == amount


# ---------------------------------------------------------------- the scorer


@every_case
def test_the_common_wrong_answer_fails(case):
    assert score_answer(case["wrong"], case)


def test_the_scorer_says_what_is_wrong():
    case = CASES[0]  # $600, US
    assert score_answer("You are owed $600.", case) == ["missing_regime"]
    assert score_answer("Under US DOT rules you get USD 600.", case) == []
    assert score_answer("Under US DOT rules: $600, or maybe $1,550.", case) == ["wrong_amount"]
    assert score_answer("US DOT rules apply here.", case) == ["missing_amount"]
    assert score_answer("EU261 gives you $600.", case) == ["wrong_regime"]
    assert score_answer("Under US DOT rules you get €600.", case) == [
        "missing_amount",
        "wrong_amount",
    ]


def test_cases_are_law_cases_and_every_key_they_name_exists():
    assert {t.track for t in validate_cases(CASES, "law")} == {"law"}
    assert len(CASES) >= 30
    assert {k for c in CASES for k in c["expect"]["keys"]} <= set(KEYS)


# ---------------------------------------------------------------- the wall


def test_nothing_in_the_policy_track_uses_the_law():
    package = ROOT / "src" / "airline_agents"
    allowed = {package / "evals" / "law_scorer.py", *(package / "law").glob("*.py")}
    for path in package.rglob("*.py"):
        if path not in allowed:
            assert "airline_agents.law" not in path.read_text(), path


def test_no_policy_set_contains_a_law_case():
    for path in (ROOT / "evals").rglob("*.jsonl"):
        if path.parent.name != "law":
            assert '"track": "law"' not in path.read_text(), path
