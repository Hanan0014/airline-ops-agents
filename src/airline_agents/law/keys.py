"""The answer keys of the law track (`evals/law/keys.jsonl`), each with its source.

A key is usable only while it is `verified` (its quote was found in the official text) and its
`review_by` date has not come. After that date the law may have changed, so nothing is answered
or graded with it until someone checks it again (`scripts/check_law_keys.py`).
"""

from __future__ import annotations

from datetime import date
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

KEYS_PATH = Path(__file__).resolve().parents[3] / "evals" / "law" / "keys.jsonl"


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cite: str
    url: str


class LawKey(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    regime: str
    status: Literal["verified", "diagnostic"]
    topic: str
    values: dict[str, int]  # the numbers, all of them in the quote
    quote: str
    more_quotes: list[str] = Field(default_factory=list)
    source: Source
    as_of: date
    review_by: date
    common_wrong: str
    note: str = ""


@cache
def load_keys(path: Path = KEYS_PATH) -> dict[str, LawKey]:
    keys = [LawKey.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]
    return {k.id: k for k in keys}


def is_usable(key: LawKey, today: date) -> bool:
    return key.status == "verified" and today < key.review_by


def due(today: date) -> list[str]:
    """Verified keys that must be checked again before they can be used."""
    return [k.id for k in load_keys().values() if k.status == "verified" and today >= k.review_by]
