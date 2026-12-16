"""Build the training messages for the small router. Run once; the .jsonl file is committed.

    uv run python evals/routing/build_training_set.py

Bitext travel messages from rows the routing sets do not use (dev: rows 0..2, held-out: 100..101 of
each intent). A message that also appears in either of those is dropped. The held-out Bitext rows are
fetched again only for that comparison; the held-out file is not opened and nothing is printed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from build_routing_set import BITEXT_INTENTS, bitext_rows

HERE = Path(__file__).resolve().parent
PAGES = (200, 350, 500, 650)  # spread out: neighbouring rows are near copies of each other
PAGE = 50


def normal(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def without_overlap(rows: list[dict[str, str]], other: list[str]) -> list[dict[str, str]]:
    """The rows whose message is neither in `other` nor a repeat of an earlier row."""
    seen = {normal(text) for text in other}
    kept = []
    for row in rows:
        if normal(row["text"]) not in seen:
            seen.add(normal(row["text"]))
            kept.append(row)
    return kept


def main() -> None:
    dev = (HERE / "routing_set.jsonl").read_text().splitlines()
    other = [json.loads(line)["text"] for line in dev]
    rows = []
    for intent, agent in BITEXT_INTENTS.items():
        other += bitext_rows(intent, offset=100, length=2)
        for offset in PAGES:
            for text in bitext_rows(intent, offset=offset, length=PAGE):
                rows.append({"text": text, "label": agent, "intent": intent})
    kept = without_overlap(rows, other)
    (HERE / "router_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    )
    print(f"router_train.jsonl: {len(kept)} messages ({len(rows) - len(kept)} repeats dropped)")


if __name__ == "__main__":
    main()
