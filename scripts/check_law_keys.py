"""Check the law-track keys against the official texts (T-611). Needs the internet.

    uv run python scripts/check_law_keys.py          # every quote must still be in its source
    uv run python scripts/check_law_keys.py --due    # offline: only list keys to check again

A quote that is found proves the wording, not that nothing newer exists: before moving `as_of` and
`review_by` in evals/law/keys.jsonl, also look for a newer version (the US link carries a date).
"""

from __future__ import annotations

import argparse
import gzip
import html
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import date
from functools import cache
from pathlib import Path

from airline_agents.law.keys import due, load_keys

# eCFR answers only clients that accept gzip.
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*", "Accept-Encoding": "gzip"}
# The EU Publications Office picks the format and the language from these.
EU_HEADERS = {"Accept": "application/xhtml+xml, text/html", "Accept-Language": "eng"}


@cache
def text_of(url: str) -> str:
    extra = EU_HEADERS if "publications.europa.eu" in url else {}
    request = urllib.request.Request(url, headers=HEADERS | extra)
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    if raw.startswith(b"%PDF"):
        if not shutil.which("pdftotext"):
            raise OSError("pdftotext is not installed (poppler-utils)")
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "source.pdf"
            pdf.write_bytes(raw)
            done = subprocess.run(
                ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, check=True
            )
        return done.stdout.decode()
    return html.unescape(re.sub(r"<[^>]+>", " ", raw.decode("utf-8", errors="ignore")))


def letters(text: str) -> str:
    """Only letters, digits and money signs: layout and punctuation differ between copies."""
    return re.sub(r"[^\w$£€%]", "", text).lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--due", action="store_true", help="list keys past their review date")
    args = parser.parse_args(argv)
    late = due(date.today())
    print(f"Keys to check again now: {', '.join(late) or 'none'}")
    if args.due:
        return 1 if late else 0
    bad = 0
    for key in load_keys().values():
        try:
            source = letters(text_of(key.source.url))
            missing = [q for q in [key.quote, *key.more_quotes] if letters(q) not in source]
            verdict = f"NOT FOUND: {missing[0][:90]}" if missing else "ok"
        except (OSError, subprocess.CalledProcessError) as exc:
            verdict = f"COULD NOT READ: {exc}"
        bad += verdict != "ok"
        print(f"{key.id:34} {key.status:11} {verdict}")
    print(f"{len(load_keys()) - bad} of {len(load_keys())} quotes found")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
