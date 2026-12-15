# Law track (T-611)

Real passenger rights, kept apart from τ²'s made-up policy. Not legal advice.

| File | What it is |
|---|---|
| `keys.jsonl` | The rules: numbers, the exact quote, source, as-of date, review date, the usual wrong answer |
| `cases.jsonl` | 32 questions with hand-worked answers and a typical wrong answer |
| `src/airline_agents/law/rights.py` | Works out what is owed, in code, from the keys |
| `src/airline_agents/evals/law_scorer.py` | Scores an answer text: right amount, no other amount, right law named |

```bash
uv run python scripts/check_law_keys.py         # find every quote in its official source (online)
uv run python scripts/check_law_keys.py --due   # keys past their review date
```

| Regime | Verified keys | Check again by | Why then |
|---|---|---|---|
| US DOT | 12 | 2027-01-31 for the dollar caps, else 2027-12-15 | Caps follow inflation about every two years |
| EU261 | 11 | 2027-10-23 | Regulation (EU) 2026/2202 starts to apply |
| UK261 | 6 | 2027-12-15 | Yearly check |
| Canada APPR | 7 | 2027-01-31 | Amendments are planned |
| Montreal Convention | 5 | 2027-12-15 | Yearly check; the limits are revised every five years |
| India DGCA | 0 (2 diagnostic) | — | No official copy of the current rule found |

From its review date on, a key is not used: the explainer raises `NoVerifiedKey`. To renew one,
run the check, look for a newer version of the text, then move `as_of` and `review_by`.

The explainer needs the regime as input. It does not work out which law applies to a trip, and it
asks for missing facts instead of guessing. No model has been scored on these cases yet.
