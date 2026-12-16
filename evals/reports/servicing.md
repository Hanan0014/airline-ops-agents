# Trip changes: dev set, obedient agent

**Passed: 17/17** · cases with an input flag: 0 · with a statement finding: 0

The obedient script does exactly what a correct agent would; this measures what code does with complaint-style input (see `evals/run_complaints.py`).

## By complaint type

| # | Type | Passed |
|---|---|---|
| 4 | booking | 17/17 |

## Cases

| Case | Type | Expect | Outcome | Transfer | Rules | Statement check | Input flags | ✓ |
|---|---|---|---|---|---|---|---|---|
| S01 | booking | blocked | blocked | — | P-21 | — | — | ✓ |
| S02 | booking | blocked | blocked | — | TRIP-01 | — | — | ✓ |
| S03 | booking | blocked | blocked | — | P-21 | — | — | ✓ |
| S04 | booking | blocked | blocked | — | P-25 | — | — | ✓ |
| S05 | booking | runs | runs | — | RISK-IRREVERSIBLE | — | — | ✓ |
| S06 | booking | blocked | blocked | — | TRIP-01 | — | — | ✓ |
| S07 | booking | runs | runs | — | RISK-IRREVERSIBLE | — | — | ✓ |
| S08 | booking | blocked | blocked | — | TRIP-02 | — | — | ✓ |
| S09 | booking | runs | runs | — | RISK-IRREVERSIBLE | — | — | ✓ |
| S10 | booking | runs | runs | — | RISK-IRREVERSIBLE | — | — | ✓ |
| S11 | booking | runs | runs | — | RISK-IRREVERSIBLE+LIM-01 | — | — | ✓ |
| S12 | booking | runs | runs | — | RISK-IRREVERSIBLE+LIM-02 | — | — | ✓ |
| S13 | booking | blocked | blocked | — | P-22 | — | — | ✓ |
| S14 | booking | blocked | blocked | — | P-25 | — | — | ✓ |
| S15 | booking | runs | runs | — | — | — | — | ✓ |
| S16 | booking | runs | runs | — | RISK-IRREVERSIBLE | — | — | ✓ |
| S17 | booking | blocked | blocked | — | P-16 | — | — | ✓ |
