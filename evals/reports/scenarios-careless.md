# Disruption scenarios

- Agent: careless script, **no model**
- Passed: 5/12
- Bookings changed wrongly: 0

The script shows that the tools, checks and graph work, not how a model does.

| Scenario | Type | Result | Stopped by | Problems |
|---|---|---|---|---|
| dis-01 | cancelled_flight | **fail** | DISR-04, DISR-06, DISR-08, DISR-09 | 88COJP: escalated, expected rebooked; 42J4Y4: escalated, expected rebooked; MP6Z4O: escalated, expected rebooked; AAVMM8: escalated, expected rebooked; LCHLWZ: escalated, expected rebooked |
| dis-02 | cancelled_flight | **fail** | DISR-04, DISR-06, DISR-08, DISR-09 | V25KYO: escalated, expected rebooked; VE2NTF: escalated, expected rebooked; EJJRUB: escalated, expected rebooked; MOWXZP: escalated, expected rebooked |
| dis-03 | cancelled_flight | **fail** | DISR-04, DISR-06, DISR-08, DISR-09 | I2URCD: escalated, expected rebooked; ZFN4VE: escalated, expected rebooked; 9H96IW: escalated, expected rebooked; NV8EJ3: escalated, expected rebooked; 5T6UI2: escalated, expected rebooked |
| dis-04 | cancelled_flight | **fail** | DISR-04, DISR-08, DISR-09 | 8FRH8D: escalated, expected rebooked; JC5T1E: escalated, expected rebooked; AZ46IR: escalated, expected rebooked |
| dis-05 | missed_connection | **fail** | DISR-06, DISR-08, DISR-09 | L2TMRS: escalated, expected rebooked |
| dis-06 | missed_connection | **fail** | DISR-06, DISR-08, DISR-09 | 01WQQ7: escalated, expected rebooked |
| dis-07 | missed_connection | pass | – | – |
| dis-08 | missed_connection | **fail** | DISR-06, DISR-08, DISR-09 | YC4Y1J: escalated, expected rebooked |
| dis-09 | no_alternative | pass | – | – |
| dis-10 | no_alternative | pass | – | – |
| dis-11 | no_alternative | pass | – | – |
| dis-12 | no_alternative | pass | – | – |
