# Routing eval — dev set

Model: `gemini/gemini-3.5-flash-lite` · accuracy **93.8%** (61/65)

## Confusion matrix (rows = expected, columns = predicted)

| expected | booking | cancellations | human | clarify |
|---|---:|---:|---:|---:|
| booking | 32 | 0 | 0 | 3 |
| cancellations | 0 | 26 | 0 | 1 |
| human | 0 | 0 | 3 | 0 |

## By source

| source | accuracy |
|---|---:|
| bitext | 32/36 (89%) |
| tau2-train | 29/29 (100%) |

## Misroutes

- `bitext-book_trip-0`: expected booking, got clarify — “To book your trip to {{DESTINATION_CITY}}, please follow these steps:”
- `bitext-change_flight-2`: expected booking, got clarify — “help me modifying a flight”
- `bitext-search_flight-0`: expected booking, got clarify — “wanna know about fucking flights how do i find more information”
- `bitext-get_refund-2`: expected cancellations, got clarify — “get an reimbursement”
