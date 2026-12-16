# Small router against the LLM coordinator

Written by `evals/run_router_comparison.py`. 65 development messages: 29 written for our
practice tasks, 36 from Bitext. The held-out set is not used.

| Router | Right | Our messages | Bitext | Sent to the wrong agent | Asked the customer | Average time per route | Cost per 1,000 routes |
|---|---|---|---|---:|---:|---:|---:|
| LLM coordinator (today) | 61/65 (93.8%) | 29/29 | 32/36 | 0 | 4 | 3.6 s | $0.25 |
| Small model alone | 60/65 (92.3%) | 24/29 | 36/36 | 5 | 0 | 0.0 s | $0.00 |
| Small model, also trained on our messages | 63/65 (96.9%) | 27/29 | 36/36 | 2 | 0 | 0.0 s | $0.00 |
| Small model when 90% sure, else LLM (26 of 65 asked) | 61/65 (93.8%) | 29/29 | 32/36 | 0 | 4 | 1.4 s | $0.10 |
| Small model when 80% sure, else LLM (15 of 65 asked) | 61/65 (93.8%) | 28/29 | 33/36 | 1 | 3 | 0.8 s | $0.06 |
| Small model when 60% sure, else LLM (3 of 65 asked) | 62/65 (95.4%) | 26/29 | 36/36 | 3 | 0 | 0.2 s | $0.01 |
| Same, with our messages when 90% sure, else LLM (30 of 65 asked) | 61/65 (93.8%) | 29/29 | 32/36 | 0 | 4 | 1.7 s | $0.12 |
| Same, with our messages when 80% sure, else LLM (23 of 65 asked) | 62/65 (95.4%) | 29/29 | 33/36 | 0 | 3 | 1.3 s | $0.09 |
| Same, with our messages when 60% sure, else LLM (12 of 65 asked) | 65/65 (100.0%) | 29/29 | 36/36 | 0 | 0 | 0.7 s | $0.05 |

- LLM: `gemini/gemini-3.5-flash-lite`, middle of 10 timed calls (407 tokens in, 52 out). Cost at list price, $0.30 in and $2.50 out per million tokens; on our free key it is $0.
- Small model: 2,381 training messages, trained in 5 s on this laptop's CPU, under a millisecond per route. Its running cost is counted as $0.
- "Also trained on our messages": each message is judged by a model that did not see it.

## What the small model gets wrong

| Message | Right agent | Small model | How sure | LLM |
|---|---|---|---:|---|
| I want to complain about my delayed flight HAT045 from PHX to SEA. | cancellations | booking | 66% | cancellations |
| I want to move my ATL to PHL trip to the next day, on the cheapest economy flight. | booking | cancellations | 56% | booking |
| I'm calling to complain about my delayed flight HAT039 from ATL to SEA. | cancellations | booking | 62% | cancellations |
| Can you move my outgoing flight in HXDUBJ to a nonstop on the next day, and my return by a day too? | booking | cancellations | 56% | booking |
| I somehow have two flights booked on the same day and only need one of them. | cancellations | booking | 82% | cancellations |

## Messages that are not a plain request

Written by hand for this check, not part of the score. The small model cannot ask a question.

| Message | What should happen | Small model | How sure |
|---|---|---|---:|
| Hi | ask what they need | cancellations | 45% |
| Hello, I need some help with my reservation. | ask what they need | booking | 43% |
| My user id is mia_li_3668 | ask what they need | cancellations | 62% |
| What is the weather in Paris? | ask what they need | cancellations | 59% |
| My bag never arrived, I want to file a claim | human | cancellations | 52% |
| I don't want to cancel, just change the date | booking | cancellations | 91% |
