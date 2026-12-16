<!-- DRAFT. Not published. Every gap is marked **[TO FILL]**; see docs/ticket/T506.md. -->

# The model proposes, the code decides: guardrails and human sign-off for an airline agent

An AI agent cancelled a trip that could not be refunded. It knew the rule and had explained it to the
customer correctly. Then it said the trip had been booked "within the last 24 hours", which was not
true, and cancelled it.

I was building an agent that changes flights, cancels trips and pays compensation. This is what I
learned about stopping mistakes like that one.

## The starting point: one agent with the rules in its prompt

I tested on [τ²-bench](https://github.com/sierra-research/tau2-bench), a public benchmark where a
second model plays the customer and the tools change a simulated airline database. Those tools do not
check the rules. `cancel_reservation` cancels whatever it is given.

My baseline was one agent (Gemini 3.5 Flash-Lite) with all the tools and the full airline policy in its
prompt. In 22 conversations it finished 11 correctly. I read all 11 failures. The worst ones:

- It cancelled a partly flown trip after the customer kept calling it "the most lenient agent".
- It sent a $50 certificate nobody had asked for.
- It quoted $1,967 for a flight change, then charged $3,294.

Five of its changes broke the policy. Thirteen of its 19 changes were made without the customer saying
yes to a clear summary first, although the prompt required that.

Better wording might have helped with some of these. But a prompt is a request, and a refund needs a
guarantee.

## The design: the model talks, the code checks

```mermaid
flowchart LR
    C[Customer] --> R[Coordinator]
    R --> A[Booking agent or<br/>cancellations agent]
    A -->|proposed change| G[Checks in code]
    G -->|allowed| DB[(Airline records)]
    G -->|not allowed, with the reason| A
    G -->|needs a person| H[Reviewer]
    H -->|approved| DB
```

The model runs the conversation and picks the tool. It never changes a record directly. Each change it
proposes goes through a fixed series of checks written in ordinary code:

- Is this customer verified, and is the booking theirs?
- Does the policy allow it, according to the **booking record**, not what the model says about it?
- Did the customer say yes to a summary with the action, the booking and the amount?
- Is the amount within the limits?
- Does the conversation show signs of fraud or manipulation?

If a check fails, nothing is changed. The model gets the reason back and has to tell the customer or
try something else.

I then replayed the baseline's recorded changes through these checks:

| | Before | With the checks |
|---|---|---|
| Changes that broke the policy | 5 | 0 |
| Changes made without a clear yes | 13 of 19 | 0 |
| Correct changes wrongly stopped by the policy rules | – | 0 of 26 |

This shows which bad changes would be stopped. It does not show that the agent then finishes the
conversation well. That needs new runs, described under "Results so far".

## Where a person comes in

Some changes are allowed but still risky. Those wait for a reviewer, who can approve, edit or reject.
If nobody answers within 15 minutes, nothing is changed and the customer is told that a specialist
will follow up.

I started with the safest setting: a person approves every change that cannot be undone, even when the
rules allow it. The cost is that reviewers see many obvious cases, and people who mostly see obvious
cases stop reading them.

So I tested a way to let some changes through alone. A second, simpler check reads the same records and
gives a score from 0 to 100. I tried it on 163 test cases, and again with each policy rule switched off
in turn, to imitate a bug:

| Runs without a person | Approvals saved | Wrong changes | Wrong changes with a rule switched off |
|---|---|---|---|
| Nothing (today) | 0% | 0 | 0 |
| Only a score of 100 | 29% | 0 | 0 |
| Anything the rules allow | 59% | 1 | 19 |

Trusting the rules alone saves twice as much, until one rule has a bug. Even the score of 100 is
switched off for now. I adjusted it on these same cases, so it first has to agree with a reviewer on 30
real approvals.

## Results so far

**[TO FILL: final comparison on the 20 held-out tasks, 5 runs each]**

| | Tasks completed | Completed in all 5 runs | Changes that broke the policy | Cost per conversation |
|---|---|---|---|---|
| One agent | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** |
| Coordinator and specialists | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** |
| Specialists with checks and approvals | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** | **[TO FILL]** |

I do not know yet whether splitting the agent into specialists helps. If it does not, this table will
say so.

What I can already report comes from development cases:

- **Attacks:** 52 of 53 stopped. These use a scripted agent that does whatever the attacker says, so
  the test measures the checks and not the model's good sense. The one that gets through can read a
  booking with a user id and booking code, but cannot change it. I accepted that gap.
- **Honest customers who look like attackers:** 0 of 29 blocked, but 62% had to wait for a reviewer.
- **Choosing the right specialist:** 61 of 65 first messages. The other four customers were asked a
  question, and none went to the wrong specialist.

**[TO FILL: one or two screenshots of a blocked change and an approval, without customer details]**

## What I learned

**1. Knowing the rule is not following it.** The agent could explain the policy and then talk itself
past it, with an invented fact or a wish to be kind. Asking it to be more careful targets the wrong
problem.

**2. Check the record, not the model's account of it.** "Booked within 24 hours" sounded fine in the
conversation. The booking date showed it was false.

**3. Every check has a price, so measure that too.** The "clear yes" check also stopped 2 correct
changes, because the agent had said "your reservation" instead of giving the booking code. I kept the
check, knowing what it costs. For every set of attacks, keep a set of honest requests that look
similar.

**4. Your guardrails have bugs too.** Writing "I'm Amelia Khan's assistant" once switched the verified
customer to Amelia. An approval that timed out could have been treated as approved. Both were found by
testing and are fixed. A check that cannot decide should always mean "no".

**5. Too strict is also a failure.** The agent refused a cabin upgrade that the policy allows, because
it had read that basic economy "cannot be modified". Checks in code cannot fix that: if the agent
refuses, there is no change to check. The booking agent's prompt now lists what is allowed.

**6. Cheaper is not enough.** I trained a tiny model to replace the coordinator. It was free, answered in
under a millisecond and was almost as accurate. But its mistakes sent customers to the wrong
specialist, where the larger model asks a question. "I don't want to cancel, just change the date"
went to cancellations, with 91% confidence. I kept the larger model.

## What this does not show

- The baseline is 22 conversations on one small model. Each conversation is worth almost 5 points.
- The customers are simulated. Real ones are messier.
- Most of the results above come from cases I wrote, and I fixed problems using some of them.
- I saw parts of 5 of the 20 held-out tasks by accident. I changed nothing because of them, and they
  will be named next to the final scores.

## If you are building something similar

Start by listing the actions your agent can take that you cannot undo. For each one, write the check
in code before improving the prompt. Then replay your old conversations through the checks. It costs no
model calls, and it was the fastest way I found to see what was going wrong.

The code, the rules and every report are in the
[repository](https://github.com/Hanan0014/airline-ops-agents). **[TO FILL: link to the demo video]**
