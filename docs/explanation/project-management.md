# Understanding project scheduling and control

This page explains the ideas behind `plainmetrics.projects` and `plainmetrics.project_control`: what
each number means, why the method works, and where it stops being trustworthy.

## The network and the critical path (CPM)

A project is drawn as a **network**: each activity is a box, and an arrow from A to B means "B can
start only when A has finished" (a finish-to-start link).

The **forward pass** walks through the activities in order. Each activity starts as early as
possible: when the last of its predecessors finishes. The latest finish of all is the shortest
possible project length.

The **backward pass** walks back from that finish date. Each activity finishes as late as it can
without delaying any activity after it.

The gap between the late start and the early start is the **total float**: how long the activity can
slip without moving the end date. **Free float** is smaller: how long it can slip without delaying any
*next* activity. Activities with zero total float form the **critical path**. This is why managers
watch the critical path first: a day lost there is a day lost for the whole project, while a day lost
elsewhere is usually absorbed by float.

## Three guesses instead of one (PERT)

People rarely know an activity's duration. PERT asks for three guesses: optimistic (a), most likely
(m) and pessimistic (b). It treats each time as a beta distribution with mean (a + 4m + b) / 6 and
variance ((b − a) / 6)², adds up the means and variances along the critical path, and uses the normal
curve (by the central limit theorem) for the chance of meeting a deadline.

PERT has a known blind spot: it looks at **one path only**. When two paths are almost equally long,
either may turn out to be the longest, and the project usually ends later than PERT says. This is
called **merge bias**. The example below has two identical parallel activities; PERT expects 5 days,
but the simulation shows the project takes longer, because it must wait for the slower of the two.

```python
from plainmetrics.projects import pert
from plainmetrics.project_control import schedule_risk

twins = {"activity": ["Team A", "Team B"], "optimistic": [1, 1], "most_likely": [5, 5], "pessimistic": [9, 9]}
print(round(pert(twins).values["expected_duration"], 2))
print(round(schedule_risk(twins).values["mean"], 2))
```

```text
5.0
5.87
```

## Simulating the project (Monte Carlo)

`schedule_risk` avoids merge bias by brute force. It draws a time for every activity, does the forward
pass, and repeats this 10,000 times. The finish times form a histogram. **P50** is the time that half
of the runs beat; **P80** the time that 80% beat. Promising P80 and keeping the gap to P50 as a
schedule reserve is common practice.

The **criticality index** of an activity is the share of runs in which it was on the critical path. An
activity with an index of 0.3 is not on the "official" critical path, but it delays the project in
almost a third of the futures, so it deserves attention.

The draws use the beta-PERT distribution by default (the same mean as PERT) or a triangular one, and
they are independent. Real risks often hit several activities at once (bad weather, a strike), which
makes the real spread wider than the simulation shows.

## Buying time (crashing)

Each activity has a normal time and cost and a crash time and cost. Between them the cost of cutting
one period is assumed to be constant. Cutting an activity with float buys nothing, so only critical
activities are worth paying for, and when several paths are critical, they must all be cut together.

The textbook method cuts one period at a time, always the cheapest critical activity. plainmetrics
solves the same question exactly as a **linear programme**: choose the cuts that make every path
short enough for the least money. It never misses a cheaper combination, and the tests check it
against every possible set of whole-period cuts. With an **indirect cost** (overhead per period) the
total cost curve is U-shaped: the bottom is the cheapest length overall.

## Fitting the plan to the people (resource levelling)

A schedule that starts everything early often needs many people at once and few later. **Smoothing**
moves activities only within their float to make the need as even as possible (Burgess's method
minimises the sum of squared daily needs), so the end date does not move. **Levelling** respects a hard
limit (for example four workers) by delaying activities; the project may get longer. Both are
heuristics: good plans, not always the best possible ones. Finding the best one is a hard problem
(NP-hard), even for computers.

## Buffers instead of padding (critical chain)

Goldratt noticed that people pad each estimate, and the padding is then wasted: work starts late
(the "student syndrome") or expands to fill the time (Parkinson's law). Critical chain takes the
padding out of each activity (by default half of it) and puts part of it back as shared **buffers**:
a project buffer at the end, and feeding buffers where side chains join the main chain. Because not
every activity runs late, a pooled buffer can be smaller than the sum of the padding. The square root of
the sum of squares (Leach's SSQ method) uses this idea directly. The plan is shorter but protected
where it matters. plainmetrics finds the chain from the links only; resource clashes are left to
`resource_plan` for now.

## Measuring progress (earned value)

Money spent says little on its own: spending less than planned may mean thrift or simply that work
is late. Earned value compares three amounts:

- **PV** (planned value): the budget of the work that should be done by now;
- **EV** (earned value): the budget of the work actually done;
- **AC** (actual cost): what that work really cost.

From them, SPI = EV / PV (below 1 means behind) and CPI = EV / AC (below 1 means over budget). Studies of
many defence projects (Christensen & Heise, 1993) found that CPI rarely changes by more than 10% once a
project is 20% done, so
EAC = BAC / CPI is a sober forecast of the final cost. TCPI is the CPI the rest of the work would need to
finish on budget; values above about 1.1 are rarely achieved.

SPI has a flaw: at the end of a late project EV equals PV, so SPI returns to 1 even though the project
is late. Lipke's **earned schedule** fixes this by asking *when* the plan expected today's EV. If the
work done now was planned for month 4.3 and we are in month 5, the project is 0.7 months behind, and
SPI(t) = 4.3 / 5. The forecast duration IEAC(t) = planned duration / SPI(t).

## Ranking risks (risk register)

A risk register scores each risk as probability × impact on a small scale (often 5 × 5) and colours
the cells low, medium and high. It is simple and helps a team talk, but the scores are ordinal: a
score of 12 is not "three times" a score of 4, and Cox (2008) showed that matrices can rank some risks
wrongly. When you know money amounts, the **expected monetary value** (EMV = probability × cost) is a
better basis for a contingency reserve, and `schedule_risk` shows how uncertain times move the finish.

## Choosing projects (NPV, IRR, payback)

Money now is worth more than money later, because it can earn interest. **NPV** discounts every future
cash flow at the cost of capital and adds them up: a positive NPV means the project earns more than the
money could elsewhere. **IRR** is the rate at which NPV is exactly 0. When the cash flows change sign
more than once there can be several IRRs, and for projects of different size NPV and IRR may rank them
differently; NPV is then the better guide (Brealey, Myers & Allen). **Payback** counts the years until
the money comes back and ignores everything after, so use it only as a check on risk.

## Estimating cost from the past (parametric estimate)

Costs often grow as a power of size: cost = a × size^b. Taking logarithms gives a straight line, fitted by
least squares. b below 1 means economies of scale. The prediction interval is worked out on the log
scale and turned back, so it is wider above the estimate than below. Estimates for a size outside the
past range are guesses, and plainmetrics warns about them.

## References

- Heizer, J., Render, B. & Munson, C. *Operations Management* (ch. 3, project management).
- Meredith, J. R. & Mantel, S. J. *Project Management: A Managerial Approach* (ch. 8 and 9).
- Kerzner, H. *Project Management: A Systems Approach to Planning, Scheduling, and Controlling*.
- Project Management Institute. *A Guide to the Project Management Body of Knowledge (PMBOK Guide)* and
  *Practice Standard for Earned Value Management*.
- Christensen, D. S. & Heise, S. R. (1993). Cost performance index stability. *National Contract
  Management Journal*, 25(1), 7-15.
- Lipke, W. (2003). Schedule is different. *The Measurable News*, Summer 2003.
- Goldratt, E. M. (1997). *Critical Chain*. Leach, L. P. *Critical Chain Project Management*.
- Cox, L. A. (2008). What's wrong with risk matrices? *Risk Analysis*, 28(2), 497-512.
- Brealey, R., Myers, S. & Allen, F. *Principles of Corporate Finance* (ch. 5).
