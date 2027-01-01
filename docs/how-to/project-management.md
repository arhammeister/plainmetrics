# How to plan and control a project

A project is a set of **activities** (jobs) with an order: some can only start when others have
finished. These recipes use `plainmetrics.projects` (the schedule) and
`plainmetrics.project_control` (risk, money and control). Each task is one call.

Words you will meet:

- **predecessor**: an activity that must finish before another one can start.
- **critical path**: the chain of activities that sets the finish date. If one of them is late,
  the whole project is late.
- **float** (or slack): how long an activity can slip without making the project late.
- **optimistic, most likely, pessimistic**: three guesses of how long an activity takes (best case,
  usual case, worst case).

## The example: a new campus study room

Every recipe uses the same small table. Write yours in Excel with the same column names and read
it with `pm.load("plan.xlsx")`; names such as `aktivitas`, `pendahulu` and `durasi` work too.

```python
import pandas as pd

plan = pd.DataFrame(
    {
        "activity": ["Choose room", "Buy furniture", "Paint walls", "Install lights", "Set up", "Open"],
        "predecessors": [
            "",
            "Choose room",
            "Choose room",
            "Paint walls",
            "Buy furniture, Install lights",
            "Set up",
        ],
        "duration": [2, 5, 3, 4, 2, 1],  # days
        "optimistic": [1, 3, 2, 2, 1, 1],
        "most_likely": [2, 5, 3, 4, 2, 1],
        "pessimistic": [4, 9, 5, 8, 3, 2],
        "crash_duration": [1, 3, 2, 2, 1, 1],  # the fastest each activity can go
        "cost": [200, 3000, 800, 1500, 300, 100],
        "crash_cost": [500, 3800, 1100, 2300, 600, 100],
        "workers": [1, 2, 3, 2, 4, 2],
    }
)
```

## Find the critical path

```python
from plainmetrics.projects import cpm

result = cpm(plan)
print(result)
```

```text
[=] Critical path method (CPM)
Works out: The shortest time the whole project can take, and which activities
           have no room to slip.
Key figures: project length = 12 days; critical activities = 5
Answer: The project takes 12 days. Critical path: Choose room -> Paint walls
        -> Install lights -> Set up -> Open.
What it means: The 5 critical activities set the finish date: if any of them
               is one day late, the whole project is one day late. The other
               activity, Buy furniture, can slip up to 2 days without delaying
               the end.
Next step: Watch the critical activities most closely. If the time guesses are
           uncertain, use pm.pert or pm.schedule_risk; to finish sooner for
           money, use pm.crash. result.plot() draws a Gantt chart.

Schedule of every activity:
        activity                  predecessors duration early_start early_finish late_start late_finish total_float free_float critical
     Choose room                             -        2           0            2          0           2           0          0      yes
   Buy furniture                   Choose room        5           2            7          4           9           2          2       no
     Paint walls                   Choose room        3           2            5          2           5           0          0      yes
  Install lights                   Paint walls        4           5            9          5           9           0          0      yes
          Set up Buy furniture, Install lights        2           9           11          9          11           0          0      yes
            Open                        Set up        1          11           12         11          12           0          0      yes
```

`result.values["duration"]` is the length and `result.values["critical_paths"]` the path(s).

## Draw a Gantt chart

```python
from plainmetrics.projects import gantt

ax = gantt(result)  # the same as result.plot()
```

Red bars are critical, grey bars show the float. In Colab or Jupyter the chart appears by itself;
elsewhere add `import matplotlib.pyplot as plt; plt.show()`.

## The chance of meeting a deadline (PERT)

```python
from plainmetrics.projects import pert

result = pert(plan, deadline=13)
print(result.summary())
print(result.table_named("finish_times"))
```

```text
[ok] PERT schedule: The project is expected to take 12.833 days (give or take 1.28); the chance of finishing by 13 is 55.2% (z = 0.13).
   probability   deadline
0         0.50  12.833333
1         0.80  13.910769
2         0.90  14.473964
3         0.95  14.939060
```

## Simulate the schedule (Monte Carlo)

PERT looks at one path only. `schedule_risk` runs the project 10,000 times with random times and
counts every path.

```python
from plainmetrics.project_control import schedule_risk

result = schedule_risk(plan, deadline=13)
print(result.summary())
print(result.table_named("activities")[["activity", "criticality_index"]])
```

```text
[!!] Monte Carlo schedule risk: Half of the runs finish within 12.847 days (P50) and 80% within 14.076 days (P80). The chance of finishing by 13 is 54.4%.
         activity  criticality_index
0     Choose room             1.0000
4          Set up             1.0000
5            Open             1.0000
2     Paint walls             0.9021
3  Install lights             0.9021
1   Buy furniture             0.0979
```

The criticality index is the share of runs in which an activity was critical. Add columns
`cost_low`, `cost_likely` and `cost_high` to simulate the cost too (and `budget=` for the chance of
staying within it). The answer repeats every time because `seed` is fixed; use `seed=None` for new
random numbers.

## Finish sooner for the least money (crashing)

```python
from plainmetrics.projects import crash

result = crash(plan, target=10)
print(result.summary())
print(result.values["cuts"])
```

```text
[=] Project crashing (time-cost trade-off): To finish in 10 days instead of 12, cut Paint walls by 1, Set up by 1. The extra cost is 600 (lowest possible).
{'Choose room': 0.0, 'Buy furniture': 0.0, 'Paint walls': 1.0, 'Install lights': 0.0, 'Set up': 1.0, 'Open': 0.0}
```

Leave `target` out to see every length from normal to fastest, or give `indirect_cost=` (overhead per
day) to find the length with the lowest total cost.

## Fit the work to your people (resource levelling)

```python
from plainmetrics.project_control import resource_plan

result = resource_plan(plan, "workers", limit=4)
print(result.summary())
print(result.values["starts"])
```

```text
[!!] Resource loading and levelling: Starting everything as early as possible needs up to 5 workers at once; levelled to the limit, the peak is 4. The project takes 13 days (1 longer than without the limit).
{'Choose room': 0, 'Buy furniture': 5, 'Paint walls': 2, 'Install lights': 5, 'Set up': 10, 'Open': 12}
```

Without `limit`, activities move only inside their float to make the daily need as smooth as
possible, and the end date never moves. `gantt(result)` draws the new plan.

## Add buffers instead of padding (critical chain)

```python
from plainmetrics.project_control import critical_chain

result = critical_chain(plan)
print(result.summary())
print(result.table_named("buffers")[["buffer", "feeds_into", "size"]])
```

```text
[=] Critical chain buffers: The critical chain is Choose room -> Paint walls -> Install lights -> Set up -> Open (6 days with cut estimates). With a project buffer of 3 days the promised finish is 9 days, against 12 days with the usual safe estimates. 1 feeding buffer(s) protect the chain.
    buffer feeds_into  size
0  project        end  3.00
1  feeding     Set up  1.25
```

## Is the project on time and on budget? (earned value)

Give the planned value for every month (cumulative), and the earned value and actual cost so far.

```python
from plainmetrics.project_control import earned_value

pv = [1000, 3000, 5500, 7500, 8900]  # planned, month 1 to 5 (the budget is 8,900)
ev = [900, 2600, 4500]  # value of the work done so far
ac = [1000, 2900, 5000]  # what it cost so far
result = earned_value(pv, ev, ac, unit="months")
print(result.summary())
print(round(result.values["eac"]), round(result.values["ieac_t"], 2))
```

```text
[!!] Earned value management (EVM): The project is behind schedule (SPI 0.818) and over budget (CPI 0.9). At this cost rate it will end at 9,889 against a budget of 8,900 (VAC -989). By earned schedule it is 0.4 months behind, heading for about 5.769 months instead of 5.
9889 5.77
```

`result.plot()` draws the S-curve.

## Rank the risks (risk register)

```python
from plainmetrics.project_control import risk_register

risks = pd.DataFrame(
    {
        "risk": ["Furniture late", "Wiring fault", "Paint runs out", "Room double-booked"],
        "probability": [3, 2, 1, 4],  # 1 (rare) to 5 (almost certain), or a share like 0.3
        "impact": [4, 5, 2, 3],  # 1 (small) to 5 (huge)
        "cost": [1500, 2500, 100, 800],  # money lost if it happens
    }
)
result = risk_register(risks, cost="cost")
print(result.summary())
```

```text
[ok] Risk register: 0 risk(s) rate high, 3 medium and 1 low. The top risk is Furniture late (score 12). The expected monetary value of all risks is 2,070, a sensible starting contingency reserve.
```

`result.plot()` draws the probability-impact heat map.

## Choose between projects (NPV, IRR, payback)

```python
from plainmetrics.project_control import compare_projects, irr, npv

flows = {"study room": [-5900, 2500, 2500, 2500], "coffee corner": [-3000, 1000, 1500, 1500]}
result = compare_projects(flows, rate=0.1)
print(result.summary())
print(round(npv(0.1, flows["study room"]), 2), round(irr(flows["study room"]), 4))
```

```text
[ok] Project selection: study room has the highest NPV, 317 (IRR 13.0%, payback 2.36 years). 2 of 2 project(s) have a positive NPV.
317.13 0.1303
```

Add `scores=` (a table of non-money criteria) and `weights=` for a weighted scoring model.

## Estimate the cost from past projects

```python
from plainmetrics.project_control import cost_estimate

past = pd.DataFrame(
    {"area_m2": [40, 55, 60, 75, 90, 110, 130, 150], "cost": [120, 150, 168, 190, 228, 262, 300, 335]}
)
result = cost_estimate(past, cost="cost", size="area_m2", new_size=100)
print(result.summary())
```

```text
[=] Parametric cost estimate: For a size of 100, the estimate is 244; the 80% prediction range is 237 to 251.
```

## Read any result in Bahasa Indonesia

```python
print(cpm(plan).summary(language="id"))
```

```text
[=] Metode jalur kritis (CPM): Proyek butuh 12 hari. Jalur kritis: Choose room -> Paint walls -> Install lights -> Set up -> Open.
```

`import plainmetrics as pm; pm.language("both")` prints every result in both languages.
