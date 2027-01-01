# A story: renovating the campus café

Dewi is a management student. The student union has asked Dewi to renovate *Kopi Kampus*, the small
café next to the library, during the semester break. The café must open again on the first day of
term, **21 working days** from now. The budget is about 55 million rupiah.

This story follows Dewi's plan from the first list of jobs to the weekly progress check. Every step
is one plainmetrics call.

## 1. Write down the jobs

Dewi lists the jobs, what each one waits for, and three guesses of how many days it takes: the best
case (optimistic), the usual case (most likely) and the worst case (pessimistic). The contractor adds
the fastest possible time for each job (the crash time) and what that would cost.

```python
import pandas as pd

cafe = pd.DataFrame(
    {
        "activity": [
            "Design",
            "Permit",
            "Order",
            "Strip",
            "Wiring",
            "Counter",
            "Setup",
            "Training",
            "Opening",
        ],
        "predecessors": [
            "",
            "Design",
            "Design",
            "Permit",
            "Strip",
            "Wiring",
            "Order, Counter",
            "Order",
            "Setup, Training",
        ],
        "duration": [3, 5, 10, 4, 3, 2, 2, 3, 1],
        "optimistic": [2, 3, 7, 3, 2, 1, 1, 2, 1],
        "most_likely": [3, 5, 10, 4, 3, 2, 2, 3, 1],
        "pessimistic": [5, 10, 15, 6, 6, 4, 3, 4, 2],
        "crash_duration": [2, 3, 8, 3, 2, 1, 1, 2, 1],
        "cost": [
            1_500_000,
            500_000,
            30_000_000,
            4_000_000,
            6_000_000,
            8_000_000,
            2_000_000,
            1_000_000,
            1_500_000,
        ],
        "crash_cost": [
            2_100_000,
            1_700_000,
            32_000_000,
            5_000_000,
            7_500_000,
            9_200_000,
            2_900_000,
            1_600_000,
            1_500_000,
        ],
    }
)
```

*Design* is the new layout, *Permit* the campus facilities office's approval, *Order* buying the
furniture and coffee machine, *Strip* removing the old counter and painting, *Wiring* the electrics and
water for the machine, *Counter* building the new counter, *Setup* putting everything in place,
*Training* teaching the staff the new machine, and *Opening* a soft opening for friends.

## 2. How long will it take? (CPM)

```python
from plainmetrics.projects import cpm

plan = cpm(cafe)
print(plan.summary())
print(plan.table_named("schedule")[["activity", "early_start", "total_float", "critical"]])
```

```text
[=] Critical path method (CPM): The project takes 20 days. Critical path: Design -> Permit -> Strip -> Wiring -> Counter -> Setup -> Opening.
   activity  early_start  total_float  critical
0    Design          0.0          0.0      True
1    Permit          3.0          0.0      True
2     Order          3.0          3.0     False
3     Strip          8.0          0.0      True
4    Wiring         12.0          0.0      True
5   Counter         15.0          0.0      True
6     Setup         17.0          0.0      True
7  Training         13.0          3.0     False
8   Opening         19.0          0.0      True
```

With the usual times the café is ready in 20 days, one day before term starts. The permit and the
building work are critical: any delay there moves the opening. Ordering the furniture and training
the staff each have 3 days of float.

## 3. How sure is that date? (PERT)

One day of spare time sounds thin, so Dewi uses the three guesses.

```python
from plainmetrics.projects import pert

print(pert(cafe, deadline=21).summary())
```

```text
[!!] PERT schedule: The project is expected to take 21.5 days (give or take 1.641); the chance of finishing by 21 is 38.0% (z = -0.3).
```

The expected length is 21.5 days, longer than the usual-case plan, because the pessimistic guesses
(a slow permit, surprises in the old wiring) are far from the usual case. The chance of opening on
time is only 38%.

## 4. Simulate the break (Monte Carlo)

PERT looks at one path. Dewi simulates the whole project 10,000 times to include the ordering and
training paths too.

```python
from plainmetrics.project_control import schedule_risk

risk = schedule_risk(cafe, deadline=21)
print(risk.summary())
print(risk.table_named("activities")[["activity", "criticality_index"]].head(4))
```

```text
[!!] Monte Carlo schedule risk: Half of the runs finish within 21.428 days (P50) and 80% within 23.011 days (P80). The chance of finishing by 21 is 40.4%.
  activity  criticality_index
0   Design             1.0000
8  Opening             1.0000
6    Setup             0.9550
1   Permit             0.9544
```

The simulation agrees: about a 40% chance. To be 80% sure, the plan would need about 23 days.
`risk.plot()` shows the histogram of finish times.

## 5. Buy some time (crashing)

The opening date cannot move, so the plan must get shorter. Which jobs should be sped up, and what will
it cost?

```python
from plainmetrics.projects import crash

faster = crash(cafe, target=18)
print(faster.summary())
print(faster.table_named("tradeoff").head(4))
```

```text
[=] Project crashing (time-cost trade-off): To finish in 18 days instead of 20, cut Permit by 2. The extra cost is 1,200,000 (lowest possible).
   project_length  extra_cost  direct_cost
0            20.0         0.0   54500000.0
1            19.0    600000.0   55100000.0
2            18.0   1200000.0   55700000.0
3            17.0   1800000.0   56300000.0
```

The cheapest way to save two days is to pay the facilities office's express fee (600,000 rupiah a day),
which shortens the permit from 5 to 3 days. Dewi checks the new plan with the simulation again, taking
two days off each guess for the permit:

```python
quick = cafe.copy()
permit = quick["activity"] == "Permit"
quick.loc[permit, ["optimistic", "most_likely", "pessimistic"]] = [1, 3, 8]
print(schedule_risk(quick, deadline=21).summary())
```

```text
[!!] Monte Carlo schedule risk: Half of the runs finish within 19.698 days (P50) and 80% within 21.095 days (P80). The chance of finishing by 21 is 78.4%.
```

For 1.2 million rupiah the chance of opening on time rises from about 40% to about 78%. The student
union agrees to pay.

## 6. Check progress every week (earned value)

The work starts. Dewi plans the spending week by week (4 weeks, 55.7 million in all). After two weeks
the contractor reports the value of the work done (EV) and what it cost (AC).

```python
from plainmetrics.project_control import earned_value

pv = [12_000_000, 30_000_000, 45_000_000, 55_700_000]  # planned, week 1 to 4
ev = [10_000_000, 25_500_000]  # value of the work done
ac = [11_000_000, 28_000_000]  # what it cost
status = earned_value(pv, ev, ac, unit="weeks")
print(status)
```

```text
[!!] Earned value management (EVM)
Works out: Whether the project is on time and on budget, by comparing the work
           planned, the work done and what it cost, and where the final cost
           is heading.
Key figures: SPI = 0.85; CPI = 0.911; EAC = 61,160,784
Answer: The project is behind schedule (SPI 0.85) and over budget (CPI 0.911).
        At this cost rate it will end at 61,160,784 against a budget of
        55,700,000 (VAC -5,460,784). By earned schedule it is 0.25 weeks
        behind, heading for about 4.571 weeks instead of 4.
What it means: Every 1 spent so far bought 0.911 of planned work. To finish on
               budget, the rest must be done at a CPI of 1.09; anything above
               about 1.1 is rarely achieved in practice, so the budget may
               need to change.
Next step: Find the activities behind the variance and agree corrective
           actions; report EAC rather than BAC to sponsors. result.plot()
           draws the S-curve when you give amounts for each period.

Earned value measures:
       measure      value                                              reading
            pv 30,000,000                                 planned value so far
            ev 25,500,000                      value of the work actually done
            ac 28,000,000                                  what that work cost
            sv -4,500,000                  schedule variance: below 0 = behind
            cv -2,500,000                 cost variance: below 0 = over budget
           spi       0.85                     schedule index: below 1 = behind
           cpi      0.911                    cost index: below 1 = over budget
       eac_cpi 61,160,784 forecast final cost if the cost rate stays (BAC/CPI)
  eac_atypical 58,200,000                    forecast if the rest goes to plan
   eac_cpi_spi 67,012,687         forecast if both cost and delay keep hurting
           etc 33,160,784                        cost still to come (EAC - AC)
           vac -5,460,784            variance at completion: below 0 = overrun
          tcpi       1.09       cost index needed from now on to finish at BAC
      tcpi_eac      0.911                   cost index needed to finish at EAC
            es       1.75         earned schedule: periods' worth of work done
          sv_t      -0.25          schedule variance in time: below 0 = behind
         spi_t      0.875                            time-based schedule index
        ieac_t      4.571                   forecast total duration in periods

Each period:
  period         pv         ev         ac   spi   cpi
       1 12,000,000 10,000,000 11,000,000 0.833 0.909
       2 30,000,000 25,500,000 28,000,000  0.85 0.911
       3 45,000,000        n/a        n/a   n/a   n/a
       4 55,700,000        n/a        n/a   n/a   n/a
```

The café is behind and slightly over budget. Dewi reports the forecast final cost (EAC) to the student
union, not the original budget, and asks the contractor to add a second painter.

## 7. What could still go wrong? (risk register)

Finally Dewi and the team list the risks, score them and put a price on each.

```python
from plainmetrics.project_control import risk_register

risks = pd.DataFrame(
    {
        "risk": [
            "Coffee machine delivered late",
            "Old wiring must be replaced",
            "Permit refused",
            "Rain delays painting",
            "Staff not trained in time",
        ],
        "probability": [0.4, 0.3, 0.05, 0.5, 0.2],
        "impact": [4, 5, 5, 2, 3],
        "cost": [3_000_000, 6_000_000, 10_000_000, 500_000, 1_000_000],
    }
)
register = risk_register(risks, cost="cost")
print(register.summary())
print(register.table_named("register")[["risk", "score", "rating", "emv"]])
```

```text
[ok] Risk register: 0 risk(s) rate high, 4 medium and 1 low. The top risk is Old wiring must be replaced (score 10). The expected monetary value of all risks is 3,950,000, a sensible starting contingency reserve.
                            risk  score  rating        emv
0    Old wiring must be replaced   10.0  medium  1800000.0
1  Coffee machine delivered late    8.0  medium  1200000.0
2           Rain delays painting    6.0  medium   250000.0
3                 Permit refused    5.0  medium   500000.0
4      Staff not trained in time    3.0     low   200000.0
```

No risk rates high, but the two at the top, the old wiring and the late coffee machine, still get an
owner and a plan: Dewi has an electrician inspect the wiring in week 1 and asks the supplier for a
delivery date in writing. The expected money at risk
becomes the contingency reserve.

## Try it yourself

1. Copy the table into Excel, change the jobs to a project of your own (a seminar, a website, a club
   event) and load it with `pm.load("my_plan.xlsx")`.
2. Run `cpm`, then `pert` and `schedule_risk` with your deadline. Which activity has the highest
   criticality index?
3. Add `indirect_cost=300_000` to `crash(cafe)`: what project length has the lowest total cost?
4. Give `earned_value` a third week of EV and AC. Is the project catching up?
5. Print any result with `language="id"` to read it in Bahasa Indonesia, or call
   `pm.language("both")` for both languages.
