# Tutorial: a quality and operations project in one afternoon

This tutorial follows Dina, an industrial engineering student doing her final project at a
small bottling plant. She has four questions. Each one takes one call to plainmetrics, and each
answer says in plain words what it means and what to do next. Every code block below runs as it is
(the test suite runs them).

If you prefer buttons to code, the no-code app does the same steps: open the
"Engineering & quality", "Logistics" or "Operations" module (see the no-code app tutorial).

## 1. Is the filling machine stable?

Every hour Dina weighs 5 bottles (in grams). One row is one hour.

```python
import numpy as np
import pandas as pd
import plainmetrics as pm

rng = np.random.default_rng(2027)
weights = pd.DataFrame(rng.normal(500, 2, (25, 5)), columns=["b1", "b2", "b3", "b4", "b5"])
weights.iloc[21:] += 4  # the machine drifted in the last hours

chart = pm.control_chart(weights)  # 5 per hour, so it picks X-bar and R charts
print(chart)
```

The report gives the centre line and limits, lists the hours that break a rule, and ends with a check
"Is the process stable?". Here hours 21 to 24 are beyond the upper limit: something changed. (Hours
10 and 11 break a pattern rule too, because the drift pulls the centre line up when every hour is used
to set the limits.) Dina asks the operator and finds a worn valve. `chart.plot()` draws the chart for
her report.

Once the valve is fixed she sets the limits from the stable hours only (Phase I) and watches new
hours against them (Phase II):

```python
chart = pm.control_chart(weights, phase1=20)
chart.values["out_of_control"]
```

## 2. Does the stable process meet the specification?

The label says 500 g; the company accepts 494 g to 506 g.

```python
stable = weights.iloc[:20]
cap = pm.capability(stable, lsl=494, usl=506)
print(cap)
cap.values["cpk"], cap.values["ppm_overall"]
```

Cpk tells how many "three standard deviations" fit between the mean and the nearest limit. 1.33 or
more is the usual target. Dina's Cpk is about 0.9: the process is stable but too wide for these
limits, so the next step is to cut the spread (or discuss the limits with the customer). The report also gives parts per million outside the limits and the sigma
level, and checks that the data are close to normal.

## 3. How long do the valves last?

Dina has the running hours of 12 valves; 3 were still working when she collected the data.

```python
hours = [410, 520, 610, 700, 760, 830, 900, 980, 1050, 1100, 1100, 1100]
failed = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
life = pm.weibull(hours, failed, at=[500, 800])
print(life)
life.values["b10"]
```

The shape beta above 1 means wear-out, so planned replacement before the B10 life (the time by which
10% fail) makes sense.

## 4. How many bottle caps to order, and from whom?

Demand is 120,000 caps a year, an order costs 250,000 rupiah to place, and holding one cap for a year
costs 40 rupiah.

```python
order = pm.eoq(demand=120_000, order_cost=250_000, holding_cost=40, lead_time_days=6, working_days=300)
print(order)
```

Three suppliers are compared on price, quality and delivery. Dina first asks her supervisor which
criterion matters more (AHP), then ranks the suppliers (TOPSIS):

```python
weights_ahp = pm.ahp({("price", "quality"): 1 / 2, ("price", "delivery"): 3, ("quality", "delivery"): 5})
w = weights_ahp.values["weights"]
suppliers = pd.DataFrame(
    {"price": [210, 195, 230], "quality": [8, 7, 9], "delivery": [5, 7, 4]},
    index=["Maju", "Sentosa", "Jaya"],
)
ranking = pm.topsis(suppliers, w, benefit={"price": False, "quality": True, "delivery": False})
print(ranking)
```

## Try it yourself

Change the drift in step 1 to `+= 1` and see whether the X-bar chart still catches it. Then try
`pm.ewma_chart(weights.mean(axis=1))`, which is made for small shifts.
