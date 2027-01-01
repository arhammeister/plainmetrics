# How to: engineering, quality, logistics and operations recipes

Short recipes for the tools added in 0.5.0. Each returns a report you can `print()`, read in Bahasa
Indonesia with `.explain(language="id")`, save with `pm.word_report(...)`, draw with `.plot()` (when
it has a chart) and use in code through `.values` and `.tables`.

## Quality

```python
import numpy as np
import pandas as pd
import plainmetrics as pm

rng = np.random.default_rng(1)
x = rng.normal(10, 0.1, (25, 5))

pm.control_chart(x)  # picks X-bar R (2-10 per subgroup) or X-bar S
pm.control_chart(x.ravel(), chart="imr")  # one value at a time
pm.p_chart([3, 5, 2, 8, 4, 6], sizes=100)  # share defective
pm.c_chart([4, 7, 3, 9, 5, 6])  # defects per unit
pm.cusum_chart(x.mean(axis=1), target=10, sigma=0.1 / np.sqrt(5))  # small shifts
pm.xbar_r_chart(x, rules="nelson")  # all 8 Nelson rules
pm.chart_arl(n=5)  # how fast a shift is caught
pm.pareto({"scratch": 50, "dent": 30, "crack": 10, "stain": 6})
pm.capability(x, lsl=9.7, usl=10.3)  # Cp, Cpk, Pp, Ppk, Cpm, PPM, sigma level
pm.capability(rng.lognormal(1, 0.4, 150), usl=8, method="boxcox")  # skewed data
pm.dpmo(defects=34, units=1000, opportunities=10)
```

Gage R&R (every operator measures every part at least twice):

```python
parts = np.repeat(np.arange(10), 6)
operators = np.tile(np.repeat(["A", "B", "C"], 2), 10)
size = rng.normal(0, 1, 10)[parts] + rng.normal(0, 0.1, 60)
study = pd.DataFrame({"part": parts, "operator": operators, "size": size})
pm.gage_rr(study, "part", "operator", "size", tolerance=6)
```

## Reliability

```python
pm.weibull([410, 520, 610, 700, 760], method="rank")  # few failures: median ranks
pm.weibull([900, 1000, 1100, 1200], [1, 1, 0, 0])  # with censored units
pm.exponential_life([500, 800, 1200], [1, 1, 0], at=100)  # MTBF and mission reliability
pm.system_reliability({"series": [0.99, {"parallel": [0.9, 0.9]}, {"k_of_n": (2, [0.95] * 3)}]})
pm.availability(mtbf=500, mttr=8)
pm.crow_amsaa([20, 60, 150, 300, 500, 800], end_time=1000)  # reliability growth
```

## Forecasting and inventory

```python
demand = [120, 132, 128, 140, 151, 149, 160, 171, 168, 180, 188, 195]
pm.forecast(demand)  # tries several methods, keeps the lowest MAD
pm.forecast(demand, "holt", horizon=3)
pm.forecast(demand, "moving_average", window=3)
pm.forecast_accuracy([100, 110, 120], [98, 112, 115])

pm.eoq(demand=1000, order_cost=10, holding_cost=0.5)
pm.eoq_discounts(5000, 49, 0.2, [(0, 5.00), (1000, 4.80), (2000, 4.75)])
pm.safety_stock(daily_demand=15, lead_time=4, service_level=0.95, demand_sd=5)
pm.newsvendor(price=10, cost=6, salvage=2, mean=100, sd=20)
pm.abc_analysis({"motor": 90000, "belt": 6000, "bolt": 800, "nut": 300})
pm.queue(arrival_rate=2, service_rate=3, servers=2)
```

## Operations and decisions

```python
pm.linear_program({"tables": 7, "chairs": 5}, [([4, 3], "<=", 240), ([2, 1], "<=", 100)])
pm.transportation([[5, 4, 3], [8, 4, 3], [9, 7, 5]], supply=[100, 300, 300], demand=[300, 200, 200])
pm.assignment([[11, 14, 6], [8, 10, 11], [9, 12, 7]])
pm.decision_table([[200, -180], [100, -20], [0, 0]], probabilities=[0.5, 0.5])
pm.schedule_jobs({"A": 6, "B": 2, "C": 8}, due=[8, 6, 18])
pm.johnson_rule([5, 3, 8], [2, 6, 4])
pm.line_balancing({"A": (10, []), "B": (11, ["A"]), "C": (5, ["B"])}, cycle_time=12)
pm.oee(planned_time=480, downtime=60, ideal_cycle_time=1.0, total_count=380, good_count=360)
pm.break_even(fixed_cost=10_000, price=15, variable_cost=5)
pm.learning_curve(first_unit_time=100, rate=0.8, units=[2, 4, 8])
```

## Choosing between options (MCDM)

```python
pm.ahp([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]], names=["cost", "quality", "delivery"])
pm.ahp_group([[[1, 3], [1 / 3, 1]], [[1, 2], [1 / 2, 1]]])
pm.topsis([[250, 16], [200, 12], [300, 32]], weights=[0.5, 0.5], benefit=[False, True])
pm.weight_sensitivity([[250, 16], [200, 12], [300, 32]], [0.5, 0.5], benefit=[False, True])
```

## Uncertainty

```python
profit = pm.monte_carlo(
    lambda price, volume, cost: (price - cost) * volume,
    {"price": ("triangular", 9, 10, 12), "volume": ("normal", 1000, 150), "cost": ("pert", 5, 6, 8)},
    target=3000,
)
profit.values["percentiles"]
pm.tornado(lambda p, q: p * q, {"p": 10, "q": 100}, low={"p": 8, "q": 80}, high={"p": 12, "q": 120})
```

## Lab and method validation

```python
conc = [0, 2, 4, 6, 8, 10, 12]
signal = [2.1, 5.0, 9.0, 12.6, 17.3, 21.0, 24.7]
pm.calibration_curve(conc, signal, unknown=[2.9, 13.5])  # line, linearity check, unknown concentrations
pm.lod_loq(concentration=conc, response=signal)  # detection and quantitation limits
pm.lod_loq(blanks=[0.11, 0.09, 0.12, 0.10, 0.08, 0.11, 0.10])  # from blank readings

ref = rng.uniform(50, 150, 30)
new = 1.02 * ref + rng.normal(0, 2, 30)
pm.bland_altman(ref, new)  # average difference and limits of agreement
pm.deming_regression(ref, new)  # slope 1 and intercept 0 when both agree
pm.passing_bablok(ref, new)  # the same, not thrown by outliers
pm.grubbs([4.2, 4.5, 4.1, 4.4, 4.3, 4.6, 6.2])  # is 6.2 an outlier?
pm.recovery(measured=[9.8, 10.3, 9.6], spiked=[10, 10, 10])  # percent found back
pm.uncertainty_budget(lambda m, v: m / v, {"m": 10.0, "v": 2.0}, {"m": 0.1, "v": 0.02})  # GUM budget
```

## Acceptance sampling and tolerance intervals

```python
pm.sampling_plan(n=89, c=2, aql=0.01, ltpd=0.06)  # check 89, accept with 2 or fewer defectives
pm.find_sampling_plan(aql=0.01, ltpd=0.06)  # the smallest plan that protects both sides
pm.sampling_plan(n=50, c=1, n2=100, c2=3, r1=4)  # a double plan
pm.tolerance_interval(ref, coverage=0.95, confidence=0.95)  # holds 95% of items, 95% sure
pm.tolerance_interval(ref, method="nonparametric")  # any shape
```

## Design of experiments

```python
pm.factorial_design(["temperature", "time", "speed"], center_points=2)  # 2^3 run sheet
pm.factorial_design(["A", "B", "C", "D"], generators={"D": "ABC"})  # half fraction, resolution IV
pm.plackett_burman(7)  # screen 7 factors in 8 runs
pm.central_composite({"temperature": (150, 200), "time": (10, 30)})  # response surface, real units
pm.box_behnken(3)

levels = [[a, b, c, d] for d in (-1, 1) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
filtration = pd.DataFrame(levels, columns=list("ABCD"))
filtration["rate"] = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96]
pm.analyze_factorial(filtration, "rate", ["A", "B", "C", "D"])  # Montgomery Example 6.2
```

## In the no-code app

The same tools have forms in the Colab app: `pm.gui(modules=["engineering"])` (quality, experiments,
reliability, sampling), `["chemistry"]` (lab), `["logistics"]` and `["operations"]`. Small tables such as
an AHP matrix, a payoff table, a transportation cost table or a task list are typed in a box, one row per
line: `1 3 5`, or `1/3 1 2`. Use a dot for decimals, or separate the values with `;` to use a decimal
comma (`0,5; 1,5`). Under every result the app shows the one line of code that gives the same result.

