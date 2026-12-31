# Tutorial: survival, causal designs, spatial and gravity models

This tutorial walks through the estimators added in 0.4.0 with small data
files that ship with the tests. Each step is one call. Every report has the
same parts as `pm.explain()`: what the model is, what each estimate means,
how well it fits, the checks that suit it, and what to do next.

```python
import pandas as pd
import plainmetrics as pm

base = "https://raw.githubusercontent.com/arhammeister/plainmetrics/main/tests/data/"
```

## 1. How long until something happens? (survival)

```python
trial = pd.read_csv(base + "survival_trial.csv")

curves = pm.kaplan_meier(trial, time="time", event="status", group="arm")
print(curves)          # median survival per arm, and the log-rank test
curves.plot()          # survival curves with confidence bands (needs matplotlib)
```

The log-rank test says whether the arms differ. To allow for age and sex,
fit a Cox model. Its checks include the proportional hazards test:

```python
model = pm.cox("age + sex + arm", trial, time="time", event="status")
print(model)           # hazard ratios, concordance, and the checks
model.plot()           # how each effect moves over time
print(pm.advise(model))
```

Here the effect of `sex` drifts over time, so `advise()` suggests
stratifying on it (`strata="sex"`). If you would rather model the time
itself, fit a parametric model; the checks compare four shapes by AIC:

```python
print(pm.survival_regression("age + sex + arm", trial, "time", "status", dist="lognormal"))
```

## 2. Did the policy work? (difference-in-differences)

```python
panel = pd.read_csv(base + "did_panel.csv")
print(pm.did(panel, "y", treated="treated", post="post", unit="unit", time="year"))
```

The report warns that treatment started in two different years. Look at the
effect year by year with an event study; the years before treatment should
show no effect:

```python
es = pm.event_study(panel, "y", unit="unit", time="year", treat_time="start")
es.plot()
print(es.table("event_study"))
```

## 3. Comparing like with like (matching)

```python
lalonde = pd.read_csv(base + "lalonde.csv")
covs = ["age", "educ", "race", "married", "nodegree", "re74", "re75"]
m = pm.match(lalonde, "treat", covs, outcome="re78", caliper=0.2)
print(m)
m.plot()                  # love plot of balance before and after
print(m.table("balance"))
```

## 4. Neighbours that are alike (spatial)

```python
import numpy as np
import statsmodels.formula.api as smf

crime = pd.read_csv(base + "columbus.csv")
w = np.loadtxt(base + "columbus_neighbours.csv", delimiter=",")

print(pm.morans_i(crime["CRIME"], w))
ols = smf.ols("CRIME ~ INC + HOVAL", crime).fit()
print(pm.spatial_diagnostics(ols, w))       # which spatial model to use
print(pm.spatial_regression("CRIME ~ INC + HOVAL", crime, w, model="lag"))
```

## 5. Trade between countries (PPML gravity)

```python
trade = pd.read_csv(base + "gravity.csv")
print(pm.ppml("trade ~ np.log(distance) + rta + contig", trade,
              fixed_effects=["exp_year", "imp_year"], cluster="pair"))
```

## What next

- Recipes for each method: [How-to](../how-to/survival-designs.md)
- Every argument and output: [Reference](../reference/survival-designs.md)
- Why the checks are there and how to read them: [Explanation](../explanation/survival-designs.md)
- Dalam Bahasa Indonesia: [Survival, desain kausal, spasial dan gravitasi](../id/survival-desain-spasial.md)
