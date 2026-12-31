# How to: survival, causal designs, spatial and gravity models

Short recipes. For every argument see the
[reference](../reference/survival-designs.md); for why each check is there
see the [explanation](../explanation/survival-designs.md).

## Survival (time to an event)

Compare groups with Kaplan-Meier curves and the log-rank test:

```python
r = pm.kaplan_meier(df, time="months", event="died", group="treatment", at=[12, 24])
print(r)                         # medians with CIs, survival at 12 and 24 months
r.table("survival")              # the full life table
r.plot()
```

Weigh early differences more (Peto-Peto), or use a different confidence interval:

```python
pm.logrank(df, "months", "died", "treatment", rho=1)
pm.kaplan_meier(df, "months", "died", conf_type="log-log")
```

Fit a Cox model and check proportional hazards:

```python
cox = pm.cox("age + C(stage) + treatment", df, time="months", event="died")
print(cox)                       # hazard ratios, likelihood ratio test, concordance, checks
cox.table("hazard_ratios")
pm.proportional_hazards(cox, transform="rank")   # other time scales: "km", "identity", "log"
```

A variable breaks proportional hazards? Stratify on it, or use Breslow ties to
match older software:

```python
pm.cox("age + treatment", df, "months", "died", strata="stage", ties="breslow")
```

A Cox model fit with statsmodels works too:

```python
m = smf.phreg("months ~ age + treatment", df, status=df["died"]).fit()
print(pm.explain(m))
```

Parametric models, read as time ratios:

```python
for dist in ["weibull", "exponential", "lognormal", "loglogistic"]:
    print(pm.survival_regression("age + treatment", df, "months", "died", dist=dist).fit[0])
```

## Difference-in-differences

Two groups and two periods:

```python
pm.did(df, "sales", treated="treated", post="after", cluster="store")
```

Panel data with unit and period fixed effects (adds the pre-trend and timing checks):

```python
r = pm.did(df, "sales", "treated", "after", unit="store", time="month", covariates=["price"])
r.table("means")                 # the 2x2 table of average outcomes
r.estimates["att"], r.estimates["low"], r.estimates["high"]
```

Event study around the start of treatment (never-treated units have an empty start):

```python
es = pm.event_study(df, "sales", unit="store", time="month", treat_time="start_month",
                    window=(-6, 6), reference=-1)
es.plot()
```

## Matching and weighting

```python
covs = ["age", "income", "region"]
pm.match(df, "program", covs, outcome="earnings")                      # 1:1 nearest neighbour (ATT)
pm.match(df, "program", covs, outcome="earnings", ratio=2, caliper=0.2)
pm.match(df, "program", covs, outcome="earnings", replace=True)
pm.match(df, "program", covs, outcome="earnings", method="weighting", estimand="ATE")
```

Read the balance table and the matched data:

```python
r = pm.match(df, "program", covs, outcome="earnings")
r.table("balance")               # SMD and variance ratio, before and after
r.table("matched")               # your data with propensity, weights and pair id
r.plot()                         # love plot
```

## Spatial dependence

Weights can be a numpy array, a DataFrame or a libpysal `W`; they are
row-standardised unless you pass `style="B"`.

```python
pm.morans_i(df["unemployment"], w)
pm.morans_i(df["unemployment"], w, randomisation=False, alternative="two-sided")
ols = smf.ols("unemployment ~ income", df).fit()
pm.spatial_diagnostics(ols, w)   # Moran's I on residuals + five LM tests
lag = pm.spatial_regression("unemployment ~ income", df, w, model="lag")
lag.table("impacts")             # direct, indirect (spillover) and total effects
pm.spatial_regression("unemployment ~ income", df, w, model="error")
```

## PPML and gravity models

```python
pm.ppml("trade ~ np.log(dist) + contig + rta", df,
        fixed_effects=["exporter_year", "importer_year"], cluster="pair")
```

Zeros stay in. Fixed-effect groups with only zeros are dropped and reported.

## Let the advisor weigh the checks

Every report here works with `pm.advise()`:

```python
print(pm.advise(pm.cox("age + sex", df, "months", "died")))
print(pm.advise(pm.did(df, "y", "treated", "post", unit="id", time="year")))
```

## In Bahasa Indonesia

```python
pm.set_options(language="id")
print(r)                       # or r.summary(language="id")
```
