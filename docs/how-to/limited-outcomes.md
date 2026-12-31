# How to fit and check categorical and limited outcome models

Short recipes, one per task. Each fitter takes a formula and a DataFrame and
returns a fitted model; `pm.explain(model)` reads it and runs its checks, and
`pm.advise(model)` says what to do if a check fails. For every argument see the
[reference](../reference/limited-outcomes.md); for which model to choose, the
[explanation](../explanation/limited-outcomes.md).

```python
import plainmetrics as pm
```

## Ordered outcome (1-5 rating, low/medium/high)

```python
m = pm.ordered("rating ~ price + quality", data=df)            # ordered logit
m = pm.ordered("rating ~ price + quality", data=df, link="probit")
print(pm.explain(m))
pm.brant(m)                     # parallel lines check on its own
pm.brant(m).details["variables"]            # which predictors break it
pm.brant(m).details["binary_coefficients"]  # their effect at each cut point
```

Text categories keep their order if you make them an ordered Categorical:

```python
df["level"] = pd.Categorical(df.level, ["low", "mid", "high"], ordered=True)
```

## Choice among unordered options

```python
m = pm.multinomial("mode ~ income + distance", data=df)              # base = first in sorted order
m = pm.multinomial("mode ~ income + distance", data=df, base="car")  # choose the base
pm.iia(m)                  # Hausman-McFadden test, each option dropped in turn
pm.iia(m, drop="train")    # drop one option
```

## Matched groups, choice sets or fixed effects logit

```python
m = pm.conditional_logit("case ~ smoker + age", data=df, group="matched_set")
m = pm.fe_logit("employed ~ training + year", data=panel, group="person")
```

## Outcome piled up at a limit (Tobit)

```python
m = pm.tobit("hours ~ age + kids", data=df)                 # censored at 0 from below
m = pm.tobit("score ~ hours", data=df, left=None, right=100)  # capped at 100
m = pm.tobit("share ~ x", data=df, left=0, right=1)         # both limits
pm.tobit_normality(m); pm.tobit_heteroskedasticity(m); pm.tobit_reset(m)
```

`pm.explain(m)` shows each coefficient's effect on the hidden outcome, on the
observed outcome, and on the chance of being inside the limits.

## Rows beyond a limit were never collected (truncated regression)

```python
m = pm.truncated("income ~ educ + age", data=df, left=20000)
```

## Outcome seen only for a selected group (Heckman)

```python
m = pm.heckman("works ~ age + kids + educ", "wage ~ age + educ", data=df)                 # maximum likelihood
m = pm.heckman("works ~ age + kids + educ", "wage ~ age + educ", data=df, method="two-step")
pm.selection_test(m)          # is rho zero?
pm.heckman_identification(m)  # exclusion restriction and Mills ratio check
```

## Proportions

```python
m = pm.beta_regression("share ~ x1 + x2", data=df)                      # strictly between 0 and 1
m = pm.beta_regression("share ~ x1 + x2", data=df, precision="~ x2")    # spread depends on x2
pm.precision_test(m)                                                     # does the spread vary?
m = pm.fractional("pass_rate ~ x1 + x2", data=df)                       # 0s and 1s allowed
pm.fractional_reset(m)
```

Values of exactly 0 or 1 stop `beta_regression` with a message: use
`fractional`, or squeeze them first with `(y * (n - 1) + 0.5) / n`.

## Counts with many zeros

```python
m = pm.zero_inflated("visits ~ age + income", data=df, inflate="~ age")
m = pm.zero_inflated("visits ~ age + income", data=df, inflate="~ age", dist="negbin")
m = pm.hurdle("visits ~ age + income", data=df, zero="~ age", dist="negbin")
pm.vuong(m, plain_model)        # against a plain Poisson or negative binomial
pm.zero_overdispersion(m)       # Poisson zero model: is negative binomial needed?
```

## Repeated or clustered outcomes

```python
m = pm.gee("smokes ~ age + female", data=panel, group="id")                       # exchangeable
m = pm.gee("smokes ~ age", data=panel, group="id", cov_struct="ar1", time="wave")
m = pm.gee("visits ~ age", data=panel, group="id", family="poisson")
pm.qic(m)                   # QIC, as R's geepack::QIC
pm.working_correlation(m)   # which working correlation fits best
pm.gee_clusters(m)          # enough clusters for robust standard errors?
m = pm.re_logit("smokes ~ age + female", data=panel, group="id")
m = pm.re_probit("smokes ~ age + female", data=panel, group="id", points=60)
pm.random_effect_test(m)
```

## Read the result in Bahasa Indonesia

```python
print(pm.explain(m).summary(language="id"))
pm.set_options(language="id")   # every report from now on
```

## Get the numbers as a table

```python
rep = pm.explain(m)
rep.coefficients_frame()   # one row per coefficient, with the effect and sentence
rep.to_dict()              # everything, ready for JSON
rep.to_markdown()          # for a report or notebook
```
