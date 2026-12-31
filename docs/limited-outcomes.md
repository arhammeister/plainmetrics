# Getting started with categories, limits, proportions and repeated outcomes

Ordinary regression assumes the outcome is a number that can take any value.
Many real outcomes are not like that:

- **categories**: a 1-5 rating, the party someone supports, how they travel;
- **numbers with a limit**: hours worked (many zeros), a score capped at 100;
- **a sample that picks itself**: wages, seen only for people who work;
- **proportions**: the share of a budget, a pass rate;
- **counts with many zeros**: doctor visits, cigarettes smoked;
- **repeated outcomes**: the same people asked every year.

plainmetrics 0.4.0 fits each of these in one call, explains the result in plain
language and runs the checks that suit it. This page walks through one example
of each, with data that ship with statsmodels, so you can run every line.

```python
import statsmodels.api as sm
import plainmetrics as pm
```

## 1. An ordered outcome: party identification

The ANES 1996 survey asks people to place themselves from 0 (strong Democrat)
to 6 (strong Republican). The answers are ordered, but the distance between 2
and 3 need not be the same as between 5 and 6, so an **ordered logit** fits
better than ordinary regression.

```python
anes = sm.datasets.anes96.load_pandas().data
model = pm.ordered("PID ~ logpopul + selfLR + age + educ + income", data=anes)
print(pm.explain(model))
```

You get, for each predictor, an odds ratio ("each step to the right on the
left-right scale multiplies the odds of a more Republican answer by ...") and
the change in the chance of the top and bottom answers, in percentage points.
The **Brant test** checks the model's main assumption, that each predictor
pushes every answer up or down by the same amount. Here it flags `selfLR`, and
`pm.advise(model)` explains your options.

## 2. A choice among options: how people travel

When the options have no order (bus, car, train), use a **multinomial logit**:

```python
model = pm.multinomial("mode ~ income + distance", data=df)   # your own data
print(pm.explain(model))
```

Each predictor gets a relative risk ratio for every option against the base
option, plus one line that shows how the chance of *every* option moves. The
**Hausman-McFadden test** checks whether the options are independent of each
other (the "red bus, blue bus" problem).

For data where each person sees several options with their own attributes
(price, travel time), or matched case-control sets, use
`pm.conditional_logit(formula, data, group="person")`.

## 3. A number with a limit: time spent on affairs

In the Fair (1978) survey, two thirds of people report no time at all on
extramarital affairs. The zeros are not missing values; they pile up at a
limit. A **Tobit** model handles that:

```python
fair = sm.datasets.fair.load_pandas().data
model = pm.tobit("affairs ~ rate_marriage + age + yrs_married + religious", data=fair)
print(pm.explain(model))
```

Each coefficient is shown twice: the effect on the hidden (uncensored) outcome,
and the smaller effect on what you actually observe. Three checks test the
Tobit model's assumptions (bell shape, equal spread, model form), because in a
Tobit model, unlike ordinary regression, those assumptions affect the
coefficients themselves.

If rows beyond a limit were never collected at all, use
`pm.truncated(formula, data, left=0)` instead.

## 4. A sample that picks itself: wages of people who work

Wages are only seen for people who work, and people who expect a good wage
are more likely to work. A **Heckman** model fits who works and what they earn
together:

```python
model = pm.heckman(
    "works ~ age + kids + educ",   # who is seen
    "wage ~ age + educ",           # the outcome, for those seen
    data=df,
)
print(pm.explain(model))
```

Notice that `kids` appears only in the first equation. That **exclusion
restriction** is what lets the model separate selection from the wage; the
identification check warns you if it is missing.

## 5. A proportion: school pass rates

For a proportion strictly between 0 and 1, use **beta regression**; when exact
0s and 1s occur, use the **fractional logit**:

```python
star = sm.datasets.star98.load_pandas().data
star["pass_rate"] = star.NABOVE / (star.NABOVE + star.NBELOW)
model = pm.fractional("pass_rate ~ LOWINC + PERMINTE + AVYRSEXP", data=star)
print(pm.explain(model))
```

Effects are reported in percentage points of the average proportion.

## 6. Counts with many zeros: doctor visits

In the RAND health insurance data, about a third of people never saw a doctor
in the year. A **zero-inflated** model treats some of them as people who never
go; a **hurdle** model treats "any visit at all" and "how many" as two
decisions:

```python
rand = sm.datasets.randhie.load_pandas().data
model = pm.zero_inflated("mdvis ~ lncoins + idp + physlm + disea", data=rand,
                         inflate="~ lncoins + idp", dist="negbin")
print(pm.explain(model))
```

The **Vuong test** compares the model with a plain count model, and the
**overdispersion test** says whether a Poisson count part is enough.

## 7. Repeated outcomes: the same people, several times

When each person appears several times, their rows are related. **GEE** gives
population-average effects with standard errors that allow for that; a
**random effects logit** gives effects for a typical person:

```python
model = pm.gee("smokes ~ age + female", data=panel, group="id")
model = pm.re_logit("smokes ~ age + female", data=panel, group="id")
model = pm.fe_logit("smokes ~ age", data=panel, group="id")   # fixed effects
```

## Next steps

- Copy-ready recipes for every model: [How-to: categorical and limited outcomes](how-to/limited-outcomes.md)
- Every function and argument: [Reference](reference/limited-outcomes.md)
- Which model to choose and why the checks matter: [Explanation](explanation/limited-outcomes.md)
- Dalam Bahasa Indonesia: [Hasil kategori dan terbatas](id/hasil-terbatas.md)
