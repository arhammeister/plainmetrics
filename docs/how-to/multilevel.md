# How to fit and explain a multilevel (mixed) model

Recipes for `pm.multilevel()`, `pm.compare_multilevel()`, `pm.icc()` and
`pm.group_center()`. Each one is a few lines you can copy. For every argument
and attribute, see the [reference](../reference/multilevel.md); for what the
numbers mean and where the thresholds come from, see the
[explanation](../explanation/multilevel.md). Panduan berbahasa Indonesia ada
di [Model multilevel](../id/multilevel.md).

All examples use datasets that ship with plainmetrics, so they run as they are.

## Start with the ICC: do the groups matter?

```python
import plainmetrics as pm

hsb = pm.datasets.load("hsb")  # 7,185 students in 160 schools
ic = pm.icc(hsb, outcome="mathach", groups="school")
print(ic)
ic.icc            # 0.180: 18% of the variation in maths lies between schools
ic.design_effect  # 8.92: well above 2, so a multilevel model is needed
```

The ICC (intraclass correlation) comes from an empty model with only a random
intercept. These are the textbook values for this dataset (Raudenbush & Bryk,
2002: between-school variance 8.61, within-school variance 39.15).

## Fit a random-intercept model

```python
fit = pm.multilevel("mathach ~ ses + catholic", hsb, groups="school")
print(fit)               # the plain-language reading, then every check
fit.fixed                # fixed effects with Satterthwaite df, p-values and CIs
fit.random               # variances and SDs of the random part, with CIs
fit.r2_marginal, fit.r2_conditional
```

`groups` is the column that says which group each row belongs to. Rows with a
missing value in any column the model uses are left out, and the reading says
how many.

## Add a random slope

A random slope lets the effect of a predictor differ from group to group. It
is written with `re_formula`, like `(Days | Subject)` in R's lme4:

```python
sleep = pm.datasets.load("sleepstudy")
fit = pm.multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")
print(fit.summary())     # reading plus one line per check
fit.correlations         # correlation of intercepts and slopes, with its CI
```

This is the lme4 sleepstudy example: fixed effects 251.405 and 10.467, with
Satterthwaite degrees of freedom of 17.0 as in lmerTest.

An uncorrelated random slope (lme4's `(Days || Subject)`) is a variance
component:

```python
fit = pm.multilevel("Reaction ~ Days", sleep, groups="Subject",
                    re_formula="1", vc_formula={"Days": "0 + Days"})
```

## Nested groups (classes within schools, casks within batches)

Give the top-level groups in `groups` and each lower level as a variance
component:

```python
pastes = pm.datasets.load("pastes")
fit = pm.multilevel("strength ~ 1", pastes, groups="batch",
                    vc_formula={"cask": "0 + C(cask)"})
print(fit.formula)  # strength ~ 1 + (1 | batch) + (1 | batch:cask)
```

A random intercept for the top level is kept automatically when
`vc_formula` is given. Use `re_formula="0"` to leave it out.

## Separate the within-group and between-group effects (centring)

When a row-level predictor (a student's SES) also differs between groups
(schools differ in average SES), its slope mixes two effects. Centre it within
groups and add the group mean:

```python
hsb2 = pm.group_center(hsb, "ses", groups="school")  # adds ses_mean and ses_within
fit = pm.multilevel("mathach ~ ses_within + ses_mean + catholic", hsb2,
                    groups="school", re_formula="~ ses_within")
```

`ses_within` is now the effect of a student's SES compared with schoolmates;
`ses_mean` is the effect of the school's average SES. The centring check in
`print(fit)` tells you when this is worth doing.

## Is the random slope worth it? Compare models

```python
small = pm.multilevel("Reaction ~ Days", sleep, groups="Subject")
big = pm.multilevel("Reaction ~ Days", sleep, groups="Subject", re_formula="~ Days")
cmp = pm.compare_multilevel(small, big)
print(cmp)
cmp.table  # AIC, BIC, log-likelihood, chi-squared, df, p_value and p_boundary
```

Models that differ only in their random part are compared on their REML
likelihoods (as lme4's `anova(m0, m1, refit = FALSE)`); models whose fixed
effects differ are refitted by ML first. `p_boundary` corrects the p-value for
testing a variance, which cannot be below 0. Use `refit=True` to always refit
by ML, as `anova(m0, m1)` does in R.

Each fit also tests a random slope for every predictor that varies within
groups (up to five): see `fit.slope_tests`, or turn it off with
`slope_checks=False` to save time on big data.

## Test a categorical predictor as a whole

```python
import numpy as np
import pandas as pd

hsb["ses_group"] = pd.cut(hsb["ses"], [-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]).astype(str)
fit = pm.multilevel("mathach ~ C(ses_group, Treatment('low')) + catholic", hsb, groups="school")
fit.anova()  # F 193.4 with 2 and 7096.4 df for ses_group, as lmerTest's anova()
```

## Profile-likelihood intervals (as lme4's confint)

```python
fit.profile_ci()        # SDs, correlations, sigma and fixed effects, 95%
fit.profile_ci(0.90)    # another level
```

The intervals printed with the model are Wald intervals on the log scale,
which are quick. Profile intervals follow the likelihood itself and are what
`confint(fit, method = "profile")` gives in R; they take a few seconds, so
they are computed only when you ask.

## Explain a statsmodels fit you already have

```python
import statsmodels.formula.api as smf

res = smf.mixedlm("Reaction ~ Days", sleep, groups=sleep["Subject"], re_formula="~Days").fit()
fit = pm.multilevel(res)  # or: from plainmetrics.multilevel import from_statsmodels
print(pm.explain(fit))
```

## Get advice when checks point different ways

```python
advice = pm.advise(fit)
print(advice)
```

The advice covers the usual dilemmas: whether to add or keep a random slope,
what to do with a singular fit, few groups, a small ICC (multilevel or OLS
with cluster-robust standard errors), residual checks and centring. It names
one option for your data when it can, and says when the choice depends on
your study.

## Plots

```python
fit.plot("caterpillar")       # each group's random effects with intervals
fit.plot("residuals")         # residuals against fitted values
fit.plot("spaghetti", x="Days")  # one fitted line per group, average in black
fit.plot("qq")                # normal Q-Q plot of the residuals
```

Plots need matplotlib (`pip install "plainmetrics[plots]"`). Each call returns
the matplotlib Figure.

## Results in Bahasa Indonesia, Markdown, and a write-up

```python
print(fit.explain(language="id"))
fit.to_markdown()             # for a notebook or report
print(fit.write_up())         # a methods-and-results paragraph to edit
print(fit.write_up(language="id"))
```

## Tables for your thesis

```python
fit.fixed_effects()        # copy of the fixed-effects table
fit.random_effects()       # variances, SDs and their CIs
fit.group_effects()        # BLUPs for every group, with conditional SDs
fit.variance_explained()   # Snijders & Bosker R2 and proportional reduction in variance
fit.fit_table()            # log-likelihood, AIC, BIC, R2 and ICC in one row
```
