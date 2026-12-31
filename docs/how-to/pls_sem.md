# How to run PLS-SEM (partial least squares structural equation modelling)

Recipes for `pm.pls_sem()`. Each one is a few lines you can copy. For every
argument and table, see the [reference](../reference/pls_sem.md); for what the
numbers mean and where the thresholds come from, see the
[explanation](../explanation/pls_sem.md). Bahasa Indonesia:
[tutorial PLS-SEM](../id/pls_sem.md).

## Fit a model and read it

Write the model like lavaan: `=~` for reflective constructs, `<~` for
formative constructs and `~` for the paths between constructs. One construct
or one outcome per line (or separate them with `;`); `#` starts a comment.

```python
import plainmetrics as pm

df = pm.datasets.load("corp_rep")  # the running example of the PLS-SEM primer

fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3     # competence (reflective)
    LIKE =~ like_1 + like_2 + like_3     # likeability (reflective)
    CUSA =~ cusa                         # satisfaction (single item)
    CUSL =~ cusl_1 + cusl_2 + cusl_3     # loyalty (reflective)

    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA
    """,
    seed=1,  # the bootstrap (5,000 resamples by default) gives the same numbers every time
)
print(fit)  # the plain reading, section by section, then every check in full
print(fit.summary())  # the reading with one line per check
```

`print(fit)` walks through the steps of Hair et al. (2022): the data and the
model, the measurement model (loadings, reliability, AVE, HTMT,
Fornell-Larcker, formative weights and VIF), the structural model (paths with
t, p and intervals, R-squared, f-squared, inner VIF), indirect effects, and
the checks with what each one means and what to do next.

You can also give the structural model separately, as text, a dict or a list
of pairs:

```python
measurement = "COMP =~ comp_1 + comp_2 + comp_3; LIKE =~ like_1 + like_2 + like_3; CUSA =~ cusa"
fit = pm.pls_sem(df, measurement, "CUSA ~ COMP + LIKE", seed=1)
fit = pm.pls_sem(df, measurement, {"CUSA": ["COMP", "LIKE"]}, seed=1)
fit = pm.pls_sem(df, measurement, [("COMP", "CUSA"), ("LIKE", "CUSA")], seed=1)
```

## Write the measurement model as a dict

```python
measurement = {
    "COMP": ["comp_1", "comp_2", "comp_3"],  # reflective
    "QUAL": {"items": [f"qual_{i}" for i in range(1, 9)], "mode": "B"},  # formative
    "CUSA": "cusa",  # single item
}
fit = pm.pls_sem(df, measurement, {"COMP": ["QUAL"], "CUSA": ["COMP"]}, seed=1)
```

`"mode"` accepts `"A"`/`"reflective"` or `"B"`/`"formative"`.

## Formative constructs (the extended model of the primer)

```python
model = """
QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8
PERF <~ perf_1 + perf_2 + perf_3 + perf_4 + perf_5
CSOR <~ csor_1 + csor_2 + csor_3 + csor_4 + csor_5
ATTR <~ attr_1 + attr_2 + attr_3
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3
COMP ~ QUAL + PERF + CSOR + ATTR
LIKE ~ QUAL + PERF + CSOR + ATTR
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"""
fit = pm.pls_sem(df, model, seed=1)
form = fit.outer[fit.outer["mode"] == "B"]
print(
    form[
        [
            "construct",
            "item",
            "weight",
            "weight_t",
            "weight_p",
            "weight_ci_low",
            "weight_ci_high",
            "loading",
            "vif",
        ]
    ]
)
```

For formative items the check uses the rule of Hair et al. (2022, ch. 5):
keep an item with a non-significant weight when its loading is 0.50 or more.

## Get every table

Every number is a pandas DataFrame on the result:

```python
fit.outer  # one row per item: loading, weight, indicator reliability, VIF (+ bootstrap columns)
fit.reliability  # Cronbach's alpha, rho_A, rho_C, AVE per construct
fit.htmt  # HTMT matrix (lower triangle)
fit.htmt_ci  # HTMT with bootstrap intervals and the one-sided 95% upper bound
fit.fornell_larcker  # square root of AVE on the diagonal, correlations below
fit.cross_loadings  # every item against every construct
fit.paths  # estimate, se, t, p, p_boot, ci_low, ci_high, significant, f2
fit.r2  # R-squared, adjusted R-squared, AIC, BIC
fit.inner_vif  # collinearity of predictors
fit.total_effects  # total effects (with bootstrap columns)
fit.indirect_effects  # every specific indirect effect, with its interval and type of mediation
fit.scores  # construct scores
fit.table("reliability")  # the same tables by name; fit.tables lists them all
```

Save them for your thesis:

```python
import pandas as pd

with pd.ExcelWriter("pls_results.xlsx") as xl:  # needs openpyxl
    for name, table in fit.tables.items():
        table.to_excel(xl, sheet_name=name[:31])
```

## Choose the bootstrap

```python
fit = pm.pls_sem(df, model, bootstrap=5000, seed=2027)  # thesis setting (the default number)
fit = pm.pls_sem(df, model, bootstrap=1000, seed=1)  # quicker while you try models
fit = pm.pls_sem(df, model, bootstrap=0)  # no significance, instant
fit = pm.pls_sem(df, model, ci=0.90, seed=1)  # 90% intervals
```

Significance is read from the percentile interval (it must leave out 0). The
table also holds `t` (estimate divided by the bootstrap standard deviation),
`p` (two-sided, from `t` with the normal curve, the basis of the 1.96 rule)
and `p_boot` (the share of resamples on the other side of zero, as seminr
reports it).

## Mediation (indirect effects)

```python
ie = fit.indirect_effects
print(ie[["effect", "estimate", "se", "ci_low", "ci_high", "mediation"]])
```

Each chain of two or more paths is listed, such as `COMP -> CUSA -> CUSL`,
with its bootstrap interval and the type of mediation of Zhao, Lynch and Chen
(2010): complementary or competitive (partial) mediation, indirect-only (full)
mediation, direct-only or no effect. `fit.total_indirect` holds the sum of
all indirect effects between two constructs.

## Discriminant validity with HTMT intervals

```python
print(fit.htmt_ci[["construct_1", "construct_2", "htmt", "ci_low", "ci_high", "upper_95"]])
```

The check compares `upper_95` (the one-sided 95% upper bound) with 0.85 and
0.90, as Franke and Sarstedt (2019) and Hair et al. (2022) recommend.

## Predictive power (PLSpredict)

```python
pred = fit.plspredict(folds=10, repeats=10, seed=1)  # Hair et al. (2022) setting
print(pred.metrics)  # Q2_predict, RMSE and MAE of PLS and of the LM benchmark per item
print(pred.power)  # verdict per endogenous construct: high, medium, low, none
print(fit)  # the reading now has a PLSpredict section and check
```

`folds=None` runs leave-one-out (no randomness). `technique="EA"` predicts
from the exogenous constructs only instead of the direct antecedents.

## Moderation (interaction terms)

Write the interaction of two constructs as `A:B` (or `A*B`) among the
predictors. Both constructs must also be in the model on their own, usually as
predictors of the same outcome:

```python
fit = pm.pls_sem(
    df,
    """
    COMP =~ comp_1 + comp_2 + comp_3
    LIKE =~ like_1 + like_2 + like_3
    CUSA =~ cusa
    SC =~ switch_1 + switch_2 + switch_3 + switch_4   # switching costs, the moderator
    CUSL =~ cusl_1 + cusl_2 + cusl_3
    CUSA ~ COMP + LIKE
    CUSL ~ COMP + LIKE + CUSA + SC + CUSA:SC
    """,
    seed=1,
)
print(fit.paths[fit.paths["from"] == "CUSA*SC"])  # the interaction path, its interval and f-squared
print(fit.simple_slopes)  # effect of CUSA at SC = -1, 0, +1 SD
fit.plot("slopes")
```

This is the two-stage approach (Hair et al., 2022, ch. 7), as seminr's
`interaction_term(..., method = two_stage)`: the scores of `CUSA` and `SC` from
a first model without the interaction are multiplied, and the product is the
single item of `CUSA*SC`. The bootstrap repeats both stages.

## Higher-order constructs

Build a higher-order construct from lower-order constructs by listing them on
the right-hand side:

```python
mobi = pm.datasets.load("mobi")
fit = pm.pls_sem(
    mobi,
    """
    Image =~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
    Expectation =~ CUEX1 + CUEX2 + CUEX3
    Quality =~ PERQ1 + PERQ2 + PERQ3 + PERQ4 + PERQ5 + PERQ6 + PERQ7
    Value =~ PERV1 + PERV2
    Perception =~ Quality + Value          # higher-order (use <~ for a formative one)
    Satisfaction =~ CUSA1 + CUSA2 + CUSA3
    Loyalty =~ CUSL1 + CUSL2 + CUSL3
    Perception ~ Image + Expectation
    Satisfaction ~ Perception
    Loyalty ~ Satisfaction
    """,
    seed=1,
)
print(fit.first_stage)  # the lower-order constructs, judged in the first stage
```

This is the disjoint two-stage approach (Sarstedt et al., 2019), as seminr's
`higher_composite(..., method = two_stage)`; the bootstrap repeats both stages.

## Redundancy analysis for a formative construct

Hair et al. (2022, ch. 5) check a formative construct against a single global
item that measures the same concept. That is a two-construct PLS-SEM model:

```python
red = pm.pls_sem(
    df,
    "QUAL <~ qual_1 + qual_2 + qual_3 + qual_4 + qual_5 + qual_6 + qual_7 + qual_8; "
    "QUAL_G =~ qual_global; QUAL_G ~ QUAL",
    bootstrap=0,
)
print(red.paths["estimate"])  # 0.708 or more supports convergent validity
```

## Weighting scheme, iterations and missing answers

```python
fit = pm.pls_sem(df, model, weighting="factor", seed=1)  # "path" (default), "centroid" or "factor"
fit = pm.pls_sem(df, model, max_iter=1000, tol=1e-7)  # if the algorithm does not converge
fit = pm.pls_sem(df, model, missing="drop")  # drop rows with missing answers
fit = pm.pls_sem(df, model, missing="raise")  # stop if anything is missing (corp_rep has 11
# missing answers, so this raises an error listing them)
```

The default, `missing="mean"`, replaces a missing answer by the item mean, as
seminr and SmartPLS do.

## Plots

```python
fit.plot("paths")  # path coefficients with their intervals
fit.plot("loadings")  # outer loadings with the 0.708 and 0.40 lines
fit.plot("weights")  # outer weights of formative items
fit.plot("htmt")  # HTMT heatmap
```

Each returns a matplotlib Figure (install matplotlib first).

## Draw the path diagram

```python
fig = pm.path_diagram(fit)  # or fit.plot("diagram")
fig.savefig("model.png", dpi=300)  # for Word or a poster
fig.savefig("model.svg")  # sharp at any size, for a journal or LaTeX
pm.path_diagram(fit, language="id")  # title and note in Bahasa Indonesia
```

Constructs are ovals and indicators are boxes. Reflective arrows point from the construct to its items;
formative arrows point from the items to the construct. Arrows carry the loadings (or formative weights) and
path coefficients with significance stars from the bootstrap (`*` p < .05, `**` p < .01, `***` p < .001),
and each endogenous construct shows its R². Interaction terms are dashed ovals. The layout puts causes on
the left and outcomes on the right, and lifts mediators above the direct path. Only matplotlib is needed.

## Decide what to do about a weak item or an HTMT problem

```python
advice = pm.advise(fit)
print(advice)
```

The PLS-SEM advice weighs the checks together and explains the options, for
example keeping a weak item for content validity or dropping it to lift the
AVE, or how to handle two constructs that are not distinct.

## Write it up, in English or Bahasa Indonesia

```python
print(fit.write_up())  # methods-and-results paragraph
print(fit.write_up(language="id"))  # the same in Bahasa Indonesia
pm.set_options(language="id")
print(fit)  # the whole reading in Bahasa Indonesia
```

## Model fit, Q-squared by blindfolding and BCa intervals (added in 0.5.0)

```python
print(fit.fit_indices())     # SRMR and d_ULS of the saturated and estimated model (below 0.08 is good)
print(fit.blindfolding())    # Stone-Geisser Q-squared, omission distance 7
print(fit.bca())             # BCa intervals for paths, total and indirect effects
fit.q2, fit.bca_paths, fit.bca_indirect   # the tables
```

SRMR matches R cSEM, Q-squared matches R semPLS `qSquared`, and the BCa limits follow R `boot::boot.ci`.
PLSpredict (`fit.plspredict()`, Q2_predict) remains the newer out-of-sample check that Hair et al. (2022)
recommend; report Q-squared next to it if your supervisor asks for it.
