# How to run CFA and SEM

Recipes for `pm.cfa()` and `pm.sem()`. Each one is a few lines you can copy. For every
argument and attribute, see the [reference](../reference/sem.md); for what the numbers mean
and where the thresholds come from, see the [explanation](../explanation/sem.md). Panduan
berbahasa Indonesia ada di [sini](../id/sem.md).

The results match R's lavaan 0.6 (`cfa()` and `sem()` with their default settings), so you
can cite lavaan's method in your thesis and check any number in R.

## Check a measurement model (CFA)

Write one line per construct: the construct, `=~` ("is measured by"), and its items.

```python
import plainmetrics as pm

df = pm.datasets.load("holzinger_swineford_1939")
hs_model = """
    visual  =~ x1 + x2 + x3   # visual ability, measured by three tests
    textual =~ x4 + x5 + x6
    speed   =~ x7 + x8 + x9
"""
fit = pm.cfa(hs_model, df)
print(fit)  # the reading: fit, loadings, reliability, validity, then every check
print(fit.summary())  # the reading with one line per check
```

## Read the key tables

```python
fit.fit_measures[["chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr"]]
fit.loadings()  # unstandardised and standardised loadings, SE, z, p, CI
fit.reliability  # omega (composite reliability), AVE, sqrt(AVE), largest correlation
fit.htmt  # heterotrait-monotrait ratio (HTMT); fit.htmt2 uses geometric means
fit.factor_correlations  # correlations between the constructs
fit.r2  # R-squared of every item and every predicted construct
fit.residual_correlations  # observed minus model-implied correlations
fit.residuals("standardized")  # residuals as z-statistics (|z| > 2.58 deserves a look), as lavaan
fit.modification_indices.head(10)
fit.standardized  # standardizedSolution(): std.all with delta-method SEs
fit.standardized_solution("std.lv")  # or "std.nox": keeps observed predictors (e.g. a dummy) in their units
```

## Fit a structural model with an indirect effect

Use `~` for the arrows between constructs, labels such as `a*` to name a path, and `:=`
to define an effect from the labels.

```python
data = pm.datasets.load("political_democracy")
model = """
  ind60 =~ x1 + x2 + x3
  dem60 =~ y1 + y2 + y3 + y4
  dem65 =~ y5 + y6 + y7 + y8
  dem60 ~ a*ind60
  dem65 ~ c*ind60 + b*dem60
  y1 ~~ y5            # residual covariances: the same item measured in 1960 and 1965
  y2 ~~ y4 + y6
  y3 ~~ y7
  y4 ~~ y8
  y6 ~~ y8
  indirect := a*b
  total := c + a*b
"""
fit = pm.sem(model, data)
fit.regressions()
fit.defined  # estimate, delta-method SE, z, p, CI and standardised value of each := effect
```

## Path analysis with observed variables only

No `=~` is needed when every variable is a column (for example scale averages):

```python
path = pm.sem("x4 ~ a*x1 + x2\n x5 ~ b*x4 + x1\n ind := a*b", df)
path.regressions()
path.defined
```

The predictors (`x1`, `x2`) keep their sample variances and covariances, as lavaan.

## Bootstrap the indirect effect

An indirect effect `a*b` is often skewed, so a percentile bootstrap interval is the usual test
(Preacher & Hayes, 2008).

```python
boot = fit.bootstrap(n_boot=2000, seed=1)
boot.loc[["indirect", "total"]]  # est, boot.se, ci.lower, ci.upper, n_ok
print(fit)  # the reading now has a bootstrap section
bc = fit.bootstrap(n_boot=2000, seed=1, ci="bc")  # bias-corrected interval (lavaan "bca.simple")
```

The intervals follow lavaan's rules exactly (`boot.ci.type = "perc"` or `"bca.simple"`); the
draws themselves differ from R's because the random numbers differ, so expect agreement within
Monte Carlo error. Use 2000 or more resamples for a thesis and report the seed.

## Use robust ML for non-normal (Likert) data

```python
fit = pm.cfa(hs_model, df, estimator="MLR")
fit.fit_measures[
    [
        "chisq.scaled",
        "chisq.scaling.factor",
        "cfi.robust",
        "tli.robust",
        "rmsea.robust",
        "rmsea.ci.lower.robust",
        "rmsea.ci.upper.robust",
        "srmr",
    ]
]
```

The estimates are the same as with ML; the standard errors are Huber-White (sandwich) ones and
the chi-square is the Yuan-Bentler scaled one (lavaan `estimator = "MLR"`). The checks then read
the scaled chi-square and the robust CFI, TLI and RMSEA.

If your supervisor or journal asks for the **Satorra-Bentler** scaled chi-square, use
`estimator="MLM"` (lavaan `estimator = "MLM"`, complete data only):

```python
fit = pm.cfa(hs_model, df, estimator="MLM")
fit.fit_measures[["chisq.scaled", "chisq.scaling.factor", "cfi.robust", "rmsea.robust"]]
```

AMOS users often report the **Bollen-Stine bootstrap** p-value of the chi-square instead
(lavaan `test = "bollen.stine"`); the chi-square check then mentions it:

```python
fit.bollen_stine(n_boot=2000, seed=1)  # chisq, df, pvalue, boot.larger, n_ok, n_boot
```

## Get advice when a check flags a problem

```python
advice = pm.advise(fit)
print(advice)  # options A/B/C with when, gains, costs, code and a write-up line
d = advice.decision("sem")
d.recommended  # "A", "B", "C", or None when the choice depends on what you know about your study
d.option("B").code  # code to try option B
```

The advice covers the real choices: what to do about poor fit (keep the model, add a parameter
you can justify, or rethink it), weak items (keep for content or drop), an impossible estimate
(Heywood case), non-normal data (ML, MLR or bootstrap), constructs that are too alike, and
models that cannot be estimated.

## Common variants

```python
pm.cfa(hs_model, df, std_lv=True)  # factor variances fixed to 1 instead of the first loading
pm.cfa(hs_model, df, orthogonal=True)  # uncorrelated factors
pm.cfa(hs_model, df, level=0.90)  # 90% confidence intervals
pm.cfa("visual =~ NA*x1 + x2 + x3\n visual ~~ 1*visual", df)  # free the first loading yourself
pm.cfa("visual =~ x1 + a*x2 + a*x3", df)  # equal loadings (same label)
pm.cfa(hs_model + "\n g =~ visual + textual + speed", df)  # a second-order factor
pm.sem("visual =~ x1 + x2 + x3\n visual ~ ageyr + grade", df)  # observed predictors (fixed.x)
```

## Compare two nested models

When one model is a restricted version of the other (a parameter fixed to 0, loadings set equal,
two factors merged), test whether the restriction makes the fit worse, as lavaan's
`anova(fit1, fit2)`:

```python
oblique = pm.cfa(hs_model, df)
orthogonal = pm.cfa(hs_model, df, orthogonal=True)
res = oblique.compare(orthogonal)
print(res)  # verdict, meaning and next step, in English or Indonesian
res.details["table"]  # Df, AIC, BIC, Chisq, Chisq diff, RMSEA, Df diff, Pr(>Chisq)
```

With `estimator="MLR"` the test is the Satorra-Bentler (2001) scaled difference, lavaan's
default for MLR. For models that are not nested, compare AIC and BIC (lower is better).

## Second-order factors

```python
second = pm.cfa(hs_model + "\n g =~ visual + textual + speed", df)
second.reliability  # omega and AVE of each first-order factor
second.reliability_higher  # omega_L1 of g, as semTools compRelSEM(fit, higher = "g")
```

The correlation of a first-order factor with `g` is its second-order loading, so those pairs are
left out of the discriminant-validity checks.

## Plots, factor scores and write-up

```python
fit.plot("loadings")  # standardised loadings with lines at 0.50 and 0.70
fit.plot("residuals")  # heatmap of residual correlations
scores = fit.factor_scores()  # regression method, as lavaan lavPredict()
bart = fit.factor_scores(method="bartlett")  # Bartlett scores, lavPredict(method = "Bartlett")
print(fit.write_up())  # methods-and-results paragraph
print(fit.write_up(language="id"))  # in Bahasa Indonesia
print(fit.explain(language="id"))
print(fit.to_markdown())  # for a report or notebook
```

## Draw the path diagram

```python
fig = pm.path_diagram(fit)  # or fit.plot("diagram")
fig.savefig("model.png", dpi=300)  # for Word or a poster
fig.savefig("model.svg")  # sharp at any size, for a journal or LaTeX
pm.path_diagram(fit, language="id")  # title and note in Bahasa Indonesia
```

Constructs are ovals and indicators are boxes. Reflective arrows point from the construct to its items;
formative arrows point from the items to the construct. Arrows carry the standardized loadings (std.all) and
path coefficients with significance stars (`*` p < .05, `**` p < .01, `***` p < .001),
and each endogenous construct shows its R². Covariances are curved two-headed arrows; observed variables in a path model are boxes; a
second-order factor points to its first-order factors. `standardized=False` shows the raw estimates. The layout puts causes on
the left and outcomes on the right, and lifts mediators above the direct path. Only matplotlib is needed.

## Missing values

By default rows with a missing value on any model variable are dropped (listwise deletion,
lavaan's default); `fit.n_dropped` says how many. To use every available answer instead, use
full-information maximum likelihood (FIML), as lavaan's `missing = "ml"`:

```python
fit = pm.cfa(hs_model, df, missing="ml")  # "fiml" also works
fit.means  # model-implied item means (the intercepts are estimated)
fit.estimates[fit.estimates["op"] == "~1"]  # intercepts with SEs
print(fit)  # says how many answers were missing
```

FIML is the recommended way when answers are missing at random; listwise deletion wastes data
and can bias results. FIML is not combined with `estimator="MLR"` or with observed predictors
that appear only on the right of `~` here.

## Test measurement invariance across groups

Before you compare groups (for example, men and women, or two schools) on a construct, check
that the questionnaire measures it the same way in each group. `pm.measurement_invariance()`
fits the same CFA in every group with more and more equality constraints, as lavaan's
`cfa(..., group = , group.equal = )`:

```python
inv = pm.measurement_invariance(hs_model, df, group="school")
print(inv)  # fit of each level, the comparisons, latent means, then every check
inv.fits  # configural, metric, scalar, strict: chisq, df, CFI, TLI, RMSEA, SRMR, AIC, BIC
inv.comparisons  # each level against the one before: chi-square difference, ΔCFI, ΔRMSEA, holds
inv.latent_means  # group differences on each factor (use them only if scalar invariance holds)
print(inv.write_up(language="id"))
```

The levels are configural (same model), metric (equal loadings), scalar (equal loadings and
intercepts) and strict (also equal residual variances). Test only some with
`levels=["configural", "metric"]`. When one level fails, free the item that differs (partial
invariance), written as lavaan's `group.partial`:

```python
inv = pm.measurement_invariance(hs_model, df, group="school", partial=["x3 ~ 1", "x7 ~ 1"])
pm.advise(inv).decision("sem")  # what to do when a level fails, with code
```

`inv.partial_suggestions` names, for each level that fails, the parameter whose release lowers
the chi-square most (for these data `x3 ~ 1` at the scalar level, as a search in lavaan finds).
Free it only if you can explain why that item differs between the groups.

Rows with a missing value are dropped (listwise). Observed predictors on the right of `~` and
defined parameters (`:=`) are not used here; test the measurement model (the `=~` lines).
