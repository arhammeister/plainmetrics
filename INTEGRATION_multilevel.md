# Integration notes: multilevel (mixed) models

Branch `wt/multilevel`. Module `src/plainmetrics/multilevel.py` (public) and
`src/plainmetrics/_multilevel_stats.py` (private numerics). Advice family
`"multilevel"` is registered at import time of `plainmetrics.multilevel`.

Important: the advice handler, the extra `SOURCES`/`CITE` entries and the
`ISSUES["multilevel"]` title are registered when `plainmetrics.multilevel` is
imported, so `__init__.py` must import it (step 1 does).

## 1. Exports for `plainmetrics/__init__.py`

```python
from .multilevel import (
    ICCResult,
    MultilevelComparison,
    MultilevelResult,
    compare_multilevel,
    group_center,
    icc,
    multilevel,
)
```

Add to `__all__`:

```python
    "multilevel",
    "compare_multilevel",
    "icc",
    "group_center",
    "MultilevelResult",
    "MultilevelComparison",
    "ICCResult",
```

Note: after `from .multilevel import multilevel`, `pm.multilevel` is the
function (it shadows the submodule attribute). `from_statsmodels` therefore is
not reachable as `pm.multilevel.from_statsmodels`; the docs use
`pm.multilevel(fitted_result)` or `from plainmetrics.multilevel import
from_statsmodels`. If you want a top-level name, also export it as
`from .multilevel import from_statsmodels as multilevel_from_statsmodels` (not
used in the docs). Check that no other agent exports a different `icc`
(for example a reliability ICC); if one does, keep this one as
`pm.multilevel_icc` and update the docs (`docs/how-to/multilevel.md`,
`docs/reference/multilevel.md`, `docs/id/multilevel.md` use `pm.icc`).

## 2. CHANGELOG lines ("Unreleased", Added)

**Multilevel (mixed) models**

- `multilevel(formula, data, groups)`: fits and explains a multilevel (linear
  mixed) model in plain English and Bahasa Indonesia, with a random intercept,
  random slopes (`re_formula="~ x"`), uncorrelated slopes and nested groups
  (`vc_formula`), by REML or ML. Also explains an existing statsmodels MixedLM
  fit.
- Fixed effects with Satterthwaite degrees of freedom and p-values, as R's
  lmerTest, plus confidence intervals and standardised effects.
- Random-effect variances, SDs and correlations with confidence intervals, and
  `fit.profile_ci()` for profile-likelihood intervals as lme4's `confint()`.
- ICC (empty model, plus adjusted and unadjusted ICC of the fitted model as
  R's performance), design effect, marginal and conditional R squared
  (Nakagawa & Schielzeth), and variance explained at each level (Snijders &
  Bosker R squared, Raudenbush & Bryk proportional reduction in variance).
- Each group's effects (BLUPs) with their uncertainty.
- `fit.anova()`: F tests for whole predictors (all categories at once) with
  Satterthwaite degrees of freedom, as lmerTest's `anova()`.
- `compare_multilevel(m0, m1, ...)`: likelihood-ratio tests with AIC and BIC,
  refitting by ML when the fixed effects differ and with the boundary
  correction when a variance is added.
- `icc(data, outcome, groups)`: the intraclass correlation and design effect
  of an empty model, with a test of whether the groups differ.
- `group_center(data, columns, groups)`: adds group means and
  group-mean-centred columns, to separate within-group and between-group
  effects.
- Checks with plain verdicts: convergence, singular fit, number of groups,
  small ICC, random slopes worth adding or dropping, normality of residuals and
  of group effects, equal spread across groups, and centring of row-level
  predictors; `advise()` weighs them (random slope or not, singular fit, few
  groups, small ICC, residual checks, centring).
- Plots: caterpillar plot of group effects, residuals against fitted values,
  one line per group (spaghetti) and a Q-Q plot.
- Datasets: `sleepstudy` (lme4), `hsb` (High School and Beyond, from nlme) and
  `pastes` (lme4, nested).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - Multilevel (mixed) models: how-to/multilevel.md
  - Reference:
      - Multilevel models: reference/multilevel.md
  - Explanation:
      - Multilevel models: explanation/multilevel.md
  - Bahasa Indonesia:
      - Model multilevel: id/multilevel.md
```

## 4. README bullet and getting-started text

README bullet (under "What is included"):

- **Multilevel (mixed) models:** `pm.multilevel("y ~ x", df, groups="school")`
  fits and explains random-intercept and random-slope models with
  Satterthwaite p-values (as lmerTest), ICC and design effect, marginal and
  conditional R squared, group effects, model comparisons and plain-language
  checks, in English and Bahasa Indonesia.

Getting-started section (English) for the shared page:

```markdown
## Data in groups: a multilevel model

When rows come in groups (students in schools, repeated measurements of the
same people), rows from the same group are alike and an ordinary regression's
p-values look stronger than they are. A multilevel model allows for that.

    import plainmetrics as pm

    hsb = pm.datasets.load("hsb")            # 7,185 students in 160 schools
    print(pm.icc(hsb, outcome="mathach", groups="school"))   # do schools matter?

    fit = pm.multilevel("mathach ~ ses + catholic", hsb, groups="school")
    print(fit)                                # reading, then every check
    print(pm.advise(fit))                     # what to do when checks disagree

Add a random slope with `re_formula="~ ses"`, compare models with
`pm.compare_multilevel(small, big)`, and read it in Bahasa Indonesia with
`fit.explain(language="id")`. See the multilevel how-to guide for more.
```

## 5. Wiring for shared files

### `models.explain`: route statsmodels MixedLM fits

In `src/plainmetrics/models.py`, inside `explain()`, right after the
`if is_method(model): ...` block and before `if _is_bayesian(model):`, add:

```python
    if type(getattr(model, "model", None)).__name__ == "MixedLM":
        # Multilevel (mixed) models fitted with statsmodels are explained by plainmetrics.multilevel.
        from .multilevel import from_statsmodels

        return from_statsmodels(model)._pm_report(alpha=alpha, checks=checks)
```

Verified by monkeypatching in a scratch script: `pm.explain(mixedlm_fit)`
returns a `MethodReport` with the 10 multilevel checks, and
`pm.advise(mixedlm_fit)` gives a `"multilevel"` decision (advise reaches it
through `_results_for_model`, which calls `models.explain`).

Optional, for completeness: in `model_kind()` add `"MixedLM": "mixed"` to
`mapping`, and in the `model_kind` docstring list `"mixed"`. Also optional: in
the `explain()` docstring's "Supported models", add "statsmodels MixedLM
(multilevel models)".

### `pm.plot` (optional)

`pm.plot(model)` draws OLS diagnostics. If you want it to accept a
multilevel fit too, add at the top of `plots.plot()`:

```python
    if callable(getattr(model, "_pm_report", None)) and callable(getattr(model, "plot", None)):
        return model.plot()  # 0.4.0 analyses draw their own standard plot
```

Not needed for the multilevel docs, which use `fit.plot(kind)`.

### Advice registry

Nothing to edit: `multilevel.py` calls `register_advice("multilevel", keys,
handler)` and adds its sources with `SOURCES.setdefault`/`CITE.setdefault`,
plus `ISSUES.setdefault("multilevel", ("Multilevel model", "Model
multilevel"))`. `CITE` and `ISSUES` must have entries because
`Decision.explain()` and `DecisionReport._clear_line()` index them. New source
keys: `snijders_bosker`, `raudenbush_bryk`, `nakagawa_schielzeth`,
`nakagawa_2017`, `self_liang`, `stram_lee`, `maas_hox`, `maas_hox_2004`,
`mcneish_stapleton`, `muthen_satorra`, `kish`, `enders_tofighi`,
`kuznetsova`, `bates_lme4`, `barr`, `matuschek`, `johnson_2014`, `belenky`,
`gelman_hill` (if another agent registers the same key with `setdefault`, the
first one wins; the texts are standard APA references, so either is fine).

## 6. Datasets added

| Name | Rows | Source |
| --- | --- | --- |
| `sleepstudy` | 180 | lme4 1.1-35.1 `sleepstudy` (Belenky et al., 2003), GPL-2/3 package data |
| `hsb` | 7,185 (160 schools), 251 KB | nlme 3.1-164 `MathAchieve` merged with `MathAchSchool` (High School and Beyond; Raudenbush & Bryk, 2002), all rows |
| `pastes` | 60 | lme4 1.1-35.1 `Pastes` (Davies & Goldsmith, 1972) |

Each has a `.txt` with description, source, citation, licence notes and column
meanings.

## 7. Reference checks

R 4.3.3, lme4 1.1-35.1, lmerTest 3.1-3, performance 0.10.8, nlme 3.1-164, on
the shipped datasets. "Rel" is relative tolerance; "abs" absolute. All are in
`tests/test_multilevel.py` with the R code, except the rows marked "manual".

| Quantity | Reference (R code) | Ours | Reference | Tolerance |
| --- | --- | --- | --- | --- |
| sleepstudy m1 fixed (Intercept), Days | `lmer(Reaction ~ Days + (Days \| Subject))` | 251.405105, 10.467286 | 251.40510485, 10.46728596 | rel 1e-8 |
| m1 SE (Intercept), Days | `summary(m1)` | 6.824582, 1.545788 | 6.824597, 1.545790 | rel 1e-5 |
| m1 Satterthwaite df | lmerTest `summary(m1)` | 16.99974, 17.00004 | 16.99973, 16.99998 | abs 1e-3 |
| m1 p-value Days | lmerTest | 3.263731e-06 | 3.263824e-06 | rel 1e-4 |
| m1 Satterthwaite CI Days | `contest(..., confint=TRUE)` equivalent | 7.205959, 13.728613 | 7.205959, 13.728613 | abs 1e-4 |
| m1 variances (int, Days, resid), cor | `VarCorr(m1)` | 612.0965, 35.07162, 654.9405, 0.065553 | 612.1002, 35.07171, 654.9400, 0.065551 | rel 1e-4 (cor 1e-3) |
| m1 logLik, AIC, BIC | `logLik`, `AIC`, `BIC` | -871.814136, 1755.628272, 1774.786013 | same | abs 1e-5 / 1e-4 |
| m1 SD/cor/sigma Wald CIs (log/atanh scale) | lmerTest `vcov_varpar` + delta method (numDeriv) | 15.58158/39.28333, 3.91828/8.95078, -0.51839/0.60780, 22.80045/28.72489 | 15.58164/39.28343, 3.91828/8.95079, -0.51839/0.60780, 22.80044/28.72488 | abs 1e-3 / 1e-4 |
| m0 SD/sigma Wald CIs | `nlme::intervals(lme(..., random = ~1\|Subject))` | 25.90983/53.19134, 27.78454/34.56802 | 25.90982/53.19137, 27.78454/34.56802 | abs 1e-3 |
| m0 SE, df | lmerTest `summary(m0)` | 9.746716, 0.804221; 22.8103, 161.0000 | 9.746716, 0.804221; 22.8102, 161.0000 | rel 1e-5; abs 1e-3 |
| m0 variances, logLik | `VarCorr(m0)`, `logLik` | 1378.1785, 960.4566, -893.232543 | 1378.1785, 960.4566, -893.232543 | rel 1e-5 |
| ML fit SE, df, logLik, AIC, BIC | `lmer(..., REML=FALSE)` | 6.632289/1.502243, 17.99987/17.99969, -875.969672, 1763.939344, 1783.097086 | 6.632123/1.502230, 18.00113/18.00018, same | rel 1e-4; abs 2e-3; 1e-5 |
| ICC adj/unadj, R2c/R2m (m1) | `performance::icc`, `r2_nakagawa` | 0.721660, 0.520568, 0.799220, 0.278651 | 0.721660, 0.520569, 0.799220, 0.278651 | rel 1e-4 |
| var.fixed, var.random (m1) | `insight::get_variance(m1)` | 908.95336, 1698.0791 | 908.95336, 1698.0837 | rel 1e-8 / 1e-4 |
| ICC, R2 (m0) | performance | 0.589309, 0.424370, 0.704255, 0.279886 | same | rel 1e-5 |
| empty-model ICC, variances, LRT | `icc(mn)`, `VarCorr(mn)`, `ranova(mn)` | 0.394890, 1278.338, 1958.865, 52.017892 | 0.394890, 1278.338, 1958.865, 52.017892 | rel 1e-5/1e-4; abs 1e-4 |
| OLS REML logLik | `ranova(mn)` lm row | -978.17220 | -978.17220 | abs 1e-4 |
| uncorrelated slope SE, df, variances, logLik | `lmer(Reaction ~ Days + (Days \|\| Subject))` | 6.885381, 18.15620/18.15620, 627.569/35.858, -871.834647 | 6.885381, 18.15620/18.15609, 627.569/35.858, -871.834647 | rel 1e-5/1e-4; abs 1e-3 |
| nested: fixed, SE, df, variances, logLik, ICC | `lmer(strength ~ 1 + (1 \| batch/cask), Pastes)` | 60.053333, 0.676870, 9.0000, 8.43367/1.65731/0.67800, -123.495373, 0.937041 | 60.053333, 0.676870, 8.999998, 8.43367/1.65731/0.67800, -123.495373, 0.937041 | rel 1e-4 (batch var 1e-3); abs 1e-3 |
| nested LRT | `anova(p1, p, refit=FALSE)` | 54.60466 | 54.60466 | abs 1e-4 |
| HSB empty model tau00, sigma2, ICC, LRT | Raudenbush & Bryk (2002): 8.614, 39.148, 0.18; R `lmer(mathach ~ 1 + (1\|school))`, `ranova` | 8.61402, 39.14832, 0.180352, 986.1238 | 8.61402, 39.14832, 0.180352, 986.1238 | rel 1e-4; abs 1e-3 |
| HSB h1 fixed, SE, df (4 terms) | lmerTest `summary(h1)` | e.g. catholic 1.372322 / 0.305528 / 149.864 | 1.372151 / 0.305521 / 149.877 | rel 5e-4; df abs 0.05 |
| HSB h1 variances, cor, logLik, ICC, R2 | `VarCorr(h1)`, performance | 2.38535, 0.70076, 36.70969, 0.17983, -23271.66783, 0.06830/0.05636, 0.23112/0.17476 | 2.38514, 0.70039, 36.70984, 0.17965, -23271.66783, 0.06829/0.05636, 0.23111/0.17476 | rel 1e-3 (cor abs 1e-3); 1e-4 |
| HSB h2 SE, df, variance, ICC, R2 | lmerTest, performance | 0.108673, 7020.24, 2.36826, 0.060121, 0.223780/0.174127 | 0.108673, 7020.29, 2.36872, 0.060133, 0.223788/0.174126 | rel 1e-4 / 5e-4 |
| S&B R2 level 1/2, PRV level 1/2 | by hand in R from `VarCorr(h0)`, `VarCorr(h2)`, harmonic mean 41.05874 | 0.175264, 0.658221, 0.054287, 0.725070 | 0.175256, 0.658173, 0.054290, 0.725016 | abs 1e-4 / 2e-4 |
| LRT random slope (HSB), AIC | `anova(h2, h1, refit=FALSE)` | 10.49664, p 0.0052564, AIC 46565.832/46559.336 | same | abs 1e-4 / 1e-6 / 1e-3 |
| LRT fixed part, ML refit | `anova(h0, h2)` | logLik -23557.905/-23274.160, 567.4908 | same | abs 1e-3 |
| sleepstudy LRT REML and ML | `anova(m0, m1, refit=FALSE)`, `anova(m0, m1)` | 42.83681 (p 4.990e-10); ML 42.1393 (p 7.072e-10), AIC 1802.0786 | same | abs 1e-4; rel 1e-3 |
| slope tests | `ranova(m1)` | 42.836813, p_naive 4.990e-10 | same | abs 1e-4 |
| boundary p-values | 50:50 chi-bar mixture (Self & Liang 1987; Stram & Lee 1994), computed with scipy | as formula | as formula | rel 1e-4 |
| BLUPs and conditional SDs | `ranef(m1, condVar=TRUE)`, `ranef(m0, condVar=TRUE)` | 2.25858 (308 int), -8.61969 (309 Days), 12.07085, 2.30484; m0 40.78371, 9.47567 | 2.25855, -8.61968, 12.07086, 2.30484; 40.78371, 9.47567 | abs 1e-3 / 1e-4 |
| Wald z CI | `confint(m1, method="Wald")` | 7.437597, 264.781041 | 7.43759393, 264.78106858 | abs 1e-4 / 1e-3 |
| profile CIs (m1, 6 parameters) | `confint(m1, method="profile")` | e.g. sd int 14.381385/37.716055, cor -0.481493/0.685019 | 14.381418/37.715995, -0.481501/0.684986 | rel 1e-4 |
| profile CIs (Pastes) | `confint(p, method="profile")` | batch sd 0/2.946602, cask sd 2.157930/4.053236 | 0/2.946591, 2.157934/4.053589 | abs 5e-4 (cask upper 1e-3: lme4 interpolates a spline) |
| profile CIs (HSB h1), manual | `confint(h1, method="profile")` | sd int 1.306398/1.775441, cor -0.226069/0.581076, sd slope 0.462444/1.152637, fixed to 1e-7 | 1.306398/1.775441, -0.226202/0.580645, 0.462381/1.152647 | manual; cor 4e-4 abs (lme4 gave 50+ warnings on this profile) |
| anova F tests | lmerTest `anova()` on `factor(Days)`, HSB `sesgrp + catholic`, m1 | 18.7027 (9, 153.0); 193.40156 (2, 7096.414); 39.88117 (1, 147.9457); 45.85305 | 18.7027 (9, 153); 193.40156 (2, 7096.4143); 39.88117 (1, 147.9456); 45.85296 | abs 1e-3 / 1e-4 |
| analytic Hessian of the deviance | finite differences of our own REML deviance | 2 inv(H) | 2 inv(H_numeric) | rel 1e-4 |

Deliberate difference: for an *uncorrelated* random slope, performance 0.10.8
leaves the slope variance out of `var.random` (627.569 only; ICC 0.4898 /
0.2865, R2 0.7016 / 0.4150). plainmetrics counts it (Johnson, 2014), as
performance itself does for the correlated slope model; so for
`(Days || Subject)` we report ICC 0.7162 / 0.5135 and R2 0.7965 / 0.2830. The
test documents this. Also, `nlme::intervals()` for the correlated-slope model
gives wider SD/correlation intervals than lmerTest's asymptotic covariance
(e.g. correlation -0.576 to 0.657 vs -0.518 to 0.608); our intervals follow
lmerTest (exact analytic Hessian, checked against finite differences); they
match nlme exactly for random-intercept models.

## 8. Gaps

- ICC confidence interval: not provided (no reference implementation to check
  against in the installed R packages for the mixed-model ICC).
- Kenward-Roger degrees of freedom: not implemented (Satterthwaite only, which
  matches lmerTest).
- `anova()` with interactions: each term's coefficients are tested jointly
  against 0 with the model's own contrasts (treatment coding). This equals
  lmerTest's type III table only for models without interactions or with
  sum-to-zero contrasts; documented in the reference.
- Satterthwaite df and variance CIs use the observed Hessian at the estimates;
  when a variance sits exactly on the boundary (Hessian not invertible), the
  model falls back to Wald z with a note, and those variance CIs are left
  empty (NaN). lmerTest would still report numbers there.
- ICC and R squared for models with several grouping factors (variance
  components) report one combined random variance (all levels together, as
  performance does for nested models); level-specific ICCs for three-level
  models are not reported separately.
- Generalised (binary or count) multilevel models (GLMMs) are not covered;
  statsmodels' Bayesian mixed GLM is not wired. Not requested.
- Crossed random effects (two grouping factors that are not nested) are only
  possible through statsmodels' variance components with one dummy group
  covering all rows; not documented or tested.
- `from_statsmodels` cannot see the original `vc_formula` text, so a variance
  component is written as `(1 | g:name)` for dummy-coded components or
  `(0 + name | g)` otherwise in `fit.formula`.
- The "oldest" CI job (statsmodels 0.14, numpy < 2.3) could not be run here;
  the module uses only long-standing statsmodels MixedLM attributes
  (`exog_re_li`, `exog_vc.mats`, `params_object`, `method`, `random_effects_cov`)
  and imports matplotlib lazily; plot tests use `pytest.importorskip`.

## 9. Tests, coverage and checks

- `tests/test_multilevel.py`: 51 tests, about 30-40 seconds (up to about 60 s on a busy machine with coverage).
- Coverage: `multilevel.py` 98%, `_multilevel_stats.py` 96% (line+branch,
  `--cov=plainmetrics`).
- `ruff check src tests`, `ruff format --check src tests`: pass.
- `mypy` (project config) and `mypy --disallow-untyped-defs
  --disallow-incomplete-defs src/plainmetrics/multilevel.py
  src/plainmetrics/_multilevel_stats.py`: no errors.
- Full suite `PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q`: 254 passed
  (the 51 new tests included).
- `examples/multilevel_example.py` runs on the shipped datasets.
