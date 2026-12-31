# Reference: multilevel models

Functions and objects in `plainmetrics.multilevel`, exported at the top level
as `pm.multilevel`, `pm.compare_multilevel`, `pm.icc` and `pm.group_center`.
Recipes are in the [how-to guide](../how-to/multilevel.md); the meaning of
each number is in the [explanation](../explanation/multilevel.md).

## `pm.multilevel(formula, data, groups, *, re_formula=None, vc_formula=None, reml=True, ci=0.95, slope_checks=True)`

Fit a linear mixed (multilevel) model with statsmodels `MixedLM` and explain it.

| Argument | Meaning |
| --- | --- |
| `formula` | Fixed part as text, `"outcome ~ predictors"`, with statsmodels/patsy syntax (`C(x)` for categories, `np.log(y)`, `Q("odd name")`). A fitted statsmodels `MixedLMResults` can be passed instead; then it is explained as by `from_statsmodels`. |
| `data` | A pandas DataFrame. |
| `groups` | Name of the grouping column, or one group label per row. |
| `re_formula` | Random part. `None`: random intercept only. `"~ x"`: random intercept and a random slope for `x`, correlated (lme4 `(x \| g)`). `"0 + x"`: random slope without random intercept. |
| `vc_formula` | Dict of extra variance components. Nested groups: `{"class": "0 + C(class)"}` (lme4 `(1 \| g/class)`). Uncorrelated slope: `{"x": "0 + x"}` with `re_formula="1"` (lme4 `(x \|\| g)`). With `vc_formula`, a random intercept for `groups` is kept unless `re_formula="0"`. |
| `reml` | `True` (default): REML. `False`: maximum likelihood. |
| `ci` | Confidence level of every interval (default 0.95). |
| `slope_checks` | Test a random slope for each predictor that varies within groups (at most 5; one refit each). Skipped for models with variance components. |

Returns a `MultilevelResult`.

Errors (all say what is wrong and how to fix it):

- `TypeError` if `data` is not a DataFrame.
- `ValueError` if a name in a formula is not a column (the message lists the
  columns), the groups column is missing, `groups` has the wrong length, there
  is only one group, no rows are left after dropping missing values, `ci` is
  not between 0 and 1, the formula has no `~` or no outcome, or statsmodels
  cannot read the formula.

How it is fitted: statsmodels' default optimiser; if it does not converge,
BFGS, L-BFGS, Powell and Nelder-Mead are tried and the converged fit with the
highest likelihood is kept; then a few BFGS steps with a tight tolerance
polish the estimates. Warnings are kept in `fit_warnings`.

## `from_statsmodels(result, *, ci=0.95, groups_name=None, slope_checks=True)`

Import it with `from plainmetrics.multilevel import from_statsmodels` (or pass the fit to `pm.multilevel(result)`). Explain an existing statsmodels `MixedLMResults`. `groups_name` sets the name
shown for the groups (by default it is found in the model's data, else
"group"). Raises `TypeError` for anything that is not a fitted MixedLM.

## `MultilevelResult`

Print it for the reading and checks. It works with `pm.explain(fit)` and
`pm.advise(fit)`.

| Attribute | Meaning |
| --- | --- |
| `fixed` | DataFrame indexed by term: `estimate`, `se`, `df` (Satterthwaite; `inf` for Wald z), `statistic` (t or z), `p_value`, `ci_low`, `ci_high`, `std_estimate` (estimate x SD of predictor / SD of outcome). |
| `df_method` | `"Satterthwaite"`, or `"Wald z"` when the variance parameters' Hessian is not usable (variances at the boundary). |
| `random` | One row per variance: `group`, `term`, `kind` (`random effect`, `variance component`, `residual`), `variance`, `sd`, `sd_ci_low`, `sd_ci_high`. |
| `correlations` | `group`, `term_1`, `term_2`, `covariance`, `correlation`, `ci_low`, `ci_high`. |
| `residual_variance` | Level-1 (residual) variance. |
| `blups` | Indexed by group: `n`, each random effect and its conditional SD (`<term>_sd`); for variance components `vc_1`, `vc_2`, ... |
| `explained` | Indexed by `measure`: `prv_level1`, `prv_level2` (Raudenbush & Bryk proportional reduction in variance), `r2_level1`, `r2_level2` (Snijders & Bosker); `from` says whether they come from this model or its random-intercept version; `explained.attrs["harmonic_group_size"]`. |
| `slope_tests` | `term`, `action` (`add` or `drop`), `lr`, `df`, `p_value` (50:50 boundary mixture), `p_naive` (plain chi-squared). |
| `icc_null` | `ICCResult` of the empty model on the same rows. |
| `icc_adjusted`, `icc_unadjusted` | ICC of this model, as `performance::icc`. |
| `r2_marginal`, `r2_conditional` | Nakagawa & Schielzeth R squared, as `performance::r2_nakagawa`. |
| `var_fixed`, `var_random`, `var_residual` | Variance parts behind the ICC and R squared. |
| `loglik`, `aic`, `bic`, `n_params` | Log-likelihood (REML or ML as fitted), AIC, BIC, number of parameters (fixed effects + variance parameters). |
| `singular` | True when a variance is at 0 (lme4's `isSingular` rule, tolerance 1e-4) or a correlation is beyond +/-0.99. |
| `converged`, `fit_warnings` | Convergence of the final fit, and every warning statsmodels gave. |
| `n_obs`, `n_groups`, `group_sizes`, `n_dropped` | Rows used, number of groups, rows per group, rows dropped for missing values. |
| `outcome`, `groups`, `formula`, `reml`, `ci` | What was fitted; `formula` is written the lme4 way. |
| `result` | The statsmodels `MixedLMResults`. |

Methods:

- `explain(level=None, language=None)` / `str(fit)`: everything. `level` is
  `"student"`, `"standard"` or `"researcher"`; `language` is `"en"` or `"id"`.
- `summary(language=None)`: the reading and one line per check.
- `report(alpha=0.05, checks=True)`: the `MethodReport` (also what
  `pm.explain(fit)` returns).
- `checks(alpha=0.05)`: the list of checks (each a `Result`).
- `to_markdown(level=None, language=None)`, `_repr_html_()` (notebooks).
- `write_up(language=None)`: a methods-and-results paragraph.
- `plot(kind="caterpillar", x=None, ax=None)`: `"caterpillar"`, `"residuals"`,
  `"spaghetti"` (with predictor `x`), `"qq"`. Returns the matplotlib Figure.
  Raises `ValueError` for an unknown kind, a predictor that is not in the
  model, a spaghetti plot of an intercept-only model, or a caterpillar plot
  of a model with no per-group random effects.
- `anova()`: a joint F test for each term (all of a categorical predictor's
  dummy coefficients at once), with Satterthwaite's denominator df computed as
  lmerTest's `contestMD` does. For models without interactions it equals
  lmerTest's `anova()` (type III). Returns a DataFrame indexed by term with
  `num_df`, `den_df`, `F`, `p_value`. When Satterthwaite is not available,
  `den_df` is infinite and the p-value is from a chi-squared test. The reading
  shows it for terms with two or more coefficients.
- `profile_ci(level=None)`: profile-likelihood intervals for every random-effect
  SD, correlation, the residual SD (sigma) and every fixed effect, as lme4's
  `confint(fit, method = "profile")`. Like lme4 it profiles the ML deviance,
  also for REML fits. An SD whose profile never reaches the cut-off on the low
  side gets 0 as its lower limit (a correlation gets -1 or 1). Returns a
  DataFrame with `parameter`, `kind` (`sd`, `cor`, `sigma`, `fixed`),
  `estimate`, `ci_low`, `ci_high`. Computed only when called (a few seconds
  for the sleepstudy, about 10 seconds for the 7,185-row High School and
  Beyond model), then kept. Raises `ValueError` when `level` is not between
  0 and 1.
- `fixed_effects()`, `random_effects()`, `group_effects()`,
  `variance_explained()`, `fit_table()`, and `tables` (all tables by name).

### Checks

| Key | Check | Problem when |
| --- | --- | --- |
| `mlm_convergence` | Did the final fit converge? | It did not. |
| `mlm_singular` | Singular fit | A variance is about 0 or a correlation is about +/-1. |
| `mlm_groups` | Number of groups | Fewer than 5 (problem); 5 to 29 is "worth a look". |
| `mlm_icc` | ICC of the empty model and LR test of the random intercept | Design effect below 2 is "worth a look" (multilevel may not be needed). |
| `mlm_slope` | Random slope for each predictor (add or drop) | Adding one fits clearly better (problem); dropping one does not fit clearly worse ("worth a look"). |
| `mlm_resid_normal` | Shapiro-Wilk (D'Agostino-Pearson above 5,000 rows) on level-1 residuals | p below alpha. |
| `mlm_re_normal` | Shapiro-Wilk on each random effect's BLUPs (8 or more groups) | p below alpha. |
| `mlm_hetero` | Brown-Forsythe test of equal residual spread across groups | p below alpha. |
| `mlm_centering` | Row-level predictors that also differ between groups | Its group means differ beyond chance (one-way ANOVA, p < 0.05), 5% to 95% of its variation is between groups, and its group mean is not in the model ("worth a look"). |

All of them feed `pm.advise()` under the family `"multilevel"`.

## `pm.compare_multilevel(*models, refit=None)`

Likelihood-ratio tests and AIC/BIC for nested models fitted to the same rows.
Accepts `MultilevelResult` objects or statsmodels `MixedLMResults`; they are
sorted from smallest to largest. `refit=None` refits by ML only when the fixed
effects differ; `True` always refits by ML; `False` never refits.

Returns a `MultilevelComparison` with `table` (`model`, `n_params`, `loglik`,
`aic`, `bic`, `deviance`, `lr`, `df`, `p_value`, `p_boundary`), `method`
(`"REML"` or `"ML"`), `models`, and the usual `explain()`, `summary()`,
`to_markdown()`, `report()`. Each step is also a check with key `mlm_compare`.
`p_boundary` is filled when a step adds exactly one random effect (with its
covariances) or one variance component and the fixed effects are the same.
Models that are not nested get no p-value; compare AIC and BIC instead.

Raises `ValueError` for fewer than two models or models fitted to different
rows or groups, and `TypeError` for anything that is not a multilevel fit.

## `pm.icc(data, outcome=None, groups=None, *, reml=True)`

ICC from an empty model. `data` is a DataFrame (then give `outcome` and
`groups`), a `MultilevelResult` or a statsmodels `MixedLMResults`.

Returns an `ICCResult` with `icc`, `between_variance`, `within_variance`,
`design_effect`, `mean_group_size`, `n_groups`, `n_obs`, `lrt_statistic`,
`lrt_p_value` (random intercept against an ordinary regression, REML, p-value
halved for the boundary), `outcome`, `groups`, `reml`, `fit`, and
`explain()`, `summary()`, `check(alpha)`, `to_frame()`.

Raises `TypeError` if `data` is not a DataFrame or a fit, and `ValueError` if
`outcome` is missing or not a column.

## `pm.group_center(data, columns, groups)`

Returns a copy of `data` with, for each column `x`, `x_mean` (its group mean)
and `x_within` (`x` minus the group mean). Raises `ValueError` when a column
is missing and `TypeError` when `data` is not a DataFrame.

## Datasets

- `pm.datasets.load("sleepstudy")`: lme4 sleepstudy (Belenky et al., 2003), 180 rows.
- `pm.datasets.load("hsb")`: High School and Beyond (Raudenbush & Bryk, 2002), 7,185 students in 160 schools.
- `pm.datasets.load("pastes")`: lme4 Pastes, casks nested in batches, 60 rows.

`pm.datasets.describe(name)` gives the source, licence and column meanings.
