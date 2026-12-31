# Reference: CFA and SEM

Recipes are in the [how-to guide](../how-to/sem.md); the meaning of every number is in the
[explanation](../explanation/sem.md).

## `cfa(model, data, *, std_lv=False, orthogonal=False, estimator="ML", missing="listwise", group=None, level=0.95)`

Confirmatory factor analysis, as lavaan's `cfa()`. Returns an [`SEMResult`](#semresult).

## `sem(model, data, *, std_lv=False, orthogonal=False, estimator="ML", missing="listwise", group=None, level=0.95)`

Structural equation model, as lavaan's `sem()`. Same arguments and result as `cfa()`.

| Argument | What it is |
|---|---|
| `model` | The model in lavaan syntax (see [Model syntax](#model-syntax)). |
| `data` | A pandas DataFrame, one row per respondent and one column per observed variable. Other columns are ignored. |
| `std_lv` | `False`: each factor takes the scale of its first item (first loading fixed to 1, the "marker variable"). `True`: every factor (residual) variance is fixed to 1 and all loadings are free. Fit and standardised results are the same. |
| `orthogonal` | `True` fixes the covariances between exogenous factors to 0. |
| `estimator` | `"ML"` (maximum likelihood, standard errors from the expected information), `"MLR"` (robust: Huber-White standard errors from the observed information, Yuan-Bentler scaled chi-square in its Mplus variant, scaled and robust fit indices) or `"MLM"` (robust standard errors from the expected information and the distribution-free covariance of the sample covariances, Satorra-Bentler scaled chi-square, scaled and robust fit indices; complete data and no observed predictors on the right of `~`), as lavaan. Lower case is accepted. |
| `missing` | `"listwise"`: rows with a missing model variable are dropped (lavaan's default). `"ml"` (or `"fiml"`): full-information maximum likelihood, as lavaan's `missing = "ml"`: intercepts are estimated (rows with `op == "~1"`), standard errors come from the observed information, the chi-square compares with the unrestricted model estimated by EM, and residuals, omega and AVE use the EM means and covariances; Mardia's test and HTMT use the complete rows. Not available with `estimator="MLR"`/`"MLM"` or with observed predictors that appear only on the right of `~`. |
| `group` | Must be `None`: a multi-group model is fitted with `measurement_invariance()`, described below (the error says so). |
| `level` | Confidence level of every interval (default 0.95). |

Defaults, as lavaan's `cfa()`/`sem()`: every residual variance is free; exogenous factors
covary; dependent variables that predict nothing covary (latent with latent, observed with
observed); observed predictors keep their sample variances and covariances (`fixed.x`); the
sample covariance matrix is divided by N.

### Errors

| Error | When |
|---|---|
| `ModelSyntaxError` (a `ValueError`) | The model text could not be read: no operator, an invalid name, an unsupported modifier, intercepts (`~ 1`), thresholds for ordinal items, formative composites (`<~`), a parameter given twice, a variable regressed on itself, a covariance between a latent and an observed variable, or a `:=` formula that uses an unknown label. The message names the line. |
| `KeyError` | A model variable is not a column of the data; the message lists the columns. |
| `TypeError` | `data` is not a DataFrame, `model` is not a string, or a model variable is not numeric. |
| `ValueError` | An unknown estimator or missing-data option, MLR or MLM with FIML, FIML or MLM with observed predictors, a variable with fewer than two answers (FIML), a bad `level`, a variable with the same value in every row, a singular covariance matrix (duplicate items or fewer rows than variables), fewer than 3 complete rows, or MLR/MLM on a model that is not identified. |
| `NotImplementedError` | `group` was given (use `measurement_invariance()`). |

## `path_diagram(fit, *, language=None, standardized=True, figsize=None, ax=None)`

Draws the path diagram of a fit from `pls_sem()`, `cfa()` or `sem()` and returns a matplotlib Figure
(also `fit.plot("diagram")`). Constructs are ovals, indicators and observed variables are boxes; arrows
carry loadings, weights and path coefficients with significance stars (`*` p < .05, `**` p < .01,
`***` p < .001; for PLS-SEM the stars need the bootstrap), and endogenous constructs show their R².

- `language`: `"en"` or `"id"` for the title and the note under the figure.
- `standardized`: CFA and SEM only; `True` shows std.all estimates, `False` the raw ones.
- `figsize`: size in inches; by default it grows with the model. `ax`: draw into an existing Axes.

Save it with `fig.savefig("model.png", dpi=300)` or `fig.savefig("model.svg")`. Raises `TypeError` for
any other kind of fit. Needs matplotlib (`pip install "plainmetrics[plots]"`).

## Model syntax

| Syntax | Meaning |
|---|---|
| `f =~ x1 + x2 + x3` | Latent variable `f` measured by `x1`, `x2`, `x3`. A factor may be split over lines. A latent variable can be an indicator (second-order factor). |
| `y ~ x1 + f` | Regression of `y` on `x1` and `f`. `y1 + y2 ~ x` regresses both. |
| `x1 ~~ x2` | Covariance (residual covariance for endogenous variables); `x1 ~~ x1` a variance. |
| `0.5*x2`, `1*x1`, `0*x2` | Fix the parameter to that value. |
| `NA*x1` | Free the parameter (for example the first loading). |
| `a*x2` | Label the parameter `a`; two parameters with the same label are equal. |
| `ind := a*b` | Defined parameter, from labels and earlier defined parameters, with `+ - * / ^`, brackets, `sqrt()`, `exp()`, `log()`, `abs()`. |
| `#`, `!` | Comment to the end of the line. |
| `;` | Separates statements on one line. |

## `SEMResult`

### Attributes

| Attribute | What it holds |
|---|---|
| `model`, `kind` | The model text and `"cfa"` or `"sem"`. |
| `nobs`, `n_dropped` | Rows used, and rows dropped for missing values (with FIML only rows with no answer at all are dropped). |
| `missing`, `means` | The missing-data option (`"listwise"` or `"ml"`), and with FIML the model-implied means of the observed variables. |
| `observed`, `latent`, `indicators` | Observed variables, latent variables, and the items of each latent variable. |
| `estimator`, `std_lv`, `orthogonal`, `level` | The options used. |
| `converged`, `iterations` | Whether the estimation converged, and after how many steps. |
| `estimates` | `parameterEstimates()`: `lhs`, `op`, `rhs`, `label`, `free`, `est`, `se`, `z`, `pvalue`, `ci.lower`, `ci.upper`, `std.lv`, `std.all`. |
| `standardized` | `standardizedSolution()` (`std.all`): `est.std`, delta-method `se`, `z`, `pvalue`, `ci.lower`, `ci.upper`; residual covariances are shown as correlations (lavaan's `cov.std`). |
| `defined` | One row per `:=` parameter: `name`, `formula`, `est`, delta-method `se`, `z`, `pvalue`, `ci.lower`, `ci.upper`, `std.all`. |
| `fit_measures` | A Series named as lavaan's `fitMeasures()` (with FIML, `rmr`, `srmr` and `crmr` include the means, as lavaan, and `gfi`, `agfi`, `pgfi` are not given): `npar`, `fmin`, `chisq`, `df`, `pvalue`, `baseline.chisq`, `baseline.df`, `baseline.pvalue`, `cfi`, `tli`, `nnfi`, `rfi`, `nfi`, `pnfi`, `ifi`, `rni`, `logl`, `unrestricted.logl`, `aic`, `bic`, `ntotal`, `bic2`, `rmsea`, `rmsea.ci.lower`, `rmsea.ci.upper`, `rmsea.pvalue`, `rmsea.notclose.pvalue`, `rmr`, `rmr_nomean`, `srmr`, `srmr_bentler`, `srmr_bentler_nomean`, `crmr`, `crmr_nomean`, `srmr_mplus` and `srmr_mplus_nomean` (Mplus's SRMR; not with FIML), `cn_05`, `cn_01`, `gfi`, `agfi`, `pgfi`, `mfi`, `ecvi`, and lavaan's settings `rmsea.ci.level` (0.90), `rmsea.close.h0` (0.05), `rmsea.notclose.h0` (0.08). With MLR or MLM also `chisq.scaled`, `df.scaled`, `pvalue.scaled`, `chisq.scaling.factor`, `baseline.chisq.scaled`, `baseline.df.scaled`, `baseline.pvalue.scaled`, `baseline.chisq.scaling.factor`, `cfi.scaled`, `tli.scaled`, `nnfi.scaled`, `rfi.scaled`, `nfi.scaled`, `pnfi.scaled`, `ifi.scaled`, `rni.scaled`, `cfi.robust`, `tli.robust`, `nnfi.robust`, `rni.robust`, `scaling.factor.h1` and `scaling.factor.h0` (MLR only), `rmsea.scaled` (with `.ci.lower`, `.ci.upper`, `rmsea.pvalue.scaled`, `rmsea.notclose.pvalue.scaled`) and `rmsea.robust` (with `rmsea.ci.lower.robust`, `rmsea.ci.upper.robust`, `rmsea.pvalue.robust`, `rmsea.notclose.pvalue.robust`). |
| `r2` | R-squared of every endogenous variable (`lavInspect(fit, "r2")`). |
| `modification_indices` | `modindices()`: `lhs`, `op`, `rhs`, `mi`, `epc`, `sepc.lv`, `sepc.all`, `sepc.nox`, largest first. Equivalent (unidentifiable) additions are left out, as lavaan. Regressions of an observed predictor (`fixed.x`) on other variables, which lavaan also lists, are not given. |
| `residual_correlations`, `residual_covariances` | Observed minus implied correlations (`residuals(fit, type = "cor")`) and covariances. |
| `implied_cov`, `sample_cov` | Model-implied and sample covariance matrices (sample divided by N). |
| `reliability` | Per factor with observed items: `items`, `omega` (`semTools::compRelSEM`), `ave` (`semTools::AVE`), `sqrt_ave`, `max_r`, `max_r_with` (the largest correlation with a factor it is not nested with: a first-order factor and the higher-order factor it measures are not compared). |
| `reliability_higher` | Per higher-order factor (measured by factors only): `items` (observed items under it) and `omega_l1`, the share of the variance of their sum explained by the higher-order factor (`semTools::compRelSEM(fit, higher = )`); empty without such factors. |
| `htmt`, `htmt2` | `semTools::htmt(..., htmt2 = FALSE)` and `htmt2 = TRUE` (geometric means); `None` with fewer than two factors that have two or more observed items. |
| `factor_correlations` | Model-implied correlations between latent variables. |
| `mardia` | `psych::mardia`: `b1p`, `b2p`, `skew`, `df`, `p_skew`, `small_skew`, `p_small`, `kurtosis` (z), `p_kurt`, `n`, `p`. |
| `vcov` | Covariance matrix of the free parameters (robust with MLR). |
| `df`, `npar` | Degrees of freedom and number of free parameters. |

### Methods

| Method | Returns |
|---|---|
| `explain(level=None, language=None)` / `str(fit)` | The reading (sections and tables) and every check explained, in English (`"en"`) or Bahasa Indonesia (`"id"`). |
| `summary(language=None)` | The reading with one line per check. |
| `report(alpha=0.05, checks=True)` | A `MethodReport` (also what `pm.explain(fit)` returns); `.results` are the checks, `.tables` the tables. |
| `to_markdown(level=None, language=None)`, `_repr_html_()` | Markdown and notebook HTML. |
| `write_up(language=None)` | A methods-and-results paragraph. |
| `loadings()`, `regressions()`, `covariances()` | The rows with `=~`, `~` and `~~`, with `std.all`, its SE and `std.lv`. |
| `standardized_solution(type="std.all")` | `"std.all"`, `"std.lv"` or `"std.nox"` (all but the observed predictors) standardised solution with delta-method SEs; other values raise `ValueError`. |
| `table(name)` | A table by name: `estimates`, `standardized`, `defined`, `fit_measures`, `r2`, `modification_indices`, `residual_correlations`, `reliability`, `htmt`, `htmt2`, `factor_correlations`, `loadings`, `regressions`, `bootstrap` (after `bootstrap()`); an unknown name raises `KeyError` listing the names. |
| `compare(other, alpha=0.05)` | Chi-square difference test of two nested models, as lavaan's `anova()`: a `Result` (key `sem_compare`) whose `details["table"]` has `Df`, `AIC`, `BIC`, `Chisq`, `Chisq diff`, `RMSEA` (ML only), `Df diff`, `Pr(>Chisq)` and `details["method"]` (`"standard"` or `"satorra.bentler.2001"` for MLR and MLM). Raises `TypeError` for a non-model, `ValueError` for different rows, different estimators or equal df. |
| `residuals(type="raw")` | As lavaan's `residuals(fit, type=)`: `"raw"` (covariance residuals), `"cor"`/`"cor.bollen"` (correlation residuals), `"cor.bentler"` (covariance residuals divided by the sample standard deviations, the residuals behind SRMR), `"normalized"` (divided by the standard error of the sample covariance), `"standardized"` (divided by the residual's own standard error, lavaan's z) and `"standardized.mplus"` (Mplus's version; NaN where its variance is negative). The last three need ML on complete data and no observed predictors on the right of `~` (`ValueError` otherwise, and for an unknown type). |
| `factor_scores(data=None, method="regression")` | Factor scores as `lavPredict()`: `"regression"` or `"bartlett"` (`method = "Bartlett"`; only when every factor is measured by observed items, with no second-order factors and no observed predictors or outcomes, otherwise `ValueError`). New data must have the observed columns (`KeyError` otherwise). With FIML each row is scored from the items it answered. |
| `bootstrap(n_boot=1000, seed=None, level=None, ci="perc")` | Nonparametric bootstrap intervals for every free and defined parameter (lavaan `se = "bootstrap"`): `est`, `boot.se`, `ci.lower`, `ci.upper`, `n_ok`. `ci="perc"` (percentile) or `"bc"`/`"bca.simple"` (bias-corrected), both with lavaan's normal-scale interpolation (`norm.inter`); `boot.se` uses divisor `n_boot` for free parameters and `n_boot - 1` for defined ones, as lavaan. Non-converged draws are dropped. `n_boot` below 20 or an unknown `ci` raises `ValueError`; fewer than 10 converged draws raise `RuntimeError`. |
| `bollen_stine(n_boot=1000, seed=None)` | Bollen-Stine bootstrap p-value of the chi-square (lavaan `test = "bollen.stine"`): a Series with `chisq`, `df`, `pvalue` (share of bootstrap chi-squares larger than the observed one, as lavaan), `boot.larger`, `n_ok`, `n_boot`; stored, and then reported in the chi-square check (`details["bollen_stine_p"]`) and the write-up. `ValueError` for `n_boot` below 20, FIML or df = 0; `RuntimeError` if fewer than 10 draws converge. |
| `plot(kind="loadings", ax=None, language=None)` | `"loadings"` (bar chart with lines at 0.50 and 0.70) or `"residuals"` (heatmap); returns the matplotlib Axes. Other kinds raise `ValueError`. |

## Checks

`pm.explain(fit)` and `pm.advise(fit)` use these checks (`Result.key`); the advice family is `"sem"`.

| Key | Flags a problem when |
|---|---|
| `sem_convergence` | The estimation did not converge. |
| `sem_identification` | df < 0, a single-item factor with a free error variance, a two-item factor linked to nothing, or a singular information matrix (unclear: a two-item factor). |
| `sem_heywood` | A negative variance, a standardised loading beyond 1, a factor correlation beyond 1, or a non-positive-definite latent covariance matrix. |
| `sem_chisq` | p < alpha (scaled chi-square with MLR and MLM); unclear for a saturated model (df = 0). |
| `sem_cfi`, `sem_tli` | Below 0.90 (unclear from 0.90 to 0.95). Robust versions with MLR and MLM. |
| `sem_rmsea` | 0.10 or more (unclear above 0.06). Robust version with MLR and MLM. |
| `sem_srmr` | Above 0.10 (unclear above 0.08). |
| `sem_loadings` | A standardised loading below 0.50 (unclear below 0.70). |
| `sem_reliability` | Omega below 0.70. |
| `sem_ave` | AVE below 0.50. |
| `sem_discriminant` | HTMT or a factor correlation above 0.85 (unclear when only the Fornell-Larcker rule fails). |
| `sem_residuals` | Unclear when a residual correlation is beyond 0.10. With ML on complete data it also reports how many standardised residuals pass 2.58 and the largest (`details["std_residuals_beyond_2.58"]`, `details["max_std_residual"]`); these do not change the verdict. |
| `sem_modindices` | Unclear when a modification index is above 10. |
| `sem_sample_size` | N below 100 or fewer than 5 cases per parameter (unclear below 200 or 10 per parameter). |
| `sem_normality` | Mardia's skewness or kurtosis test p < alpha with ML (fine with MLR and MLM). |

## `measurement_invariance(model, data, group, *, levels=("configural", "metric", "scalar", "strict"), partial=(), level=0.95)`

Measurement invariance across the groups in the column `group`, as lavaan's
`cfa(model, data, group = group, group.equal = ...)` for each level. Returns an
[`InvarianceResult`](#invarianceresult).

| Argument | What it is |
|---|---|
| `model` | A measurement model in lavaan syntax (`=~`, `~~`, `~` among factors, fixed values, labels). A label names the same parameter in every group, as lavaan. |
| `data` | A pandas DataFrame with the items and the group column. Rows with a missing group or item are dropped. |
| `group` | The grouping column. The first group in the data is the reference group (latent means fixed to 0). |
| `levels` | Any of `"configural"` (no equality constraints), `"metric"` (`group.equal = "loadings"`), `"scalar"` (`c("loadings", "intercepts")`; latent means are free in the other groups) and `"strict"` (`c("loadings", "intercepts", "residuals")`). They are always fitted in this order. |
| `partial` | Parameters kept free across groups, as lavaan's `group.partial`: `"visual =~ x2"` (a loading), `"x3 ~ 1"` (an intercept), `"x3 ~~ x3"` (a residual variance). A single string is allowed; spaces are ignored. |
| `level` | Confidence level of every interval (default 0.95). |

Estimation is ML with the expected information, as lavaan's defaults. Fit measures follow
lavaan for a multi-group model: the chi-square is the sum over groups, RMSEA is multiplied by
the square root of the number of groups and SRMR is the N-weighted mean of the groups' SRMR
(with means).

### Errors

| Error | When |
|---|---|
| `KeyError` | `group` or a model variable is not a column of the data. |
| `TypeError` | `model` is not a string or `data` is not a DataFrame. |
| `ValueError` | An unknown level, a `partial` entry that is not a parameter of the model, observed predictors that only appear on the right of `~`, a `:=` line, fewer than two groups, a group with no more complete rows than variables, or a singular covariance matrix in a group. |

## `InvarianceResult`

| Attribute | What it is |
|---|---|
| `fits` | One row per level: `npar`, `chisq`, `df`, `pvalue`, `cfi`, `tli`, `rmsea`, `rmsea.ci.lower`, `rmsea.ci.upper`, `rmsea.pvalue`, `srmr`, `aic`, `bic`, `baseline.chisq`, `baseline.df`, `logl`, `unrestricted.logl` (lavaan's `fitMeasures()`). |
| `comparisons` | Each level against the one before (`against`): `chisq diff`, `df diff`, `pvalue` (lavaan's `anova()`), `delta cfi`, `delta rmsea`, `delta srmr` and `holds` (`False` when CFI drops by more than 0.010 or RMSEA rises by more than 0.015; otherwise `True` when the chi-square difference has p ≥ 0.05 and `None` when it is significant, so the tests disagree). |
| `parameters` | A dict: for each level, every parameter by group (`group`, `lhs`, `op`, `rhs`, `est`, `se`, `z`, `pvalue`, `ci.lower`, `ci.upper`), as `parameterEstimates()`; intercepts and latent means have `op == "~1"`. |
| `latent_means` | From the scalar level: each factor's mean in each group against the reference group, with SE, z, p and interval; `None` when scalar is not tested. |
| `partial_suggestions` | For each level that does not hold: the one parameter whose release lowers the chi-square most (each newly constrained parameter is freed in turn and the level refitted) and that drop, e.g. `{"scalar": ("x3 ~ 1", 19.52)}`. A search result, not a theory: free a parameter only if you can explain why it differs. |
| `groups`, `nobs`, `levels`, `partial`, `converged`, `model`, `group`, `level` | Group labels, rows per group, levels fitted, freed parameters, convergence per level, the inputs. |

Methods: `explain(level=None, language=None)` / `str(inv)`, `summary(language=None)`,
`report(alpha=0.05, checks=True)` (what `pm.explain(inv)` returns), `to_markdown()`,
`_repr_html_()`, `write_up(language=None)` and `table(name)` (`"fits"`, `"comparisons"`,
`"latent_means"` or a level name; `KeyError` otherwise).

### Checks

| Key | Flags a problem when |
|---|---|
| `sem_inv_configural` | The configural model fits poorly (CFI below 0.90 or RMSEA 0.10 or more); fine with CFI ≥ 0.95, RMSEA ≤ 0.06 and SRMR ≤ 0.08; unclear in between. |
| `sem_inv_metric`, `sem_inv_scalar`, `sem_inv_strict` | The level does not hold against the one before (`holds` is `False`); unclear when `holds` is `None`. |

`pm.advise(inv).decision("sem")` explains what to do: compare groups, free one item (partial
invariance, with the code), or report the groups separately.
