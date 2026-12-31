# Reference: PCA, PCR and PLS regression

Module `plainmetrics.components`. Recipes are in the [how-to guide](../how-to/components.md); the ideas
behind each number are in the [explanation](../explanation/components.md).

## `pca(data, *, scale=True, n_components=None, columns=None, variance="sample", labels=None, rotation="none")`

Principal component analysis. Matches R's `prcomp(x, scale. = scale)`, or `princomp(x, cor = scale)` with
`variance="population"`; rotation matches `psych::principal`.

| Argument | What it is |
|---|---|
| `data` | DataFrame or 2-D array. Non-numeric columns are left out (and named in the reading) unless `columns` is given. |
| `scale` | `True` (default): scale each variable to standard deviation 1, i.e. PCA of the correlation matrix. `False`: centre only (covariance matrix); use it only when all variables share one unit and their size matters. |
| `n_components` | Components kept for the reading, communalities, rotation, T2 and Q. `None`: Kaiser rule (eigenvalue above 1; above the mean eigenvalue when `scale=False`), at least 1. A whole number: that many. A float between 0 and 1: the fewest components reaching that share of variance. All components are always in the tables. |
| `columns` | List of columns to analyse. |
| `variance` | `"sample"` (divisor n - 1, as `prcomp` and SPSS) or `"population"` (divisor n, as `princomp`). |
| `labels` | Row labels: a column name or a sequence. Default: a text column whose values are all different, else the index. |
| `rotation` | `"none"`, `"varimax"` (uncorrelated components) or `"promax"` (correlated components, power 4). Needs `scale=True`; skipped when only one component is kept. |

Returns a `PCAResult`.

Errors: `KeyError` (a named column does not exist; the message lists those that do, or `labels` names a
missing column); `TypeError` (a named column is not numeric); `ValueError` (fewer than 2 numeric variables,
fewer than 3 complete rows, a constant variable, `n_components` out of range or of the wrong type, a bad
`variance` or `rotation`, rotation with `scale=False`, `labels` of the wrong length).

### `PCAResult`

| Attribute | What it holds |
|---|---|
| `variables`, `n_variables`, `n_obs` | Variables analysed and rows used. |
| `scale`, `variance`, `rotation` | The options used (`rotation` is `"none"` when it was skipped). |
| `n_components`, `rule` | Components kept and how: `"kaiser"`, `"given"` or `"variance"`. |
| `sdev`, `eigenvalues` | Standard deviation and variance of each component (R's `sdev` and `sdev^2`). |
| `explained` | Per component: `eigenvalue`, `% variance`, `cumulative %`, `broken-stick %` and `kaiser` (passes the Kaiser rule). This is the scree data. |
| `kaiser_n`, `broken_stick_n`, `variance_n` | Components kept by the Kaiser rule, the broken-stick rule, and (dict with keys 70, 80, 90) to reach that % of variance. |
| `loadings` | Eigenvectors, variables by components (R's `rotation`). |
| `scores` | Component scores, rows by components (R's `x`). |
| `correlations` | Correlation of each variable with each component (SPSS "component matrix"; factoextra's `coord` for scaled PCA). |
| `cos2`, `contributions` | Squared correlations, and % contribution of each variable to each component (factoextra's `cos2` and `contrib`). |
| `communalities` | Share of each variable's variance carried by the kept components (after rotation for promax: diag(L Phi L')). |
| `rotated_loadings`, `rotation_matrix`, `rotated_scores`, `rotated_variance`, `component_correlations` | With a rotation: loadings RC1, RC2, ... (pattern loadings for promax), the rotation matrix, regression-method scores, sum of squared loadings with % and cumulative %, and the correlations of promax components (`None` for varimax). `None` without rotation. |
| `t2`, `q` | Hotelling T2 and Q residual of each row for the kept components. |
| `means`, `scales` | Centring and scaling used (`scales` are 1 when `scale=False`). |
| `limits` | Dict with `T2_95`, `T2_99`, `Q_95`, `Q_99`. |
| `dropped_rows`, `skipped_columns` | Rows left out for missing values; non-numeric columns left out. |

| Method | What it does |
|---|---|
| `explain(level=None, language=None)` | The reading and every check in full (`language="id"` for Bahasa Indonesia). Same as `str(fit)`. |
| `summary(language=None)` | The reading with one line per check. |
| `report(alpha=0.05, checks=True)` | The `MethodReport` (same as `pm.explain(fit)`); `report().tables` holds every table. `ValueError` for a bad `alpha`. |
| `to_markdown(level=None, language=None)`, `_repr_html_()` | Markdown and notebook output. |
| `write_up(language=None)` | A methods-and-results paragraph. |
| `transform(new_data)` | Scores of new rows (DataFrame with the same columns, or an array). `KeyError` for missing columns, `ValueError` for the wrong number of columns. |
| `n_for_variance(share)` | Fewest components reaching `share` (0 to 1) of the variance. `ValueError` outside (0, 1]. |
| `outliers()` | DataFrame with `T2`, `Q`, `T2_over_99`, `Q_over_99`. |
| `bootstrap(n_boot=1000, seed=None, level=0.95)` | Percentile bootstrap intervals for each eigenvalue, % variance and cumulative %. `ValueError` if `n_boot < 50` or `level` is not in (0, 1). |
| `plot(kind="scree", components=(1, 2), ax=None)` | `kind`: `"scree"`, `"biplot"`, `"scores"`, `"loadings"` (correlation circle), `"outliers"`. Returns a matplotlib Axes. `ValueError` for an unknown kind or components. |

Checks in the reading (keys, for `pm.advise`): `pca_retain` (do the retention rules agree), `pca_variance`
(at least 70% of variance kept), `pca_sample_size` (at least 50 rows and 5 per variable),
`pca_communality` (every communality at least 0.5), `pca_scaling`, `pca_outliers`.

## `pcr(formula_or_y, data=None, X=None, *, n_components=None, scale=True, cv=10, seed=None, segments="random", select="onesigma", max_components=None, labels=None, nperm=999, randomization_alpha=0.01)`

Principal component regression. Matches R's `pls::pcr` (algorithm `svdpc`). Returns a `PCRResult`.

## `pls_regression(formula_or_y, data=None, X=None, *, n_components=None, scale=True, cv=10, seed=None, segments="random", select="onesigma", algorithm="kernel", max_components=None, labels=None, nperm=999, randomization_alpha=0.01)`

PLS regression with one outcome (PLS1) or several (PLS2). Matches R's `pls::plsr`. Returns a
`PLSRegressionResult`. This is PLS regression, not PLS-SEM.

| Argument | What it is |
|---|---|
| `formula_or_y` | A formula with `data`: `"y ~ x1 + x2"`, `"y ~ ."` (all other numeric columns), `"y ~ . - id"`, `"y1 + y2 ~ x1 + x2"` or `"cbind(y1, y2) ~ ..."` (several outcomes). Only plain column names (backticks allowed for odd names); no `log(x)` or interactions. Or an outcome column name (or list) with `data`. Or outcome values (Series, DataFrame, array) with `X`. |
| `data` | DataFrame for a formula or names. |
| `X` | Predictors: values (DataFrame or array), or a list of column names in `data`. With an outcome name and no `X`, all other numeric columns are used. |
| `n_components` | Components used for coefficients, predictions, VIP, T2 and Q. `None`: chosen by cross-validation with `select`. |
| `scale` | Scale each predictor to standard deviation 1 (default `True`; R's default is `FALSE`). Outcomes are never scaled, as in R. |
| `cv` | Number of folds (2 to n), `"loo"` (leave-one-out), one fold label per row, or `None` (no cross-validation; `n_components` is then required). `cv=n` equals `"loo"`. |
| `seed` | Seed for random folds and the randomization test. Without it, random folds differ each run (the reading says so). |
| `segments` | `"random"`, `"consecutive"` or `"interleaved"` folds, laid out as R's `cvsegments` (random folds use numpy's generator, so they differ from R's). |
| `select` | `"onesigma"` (default; fewest components within one standard error of the lowest CV error), `"min"` (lowest CV error) or `"randomization"` (van der Voet's test; R's `selectNcomp`). With several outcomes the largest pick over the outcomes is used. If 0 components is picked, 1 is used and the check says so. |
| `algorithm` | `pls_regression` only: `"kernel"` (R's default `kernelpls`), `"nipals"` (R's `oscorespls`; same coefficients as kernel) or `"simpls"` (R's `simpls`, de Jong 1993; same as the others for one outcome, slightly different with several; no loading weights, so no VIP and no VIP check). |
| `max_components` | Largest number of components fitted and cross-validated. Default: the smallest of rows - 1, predictors and 30. Cross-validation may lower it (each training part needs more rows than components), as in R. |
| `labels` | Row labels (a column name or values) for naming unusual rows. |
| `nperm`, `randomization_alpha` | Sign flips and significance level of the randomization test (R's defaults 999 and 0.01). |

Errors: `KeyError` (a column in the formula, outcome names or `X` is not in the data; the message lists the
columns that exist); `TypeError` (a non-numeric outcome or predictor; `X` given as values with an outcome
name); `ValueError` (formula without exactly one `~` or with transformations, no data for a formula, no
predictors, outcome and `X` of different lengths, a column that is both outcome and predictor, a constant
column, fewer than 4 complete rows, `n_components` or `max_components` outside 1 to min(n - 1, p), more
components than cross-validation can check, `cv=None` without `n_components`, a bad `cv`, `segments`,
`select`, `algorithm`, `nperm` or `randomization_alpha`).

### `PCRResult` and `PLSRegressionResult`

Both are `ComponentRegressionResult` objects.

| Attribute | What it holds |
|---|---|
| `kind`, `method` | `"pcr"` or `"pls"`; R's algorithm name `"svdpc"`, `"kernelpls"`, `"oscorespls"` or `"simpls"`. |
| `outcomes`, `predictors`, `n_predictors`, `n_obs`, `formula` | What was modelled. |
| `n_components`, `max_components` | Components used, and fitted. |
| `scale`, `cv`, `select`, `seed` | The options used (`cv` as text, e.g. `"10-fold (random)"`; `select` is `"given"` when you set `n_components`). |
| `ncomp_min`, `ncomp_onesigma`, `ncomp_randomization` | Dict per outcome (None without CV). |
| `randomization_pvalues` | Dict per outcome: p-value of each smaller model against the best one. |
| `cv_selected` | The raw pick of the selection rule (may be 0). |
| `validation` | One row per outcome and number of components (0 = the mean only): `rmsep_train`, `rmsep_cv`, `rmsep_adjcv`, `rmsep_cv_se` (standard error used by the one-sigma rule), `r2_train`, `q2`. R's `RMSEP(m, "train"/"CV"/"adjCV")` and `R2(m, "train"/"CV")`. |
| `explained` | Per component: `X %`, `X cumulative %` (R's `explvar`), `<outcome> %` and `<outcome> cumulative %` (100 x fitted R2). |
| `x_loadings`, `x_scores`, `y_loadings`, `projection` | R's `loadings`, `scores`, `Yloadings` and `projection`. |
| `weights`, `y_scores` | R's `loading.weights` and `Yscores` (PLS only; `weights` is `None` for PCR and SIMPLS, `y_scores` is `None` for PCR). With SIMPLS the scores have length 1, as in R. |
| `x_means`, `x_scales`, `y_means` | Centring and scaling of the predictors on their original units, and outcome means. |
| `vif`, `condition_number` | Overlap between the predictors (`vif` is `None` when n <= p + 1). |
| `vip` | VIP with the chosen number of components (PLS only; `None` for PCR). |
| `intercept` | Intercept(s) with the chosen number of components. |
| `has_cv` | Whether cross-validation was run. |
| `dropped_rows`, `skipped_columns` | Rows left out for missing values; non-numeric columns left out. |

| Method | What it does |
|---|---|
| `coefficients(n_components=None, scale="original")` | `"original"`: intercept and coefficients per unit of each predictor (use to predict). `"standardized"`: per SD of each predictor (R's `coef()` with `scale = TRUE`). `"beta"`: per SD of predictor and outcome. `ValueError` for a bad `scale` or number. |
| `coefficient_path(outcome=None, scale="original")` | Predictors by 1, 2, ... components. `KeyError` for an unknown outcome. |
| `r2(n)`, `q2(n)`, `rmsep(n, estimate="CV")` | Per outcome; `estimate` is `"train"`, `"CV"` or `"adjCV"`. |
| `fitted_values(n)`, `residuals(n)`, `cv_predictions(n)` | DataFrames; `cv_predictions` raises `ValueError` without CV. |
| `predict(new_data, n_components=None)` | Series (one outcome) or DataFrame. `KeyError` for missing columns, `ValueError` for the wrong number. |
| `transform(new_data, n_components=None)` | Component scores of new rows (R's `predict(type = "scores")`). |
| `vip_scores(n_components=None)` | VIP over all outcomes (plsVarSel's formula). `ValueError` for PCR and SIMPLS. |
| `jackknife(n_components=None, level=0.95)` | Per predictor (and outcome): `estimate`, `std_error`, `t`, `df`, `p_value`, `ci_low`, `ci_high` (R's `jack.test`; coefficients on the original units). `ValueError` without CV or for a bad `level`. |
| `outliers(n)`, `limits(n)` | T2 and Q per row with 99% flags; the 95% and 99% limits. |
| `explain`, `summary`, `report`, `to_markdown`, `write_up`, `_repr_html_` | As for `PCAResult`. |
| `plot(kind="cv", outcome=None, components=(1, 2), ax=None)` | `kind`: `"cv"`, `"predicted"`, `"coefficients"`, `"vip"` (PLS), `"variance"`, `"scores"`, `"loadings"`, `"outliers"`. `ValueError` for an unknown kind, components out of range, or `"cv"` without CV. |

Checks in the reading (keys): `comp_why` (overlap between predictors: VIF, condition number, n vs p),
`comp_ncomp` (components chosen, CV minimum vs one-sigma, flat curve), `comp_q2` (prediction quality),
`comp_overfit` (gap between fitted R2 and Q2), `pcr_interpret` (PCR only: useful components left out),
`pls_vip` (PLS with loading weights only: importance of predictors), `comp_scaling`, `comp_outliers`.

## Advice

`pm.advise(fit)` weighs the checks in the family `"components"` and returns at most one decision, picking the
most pressing dilemma: how many principal components to keep (Kaiser, broken stick or variance target);
weak or overfitted prediction (fewer components, the other method, or ridge regression); CV minimum or the
one-sigma rule; unusual rows; PCR, PLS, ridge or ordinary regression when predictors hardly overlap; PCR,
PLS or ridge when PCR leaves a useful component out; keep or drop low-VIP predictors. Other points are
listed under "Also note".

## Datasets

`pm.datasets.load("usarrests")`, `"mtcars"`, `"yarn"` and `"oliveoil"`; see `pm.datasets.describe(name)`.
