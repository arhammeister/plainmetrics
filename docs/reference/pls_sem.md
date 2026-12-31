# Reference: PLS-SEM

Recipes: [how-to](../how-to/pls_sem.md). Background and thresholds:
[explanation](../explanation/pls_sem.md). Bahasa Indonesia:
[tutorial](../id/pls_sem.md).

## `pls_sem(data, measurement, structural=None, *, weighting="path", bootstrap=5000, ci=0.95, seed=None, max_iter=300, tol=1e-7, missing="mean")`

Fits a PLS-SEM model (composite-based PLS path modelling, as R seminr's
`estimate_pls` with `composite()` constructs and the PLS-SEM primer of Hair et
al., 2022) and returns a `PLSSEMResult`.

| Argument | What it is |
|---|---|
| `data` | A pandas DataFrame, one row per respondent, one column per indicator. Indicator columns must be numeric. |
| `measurement` | The measurement (outer) model. Text: one construct per line or separated by `;`, `#` starts a comment. `A =~ x1 + x2` is reflective (mode A, correlation weights), `A <~ x1 + x2` formative (mode B, regression weights), `A =~ x1` a single-item construct, `H =~ A + B` a higher-order construct built from constructs `A` and `B` (`<~` for a formative one). The text may also hold the `~` lines of the structural model. Dict: `{"A": ["x1", "x2"], "F": {"items": ["f1", "f2"], "mode": "B"}, "S": "s1"}`; `mode` is `"A"`/`"reflective"` or `"B"`/`"formative"` (default `"A"`). |
| `structural` | The paths: text such as `"Y ~ A + B"` (several lines or `;`), a dict `{"Y": ["A", "B"]}`, a list of `(from, to)` pairs, or `None` when `measurement` holds the `~` lines. Repeated paths are kept once. A predictor written `A:B` (or `A*B`) is the interaction of constructs `A` and `B` (moderation, two-stage approach); it is named `A*B` in every table. |
| `weighting` | Inner weighting scheme: `"path"` (default, as seminr and SmartPLS), `"factor"` (alias `"factorial"`) or `"centroid"`. |
| `bootstrap` | Number of bootstrap resamples (default 5000). `0` skips the bootstrap (no SE, t, p or intervals). Between 1 and 49 is refused as too few. |
| `ci` | Coverage of the two-sided percentile intervals (default 0.95). |
| `seed` | Seed of the bootstrap's random numbers, so results can be repeated. |
| `max_iter` | Maximum iterations of the PLS algorithm (default 300). |
| `tol` | Stop when the sum of absolute changes of the outer weights is below this (default `1e-7`, seminr's `stopCriterion = 7`). |
| `missing` | `"mean"` (default): replace missing answers by the item mean, within each bootstrap resample too (seminr `mean_replacement`). `"drop"`: drop rows with any missing indicator. `"raise"`: raise an error that lists the indicators with missing values. |

Constructs defined in the measurement model but used in no path are left out
and listed in `unused_constructs`.

### Errors

| Error | When |
|---|---|
| `TypeError` | `data` is not a DataFrame; an indicator column is not numeric (named in the message); `measurement` or `structural` has the wrong type. |
| `KeyError` | An indicator is not a column of `data` (the message lists the missing names and the columns that exist). |
| `ValueError` | A line cannot be read; a name is not valid; a construct is defined twice; the structural model uses an undefined construct (the message lists the defined ones); there are no paths; a path points a construct at itself; the model has a loop; an indicator is used by two constructs; a higher-order construct mixes constructs and columns, has fewer than two lower-order constructs, is built from another higher-order construct, or its lower-order constructs appear in paths or clash with column names; an argument is out of range; an indicator has no answers or the same value for everyone; a formative construct has perfectly collinear items; an interaction is an outcome, is not two-way, uses an undefined construct or a construct with no path of its own, or its product column name exists in the data; higher-order constructs and interactions are combined; fewer than 3 rows; the model cannot be estimated; fewer than 2 bootstrap resamples could be estimated. |

## `PLSSEMResult`

| Attribute | What it holds |
|---|---|
| `constructs`, `items`, `modes`, `structural` | The model: construct names, their indicators, `"A"`/`"B"`/`"single"`, and the paths as `(from, to)`. |
| `nobs`, `n_dropped`, `missing`, `missing_counts` | Rows used, rows dropped (`missing="drop"`), the missing-data option and missing answers per indicator. |
| `weighting`, `iterations`, `converged`, `max_iter`, `tol` | Algorithm settings and outcome (iterations counted as seminr does). |
| `loadings`, `weights` | Outer loadings and outer weights, items by constructs, 0 where an item does not belong (as seminr). |
| `outer` | One row per indicator: `construct`, `item`, `mode`, `loading`, `weight`, `indicator_reliability` (loading squared), `vif` (among the items of its construct); with the bootstrap also `loading_se`, `loading_t`, `loading_p`, `loading_p_boot`, `loading_ci_low`, `loading_ci_high` and the same for `weight_`. |
| `reliability` | Per construct: `mode`, `n_items`, `alpha` (Cronbach's alpha of the standardized items), `rho_a` (Dijkstra-Henseler), `rho_c` (composite reliability), `ave`. Single items show 1; formative constructs show NaN. |
| `cross_loadings` | Correlation of every indicator with every construct score. |
| `construct_correlations` | Correlations of the construct scores. |
| `fornell_larcker` | Square root of AVE on the diagonal, correlations below it, NaN above. |
| `htmt` | Heterotrait-monotrait ratio (absolute correlations, as seminr), lower triangle, all constructs. |
| `htmt_ci` | With the bootstrap: `construct_1`, `construct_2`, `htmt`, `boot_mean`, `se`, `ci_low`, `ci_high`, `upper_95` (the 95th percentile, the one-sided 95% upper bound). `None` without the bootstrap. |
| `paths` | One row per path: `from`, `to`, `estimate`, `f2` (NaN for the parts of an interaction term, as in seminr); with the bootstrap also `boot_mean`, `se`, `t`, `p`, `p_boot`, `ci_low`, `ci_high`, `significant`. |
| `path_matrix` | Path coefficients, from (rows) by to (columns). |
| `r2` | Per endogenous construct: `r2`, `adj_r2`, `n_predictors`, `aic`, `bic` (seminr's formulas). |
| `inner_vif` | `outcome`, `predictor`, `vif` (NaN for a single predictor). |
| `total_effects`, `total_indirect` | `from`, `to`, `estimate` (+ bootstrap columns). |
| `indirect_effects` | Every specific indirect effect: `effect` (the chain), `from`, `through`, `to`, `estimate`; with the bootstrap also `boot_mean`, `se`, `t`, `p`, `p_boot`, `ci_low`, `ci_high`, `significant`, `mediation`. |
| `scores` | Standardized construct scores. |
| `min_sample` | `detectable_path` (2.486 / sqrt(n)), `weakest_path`, `weakest_estimate`, `n_min_for_0.10`, `n_min_for_0.20` (Kock & Hadaya, 2018), `ten_times_rule`, `nobs`. |
| `ci`, `seed`, `n_boot`, `n_boot_failed`, `boot` | Bootstrap settings, resamples used and dropped, and the raw draws. |
| `unused_constructs` | Defined constructs that are in no path. |
| `hoc`, `first_stage` | Higher-order constructs with their lower-order constructs, and the first-stage model (a `PLSSEMResult`), or `{}` and `None`. |
| `interactions`, `simple_slopes` | Interaction terms (`"A*B"` -> `(A, B)`), and per interaction and outcome the slope of `A` at the moderator's mean and +/- 1 SD (`interaction`, `predictor`, `moderator`, `outcome`, `moderator_sd`, `slope`, and `ci_low`/`ci_high` with the bootstrap). Slope = path of `A` + path of `A*B` x level. |
| `prediction` | The `PLSPredictResult` of the last `plspredict()` call, or `None`. |

The columns of the bootstrap: `se` is the standard deviation of the bootstrap
estimates; `t` = estimate / `se`; `p` is two-sided from `t` with the normal
curve; `p_boot` is 2 x the smaller share of resamples at or below 0 and above
0 (seminr); `ci_low`/`ci_high` are percentiles (R's default quantile, type 7);
`significant` means the interval leaves out 0.

| Property / method | What it does |
|---|---|
| `reflective`, `formative`, `endogenous`, `bootstrapped` | Lists of constructs, and whether the bootstrap ran. |
| `tables`, `table(name)` | Every table by name (`KeyError` lists the names). |
| `report(checks=True)` | The `MethodReport` (sections, tables and checks). `pm.explain(fit)` returns the same. |
| `explain(level=None, language=None)`, `str(fit)` | The full reading with every check explained. |
| `summary(language=None)` | The reading with one line per check. |
| `to_markdown(level=None, language=None)`, `_repr_html_()` | For notebooks and reports. |
| `write_up(language=None)` | A methods-and-results paragraph (English or `"id"`). |
| `plot(kind="paths", ax=None, figsize=None)` | `"paths"`, `"loadings"`, `"weights"`, `"htmt"` or `"slopes"` (simple slopes of a moderation); returns a matplotlib Figure. `ValueError` for another kind, or `"slopes"` without an interaction. |
| `plspredict(folds=10, repeats=10, seed=None, technique="DA")` | PLSpredict, see below. |

## `PLSSEMResult.plspredict(folds=10, repeats=10, seed=None, technique="DA")`

Cross-validated predictions of every indicator of every endogenous construct
(Shmueli et al., 2016; 2019), computed as seminr's `predict_pls`. Returns a
`PLSPredictResult` and stores it as `fit.prediction`, so the reading and the
checks include it.

| Argument | What it is |
|---|---|
| `folds` | Number of folds (2 to n), or `None` for leave-one-out (then `repeats` is ignored). |
| `repeats` | Random repetitions of the k-fold split; predictions are averaged over them. |
| `seed` | Seed of the random splits. |
| `technique` | `"DA"`: predict each construct from its direct antecedents (seminr default). `"EA"`: from the exogenous constructs only, through the model. The LM benchmark regresses the indicators on the indicators of the same antecedents. |

Errors: `ValueError` for folds outside 2..n, repeats below 1, an unknown
technique, a fold that cannot be estimated, a model with higher-order
constructs (no published solution; use `fit.first_stage.plspredict()`) or a
model with interaction terms (run it on the main-effects model).

### `PLSPredictResult`

| Attribute | What it holds |
|---|---|
| `metrics` | Per indicator: `construct`, `q2_predict` (1 - SSE of PLS / SSE of the training-sample mean), `rmse_pls`, `rmse_lm`, `mae_pls`, `mae_lm`, `pls_lower_rmse`, `pls_lower_mae`, `error_skew`. |
| `power` | Per endogenous construct: `n_items`, `pls_better_rmse`, `pls_better_mae`, `min_q2_predict`, `verdict` (`"high"`, `"medium"`, `"low"`, `"none"` or `"no_relevance"`). |
| `predictions` | Averaged out-of-sample PLS predictions of each indicator. |
| `folds`, `repeats`, `technique`, `seed` | The settings used. |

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

## Checks

Each check is a `Result` with `key`, `problem` (`True` = problem, `False` =
fine, `None` = worth a look), `verdict`, `meaning`, `next_step` and
`details`, in English and Bahasa Indonesia. `pm.advise(fit)` weighs them in
the advice family `"pls_sem"`.

| Key | What it checks | Thresholds |
|---|---|---|
| `pls_convergence` | The algorithm settled within `max_iter`. | |
| `pls_sample_size` | Smallest path detectable with 80% power at 5% (inverse square root method). | 2.486 / sqrt(n) |
| `pls_loadings` | Reflective loadings. | 0.708; below 0.40 remove |
| `pls_reliability` | Alpha, rho_A and rho_C of reflective constructs. | 0.70 to 0.95 |
| `pls_ave` | Average variance extracted. | 0.50 |
| `pls_htmt` | HTMT of reflective and single-item constructs (bootstrap upper bound when available). | 0.85 / 0.90 |
| `pls_fornell_larcker` | Square root of AVE above the correlations. | |
| `pls_cross_loadings` | Each item highest on its own construct. | |
| `pls_outer_vif` | Collinearity of formative items. | 3 / 5 |
| `pls_formative_weights` | Formative weights significant, or loading of 0.50 or more. | 0.50 |
| `pls_inner_vif` | Collinearity of predictors in the structural model. | 3 / 5 |
| `pls_paths` | Which paths are significant (bootstrap interval). | |
| `pls_r2` | R-squared of each endogenous construct. | 0.25 / 0.50 / 0.75 |
| `pls_f2` | Effect sizes. | 0.02 / 0.15 / 0.35 |
| `pls_indirect` | Specific indirect effects and type of mediation. | |
| `pls_predict` | PLSpredict (after `plspredict()`). | Q2_predict > 0; RMSE vs LM |
| `pls_hoc_first_stage` | Measurement of the lower-order constructs (higher-order models). | as above |
| `pls_moderation` | Interaction paths, their f-squared and the simple slopes. | f-squared 0.005 / 0.01 / 0.025 |

## Datasets

- `pm.datasets.load("corp_rep")`: corporate reputation survey (344 rows), the
  running example of Hair et al. (2022); missing answers are empty cells.
- `pm.datasets.load("mobi")`: ECSI mobile phone customer satisfaction survey
  (250 rows; Tenenhaus et al., 2005).

`pm.datasets.describe(name)` gives the source and the meaning of every column.

## Added in 0.5.0

| Method | Returns |
|---|---|
| `fit.fit_indices()` | `MsgResult`; `details["table"]`: `srmr` and `d_uls` for the `saturated` and `estimated` model (cSEM `calculateSRMR`, `calculateDL`; reflective constructs as common factors, formative blocks as observed). Not for higher-order or interaction models. |
| `fit.blindfolding(omission=7, by="data points")` | `MsgResult`; `details["table"]` (also `fit.q2`): `q2`, `sse`, `sso`, `relevance` per reflective endogenous construct. `by="cases"` hides whole rows. Matches semPLS `qSquared(impfun = meanrep)`. |
| `fit.bca(ci=None)` | `MsgResult`; adds `bca_low`, `bca_high`, `bca_significant` to the paths, total and indirect effects (`fit.bca_paths`, `fit.bca_total`, `fit.bca_indirect`). Needs the bootstrap; one jackknife refit per case. |
