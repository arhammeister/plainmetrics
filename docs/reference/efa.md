# Reference: exploratory factor analysis

All functions live in `plainmetrics.efa` and are exported as `pm.efa`,
`pm.kmo`, `pm.bartlett_sphericity`, `pm.parallel_analysis` and `pm.map_test`.
Recipes: [how-to](../how-to/efa.md). Background and thresholds:
[explanation](../explanation/efa.md).

Every function accepts either raw answers (a pandas DataFrame or 2-D array, one
column per item, one row per person) or a correlation matrix (a square
DataFrame whose index equals its columns, a square symmetric array, or a table
with one text column of names, as `pm.datasets.load("harman74")` gives). A
covariance matrix is turned into correlations.

## `efa(data, n_factors=None, *, method="minres", rotation="oblimin", n_obs=None, correlation="pearson", missing="pairwise", scores="regression", columns=None, cut=0.3, n_iter=20, seed=1, max_iter=50)`

Runs an exploratory factor analysis and returns an `EFAResult`.

| Argument | What it is |
|---|---|
| `data` | Raw answers or a correlation/covariance matrix. |
| `n_factors` | Number of factors. `None` (default): the number suggested by parallel analysis (at least 1). Must leave non-negative degrees of freedom. |
| `method` | Extraction: `"minres"` (minimum residual, default as in psych), `"uls"` (unweighted least squares; same solution as minres), `"ml"` (maximum likelihood), `"pa"` (iterated principal axis). Case does not matter. |
| `rotation` | Oblique: `"oblimin"` (= `"quartimin"`, default), `"promax"` (Kaiser-normalised, power 4, as psych), `"geomin"` (= `"geominQ"`, delta 0.01). Orthogonal: `"varimax"` (Kaiser-normalised, as `stats::varimax`), `"quartimax"`, `"geominT"`. `"none"` or `None`: unrotated. One factor is never rotated. |
| `n_obs` | Number of people behind a matrix. Needed for chi-square, TLI, RMSEA, BIC, Bartlett's test and parallel analysis. Ignored (with a note) for raw data. |
| `correlation` | `"pearson"` (default) or `"spearman"`. Ignored for a matrix. `"polychoric"` is not available (see Gaps in the explanation). |
| `missing` | `"pairwise"` (default: each correlation uses everyone who answered both items, as psych) or `"listwise"` (only people who answered every item). |
| `scores` | `"regression"` (Thurstone, default), `"bartlett"`, `"tenberge"`, or `None`. Needs raw data. |
| `columns` | The item columns to use. |
| `cut` | Loadings below this are hidden in the printed table; an item needs at least this loading to count towards a factor (items per factor, alpha). Default 0.3. |
| `n_iter`, `seed` | Random data sets and seed for the built-in parallel analysis. |
| `max_iter` | Iterations for principal axis factoring (psych's `max.iter`); convergence is reached when the sum of communalities changes by less than 0.001. |

**Errors.** `ValueError` for an unknown `method`, `rotation`, `scores`,
`correlation` or `missing`; fewer than 3 items; too many factors (the message
gives the largest allowed number); `n_factors` that is not a whole number of
at least 1; a matrix without `n_obs` when `n_factors=None`; `n_obs` below 3;
non-numeric columns (named); columns with the same value for everyone or fewer
than 3 answers (named); a pair of items whose correlation cannot be computed
(named); listwise deletion leaving fewer than 3 rows; `cut` outside [0, 1);
`n_iter` below 1. `KeyError` when a name in `columns` is not in the data (the
message lists the columns that exist). `TypeError` when `data` is not a
DataFrame or array.

## `EFAResult`

| Attribute | What it holds |
|---|---|
| `loadings` | Pattern loadings (items x factors). |
| `structure` | Structure loadings = pattern x factor correlations (equal to `loadings` for orthogonal rotations). |
| `phi` | Factor correlations (oblique rotations), else `None`. |
| `unrotated` | Loadings before rotation. |
| `communalities`, `uniquenesses`, `complexity` | h2, u2 = 1 - h2, and Hofmann's complexity per item. |
| `mean_complexity`, `hyperplane` | Mean item complexity, and the number of loadings below .15 per factor (psych's `hyperplane`). |
| `variance` | Rows `SS loadings`, `Proportion Var`, `Cumulative Var`, `Proportion Explained`, `Cumulative Proportion` (psych's `Vaccounted`). |
| `eigenvalues` | Eigenvalues of the correlation matrix (psych's `e.values`). |
| `reduced_eigenvalues` | Eigenvalues of the matrix with communalities on the diagonal (psych's `values`). |
| `fit` | Dict: `objective`, `chi_square`, `dof`, `p_value`, `empirical_chi_square`, `empirical_p`, `rmsr`, `crms`, `tli`, `rmsea`, `rmsea_lower`, `rmsea_upper` (90% interval), `bic`, `sabic`, `ebic`, `esabic`, `fit`, `fit_off`, `null_chi_square`, `null_dof`, `null_objective`, `harmonic_n`. NaN when not defined (no `n_obs`, or zero degrees of freedom). |
| `residuals` | Observed minus reproduced correlations. |
| `correlation` | The correlation matrix analysed. |
| `scores` | Factor scores (DataFrame, same index as the data for pairwise deletion; NaN for people who skipped an item, as psych) or `None`. |
| `score_method`, `score_weights` | The score method used and the weights applied to standardised answers. |
| `score_adequacy` | Per factor: `correlation_of_scores`, `multiple_R2`, `minimum_correlation` (2R2 - 1). |
| `reliability` | Per factor: `n_items`, `alpha_raw` (raw data only), `alpha_std`, `items`, `reversed`. |
| `kmo_value`, `msa` | Overall KMO and per-item MSA. |
| `bartlett` | Dict `chisq`, `df`, `p_value` (NaN without `n_obs`). |
| `parallel` | `ParallelResult` (or `None` without `n_obs`). |
| `map` | `MAPResult`. |
| `n_factors`, `n_factors_chosen_by` | The number fitted and `"parallel"` or `"user"`. |
| `method`, `rotation`, `correlation_type`, `missing`, `n_obs`, `n_rows`, `variables`, `cut` | The settings used. |
| `converged`, `rotation_converged`, `iterations` | Whether extraction and rotation settled, and the extraction iterations. |
| `smoothed` | Whether the correlation matrix had to be smoothed (not positive definite). |
| `checks` | The plain-language checks (list of `Result`). |
| `notes` | Notes as (English, Indonesian) pairs, for example rows dropped; printed under "Notes". |

| Method | What it does |
|---|---|
| `loadings_table(cut=None, sort=True)` | Loadings with `h2`, `u2`, `com`; values below `cut` as NaN; sorted by main factor. |
| `items_of(factor, cut=None)` | Items whose largest loading is on `factor` and at least `cut`. `KeyError` for an unknown factor. |
| `main_factor()` | Series: the factor with each item's largest absolute loading. |
| `fit_table()` | The fit statistics as a one-column table. |
| `scree_table()` | The parallel-analysis table (or the eigenvalues alone). |
| `explain(level=None, language=None)`, `summary(language=None)`, `to_markdown(...)`, `report()` | The plain reading (`print(fit)` = `explain()`), in `"en"` or `"id"`; `report()` returns a `MethodReport` whose `.tables` holds every table. |
| `write_up(language=None)` | A methods-and-results paragraph. |
| `plot(kind="scree", ax=None)` | `"scree"` or `"loadings"`; returns a matplotlib Axes. `ValueError` for another kind. |

`pm.explain(fit)` and `pm.advise(fit)` work on an `EFAResult`.

## Checks (`fit.checks`, weighed by `pm.advise`)

| Key | Flags a problem when |
|---|---|
| `efa_kmo` | KMO below .50 (unclear .50 to .59). |
| `efa_msa` | Any item MSA below .50. |
| `efa_bartlett` | Bartlett's test not significant at 0.05 (unclear without `n_obs`). |
| `efa_sample_size` | N below 100 or fewer than 5 people per item (unclear when N < 200 or fewer than 10 per item with mean communality below .50). |
| `efa_n_factors` | Unclear (a choice) when parallel analysis, the Kaiser rule, MAP and the fitted number do not all agree. |
| `efa_convergence` | Extraction or rotation did not converge. |
| `efa_heywood` | A communality of .995 or more. |
| `efa_weak_items` | Communality below .20 or largest loading below .40. |
| `efa_cross_loadings` | Two or more loadings of .32 or more (unclear when the top loading is at least .40 and the next within .20 of it). |
| `efa_few_items` | A factor with fewer than 3 items whose main loading is .40 or more. |
| `efa_rotation` | No rotation with 2+ factors, or an orthogonal rotation while an oblimin rotation of the same factors finds a correlation of .32 or more. |
| `efa_fit` | RMSR above .08 (unclear when RMSEA is above .08 or TLI below .90). Needs `n_obs` and degrees of freedom. |
| `efa_alpha` | Cronbach's alpha below .60 for a factor (unclear .60 to .69). |

## `kmo(data, *, columns=None, correlation="pearson", missing="pairwise")`

Returns a `Result` (key `efa_kmo`): `statistic` is the overall KMO;
`details["msa"]` (dict) and `details["msa_table"]` (DataFrame) hold each
item's MSA; `details["items"]` is the per-item check (`efa_msa`);
`details["smoothed"]` says whether the matrix had to be smoothed. Matches
`psych::KMO`.

## `bartlett_sphericity(data, n_obs=None, *, alpha=0.05, columns=None, correlation="pearson", missing="pairwise")`

Returns a `Result` (key `efa_bartlett`) with the chi-square, `p_value` and
`details["df"]`, as `psych::cortest.bartlett`. For a matrix without `n_obs`
the result says the test needs it. `ValueError` for `alpha` outside (0, 1).

## `parallel_analysis(data, n_obs=None, *, n_iter=20, seed=1, quantile=0.95, method="minres", resample=True, columns=None, correlation="pearson", missing="pairwise")`

Horn's parallel analysis as `psych::fa.parallel(fa="both")`. Returns a
`ParallelResult` with `table` (columns `pc_observed`, `pc_sim_mean`,
`pc_sim_q`, `fa_observed`, `fa_sim_mean`, `fa_sim_q`, and with raw data and
`resample=True` also `pc_resampled_q`, `fa_resampled_q`), `n_factors`,
`n_components`, `kaiser`, `n_iter`, `quantile`, `n_obs`, `seed`, `method`,
`resampled`, plus `check()`, `plot(ax=None)`, `explain()`, `summary()`.
Factor eigenvalues come from a one-factor fit, as psych. `ValueError` for
`n_iter` below 1, `quantile` outside (0, 1), or a matrix without `n_obs`.

## `map_test(data, max_factors=8, *, columns=None, correlation="pearson", missing="pairwise")`

Velicer's MAP test as `psych::VSS(x, n=8)$map`. Returns a `MAPResult` with
`table` (column `map`, one row per number of components, at most items - 1),
`n_factors` (the minimum), `step0` (average squared correlation before any
component is removed), `check()`, `explain()`, `summary()`. `ValueError` for
`max_factors` below 1.

## Datasets

- `pm.datasets.load("bfi")`: 25 Big Five items (A1-O5, answers 1-6) plus
  `gender`, `education`, `age`; 2,800 people (psych::bfi, SAPA project).
- `pm.datasets.load("harman74")`: correlation matrix of 24 ability tests,
  145 children (datasets::Harman74.cor); use `n_obs=145`.
