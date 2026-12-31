# Integration notes: `components` (PCA, PCR, PLS regression)

Branch `wt/components`. New files only:

- `src/plainmetrics/components.py` (public API, results, checks, advice, plots)
- `src/plainmetrics/_components_core.py` (numerics: prcomp/princomp, svdpc, kernelpls, oscorespls, simpls, cvsegments,
  mvrCv, selectNcomp, jackknife, VIP, varimax/promax, T2/Q limits)
- `tests/test_components.py`
- `src/plainmetrics/data/{usarrests,mtcars,yarn,oliveoil}.{csv,txt}`
- `examples/components_example.py`
- `docs/how-to/components.md`, `docs/reference/components.md`, `docs/explanation/components.md`, `docs/id/components.md`

## 1. Public names to export (`src/plainmetrics/__init__.py`)

```python
from .components import PCAResult, PCRResult, PLSRegressionResult, pca, pcr, pls_regression
```

Add to `__all__`: `"pca"`, `"pcr"`, `"pls_regression"`, `"PCAResult"`, `"PCRResult"`, `"PLSRegressionResult"`.

Importing the module also registers the advice family `"components"` (`register_advice`), adds its sources to
`_advice_core.SOURCES` and `_advice_core.CITE`, and its family title to `_advice_core.ISSUES` (all with
`setdefault`), so the import must stay in `__init__.py`.
`examples/components_example.py` imports from `plainmetrics.components` so it runs before and after the export;
the docs use `pm.pca`, `pm.pcr` and `pm.pls_regression` (they need the export above).

## 2. CHANGELOG ("Unreleased", Added)

- `pm.pca()`: principal component analysis explained in plain language (English and Bahasa Indonesia): eigenvalues, explained and cumulative variance, loadings, scores, correlations of variables with components, cos2, contributions, communalities, Kaiser, broken-stick and variance-target rules, scree plot, biplot; matches R's `prcomp` and `princomp`.
- `pm.pca(..., rotation="varimax" | "promax")`: rotated components with communalities, component correlations and scores, matching R's `psych::principal`.
- `pm.pcr()`: principal component regression with the number of components chosen by cross-validation (one-sigma rule, CV minimum or randomization test); matches R's `pls::pcr`.
- `pm.pls_regression()`: PLS regression for one or several outcomes (kernel, NIPALS or SIMPLS algorithm), with VIP scores; matches R's `pls::plsr` and `plsVarSel::VIP`. (This is PLS regression, not PLS-SEM.)
- PCR and PLS regression report coefficients for every number of components (original units, standardized and beta), RMSEP and R2 on the fitted data and by cross-validation (CV and adjCV), Q2, explained variance of X and of each outcome, loadings, weights and scores, and `predict()` / `transform()` for new data.
- `fit.jackknife()`: approximate standard errors, t, p-values and confidence intervals for PCR/PLS coefficients from the cross-validation models (Martens & Martens, 2000), matching R's `pls::jack.test`.
- `PCAResult.bootstrap()`: bootstrap confidence intervals for eigenvalues and shares of variance.
- Checks for PCA, PCR and PLS regression: why components (VIF, condition number, more predictors than rows), number of components and a flat CV curve, prediction quality (Q2), overfitting (R2 vs Q2), PCR components left out that matter for the outcome, low-VIP predictors, scaling, sample size, communalities, and unusual rows by Hotelling T2 and Q residuals (with chance-aware limits).
- `pm.advise()` on a PCA, PCR or PLS fit weighs the real dilemmas: how many components to keep (Kaiser, broken stick or variance target), CV minimum or one-sigma rule, PCR vs PLS vs ridge vs ordinary regression, keeping or dropping low-VIP predictors, weak or overfitted prediction, and unusual rows.
- Plots: scree, biplot, scores, loadings (correlation circle), T2-Q outlier map, CV RMSEP curve with one-standard-error bars, predicted vs observed, coefficients, VIP and explained variance.
- New example datasets: `usarrests`, `mtcars`, `yarn` (NIR spectra, more predictors than rows) and `oliveoil` (several outcomes).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - PCA, PCR and PLS regression: how-to/components.md
  - Reference:
      - PCA, PCR and PLS regression: reference/components.md
  - Explanation:
      - Principal components, PCR and PLS regression: explanation/components.md
  - Bahasa Indonesia:
      - PCA, PCR dan regresi PLS: id/components.md
```

## 4. README bullets and getting-started text

README bullets:

- **PCA** (`pm.pca`): summarise many related variables in a few components, with the Kaiser, broken-stick and variance rules, varimax/promax rotation, communalities and unusual rows, all explained in plain English or Bahasa Indonesia. Matches R's `prcomp` and `psych::principal`.
- **PCR and PLS regression** (`pm.pcr`, `pm.pls_regression`): predict from many overlapping predictors (or more predictors than rows), with the number of components chosen by cross-validation, Q2, VIP, jackknife p-values and `predict()`. Matches R's `pls` package.

Getting-started section (English):

> ### Summarise many variables, or predict from overlapping ones
>
> When several variables measure related things, `pm.pca()` turns them into a few components and tells you
> how many are worth keeping and what each one is made of:
>
> ```python
> import plainmetrics as pm
>
> arrests = pm.datasets.load("usarrests")
> fit = pm.pca(arrests)
> print(fit)  # how many components, what they are made of, unusual states
> pm.pca(arrests, n_components=2, rotation="varimax").rotated_loadings
> ```
>
> When predictors overlap so much that ordinary regression is unstable, or there are more predictors than
> rows, use PLS regression (or principal component regression). The number of components is chosen by
> cross-validation, and the reading tells you how well the model predicts new rows (Q2):
>
> ```python
> cars = pm.datasets.load("mtcars")
> fit = pm.pls_regression("mpg ~ cyl + disp + hp + drat + wt + qsec", data=cars, cv="loo")
> print(fit)
> fit.vip  # which predictors matter most
> print(pm.advise(fit))  # PCR or PLS? how many components? drop low-VIP predictors?
> ```
>
> See [PCA, PCR and PLS regression](how-to/components.md) for more recipes.

## 5. Wiring needed in shared files

None is required: `pm.explain(fit)` and `pm.advise(fit)` work through `fit._pm_report()` and
`register_advice("components", ...)`.

Notes for the integrator:

- **`CITE` must be filled too.** `Decision.explain()` prints short citations from `_advice_core.CITE[key]`
  and raises `KeyError` for a key that is only in `SOURCES`. This module adds its keys to both. The brief
  mentions only `SOURCES`, so other threads' advice may crash on `print(pm.advise(fit))`; worth checking at
  integration (one test of each module calling `str(pm.advise(fit))` catches it).
- **`ISSUES` must be filled too.** When a registered family has no decision, `DecisionReport.summary()`
  prints "No decision needed: ..." using `_advice_core.ISSUES[family]` and raises `KeyError` otherwise; also
  `Decision.text("title")` falls back to `ISSUES` when no `title_msg` is given. This module adds
  `ISSUES["components"]`. Other 0.4.0 families need the same (or a fallback in `_clear_line`, e.g.
  `ISSUES.get(c, (c, c))`), which I would suggest adding to `_advice_core.py` at integration.
- Check statistic names were chosen to read the same in both languages (`k` is not used; names are like
  `"VIF (max)"`, `"T2 (max)"`, `"Q2"`, `"R2 - Q2"`, `"SD max/min"`, `"eigenvalue (last kept)"`,
  `"RMSEP (CV)"`, `"h2 (min)"`, `"n/p"`, `"|r| (max, left out)"`), so no `_i18n` entries are needed. If you
  prefer Indonesian labels, add them to the label catalogue: `"eigenvalue (last kept)": "eigenvalue (terakhir
  dipertahankan)"`, `"SD max/min": "SD maks/min"`, `"|r| (max, left out)": "|r| (maks, tidak dipakai)"`,
  `"|r| (max, kept)": "|r| (maks, dipakai)"`.
- **Datasets that other threads may also ship:** `usarrests` and `mtcars` are common choices for cluster
  analysis and EFA. If another branch adds a file with the same name, keep one copy (both are exported from
  R 4.3.3 with `write.csv`, row names in the first column named `state` / `model`) and merge the `.txt`
  descriptions.
- PLS-SEM is a separate thread; the module docstring and docs say clearly that this is PLS regression.

## 6. Datasets added

| Name | Rows x columns | Source |
|---|---|---|
| `usarrests` | 50 x 5 | R `datasets::USArrests` (McNeil, 1977), exported from R 4.3.3; column `state` holds the row names. |
| `mtcars` | 32 x 12 | R `datasets::mtcars` (Henderson & Velleman, 1981; Motor Trend 1974); column `model` holds the row names. |
| `yarn` | 28 x 270 | R package `pls` 2.8-3, `yarn` (Swierenga et al., 1999): `density`, `train` (TRUE/FALSE), `NIR1`..`NIR268`. 58 KB. |
| `oliveoil` | 16 x 12 | R package `pls` 2.8-3, `oliveoil` (Massart et al., 1998, Tables 35.1 and 35.4): `sample`, 5 chemical and 6 sensory columns. |

## 7. Reference checks

All R numbers come from R 4.3.3 run on the shipped CSV files (so both sides see identical data); the R code
is in the docstring of `tests/test_components.py` and next to each reference block. Tolerance 1e-6 absolute
for every deterministic number (observed differences are 1e-12 to 1e-15); component signs are aligned before
comparing (the sign of a component is arbitrary).

| What | Reference | Our value vs reference | Tolerance |
|---|---|---|---|
| PCA scaled: sdev (4), rotation (16), scores of 5 rows (20), % variance | `prcomp(USArrests, scale. = TRUE)` | max diff 7e-15 | 1e-6 |
| PCA covariance: sdev, rotation, `cor(us, x)` | `prcomp(USArrests)` | 6e-14 | 1e-9 (sdev), 1e-6 |
| PCA population divisor: sdev, scores of 5 rows, correlation and covariance | `princomp(us, cor = TRUE)`, `princomp(us)` | 3e-13 | 1e-9 |
| Correlations (coord), cos2, contrib | `factoextra::get_pca_var(prcomp(us, scale. = TRUE))` | < 1e-14 | 1e-6 |
| Varimax loadings, communalities, scores, SS loadings (2 and 3 components); promax pattern loadings, Phi, scores, communalities | `psych::principal(us, nfactors, rotate = ...)` (psych 2.4.1); `stats::varimax`, `stats::promax` | < 7e-15 | 1e-6 |
| Unrotated loadings and communalities | `psych::principal(us, 2, rotate = "none")` | 3e-15 | 1e-6 |
| PLS (yarn, 21 rows x 268 predictors), unscaled and scaled, LOO, 5 consecutive and 4 interleaved folds, kernel and NIPALS: coefficients for 1..6 components (9 rows + column sums of all 268), R2 train and CV, RMSEP train, CV and adjCV (0..6 components), explvar, scores, loadings, loading weights, Y loadings, CV predictions, one-sigma choice, VIP (1 and 3 components) | `plsr(density ~ NIR, ncomp = 6, ..., validation = "LOO"/"CV")`, `selectNcomp(m, "onesigma")`, `plsVarSel::VIP` (0.10.0 source) | coefficients 7e-12, others < 5e-13 | 1e-6 |
| PCR (yarn), scaled LOO and unscaled 7 consecutive folds, 10 components: same list without weights/VIP | `pcr(density ~ NIR, ncomp = 10, ...)` | 5e-12 | 1e-6 |
| Predictions and scores of the 7 test yarns | `predict(m, ncomp = 3, newdata = ...)`, `type = "scores"`; PCR `ncomp = 4` | < 1e-12 | 1e-6 |
| PLS2 (oliveoil, 6 outcomes), kernel and NIPALS, LOO: coefficients (2 and 4 components), R2 train and CV, RMSEP CV and adjCV for every outcome, explvar, scores, weights, Y loadings, VIP | `plsr(sensory ~ chemical, scale = TRUE, validation = "LOO", method = ...)` | < 1e-12 | 1e-6 |
| mtcars PLS, 4 interleaved folds: coefficients for 1..6 components, R2, RMSEP CV and adjCV, CV predictions, one-sigma and minimum, VIP | `plsr(mpg ~ cyl + disp + hp + drat + wt + qsec, scale = TRUE, validation = "CV", segments = 4, segment.type = "interleaved")` | < 1e-12 | 1e-6 |
| Randomization test p-values and choice, using R's own random signs | `set.seed(1); selectNcomp(m, "randomization", nperm = 99, alpha = 0.05)` and `pls:::randomiz.test` | p-values exact (0.005, 0.285), choice 1 = 1 | 1e-12 |
| SIMPLS: oliveoil PLS2 coefficients (2 and 5 components), R2 train and CV, RMSEP adjCV, explvar, scores, projection, loadings, Y loadings; yarn coefficient sums, coefficients (3 components), RMSEP CV, explvar, scores | `plsr(..., method = "simpls")` | < 5e-12 | 1e-6 |
| mtcars PCR LOO: coefficients, R2, RMSEP train/CV/adjCV, explvar, one-sigma | `pcr(mpg ~ ..., scale = TRUE, validation = "LOO")` | < 1e-12 | 1e-6 |
| Jackknife SE, t, p (PLS LOO 2 comps; PCR 4 interleaved folds 3 comps; yarn LOO 3 comps) | `jack.test(plsr(..., jackknife = TRUE), ncomp = ...)` | < 1e-12 | 1e-6 |
| VIF | `statsmodels variance_inflation_factor` | < 1e-9 | 1e-9 |
| Condition number | hand computation: sqrt(max/min eigenvalue of the correlation matrix) | equal | 1e-6 rel |
| Hotelling T2 and its 99% limit (Tracy et al., 1992); Q and its 95% limit (Jackson & Mudholkar, 1979) | hand computation of the published formulas | equal | 1e-9 |
| Broken-stick shares for p = 4 | hand computation (Jackson, 1993) | 52.083, 27.083, 14.583, 6.25 | 1e-6 |
| VIP for PLS2 | hand computation of the plsVarSel formula; mean VIP^2 = 1 | equal | 1e-12 |
| PLS with all components = OLS (4 outcomes) | `numpy.linalg.lstsq` | equal | 1e-10 |
| Bootstrap eigenvalue intervals | sanity check vs Anderson's large-sample interval (Jolliffe, 2002, 3.7), n = 2000 | widths within 25% | - |

## 8. Gaps

- **Random folds differ from R's.** `segments="random"` uses numpy's generator, so random-fold numbers cannot
  match R's `sample()`; consecutive, interleaved, user folds and leave-one-out match R exactly (tested).
- **Randomization test without fixed signs** uses numpy's random numbers; it matches R exactly only when given
  R's sign matrices (tested via the core function). With `seed=` results repeat in Python.
- **Choosing components with several outcomes**: R's `selectNcomp` supports one outcome only. For PLS2 we
  apply the rule to each outcome and take the largest pick; there is no R reference for that combination
  (the per-outcome numbers are R-checked).
- **Not implemented**: the wide-kernel and CPPLS algorithms (R's `widekernelpls`, which gives the same results
  as kernel, and `cppls`); VIP for SIMPLS (R's SIMPLS has no loading weights either);
  ridge regression (mentioned in the advice with the statsmodels code); parallel analysis for PCA
  (expected in the EFA module; KMO/Bartlett also left to EFA as instructed); oblique rotations other than
  promax (oblimin etc.); missing-value imputation (rows with missing values are left out and counted).
- **Q-residual limit** uses the Jackson-Mudholkar approximation from the left-out eigenvalues; it is checked
  against a hand computation of the formula, not against an R package (none installed here).
- **Bootstrap intervals for PCA** are percentile intervals; checked for reproducibility and against Anderson's
  asymptotic interval in a large simulated sample, but not against an R function (random resampling).
- **Thresholds** are rules of thumb from the cited sources (Q2 0.5, R2 - Q2 0.2-0.3: Eriksson et al., 2006;
  VIF 10: Hair et al., 2019; condition number 30: Belsley et al., 1980; communality 0.5 and sample size: Hair
  et al., 2019; 70-90% variance: Jolliffe, 2002); page numbers are not given.

## 9. Tests and quality

- `tests/test_components.py`: 55 tests (54 run without matplotlib, where the plot test is skipped), about 3 to 10 seconds.
- Coverage: `components.py` 99%, `_components_core.py` 98% (branch coverage on).
- `ruff check src tests examples`, `ruff format --check`, project `mypy` and
  `mypy --disallow-untyped-defs --disallow-incomplete-defs` on both modules: all pass.
- Full suite `PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q`: 258 passed (the 2 warnings come
  from existing statsmodels-based tests and appear on the base commit too).
- The module imports without matplotlib (plots import it lazily; plot tests use `pytest.importorskip`).
- Also run against an "oldest"-style environment found on this machine (`/tmp/pls_oldenv`: numpy 2.2.6, scipy
  1.15.3, pandas 2.3.3, statsmodels 0.14.6, no matplotlib): 54 passed, 1 skipped (plots). Python 3.10 itself
  was not available here; the code uses no 3.11+ syntax (`ruff` target py310 passes).
