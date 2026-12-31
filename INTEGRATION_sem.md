# INTEGRATION: covariance-based SEM and CFA (`sem`)

Worktree `/home/user/work/wt-sem`, branch `wt/sem`. New files only; no shared file was edited.

Files:

- `src/plainmetrics/sem.py` (public API: `cfa`, `sem`, `SEMResult`, `ModelSyntaxError`, `measurement_invariance`,
  `InvarianceResult`)
- `src/plainmetrics/_sem_syntax.py` (lavaan syntax parser), `src/plainmetrics/_sem_engine.py` (RAM
  matrices, ML/MLR/MLM and FIML estimation, fit measures, Mardia), `src/plainmetrics/_sem_checks.py` (bilingual checks,
  sections, write-up, sources, advice registration), `src/plainmetrics/_sem_advice.py` (advice handler),
  `src/plainmetrics/_sem_groups.py` (multi-group model with mean structure), `src/plainmetrics/_sem_invariance.py`
  (measurement invariance: levels, comparisons, bilingual checks and sections)
- `src/plainmetrics/data/holzinger_swineford.{csv,txt}`, `src/plainmetrics/data/political_democracy.{csv,txt}`
- `tests/test_sem.py`, `examples/sem_example.py`
- `docs/how-to/sem.md`, `docs/reference/sem.md`, `docs/explanation/sem.md`, `docs/id/sem.md`

## 1. Public names to export

In `src/plainmetrics/__init__.py` (e.g. after `from .plots import plot`):

```python
from .sem import InvarianceResult, ModelSyntaxError, SEMResult, cfa, measurement_invariance, sem
```

and add to `__all__`: `"cfa"`, `"sem"`, `"measurement_invariance"`, `"SEMResult"`, `"InvarianceResult"`,
`"ModelSyntaxError"`.

Note on the name `sem`: once `pm.sem` (the function) is exported, the attribute `plainmetrics.sem` is the
function, not the module (Python binds the module first, then the `from ... import` overwrites it). This is
intended (`pm.sem(model, data)` is the API). `from plainmetrics.sem import cfa, sem, SEMResult` still works
(it goes through `sys.modules`), and `tests/test_sem.py` takes the module with
`importlib.import_module("plainmetrics.sem")`, so the tests pass before and after the export (checked in a
scratch copy of the package with the export line added: the whole test suite passes there except
`tests/test_notebooks.py`, only because that scratch copy has no `notebooks/` folder; every code block of
`docs/how-to/sem.md` and `docs/id/sem.md` also runs there with `pm.cfa`, `pm.sem` and
`pm.measurement_invariance`). Importing `plainmetrics.sem` registers the advice family, so the export
line is also what wires `pm.advise()`.

## 2. CHANGELOG lines ("Unreleased", Added)

- Added `pm.cfa()` and `pm.sem()`: confirmatory factor analysis and structural equation models with lavaan
  syntax (`=~`, `~`, `~~`, fixed values, labels, equal labels, `:=` defined effects), matching R's lavaan 0.6.
- Added plain-language CFA/SEM reports in English and Bahasa Indonesia: fit, measurement model, reliability,
  validity, structural paths, defined effects, modification indices and residual correlations.
- Added every lavaan fit measure students report: chi-square, CFI, TLI, RMSEA with 90% CI and p-close,
  SRMR (also Mplus's version), AIC, BIC, GFI/AGFI, NFI, IFI, RNI, RMR, CRMR, ECVI, Hoelter's N, and the
  baseline model.
- Added the standardised solution (std.lv, std.all and std.nox) with delta-method standard errors, R-squared
  and model-implied factor correlations.
- Added robust ML (`estimator="MLR"`): Huber-White standard errors, the Yuan-Bentler scaled chi-square and
  scaled and robust CFI, TLI and RMSEA, as lavaan.
- Added `estimator="MLM"`: robust standard errors and the Satorra-Bentler scaled chi-square with scaled and
  robust fit indices, as lavaan's `estimator = "MLM"`.
- Added indirect and total effects with `:=` (delta-method SEs) and percentile or bias-corrected bootstrap
  intervals (`fit.bootstrap(ci="perc" / "bc")`), computed with lavaan's interval rules.
- Added reliability and validity for CFA: composite reliability (omega) and AVE as semTools, omega_L1 for
  higher-order factors, HTMT and HTMT2, and the Fornell-Larcker comparison (a first-order factor and the
  higher-order factor it measures are not compared).
- Added the Bollen-Stine bootstrap p-value of the chi-square (`fit.bollen_stine()`), as lavaan's
  `test = "bollen.stine"`.
- Added modification indices with EPC and standardised EPC, residual correlations, and normalized and
  standardized residuals (`fit.residuals("standardized")`), as lavaan.
- Added `fit.compare(other)`: chi-square difference test of nested models (Satorra-Bentler scaled with MLR
  and MLM).
- Added full-information maximum likelihood for missing data (`missing="ml"`), as lavaan: every available
  answer is used, with intercepts, EM-based fit and observed-information standard errors.
- Added `pm.measurement_invariance(model, df, group=)`: configural, metric, scalar and strict invariance across
  groups as lavaan's `group.equal`, with partial invariance (`partial=`, as `group.partial`), chi-square
  difference tests, the ΔCFI/ΔRMSEA rules (Cheung & Rensvold, 2002; Chen, 2007), latent mean differences, a
  bilingual reading and `pm.advise()` options when a level fails.
- Added path analysis with observed variables only (`pm.sem("y ~ a*x; z ~ b*y; ind := a*b", df)`), as lavaan.
- Added 16 CFA/SEM checks (convergence, identification, Heywood cases, fit with Hu & Bentler cutoffs, loadings,
  reliability, AVE, discriminant validity, residuals, modification indices, sample size, Mardia's multivariate
  normality), 4 invariance checks, and `pm.advise()` options for poor fit, weak items, Heywood cases,
  non-normal data, constructs that are too alike, models that cannot be estimated and failed invariance levels.
- Added factor scores (regression and Bartlett methods), loading and residual-correlation plots, and a
  write-up paragraph.
- Added the datasets `holzinger_swineford` (Holzinger & Swineford, 1939) and `political_democracy`
  (Bollen, 1989).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - CFA and SEM: how-to/sem.md
  - Reference:
      - CFA and SEM: reference/sem.md
  - Explanation:
      - What CFA and SEM tell you: explanation/sem.md
  - Bahasa Indonesia:
      - CFA dan SEM: id/sem.md
```

## 4. README bullets and getting-started text

README bullets:

- **CFA and SEM** (`pm.cfa`, `pm.sem`): lavaan-style models with every fit index, standardised solution,
  reliability (omega, AVE), HTMT, modification indices, indirect effects with bootstrap, robust MLR/MLM and
  nested-model tests, FIML for missing data and measurement invariance across groups, all explained in plain
  English or Bahasa Indonesia and checked against R's lavaan.
- Ships the classic `holzinger_swineford` and `political_democracy` datasets for practice.

Getting-started section (English):

> ### Confirmatory factor analysis and SEM
>
> Questionnaire constructs such as "job satisfaction" are measured with several items. `pm.cfa()` tests
> whether the items of each construct really belong together, and `pm.sem()` adds the arrows between the
> constructs. Write the model the way R's lavaan does: one line per construct with `=~` ("is measured by"),
> and `~` for the arrows.
>
> ```python
> import plainmetrics as pm
>
> df = pm.datasets.load("holzinger_swineford")
> fit = pm.cfa("""
>     visual  =~ x1 + x2 + x3
>     textual =~ x4 + x5 + x6
>     speed   =~ x7 + x8 + x9
> """, df)
> print(fit)            # fit, loadings, reliability, validity and every check, in plain language
> print(pm.advise(fit)) # what to do about anything the checks flag
> ```
>
> The numbers match lavaan (chi-square 85.31 with 24 df, CFI 0.931, RMSEA 0.092, SRMR 0.065 for this
> model). Add `estimator="MLR"` for non-normal Likert data (or `"MLM"` for the Satorra-Bentler chi-square),
> `fit.bootstrap(2000)` for indirect effects, `pm.measurement_invariance(model, df, group="school")` to compare
> groups, and
> `language="id"` (or `pm.set_options(language="id")`) for Bahasa Indonesia.

## 5. Wiring for shared files

Nothing else is needed:

- `pm.explain(fit)` and `pm.advise(fit)` already route objects with `_pm_report` (`is_method`).
- At import, `plainmetrics.sem` (through `_sem_checks`) calls `register_advice("sem", KEYS, handler)` and
  adds its references with `SOURCES.setdefault`, short citations with `CITE.setdefault` (needed because a
  `Decision` prints `CITE[key]`), and `ISSUES.setdefault("sem", ("Structural equation model (SEM/CFA)",
  "Model persamaan struktural (SEM/CFA)"))` (needed because `DecisionReport` prints `ISSUES[family]` for a
  family with no decision). If you prefer, move these three entries into `_advice_core.py` and keep the
  `setdefault` calls as they are (they then do nothing).
- Source keys added: `hu_bentler`, `marsh2004`, `kline2016`, `brown2015`, `bollen1989`, `browne_cudeck`,
  `bentler_bonett`, `maccallum1992`, `henseler2015`, `roemer2021`, `fornell_larcker`, `mardia1970`,
  `curran1996`, `kolenikov_bollen`, `sobel1982`, `preacher_hayes2008`, `rosseel2012`, `yuan_bentler2000`,
  `mcdonald1999`, `brosseau_savalei2014`, `brosseau2012`, `satorra_bentler2001`, `satorra_bentler1994`,
  `bollen_stine1992`,
  `cheung_rensvold2002`, `chen2007`, `putnick2016`, `byrne1989`. If another module (for
  example PLS-SEM) adds the same reference under a different key, both keys can stay.
- Datasets: if the EFA module also ships Holzinger-Swineford, keep one file named `holzinger_swineford`
  (mine is the full lavaan export: 301 rows, columns `id, sex, ageyr, agemo, school, grade, x1..x9`, one
  missing `grade`).
- Coverage note: `pytest --cov=plainmetrics.sem` can fail at collection with numpy's "cannot load module more
  than once per process" in this environment; `--cov=plainmetrics` works.

## 6. Datasets added

| Name | Source |
|---|---|
| `holzinger_swineford` | R lavaan 0.6-17 `HolzingerSwineford1939` (Holzinger & Swineford, 1939), 301 x 15, exported with `write.csv` |
| `political_democracy` | R lavaan 0.6-17 `PoliticalDemocracy` (Bollen, 1989), 75 x 11, exported with `write.csv` |

## 7. Reference checks

R 4.3.3, lavaan 0.6-17, semTools 0.5-6, psych 2.4.1. Models: `hs` = `cfa(HS.model, HS)`; `hs_stdlv`
(`std.lv = TRUE`); `hs_orth` (`orthogonal = TRUE`); `hs_second` (plus `g =~ visual + textual + speed`); `pd` =
`sem()` of the lavaan tutorial PoliticalDemocracy model with residual covariances; `pd_med` (same with labels
`a`, `b`, `c` and `ind := a*b`, `total := c + a*b`); `hs_cov` = `sem('visual =~ x1+x2+x3; textual =~
x4+x5+x6; visual + textual ~ ageyr + grade')` (fixed.x, listwise drops 1 row); `hs_eq` (equal labels and `x7
~~ x8`). MLR: `cfa(HS.model, estimator = "MLR")`, `sem(pd_med, estimator = "MLR")`, `sem(hs_cov, estimator =
"MLR")`, `cfa(HS.model + x7 ~~ x8, estimator = "MLR", std.lv = TRUE)`. All comparisons are in
`tests/test_sem.py` (values pasted from R, code in the module docstring).

| What | Reference (R function) | Models | Values compared | Largest difference | Test tolerance |
|---|---|---|---|---|---|
| Published HS fit: chisq 85.306, df 24, CFI .931, TLI .896, RMSEA .092 [.071, .114], SRMR .065 | lavaan tutorial / Rosseel (2012) | hs | 8 | < 5e-4 (rounding of the publication) | 5e-4 |
| Published PD: chisq 38.125, df 35, p .329, dem65 ~ dem60 .837 | lavaan tutorial | pd | 4 | < 5e-4 | 5e-4 |
| est, se, z, p, CI of every parameter and `:=` | `parameterEstimates()` | all 8 ML | 864 | est 6.8e-6, se 1.0e-6, z 2.7e-5, p 4.1e-6, CI 8.8e-6 | est/se/CI 1e-4, z 1e-3, p 1e-4 |
| std.all and std.lv estimates and delta-method SEs (incl. `:=`) | `standardizedSolution()`, `type = "std.lv"` | all 8 ML | 856 (est and se) | est 6.8e-6, se 1.0e-6 (z 7.3e-5, CI 8.8e-6 in development) | 1e-4 |
| All 46 ML fit measures lavaan gives (npar, fmin, chisq, df, pvalue, baseline chisq/df/p, cfi, tli, nnfi, rfi, nfi, pnfi, ifi, rni, logl, unrestricted.logl, aic, bic, ntotal, bic2, rmsea + CI + p-close + notclose and the three RMSEA settings, rmr, srmr, crmr (+ _nomean / _bentler aliases), srmr_mplus (+ _nomean), cn_05, cn_01, gfi, agfi, pgfi, mfi, ecvi) | `fitMeasures()` | all 8 ML | 368 | 1.1e-7 | 1e-4 (1e-3 above 50); srmr_mplus 1e-7 |
| Modification indices: count, mi, epc, sepc.lv, sepc.all | `modindices()` | 7 ML (not hs_eq) | 7 counts + 224 values (top 8 rows; all rows in development) | mi 2.2e-4, epc 5.5e-5 | mi 1e-3, epc 1e-4 |
| R-squared | `lavInspect(fit, "r2")` | all 8 | 82 | 1.9e-6 | 1e-5 |
| Residual correlations | `residuals(fit, type = "cor")` | hs, pd, pd_med, hs_cov | 4 matrices | 1.2e-6 | 1e-5 |
| `cor.bentler` residuals | `residuals(fit, type = "cor.bentler")` | hs | 12 | 1e-7 | 1e-6 |
| Normalized, standardized and standardized.mplus residuals (incl. the NA pattern of the Mplus version) | `residuals(fit, type = "normalized" / "standardized" / "standardized.mplus")` | hs, pd | 3 x (45 + 66) | normalized 4.9e-6, mplus 3.1e-5, standardized 3.4e-4 (at a residual of -0.0006 whose z depends on the 7th decimal of the estimates; lavaan itself moves it by 3e-4 with a tighter optimiser tolerance) | 1e-4 (standardized 1e-3) |
| Implied covariance | `fitted(fit)$cov` | all 8 (development script) | 8 matrices | 6.5e-6 | n/a |
| Factor scores (regression) | `lavPredict()` | all 8 (first 3 rows) | 8 x 3 rows | 3.9e-6 | 1e-5 |
| Bartlett factor scores | `lavPredict(fit, method = "Bartlett")` | hs (rows 1-3, 301), pd (rows 1, 2, 75), FIML HS (rows 1, 13-15 with missing answers) | 33 | 2.5e-6 | 1e-5 |
| Omega | `semTools::compRelSEM()` | hs, pd | 6 | 5.3e-7 | 1e-5 |
| AVE | `semTools::AVE()` | hs, pd | 6 | 3.8e-7 | 1e-5 |
| Higher-order omega (omega_L1) and first-order omegas of a second-order model | `semTools::compRelSEM(fit, higher = "g")` | hs_second | 4 | 8e-7 | 1e-6 |
| HTMT and HTMT2 | `semTools::htmt(htmt2 = FALSE / TRUE)` | hs | 2 matrices | 2.2e-16 | 1e-8 |
| Mardia b1p, b2p, skew, p, small-sample skew, p, kurtosis z, p | `psych::mardia()` | hs, pd | 14 | relative 1e-12 | rel 1e-7 |
| MLR: est, robust se, z, p of every parameter and `:=` | `parameterEstimates()` | 4 MLR | 400 | se < 1e-5 | 1e-4 (z 1e-3) |
| MLR: std.all and robust delta SEs | `standardizedSolution()` | 4 MLR | 214 | < 1e-5 | 1e-4 |
| MLR: chisq.scaled, pvalue.scaled, scaling factors (model, baseline, h1, h0), baseline scaled, cfi/tli/nnfi/rfi/nfi/pnfi/ifi/rni scaled, cfi/tli/nnfi/rni robust, rmsea scaled and robust with CI, p-close and notclose, srmr, aic, bic | `fitMeasures()` | 4 MLR (incl. fixed.x) | 144 | 1.6e-5 | 1e-4 (1e-3 above 50) |
| MLR modification indices (lavaan gives the ML ones) | `modindices()` | 4 MLR | counts + top 3 | epc relative 1.4e-4 for one row with MI 0.9 | mi 1e-3, epc rel 1e-3 |
| MLM: 32 fit measures (chisq, scaled chisq, df, p, scaling factor, baseline scaled + factor, CFI/TLI/NFI/IFI/RFI/PNFI/RNI scaled, CFI/TLI/NNFI/RNI robust, RMSEA scaled and robust with CI and p-close, SRMR, AIC, BIC), est and robust se of every parameter and `:=`, std.all and its SE, MI count + top 3, Satorra-Bentler 2001 difference | `cfa(HS.model, estimator = "MLM")`, `sem(pd_med, estimator = "MLM")`, `fitMeasures()`, `parameterEstimates()`, `standardizedSolution()`, `modindices()`, `anova(f1, f0)` | hs, pd_med (+ hs orthogonal) | 64 fit + 60 x 2 (est, se) + 58 x 2 (std est, se) + 4 MI + 2 | fit 7.9e-6 (chisq.scaled), se 2.5e-7, est 6.8e-6, std 5.8e-7 | 1e-5 (1e-3 above 50), est 1e-4 |
| Path analysis (observed variables only, fixed.x, `ind := a*b`): est, se (ML and MLR), fit measures, scaled chi-square and scaling factor, the scaled RMSEA interval rule (df * c < 1 gives 0) | `sem('x4 ~ a*x1 + x2; x5 ~ b*x4 + x1; ind := a*b')` | path, ML and MLR | 7 est + 7 se each, 5-8 fit values, the MI rows we report | < 1e-6 (fit 1.5e-7) | 1e-6 / 1e-5 |
| std.nox and sepc.nox | `standardizedSolution(type = "std.nox")`, `modindices()$sepc.nox` | path, hs_cov | 10 + 24 | 1.5e-6 | 5e-4 (printed R values) |
| FIML (`missing = "ml"`): est and se of all 36 rows incl. intercepts, std.all est and se, 29 fit measures (chisq vs EM h1, baseline, CFI, TLI, RMSEA + CI, logl, h1 logl, AIC, BIC, RMR/SRMR/CRMR with means, ...), MI count + top 5, R2, omega, AVE, factor scores | `cfa(HS.model, data = HSm, missing = "ml")` with 179 values set missing (code in the test file), `parameterEstimates()`, `standardizedSolution()`, `fitMeasures()`, `modindices()`, `lavInspect(, "r2")`, `compRelSEM()`, `AVE()`, `lavPredict()` | HS with missing values | 36x2 + 36x2 + 29 + 11 + 9 + 6 + 9 | est/se 6.2e-7, fit 1e-7, MI 2.9e-5 | 1e-5 (MI 1e-3/1e-4) |
| FIML structural model: est and se of every parameter and `ind := a*b`, 12 fit measures | `sem(PD med model, data = PDm, missing = "ml")`, 66 values set missing (code in the test file) | PD with missing values | 2 x 49 + 12 | est/se 4.8e-6 | 1e-4 |
| Measurement invariance: 17 fit measures per level (npar, chisq, df, p, baseline chisq/df, CFI, TLI, RMSEA + CI + p-close, SRMR, AIC, BIC, logl, h1 logl) and est + se of all 72 rows per level and group (loadings, residual variances, factor (co)variances, intercepts, latent means) | `cfa(HS.model, HS, group = "school", group.equal = ...)` for configural, `"loadings"`, `c("loadings", "intercepts")`, `c(..., "residuals")`; `fitMeasures()`, `parameterEstimates()` | HS by school (156 + 145) | 4 x 17 + 4 x 72 x 2 | fit 2.0e-7, est 1.6e-5, se 2.7e-6 | 1e-5 (1e-3 above 50), 1e-4 |
| Invariance comparisons | `anova()` of the four fits; published chisq 115.851, 124.044, 164.103 | same | 3 x 3 + 3 | 1e-6 | 1e-4, p rel 1e-4 |
| Partial invariance and latent means | `group.partial = c("x3~1", "x7~1")`; textual mean 0.576 (SE 0.117) | same | 6 + 3 + 2 | < 5e-4 (printed R values) | 5e-4 |
| Partial-invariance search (the one parameter whose release lowers the chi-square most) | `cfa(..., group.equal = ..., group.partial = <each candidate>)`: scalar x3~1 (144.578999), metric textual=~x5 (119.434779), strict x6~~x6 (178.065849) | HS by school | 3 picks + 3 chi-square drops | 1e-6 | 1e-4 |
| A label shared across groups (`a*x2`) | `cfa(m, group = "school")`: chisq 118.2520846, df 49, npar 59, CFI, RMSEA, a = 0.5862219 (SE 0.0998519) in both groups | HS by school | 9 | < 1e-6 | 1e-5 |
| Chi-square difference: Chisq diff, RMSEA, p, AIC, BIC | `anova(f1, f0)`, `anova(f2, f1)` | HS oblique vs orthogonal, + x7~~x8 | 10 | 1e-6 | 1e-4 / 1e-6 |
| Satorra-Bentler 2001 scaled difference | `anova()` with MLR | same, MLR | 3 | 5e-5 (44.625); 0.022 on 322.54 (cd = 0.099 amplifies) | 1e-3 abs / rel 1e-3 |
| Bootstrap interval rules: percentile and bias-corrected (`bca.simple`) intervals and boot SEs computed from lavaan's own draws | `sem(pd_med, se = "bootstrap", bootstrap = 300)`, `set.seed(11)`, `lavInspect(fit, "boot")`, `parameterEstimates(boot.ci.type = "perc" / "bca.simple")`; `boot:::norm.inter()` on a fixed vector | pd_med (33 parameters incl. `:=`) | 33 x 4 + 9 + 3 (`norm.inter`, `bca.simple`) | intervals 7e-14, boot SE 0 (after matching lavaan's divisors) | 1e-10 in tests (`norm.inter` and `bca.simple` on the fixed vector) |
| Bollen-Stine bootstrap p-value (statistical check, different random numbers) | `set.seed(2027); sem(PD, test = "bollen.stine", bootstrap = 2000)`; `cfa(HS.model, test = "bollen.stine", bootstrap = 1000)`; `lavInspect(fit, "test")$bollen.stine` | pd, hs | 2 p-values | pd 0.432 vs 0.4405 (Monte Carlo SE 0.011); hs 0 vs 0 | tests: p range and reproducibility with a seed |
| Bootstrap percentile CI of ind and total (statistical check, different random numbers) | `sem(..., se = "bootstrap", bootstrap = 5000)`, `parameterEstimates(boot.ci.type = "perc")`, `set.seed(2027)` | pd_med | ind [0.587, 1.950] vs [0.586, 1.959]; total [1.050, 2.606] vs [1.051, 2.642]; SE 0.347 vs 0.348, 0.404 vs 0.409 | Monte Carlo error | not in tests (tests check reproducibility with a seed and est inside the CI) |

## 8. Gaps

- FIML (`missing="ml"`) is not combined with MLR (robust FIML) or with observed predictors that only appear
  on the right of `~` (lavaan's fixed.x handling with missing data); both raise a clear error. With FIML,
  GFI/AGFI/PGFI are not given (lavaan weights the means in a way we did not reproduce); Mardia's test and HTMT
  use complete rows (as psych and semTools by default). A FIML bootstrap is slow (about 0.2 s per draw).
- Multi-group models: only through `measurement_invariance()`, for measurement models (`=~`, `~~`, `~` among
  factors, labels). Not available there: observed predictors that only appear on the right of `~`, `:=`,
  `std_lv`, MLR, FIML (rows with missing values are dropped), equal regressions/latent variances
  (`group.equal = "regressions"`, `"lv.variances"`, ...), group-specific labels (`c(a1, a2)*x2`),
  modification indices, standardised solution, factor scores and plots per group. `cfa()`/`sem()` with
  `group=` still raise a `NotImplementedError` that points to `measurement_invariance()`.
- Mean structures and intercepts (`~ 1`, `meanstructure = TRUE`), ordinal items (thresholds, WLSMV), formative
  composites (`<~`), `start()`/`equal()` modifiers, explicit `==`/`<`/`>` constraints: rejected with clear
  syntax errors.
- Other robust variants (MLMV, scaled-shifted, robust FIML): not implemented. MLM is not available with
  observed predictors that only appear on the right of `~` (use MLR there) or with FIML.
- Modification indices for models with equality labels: we compute them for the constrained (shared)
  parameter, while lavaan ignores equality constraints in `modindices()`; not compared with R. Regressions of
  an observed predictor (`fixed.x`) on other variables, and the predictors' own (co)variances, which lavaan
  lists in path models (with values we could not reproduce), are left out; every row we do give matches
  lavaan. Models with no free parameters get no modification indices.
- Normalized and standardized residuals (`fit.residuals()`) only for ML on complete data without observed
  predictors on the right of `~`; the SEs and z-statistics of correlation residuals (`lavResiduals()`) are not
  given.
- Bootstrap: percentile and bias-corrected (`bca.simple`) intervals of the nonparametric bootstrap; no BCa with
  acceleration, no normal/basic intervals; the Bollen-Stine bootstrap gives the chi-square p-value only (not
  bootstrapped fit indices, `bootstrapLavaan(FUN = fitMeasures)`), with complete data. Given the same draws
  the intervals equal lavaan's; the draws themselves differ from R's (different random numbers).
- Reliability: omega and AVE for factors with observed items, omega_L1 for factors measured only by factors
  (`compRelSEM(higher=)` with its default `obs.var = TRUE`); no omega for factors measured by both factors
  and items, no hierarchical omega of a bifactor model; HTMT only for factors with two or more observed items.
- Factor scores: regression and Bartlett; Bartlett only for models whose factors are all measured by observed
  items (lavaan also handles second-order factors and observed predictors there).
- Path-diagram plot: not provided (loadings bar plot and residual heatmap only).

## 9. Tests, coverage, linters

- `tests/test_sem.py`: 132 tests, about 15 seconds. In an "oldest"-like environment (numpy 2.2, scipy 1.15,
  pandas 2.3, no matplotlib) 130 pass and the 2 plot tests skip; that run found an overflow in older SciPy's
  non-central chi-square, now guarded (`ncx2_cdf`/`ncx2_sf` fall back to the normal approximation). The files
  parse with Python 3.11's parser and use no API newer than Python 3.10; they were not run on Python 3.10
  itself (no 3.10 interpreter here).
- Coverage (pytest-cov with branches, `--cov=plainmetrics`): `sem.py` 98%, `_sem_checks.py` 96%,
  `_sem_advice.py` 97%, `_sem_engine.py` 96%, `_sem_syntax.py` 98%, `_sem_groups.py` 93%, `_sem_invariance.py`
  98% (3,102 statements, 74 missed: about 98%).
- `ruff check src tests`, `ruff format --check src tests`, `mypy --disallow-untyped-defs
  --disallow-incomplete-defs` on the seven modules and the project's `mypy` all pass.
- Full suite `PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q` passes in the worktree: 335 passed
  (2 warnings from statsmodels in other modules' tests).
- The module imports without matplotlib (lazy import in `plot()`); plot tests use
  `pytest.importorskip("matplotlib")`. Only numpy, scipy and pandas APIs available in the "oldest" job are used.
