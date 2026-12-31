# INTEGRATION: exploratory factor analysis (`efa`)

Worktree `/home/user/work/wt-efa`, branch `wt/efa`. Module `src/plainmetrics/efa.py`
(public API), with private helpers `src/plainmetrics/_efa_core.py` (numbers, matching
R psych 2.4.1 and GPArotation 2024.2-1) and `src/plainmetrics/_efa_text.py` (checks,
reading, write-up, plots, advice). Advice family: `"efa"`.

## 1. Public names to export from `plainmetrics/__init__.py`

```python
from .efa import EFAResult, MAPResult, ParallelResult, bartlett_sphericity, efa, kmo, map_test, parallel_analysis
```

Add to `__all__`:

```python
"efa",
"kmo",
"bartlett_sphericity",
"parallel_analysis",
"map_test",
"EFAResult",
"ParallelResult",
"MAPResult",
```

Importing `plainmetrics.efa` registers the advice family `"efa"` (via
`register_advice`), adds its sources to `_advice_core.SOURCES`/`CITE` and its
title to `_advice_core.ISSUES` (with `setdefault`), so the import above is all
the wiring `pm.advise()` and `pm.explain()` need.

Note on the name: after this import `pm.efa` is the function, which shadows the
submodule attribute `plainmetrics.efa`. `from plainmetrics.efa import ...` keeps
working (it goes through `sys.modules`); the tests get the module with
`importlib.import_module("plainmetrics.efa")`. Checked in a scratch copy with the
import added: `tests/test_efa.py`, `test_advisor.py`, `test_result.py` and
`test_features.py` pass (123 tests), and every code block in `docs/how-to/efa.md`
and `docs/id/efa.md` runs.

## 2. CHANGELOG lines ("Unreleased", Added)

- Added `pm.efa()`: exploratory factor analysis with minres, ULS, maximum likelihood or principal axis extraction and oblimin, promax, geomin, varimax, quartimax or no rotation; numbers match R's `psych::fa` (loadings, communalities, factor correlations, variance explained, chi-square, RMSEA with 90% interval, TLI, BIC, RMSR) and every result is explained in English and Bahasa Indonesia.
- Added automatic choice of the number of factors by parallel analysis, with the Kaiser rule and Velicer's MAP test shown beside it, and a check that says when the rules disagree.
- Added plain-language EFA checks: KMO and per-item MSA, Bartlett's test, sample size, weak items, cross-loadings, Heywood cases, factors with fewer than three items, choice of rotation, fit and Cronbach's alpha per factor, each with its source.
- Added `pm.advise()` support for EFA: options for how many factors to keep when rules disagree, whether to drop weak or cross-loading items, orthogonal versus oblique rotation, unsuitable items and improper solutions.
- Added `pm.kmo()`, `pm.bartlett_sphericity()`, `pm.parallel_analysis()` and `pm.map_test()` as standalone checks.
- Added factor scores (regression, Bartlett, ten Berge), a sorted loadings table with small loadings hidden, a scree plot with parallel-analysis lines, a loadings heat map and a thesis-ready write-up paragraph in both languages.
- Added datasets `bfi` (25 Big Five items, 2,800 people, from psych/SAPA) and `harman74` (correlations of 24 ability tests, 145 children).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - Exploratory factor analysis: how-to/efa.md
  - Reference:
      - Exploratory factor analysis: reference/efa.md
  - Explanation:
      - Exploratory factor analysis: explanation/efa.md
  - Bahasa Indonesia:
      - Analisis faktor eksploratori (EFA): id/efa.md
```

## 4. README bullet and getting-started text

README bullet:

- **Exploratory factor analysis**: `pm.efa(df)` finds the factors behind questionnaire items, picks the number of factors by parallel analysis, hides small loadings, checks KMO, Bartlett, cross-loadings, Heywood cases and reliability, and explains it all in English or Bahasa Indonesia. Numbers match R's `psych::fa`.

Getting-started section (English):

> ### Find the factors behind questionnaire items
>
> Exploratory factor analysis (EFA) looks for a few hidden factors that explain why
> some items move together. Load your answers (one column per item, one row per
> person) and call `pm.efa`:
>
> ```python
> import plainmetrics as pm
>
> bfi = pm.datasets.load("bfi")  # 25 personality items answered by 2,800 people
> items = [c for c in bfi.columns if c[0] in "ACENO" and c[1:].isdigit()]
> fit = pm.efa(bfi, columns=items)
> print(fit)
> ```
>
> plainmetrics first checks that the items are fit for factor analysis (KMO and
> Bartlett's test), chooses the number of factors by parallel analysis (and shows
> what the Kaiser rule and the MAP test say), extracts and rotates the factors,
> and prints a sorted loadings table with small loadings hidden. Each factor is
> described by its strongest items, and checks flag weak items, cross-loadings
> and low reliability, with what to do next. `fit.write_up()` gives a paragraph
> for your methods chapter and `pm.advise(fit)` weighs the options when the
> checks disagree. Add `language="id"` for Bahasa Indonesia.

## 5. Wiring the integrator must add to shared files

None beyond the import in section 1. `pm.explain(fit)` and `pm.advise(fit)`
already route any object with `_pm_report` (base commit). The module calls, at
import time:

```python
SOURCES.setdefault(key, full_reference); CITE.setdefault(key, short_citation)   # 19 keys, e.g. "horn1965"
ISSUES.setdefault("efa", ("Exploratory factor analysis", "Analisis faktor eksploratori"))
register_advice("efa", [13 check keys], handler)
```

`ISSUES["efa"]` is needed because `DecisionReport._clear_line` looks up every
clear family in `ISSUES` (it would raise `KeyError` otherwise). Other 0.4.0
modules registering families need the same `ISSUES.setdefault` (or the
integrator can make `_clear_line` fall back to the family name).

## 6. Datasets added

| Name | File | Source |
|---|---|---|
| `bfi` | `src/plainmetrics/data/bfi.csv` (159 KB, 2,800 x 28) + `bfi.txt` | R psych 2.4.1 `bfi` (Revelle, 2024; SAPA project; IPIP items, public domain), exported with `write.csv`. |
| `harman74` | `src/plainmetrics/data/harman74.csv` (4 KB, 24 x 24 + names) + `harman74.txt` | R 4.3.3 `datasets::Harman74.cor$cov` (Harman, 1976, Table 7.4; Holzinger & Swineford data), n = 145. |

`pm.datasets.load("harman74")` returns a table with a `variable` column of names;
`pm.efa` recognises it as a correlation matrix.

## 7. Reference checks

R 4.3.3, psych 2.4.1, GPArotation 2024.2-1, on `psych::bfi[1:25]` (pairwise
correlations, N = 2800), `na.omit(bfi[1:25])` (N = 2436), `datasets::Harman74.cor`
(n.obs = 145) and `datasets::ability.cov` (n.obs = 112). plainmetrics follows psych's
code step by step, including psych's exact optimiser settings (L-BFGS-B, parscale
0.01, factr 1e7, lmm 5, bounds .005 to max(SMC, 1)), so differences are at
machine precision except ML on the 6-variable ability matrix (2.6e-6, flat
likelihood). "max abs diff" is measured on the unrounded R values; the test
file stores R values rounded (6 decimals for loadings, 10 for statistics) and
uses the tolerance shown. Every row is a test in `tests/test_efa.py` with the R
call in a comment.

| Case | R code (psych 2.4.1) | Quantity | plainmetrics | R | max abs diff | test tolerance |
|---|---|---|---|---|---|---|
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | pattern loadings | [125 values] e.g. 0.212934 | [125 values] e.g. 0.212934 | 3.9e-15 | 1e-5 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | factor correlations Phi | [25 values] e.g. 1.000000 | [25 values] e.g. 1.000000 | 2.3e-15 | 1e-5 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | communalities h2 | [25 values] e.g. 0.191636 | [25 values] e.g. 0.191636 | 3.5e-15 | 1e-5 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | complexity | [25 values] e.g. 1.973015 | [25 values] e.g. 1.973015 | 2.0e-14 | 1e-4 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.569949 | [25 values] e.g. 2.569949 | 1.1e-14 | 1e-5 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | reduced eigenvalues (values) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.2e-14 | 1e-5 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | likelihood chi-square | 1808.94 | 1808.94 | 3.9e-12 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | TLI | 0.867265 | 0.867265 | 2.2e-16 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | RMSR | 0.0289845 | 0.0289845 | 5.2e-17 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | df-corrected RMSR | 0.0369097 | 0.0369097 | 6.9e-18 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | empirical chi-square | 1392.16 | 1392.16 | 1.8e-12 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | BIC | 340.528 | 340.528 | 3.4e-13 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | fit off diagonal | 0.980344 | 0.980344 | 2.2e-16 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | objective | 0.649181 | 0.649181 | 1.1e-16 | 1e-5 rel |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055990 | [3 values] e.g. 0.055990 | 9.4e-11 | 1e-6 |
| bfi_minres_oblimin | `fa(bfi[1:25], 5)` | R2 of regression scores | [5 values] e.g. 0.852000 | [5 values] e.g. 0.852000 | 2.8e-15 | 1e-5 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | pattern loadings | [125 values] e.g. 0.113231 | [125 values] e.g. 0.113231 | 3.4e-15 | 1e-5 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | communalities h2 | [25 values] e.g. 0.149797 | [25 values] e.g. 0.149797 | 2.8e-15 | 1e-5 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | complexity | [25 values] e.g. 1.270438 | [25 values] e.g. 1.270438 | 1.2e-14 | 1e-4 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.667596 | [25 values] e.g. 2.667596 | 6.9e-15 | 1e-5 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | reduced eigenvalues (values) | [25 values] e.g. 4.495029 | [25 values] e.g. 4.495029 | 1.2e-14 | 1e-5 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | likelihood chi-square | 1749.88 | 1749.88 | 9.1e-13 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | TLI | 0.872092 | 0.872092 | 1.1e-16 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | RMSR | 0.0298313 | 0.0298313 | 2.8e-17 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | df-corrected RMSR | 0.037988 | 0.037988 | 5.6e-17 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | empirical chi-square | 1474.7 | 1474.7 | 3.4e-12 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | BIC | 281.469 | 281.469 | 4.0e-13 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | fit off diagonal | 0.979179 | 0.979179 | 4.4e-16 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | objective | 0.627986 | 0.627986 | 4.4e-16 | 1e-5 rel |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.054963 | [3 values] e.g. 0.054963 | 1.2e-10 | 1e-6 |
| bfi_ml_varimax | `fa(bfi[1:25], 5, fm='ml', rotate='varimax')` | R2 of regression scores | [5 values] e.g. 0.859063 | [5 values] e.g. 0.859063 | 4.4e-16 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | pattern loadings | [125 values] e.g. 0.156883 | [125 values] e.g. 0.156883 | 2.0e-15 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | factor correlations Phi | [25 values] e.g. 1.000000 | [25 values] e.g. 1.000000 | 1.6e-15 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | communalities h2 | [25 values] e.g. 0.191768 | [25 values] e.g. 0.191768 | 1.9e-15 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | complexity | [25 values] e.g. 1.506665 | [25 values] e.g. 1.506665 | 1.4e-14 | 1e-4 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.672654 | [25 values] e.g. 2.672654 | 3.6e-15 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | reduced eigenvalues (values) | [25 values] e.g. 4.492826 | [25 values] e.g. 4.492826 | 7.1e-15 | 1e-5 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | likelihood chi-square | 1809.1 | 1809.1 | 3.2e-12 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | TLI | 0.867252 | 0.867252 | 2.2e-16 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | RMSR | 0.0289845 | 0.0289845 | 5.2e-17 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | df-corrected RMSR | 0.0369097 | 0.0369097 | 6.9e-17 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | empirical chi-square | 1392.16 | 1392.16 | 1.1e-12 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | BIC | 340.684 | 340.684 | 3.4e-13 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | fit off diagonal | 0.980344 | 0.980344 | 3.3e-16 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | objective | 0.649237 | 0.649237 | 1.1e-16 | 1e-5 rel |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055993 | [3 values] e.g. 0.055993 | 8.9e-11 | 1e-6 |
| bfi_pa_promax | `fa(bfi[1:25], 5, fm='pa', rotate='promax')` | R2 of regression scores | [5 values] e.g. 0.853739 | [5 values] e.g. 0.853739 | 2.3e-15 | 1e-5 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | pattern loadings | [125 values] e.g. -0.017193 | [125 values] e.g. -0.017193 | 7.0e-15 | 1e-5 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | communalities h2 | [25 values] e.g. 0.191636 | [25 values] e.g. 0.191636 | 3.5e-15 | 1e-5 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | complexity | [25 values] e.g. 1.478454 | [25 values] e.g. 1.478454 | 3.6e-14 | 1e-4 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.827301 | [25 values] e.g. 2.827301 | 3.0e-14 | 1e-5 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | reduced eigenvalues (values) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.2e-14 | 1e-5 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | likelihood chi-square | 1808.94 | 1808.94 | 3.9e-12 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | TLI | 0.867265 | 0.867265 | 2.2e-16 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | RMSR | 0.0289845 | 0.0289845 | 5.6e-17 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | df-corrected RMSR | 0.0369097 | 0.0369097 | 1.4e-17 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | empirical chi-square | 1392.16 | 1392.16 | 1.4e-12 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | BIC | 340.528 | 340.528 | 3.4e-13 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | fit off diagonal | 0.980344 | 0.980344 | 2.2e-16 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | objective | 0.649181 | 0.649181 | 1.1e-16 | 1e-5 rel |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055990 | [3 values] e.g. 0.055990 | 9.4e-11 | 1e-6 |
| bfi_uls_quartimax | `fa(bfi[1:25], 5, fm='uls', rotate='quartimax')` | R2 of regression scores | [5 values] e.g. 0.794096 | [5 values] e.g. 0.794096 | 4.3e-15 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | pattern loadings | [125 values] e.g. 0.054936 | [125 values] e.g. 0.054936 | 4.6e-15 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | factor correlations Phi | [25 values] e.g. 1.000000 | [25 values] e.g. 1.000000 | 1.7e-15 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | communalities h2 | [25 values] e.g. 0.191636 | [25 values] e.g. 0.191636 | 3.5e-15 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | complexity | [25 values] e.g. 1.329209 | [25 values] e.g. 1.329209 | 2.0e-14 | 1e-4 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.684499 | [25 values] e.g. 2.684499 | 1.3e-14 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | reduced eigenvalues (values) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.2e-14 | 1e-5 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | likelihood chi-square | 1808.94 | 1808.94 | 3.9e-12 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | TLI | 0.867265 | 0.867265 | 2.2e-16 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | RMSR | 0.0289845 | 0.0289845 | 5.2e-17 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | df-corrected RMSR | 0.0369097 | 0.0369097 | 6.9e-18 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | empirical chi-square | 1392.16 | 1392.16 | 1.6e-12 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | BIC | 340.528 | 340.528 | 3.4e-13 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | fit off diagonal | 0.980344 | 0.980344 | 2.2e-16 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | objective | 0.649181 | 0.649181 | 1.1e-16 | 1e-5 rel |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055990 | [3 values] e.g. 0.055990 | 9.4e-11 | 1e-6 |
| bfi_minres_geominQ | `fa(bfi[1:25], 5, rotate='geominQ')` | R2 of regression scores | [5 values] e.g. 0.816130 | [5 values] e.g. 0.816130 | 2.2e-15 | 1e-5 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | pattern loadings | [125 values] e.g. -0.069263 | [125 values] e.g. -0.069263 | 2.6e-15 | 1e-5 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | communalities h2 | [25 values] e.g. 0.191636 | [25 values] e.g. 0.191636 | 3.5e-15 | 1e-5 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | complexity | [25 values] e.g. 1.229889 | [25 values] e.g. 1.229889 | 1.1e-14 | 1e-4 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 3.158312 | [25 values] e.g. 3.158312 | 1.2e-14 | 1e-5 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | reduced eigenvalues (values) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.2e-14 | 1e-5 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | likelihood chi-square | 1808.94 | 1808.94 | 3.9e-12 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | TLI | 0.867265 | 0.867265 | 2.2e-16 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | RMSR | 0.0289845 | 0.0289845 | 5.6e-17 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | df-corrected RMSR | 0.0369097 | 0.0369097 | 1.4e-17 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | empirical chi-square | 1392.16 | 1392.16 | 1.4e-12 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | BIC | 340.528 | 340.528 | 3.4e-13 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | fit off diagonal | 0.980344 | 0.980344 | 2.2e-16 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | objective | 0.649181 | 0.649181 | 1.1e-16 | 1e-5 rel |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055990 | [3 values] e.g. 0.055990 | 9.4e-11 | 1e-6 |
| bfi_minres_geominT | `fa(bfi[1:25], 5, rotate='geominT')` | R2 of regression scores | [5 values] e.g. 0.823042 | [5 values] e.g. 0.823042 | 2.0e-15 | 1e-5 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | pattern loadings | [125 values] e.g. -0.224850 | [125 values] e.g. -0.224850 | 2.8e-15 | 1e-5 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | communalities h2 | [25 values] e.g. 0.191636 | [25 values] e.g. 0.191636 | 3.5e-15 | 1e-5 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | complexity | [25 values] e.g. 1.859890 | [25 values] e.g. 1.859890 | 2.5e-14 | 1e-4 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.9e-14 | 1e-5 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | reduced eigenvalues (values) | [25 values] e.g. 4.492894 | [25 values] e.g. 4.492894 | 1.2e-14 | 1e-5 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | likelihood chi-square | 1808.94 | 1808.94 | 3.9e-12 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | TLI | 0.867265 | 0.867265 | 2.2e-16 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | RMSR | 0.0289845 | 0.0289845 | 5.6e-17 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | df-corrected RMSR | 0.0369097 | 0.0369097 | 1.4e-17 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | empirical chi-square | 1392.16 | 1392.16 | 1.4e-12 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | BIC | 340.528 | 340.528 | 3.4e-13 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | fit off diagonal | 0.980344 | 0.980344 | 2.2e-16 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | objective | 0.649181 | 0.649181 | 1.1e-16 | 1e-5 rel |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.055990 | [3 values] e.g. 0.055990 | 9.4e-11 | 1e-6 |
| bfi_minres_none | `fa(bfi[1:25], 5, rotate='none')` | R2 of regression scores | [5 values] e.g. 0.894561 | [5 values] e.g. 0.894561 | 2.2e-15 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | pattern loadings | [125 values] e.g. 0.204028 | [125 values] e.g. 0.204028 | 3.3e-15 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | factor correlations Phi | [25 values] e.g. 1.000000 | [25 values] e.g. 1.000000 | 2.0e-15 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | communalities h2 | [25 values] e.g. 0.149797 | [25 values] e.g. 0.149797 | 2.8e-15 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | complexity | [25 values] e.g. 1.996128 | [25 values] e.g. 1.996128 | 2.0e-14 | 1e-4 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | Vaccounted (SS, prop, cum) | [25 values] e.g. 2.489533 | [25 values] e.g. 2.489533 | 8.0e-15 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | reduced eigenvalues (values) | [25 values] e.g. 4.495029 | [25 values] e.g. 4.495029 | 1.2e-14 | 1e-5 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | likelihood chi-square | 1749.88 | 1749.88 | 8.9e-12 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | TLI | 0.872092 | 0.872092 | 6.7e-16 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | RMSR | 0.0298313 | 0.0298313 | 2.8e-17 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | df-corrected RMSR | 0.037988 | 0.037988 | 5.6e-17 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | empirical chi-square | 1474.7 | 1474.7 | 3.6e-12 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | BIC | 281.469 | 281.469 | 9.4e-12 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | fit off diagonal | 0.979179 | 0.979179 | 4.4e-16 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | objective | 0.627986 | 0.627986 | 3.1e-15 | 1e-5 rel |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.054963 | [3 values] e.g. 0.054963 | 1.2e-10 | 1e-6 |
| bfi_ml_oblimin | `fa(bfi[1:25], 5, fm='ml')` | R2 of regression scores | [5 values] e.g. 0.864129 | [5 values] e.g. 0.864129 | 4.4e-16 | 1e-5 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | pattern loadings | [25 values] e.g. -0.222585 | [25 values] e.g. -0.222585 | 2.9e-14 | 1e-5 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | communalities h2 | [25 values] e.g. 0.049544 | [25 values] e.g. 0.049544 | 3.3e-14 | 1e-5 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | complexity | [25 values] e.g. 1.000000 | [25 values] e.g. 1.000000 | 2.2e-16 | 1e-4 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | Vaccounted (SS, prop, cum) | [2 values] e.g. 4.260640 | [2 values] e.g. 4.260640 | 2.2e-14 | 1e-5 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | reduced eigenvalues (values) | [25 values] e.g. 4.260640 | [25 values] e.g. 4.260640 | 1.0e-14 | 1e-5 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | likelihood chi-square | 11862.6 | 11862.6 | 1.1e-11 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | TLI | 0.363463 | 0.363463 | 1.5e-15 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | RMSR | 0.118798 | 0.118798 | 2.5e-16 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | df-corrected RMSR | 0.12408 | 0.12408 | 2.5e-16 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | empirical chi-square | 23387 | 23387 | 4.4e-11 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | BIC | 9679.78 | 9679.78 | 3.5e-11 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | fit off diagonal | 0.6698 | 0.6698 | 3.3e-16 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | objective | 4.25308 | 4.25308 | 6.2e-15 | 1e-5 rel |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | RMSEA, lower, upper (90%) | [3 values] e.g. 0.122673 | [3 values] e.g. 0.122673 | 1.1e-11 | 1e-6 |
| bfi_minres_1 | `fa(bfi[1:25], 1)` | R2 of regression scores | 0.847773 | 0.847773 | 6.3e-15 | 1e-5 |
| bfi_listwise | `fa(na.omit(bfi[1:25]), 5)` | loadings | [125 values] e.g. 0.203601 | [125 values] e.g. 0.203601 | 9.3e-15 | 1e-5 |
| bfi_listwise | `fa(na.omit(bfi[1:25]), 5)` | TLI | 0.876837 | 0.876837 | 2.2e-16 | 1e-5 rel |
| harman_minres | `fa(Harman74.cor$cov, 4, n.obs=145)` | loadings | [96 values] e.g. 0.042249 | [96 values] e.g. 0.042249 | 3.2e-14 | 1e-5 |
| harman_minres | `fa(Harman74.cor$cov, 4, n.obs=145)` | Phi | [16 values] e.g. 1.000000 | [16 values] e.g. 1.000000 | 1.2e-14 | 1e-5 |
| harman_minres | `fa(Harman74.cor$cov, 4, n.obs=145)` | chi-square | 228.036 | 228.036 | 8.5e-14 | 1e-5 rel |
| harman_minres | `fa(Harman74.cor$cov, 4, n.obs=145)` | TLI | 0.94967 | 0.94967 | 3.3e-16 | 1e-5 rel |
| harman_minres | `fa(Harman74.cor$cov, 4, n.obs=145)` | RMSEA | 0.0388683 | 0.0388683 | 6.9e-18 | 1e-6 |
| harman_ml_promax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='ml', rotate='promax')` | loadings | [96 values] e.g. -0.065616 | [96 values] e.g. -0.065616 | 3.9e-14 | 1e-5 |
| harman_ml_promax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='ml', rotate='promax')` | Phi | [16 values] e.g. 1.000000 | [16 values] e.g. 1.000000 | 3.3e-15 | 1e-5 |
| harman_ml_promax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='ml', rotate='promax')` | chi-square | 226.684 | 226.684 | 2.8e-14 | 1e-5 rel |
| harman_ml_promax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='ml', rotate='promax')` | TLI | 0.95129 | 0.95129 | 0.0e+00 | 1e-5 rel |
| harman_ml_promax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='ml', rotate='promax')` | RMSEA | 0.0382177 | 0.0382177 | 4.2e-17 | 1e-6 |
| harman_pa_varimax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='pa', rotate='varimax')` | loadings | [96 values] e.g. 0.150121 | [96 values] e.g. 0.150121 | 1.6e-15 | 1e-5 |
| harman_pa_varimax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='pa', rotate='varimax')` | chi-square | 228.037 | 228.037 | 8.8e-13 | 1e-5 rel |
| harman_pa_varimax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='pa', rotate='varimax')` | TLI | 0.94967 | 0.94967 | 8.9e-16 | 1e-5 rel |
| harman_pa_varimax | `fa(Harman74.cor$cov, 4, n.obs=145, fm='pa', rotate='varimax')` | RMSEA | 0.0388685 | 0.0388685 | 2.6e-16 | 1e-6 |
| scores | `fa(bfi[1:25],5)$scores[c(1,2,3,10,100),]` | regression scores | [25 values] e.g. -0.214109 | [25 values] e.g. -0.214109 | 1.5e-14 | 1e-5 |
| scores | `fa(..., scores='Bartlett')$scores` | Bartlett scores | [25 values] e.g. -0.268298 | [25 values] e.g. -0.268298 | 1.1e-14 | 1e-5 |
| scores | `fa(..., scores='tenBerge')$scores` | ten Berge scores | [25 values] e.g. -0.246777 | [25 values] e.g. -0.246777 | 1.5e-14 | 1e-5 |
| spearman | `fa(bfi[1:25], 5, cor='spearman')` | loadings | [125 values] e.g. 0.191649 | [125 values] e.g. 0.191649 | 2.7e-14 | 1e-5 |
| alpha | `alpha(x)$total (keyed items reversed)` | raw alpha per factor | [5 values] e.g. 0.813963 | [5 values] e.g. 0.813963 | 7.8e-16 | 1e-7 |
| alpha | `alpha(x)$total (keyed items reversed)` | standardised alpha per factor | [5 values] e.g. 0.814535 | [5 values] e.g. 0.814535 | 4.4e-16 | 1e-7 |
| ability.cov | `fa(ability.cov$cov, 2, n.obs=112, fm='ml')` | loadings | [12 values] e.g. 0.386368 | [12 values] e.g. 0.386367 | 2.6e-06 | 5e-6 |
| KMO | `KMO(bfi[1:25])` | overall MSA | 0.845897 | 0.845897 | 4.4e-16 | 1e-9 |
| KMO | `KMO(bfi[1:25])` | item MSA | [25 values] e.g. 0.744724 | [25 values] e.g. 0.744724 | 1.3e-15 | 1e-9 |
| KMO | `KMO(Harman74.cor$cov)` | overall MSA | 0.881334 | 0.881334 | 4.4e-16 | 1e-9 |
| Bartlett | `cortest.bartlett(cor(bfi[1:25],use='pairwise'), n=2800)` | chi-square (df 300) | 20163.8 | 20163.8 | 1.8e-11 | 1e-5 |
| Bartlett | `cortest.bartlett(Harman74.cor$cov, n=145)` | chi-square (df 276) | 1545.86 | 1545.86 | 3.9e-12 | 1e-7 |
| MAP | `VSS(bfi[1:25], n=8)$map` | average squared partials | [8 values] e.g. 0.024159 | [8 values] e.g. 0.024159 | 1.8e-16 | 1e-9 |
| MAP | `VSS(Harman74.cor$cov, n=24, n.obs=145)$map` | average squared partials | [23 values] e.g. 0.024538 | [23 values] e.g. 0.024538 | 2.2e-12 | 1e-9 |
| parallel | `fa.parallel(bfi[1:25])` | observed fa.values | [25 values] e.g. 4.260640 | [25 values] e.g. 4.260640 | 1.0e-14 | 1e-9 |
| parallel | `fa.parallel(bfi[1:25])` | observed pc.values | [25 values] e.g. 5.036903 | [25 values] e.g. 5.036903 | 5.3e-15 | 1e-9 |
| parallel | `set.seed(1); fa.parallel(bfi[1:25])` | nfact, ncomp (random; plausibility) | [2 values] e.g. 6.000000 | [2 values] e.g. 6.000000 | 0.0e+00 | equal |
| parallel | `fa.parallel(bfi[1:25])` | simulated pc mean (random; plausibility) | [25 values] e.g. 1.171930 | [25 values] e.g. 1.169035 | 5.2e-03 | 0.03 |
| parallel | `set.seed(1); fa.parallel(Harman74.cor$cov, n.obs=145)` | nfact, ncomp (random; plausibility) | [2 values] e.g. 4.000000 | [2 values] e.g. 4.000000 | 0.0e+00 | equal |


Other numbers checked in the tests (same R session): psych's `hyperplane`
(`fa(bfi[1:25],5)$hyperplane` = 15 14 18 15 18; varimax 15 10 17 15 17) and
mean item complexity 1.507776; `smc(bfi[1:25])` (1e-10); Spearman correlations
`cor(bfi[1:25], use="pairwise", method="spearman")` (1e-12); principal axis
iteration counts (`length(fa(bfi[1:25],1,fm="pa")$communality.iterations)` = 4;
`fa(Harman74.cor$cov, 3, fm="pa", max.iter=3)` stops at 3 with "maximum
iteration exceeded", which plainmetrics reports as non-convergence);
`fa(Harman74.cor$cov, 4)` without n.obs (RMSR only, no chi-square/TLI/RMSEA);
regression-score column means, SDs and the 364 missing rows of
`fa(bfi[1:25],5)$scores`.

## 8. Gaps (requested or common, left out because they could not be done to the standard)

- Polychoric/tetrachoric correlations (`psych::polychoric`, `fa(cor="poly")`): not
  implemented; `correlation="polychoric"` raises a ValueError that suggests
  `correlation="spearman"` or passing a polychoric matrix computed elsewhere with `n_obs`.
- Omega (hierarchical) reliability, Schmid-Leiman and bifactor solutions: out of
  scope (as the task said); alpha per factor is given instead.
- Bootstrapped confidence intervals for loadings (`fa(n.iter=...)`): not included.
- Rotations other than oblimin/quartimin, promax (psych's Kaiser-normalised
  `"promax"`), geominQ, geominT, varimax and quartimax (for example equamax,
  simplimax, bentler, biquartimin, target, cluster, psych's unnormalised `"Promax"`).
- Extraction methods wls, gls, alpha, minchi and minrank.
- Velicer's revised MAP (fourth power, Velicer et al., 2000): psych has no
  reference implementation to check against, so only the classic squared MAP
  (`VSS()$map`) is given. The full VSS complexity-1/2 fit table is not reported.
- Parallel analysis: simulated eigenvalues use numpy's random numbers, so they
  match psych only by plausibility (means within 0.03; the first noise-factor
  eigenvalue within 0.1 because a few random sets give a near-Heywood one-factor
  fit, in psych too); observed eigenvalues and the suggested numbers on bfi (6/6)
  and Harman74 (4/3) match. psych's `fa.parallel(SMC=TRUE)` variant is not offered.
- Factor scores with imputation of missing answers (psych `impute="median"/"mean"`):
  not offered; people who skipped an item get no score (psych's default).
- psych's `valid` and `score.cor` (correlations of unit-weighted cluster scores)
  are not exposed.
- ML on the 6-variable ability.cov matrix agrees with psych to 2.6e-6 rather than
  machine precision (flat likelihood; different builds of L-BFGS-B), so that test
  uses 5e-6.
- Shared file note: `DecisionReport._clear_line` looks up `ISSUES[family]`; this
  module adds `ISSUES["efa"]` with `setdefault`. Other new families need the same,
  or `_clear_line` could fall back to the family name (integrator's choice).

## 9. Tests, coverage, lint, types

- `tests/test_efa.py`: 52 tests (1 needs matplotlib and is skipped in the oldest
  job), about 7-20 s on an idle machine (up to ~90 s while other agents and mypy
  were running).
- Coverage (`pytest tests/test_efa.py --cov=plainmetrics`): `efa.py` 98%,
  `_efa_core.py` 96%, `_efa_text.py` 98%.
- `ruff check src tests examples` and `ruff format --check src tests examples`: pass.
- `mypy --disallow-untyped-defs --disallow-incomplete-defs` on the three modules and
  the project's `mypy` (pyproject config): no issues.
- Full suite in the worktree (`PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q`):
  255 passed.
- Also run with an older stack found on this machine (scipy 1.15.3, numpy 2.2.6,
  pandas 2.3.3, no matplotlib): 51 passed, 1 skipped.
- `examples/efa_example.py` runs and prints the full explanation.
