# INTEGRATION: PLS-SEM (`pls_sem`)

Worktree `/home/user/work/wt-pls_sem`, branch `wt/pls_sem`. Advice family: `"pls_sem"`.

Files added (no existing file was edited):

- `src/plainmetrics/pls_sem.py` (public API, result objects, checks, reading, write-up, plots, advice)
- `src/plainmetrics/_pls_sem_core.py` (model syntax, PLS algorithm, two-stage HOC and moderation, bootstrap, PLSpredict)
- `src/plainmetrics/data/corp_rep.csv` + `.txt`, `src/plainmetrics/data/mobi.csv` + `.txt`
- `tests/test_pls_sem.py`
- `examples/pls_sem_example.py`
- `docs/how-to/pls_sem.md`, `docs/reference/pls_sem.md`, `docs/explanation/pls_sem.md`, `docs/id/pls_sem.md`

## 1. Public names to export

In `src/plainmetrics/__init__.py`:

```python
from .pls_sem import PLSPredictResult, PLSSEMResult, pls_sem
```

and add to `__all__`: `"pls_sem"`, `"PLSSEMResult"`, `"PLSPredictResult"`.

Importing `plainmetrics.pls_sem` registers the advice family (`register_advice("pls_sem", KEYS, _advise)`), so the
import in `__init__` is what makes `pm.advise(fit)` weigh the PLS-SEM checks. `pm.explain(fit)` and
`pm.advise(fit)` already work through `_pm_report` (no wiring needed). After the export, the example may use
`pm.pls_sem` instead of `from plainmetrics.pls_sem import pls_sem` (both work).

## 2. CHANGELOG lines (Unreleased, Added)

- `pm.pls_sem()`: PLS-SEM (partial least squares structural equation modelling) in one call, with lavaan-style model text (`=~` reflective, `<~` formative, `~` paths) or dicts, single-item constructs, path/factor/centroid weighting, and mean replacement or dropping of missing answers. Numbers match R seminr 2.6.0.
- PLS-SEM measurement model: outer loadings and weights, indicator reliability, Cronbach's alpha, rho_A, rho_C, AVE, HTMT (with bootstrap intervals and the one-sided upper bound), Fornell-Larcker table, cross-loadings, outer VIF and the significance of formative weights and loadings.
- PLS-SEM structural model: path coefficients with bootstrap SE, t, p and percentile intervals (5,000 resamples by default), R-squared and adjusted R-squared, f-squared, inner VIF, AIC/BIC, total effects and every specific indirect effect with its interval and type of mediation (Zhao, Lynch & Chen, 2010).
- PLS-SEM checks in plain English and Bahasa Indonesia with thresholds and sources (Hair et al., 2022; Henseler et al., 2015; Kock & Hadaya, 2018 inverse square root sample size), and `pm.advise()` advice for weak indicators, discriminant validity problems, formative collinearity and weak structural results.
- `fit.plspredict()`: PLSpredict (Shmueli et al., 2019) with k-fold cross-validation and repeats or leave-one-out, Q2_predict, RMSE and MAE against a linear-model benchmark, and a predictive-power verdict per construct.
- PLS-SEM higher-order constructs (`Perception =~ Quality + Value`) with the disjoint two-stage approach, and moderation (`Y ~ X + M + X:M`) with the two-stage interaction approach and simple slopes.
- PLS-SEM plots (`fit.plot("paths" | "loadings" | "weights" | "htmt" | "slopes")`) and a methods-and-results paragraph (`fit.write_up()`, English or Indonesian).
- Datasets `corp_rep` (corporate reputation data of the PLS-SEM primer) and `mobi` (ECSI mobile phone satisfaction data).

## 3. mkdocs nav entries

```yaml
  - How-to recipes:
      - PLS-SEM: how-to/pls_sem.md
  - Reference:
      - PLS-SEM: reference/pls_sem.md
  - Explanation:
      - "PLS-SEM, step by step": explanation/pls_sem.md
  - Bahasa Indonesia:
      - PLS-SEM: id/pls_sem.md
```

## 4. README bullet(s) and getting-started text

README bullets:

- **PLS-SEM** for questionnaire models: `pm.pls_sem(df, "Image =~ i1 + i2 + i3; Loyalty =~ l1 + l2; Loyalty ~ Image")` reports loadings, reliability (alpha, rho_A, rho_C), AVE, HTMT, formative weights and VIF, paths with bootstrap tests, R-squared, f-squared, mediation, moderation, higher-order constructs and PLSpredict, each explained in English or Bahasa Indonesia, with numbers matching R seminr.

Getting-started section (English):

> ### PLS-SEM: a questionnaire model in one call
>
> Many theses measure ideas such as satisfaction or loyalty with several questionnaire items each, and test how
> these ideas affect each other. `pm.pls_sem()` runs the whole PLS-SEM analysis of Hair et al. (2022). Write the
> model as text: `=~` lists the items of a reflective construct, `<~` the items of a formative construct, and `~`
> the paths.
>
> ```python
> import plainmetrics as pm
>
> df = pm.datasets.load("corp_rep")
> fit = pm.pls_sem(df, """
>     COMP =~ comp_1 + comp_2 + comp_3
>     LIKE =~ like_1 + like_2 + like_3
>     CUSA =~ cusa
>     CUSL =~ cusl_1 + cusl_2 + cusl_3
>     CUSA ~ COMP + LIKE
>     CUSL ~ COMP + LIKE + CUSA
> """, seed=1)
> print(fit)              # measurement model, structural model and every check, explained
> print(pm.advise(fit))   # what to do about a weak item or two constructs that are too alike
> print(fit.write_up())   # a paragraph for your methods and results chapter
> ```
>
> The reading tells you whether each construct is measured well (loadings of 0.708 or more, reliability between
> 0.70 and 0.95, AVE of 0.50 or more, HTMT below 0.85), which paths are significant (bootstrap intervals), how
> much each outcome is explained (R-squared) and how large each effect is (f-squared). Every table is a pandas
> DataFrame (`fit.paths`, `fit.reliability`, `fit.htmt`...). See the [PLS-SEM how-to](how-to/pls_sem.md).

## 5. Wiring the integrator must add to shared files

Only the export in section 1. Notes on shared dictionaries (no edit needed, but the integrator may prefer to move
them into the shared files):

- At import, `pls_sem.py` adds its references with `SOURCES.setdefault(...)` and `CITE.setdefault(...)` (keys
  `hair_pls2022`, `hair_risher2019`, `hair_silver2011`, `henseler_htmt2015`, `fornell_larcker1981`,
  `franke_sarstedt2019`, `dijkstra_henseler2015`, `cenfetelli2009`, `kock_hadaya2018`, `cohen1988`, `zhao2010`,
  `lohmoller1989`, `shmueli2019`, `shmueli2016`, `sarstedt_hoc2019`, `tenenhaus2005`), because `Decision.explain`
  looks citations up in `CITE`.
- It adds `ISSUES.setdefault("pls_sem", ("PLS-SEM measurement and structural model", "Model pengukuran dan
  struktural PLS-SEM"))`, because `DecisionReport._clear_line` looks every clear family up in `ISSUES` (without it,
  `print(pm.advise(fit))` would raise `KeyError` when all PLS-SEM checks pass). Suggested permanent fix in
  `_advice_core.py`: add that entry to `ISSUES` (and possibly make `_clear_line` fall back to the family name).
- It adds Indonesian names for its statistic labels to `_i18n.LABELS["id"]` with `setdefault` (`"smallest detectable
  path"`, `"lowest loading"`, `"lowest rho_C"`, `"lowest AVE"`, `"highest HTMT"`, `"highest VIF"`, `"lowest R2"`,
  `"lowest Q2_predict"`), because `Result.numbers_line` translates `statistic_name` through that dict.

## 6. Datasets added

| Name | Source |
|---|---|
| `corp_rep` | R package seminr 2.6.0, `corp_rep_data` (Hair, Hult, Ringle & Sarstedt, 2022, PLS-SEM primer, 3rd ed.; Hair et al., 2021, PLS-SEM using R). 344 rows, 41 columns; the 11 answers coded -99 are empty cells. Distributed with seminr (GPL-3) for teaching. |
| `mobi` | R package seminr 2.6.0, `mobi`: ECSI mobile phone customer satisfaction data (Tenenhaus, Esposito Vinzi, Chatelin & Lauro, 2005). 250 rows, 24 columns, 1-10 scale. Distributed with seminr (GPL-3). |

The `.txt` files give the first-line description, source, citation, licence note and every column.

## 7. Reference checks

R 4.3.3, seminr 2.6.0 (`estimate_pls` with `composite()` constructs; `summary()`, `bootstrap_model()`,
`predict_pls()`, `higher_composite(method = two_stage)`, `interaction_term(method = two_stage)`); R plspm algorithm
from github.com/cran/plspm (`get_weights.R`, centroid scheme, tol 1e-14). Models: corp_rep simple model (COMP, LIKE,
CUSA, CUSL; mean replacement of the 11 missing answers), corp_rep extended model (+ formative QUAL, PERF, CSOR,
ATTR), mobi ECSI model (path and factor schemes, and Image as mode B), a mobi higher-order model (Perception from
Quality and Value) and a corp_rep moderation model (CUSA x switching costs). R scripts: `ref.R`, `ref_predict.R`,
`ref_hoc.R`, `ref_mod.R`, `plspm_centroid.R` (kept outside the worktree in `/home/user/work/pls_scripts/`; the
R code is summarised in the docstring and comments of `tests/test_pls_sem.py`).

Complete comparisons (every entry of every table, max absolute difference):

| Table (5 models: corp simple, corp extended, mobi, mobi factor, mobi Image mode B) | Max abs. difference | Tolerance in tests |
|---|---|---|
| path coefficients, outer loadings, outer weights | 4e-15 | 1e-9 |
| R-squared, adjusted R-squared | 3e-15 | 1e-9 |
| alpha, rho_A, rho_C, AVE (reflective and single-item constructs) | 3e-15 | 1e-9 |
| HTMT, Fornell-Larcker, cross-loadings | 4e-15 | 1e-9 |
| item VIF, inner VIF | 1e-14 | 1e-9 |
| f-squared (refits the model without each path), total effects, total indirect effects | 8e-15 | 1e-9 |
| AIC, BIC | 2.4e-12 | 1e-8 |
| first 5 rows of construct scores; number of iterations | 5e-15; equal | - |
| centroid scheme paths and loadings vs R plspm algorithm (corp simple, mobi, corp extended) | 1e-10 | 1e-8 |
| PLSpredict leave-one-out: RMSE and MAE of PLS and LM, Q2_predict (corp simple DA and EA, corp extended DA) vs seminr `predict_pls(noFolds = NULL)` | 7e-15 | 1e-10 |
| higher-order model: paths, HOC loadings and weights, R2, first-stage paths and loadings vs seminr two-stage | 1e-12 | 1e-9 |
| higher-order model: f2, reliability, HTMT vs seminr (printed to 3 decimals) | < 5e-4 | 5e-4 |
| moderation model: paths, R2, adjusted R2, loadings, interaction loading (SD of product) and weight vs seminr | 1e-12 | 1e-9 |
| moderation model: f2, inner VIF, HTMT vs seminr (3 decimals); f2 of the interaction's parts NaN as in seminr | < 5e-4 | 5e-4 |

Selected individual numbers (ours vs reference):

| Number | Reference | Ours | Reference value | Tolerance |
|---|---|---|---|---|
| corp_rep simple: path COMP -> CUSA | seminr estimate_pls (path_coef) | 0.1620512249 | 0.1620512249 | 1e-9 |
| corp_rep simple: path LIKE -> CUSA | seminr estimate_pls (path_coef) | 0.4238696061 | 0.4238696061 | 1e-9 |
| corp_rep simple: path COMP -> CUSL | seminr estimate_pls (path_coef) | 0.0091745431 | 0.0091745431 | 1e-9 |
| corp_rep simple: path LIKE -> CUSL | seminr estimate_pls (path_coef) | 0.3420694366 | 0.3420694366 | 1e-9 |
| corp_rep simple: path CUSA -> CUSL | seminr estimate_pls (path_coef) | 0.5044663085 | 0.5044663085 | 1e-9 |
| corp_rep simple: R2 CUSL | seminr rSquared | 0.5620387600 | 0.5620387600 | 1e-9 |
| corp_rep simple: adj R2 CUSA | seminr rSquared | 0.2904304461 | 0.2904304461 | 1e-9 |
| corp_rep simple: alpha COMP | seminr summary()$reliability | 0.7760282730 | 0.7760282730 | 1e-9 |
| corp_rep simple: rho_a COMP | seminr summary()$reliability | 0.8318793121 | 0.8318793121 | 1e-9 |
| corp_rep simple: rho_c COMP | seminr summary()$reliability | 0.8646150532 | 0.8646150532 | 1e-9 |
| corp_rep simple: ave COMP | seminr summary()$reliability | 0.6805816478 | 0.6805816478 | 1e-9 |
| corp_rep simple: alpha LIKE | seminr summary()$reliability | 0.8309866384 | 0.8309866384 | 1e-9 |
| corp_rep simple: rho_a LIKE | seminr summary()$reliability | 0.8360572904 | 0.8360572904 | 1e-9 |
| corp_rep simple: rho_c LIKE | seminr summary()$reliability | 0.8985663777 | 0.8985663777 | 1e-9 |
| corp_rep simple: ave LIKE | seminr summary()$reliability | 0.7470805458 | 0.7470805458 | 1e-9 |
| corp_rep simple: alpha CUSL | seminr summary()$reliability | 0.8309881696 | 0.8309881696 | 1e-9 |
| corp_rep simple: rho_a CUSL | seminr summary()$reliability | 0.8390415082 | 0.8390415082 | 1e-9 |
| corp_rep simple: rho_c CUSL | seminr summary()$reliability | 0.8990670940 | 0.8990670940 | 1e-9 |
| corp_rep simple: ave CUSL | seminr summary()$reliability | 0.7484172402 | 0.7484172402 | 1e-9 |
| corp_rep simple: HTMT LIKE-COMP | seminr HTMT() | 0.7797567143 | 0.7797567143 | 1e-9 |
| corp_rep simple: HTMT CUSL-CUSA | seminr HTMT() | 0.7546137745 | 0.7546137745 | 1e-9 |
| corp_rep simple: f2 COMP -> CUSA | seminr summary()$fSquare | 0.0217275084 | 0.0217275084 | 1e-9 |
| corp_rep simple: f2 CUSA -> CUSL | seminr summary()$fSquare | 0.4009802785 | 0.4009802785 | 1e-9 |
| corp_rep simple: BIC CUSL | seminr summary()$it_criteria | -261.6538434734 | -261.6538434734 | 1e-8 |
| corp_rep simple: item VIF cusl_2 | seminr summary()$validity$vif_items | 2.5638674224 | 2.5638674224 | 1e-9 |
| corp_rep extended: path QUAL -> COMP | seminr estimate_pls (mode_B) | 0.4296594965 | 0.4296594965 | 1e-9 |
| corp_rep extended: path PERF -> COMP | seminr estimate_pls (mode_B) | 0.2954606675 | 0.2954606675 | 1e-9 |
| corp_rep extended: path CSOR -> LIKE | seminr estimate_pls (mode_B) | 0.1784305366 | 0.1784305366 | 1e-9 |
| corp_rep extended: path ATTR -> LIKE | seminr estimate_pls (mode_B) | 0.1670580780 | 0.1670580780 | 1e-9 |
| corp_rep extended: path CUSA -> CUSL | seminr estimate_pls (mode_B) | 0.5050124501 | 0.5050124501 | 1e-9 |
| corp_rep extended: weight qual_1 | seminr outer_weights | 0.2023888121 | 0.2023888121 | 1e-9 |
| corp_rep extended: loading qual_1 | seminr outer_loadings | 0.7405210209 | 0.7405210209 | 1e-9 |
| corp_rep extended: weight csor_2 | seminr outer_weights | 0.0372243249 | 0.0372243249 | 1e-9 |
| corp_rep extended: loading csor_2 | seminr outer_loadings | 0.5705026340 | 0.5705026340 | 1e-9 |
| corp_rep extended: weight attr_3 | seminr outer_weights | 0.6575638797 | 0.6575638797 | 1e-9 |
| corp_rep extended: loading attr_3 | seminr outer_loadings | 0.8909212138 | 0.8909212138 | 1e-9 |
| corp_rep extended: outer VIF qual_3 | seminr vif_items | 2.2692706062 | 2.2692706062 | 1e-9 |
| mobi ECSI: path Image -> Expectation | seminr estimate_pls | 0.5049139336 | 0.5049139336 | 1e-9 |
| mobi ECSI: path Quality -> Satisfaction | seminr estimate_pls | 0.5120239400 | 0.5120239400 | 1e-9 |
| mobi ECSI: path Satisfaction -> Loyalty | seminr estimate_pls | 0.4854776236 | 0.4854776236 | 1e-9 |
| mobi ECSI: path Complaints -> Loyalty | seminr estimate_pls | 0.0669260690 | 0.0669260690 | 1e-9 |
| mobi ECSI: R2 Satisfaction | seminr rSquared | 0.6810782914 | 0.6810782914 | 1e-9 |
| mobi ECSI: total effect Image -> Loyalty | seminr total_effects | 0.3987323842 | 0.3987323842 | 1e-9 |
| mobi factor scheme: path Image -> Expectation | seminr path_factorial | 0.5049431380 | 0.5049431380 | 1e-9 |
| mobi Image mode B: weight IMAG4 | seminr mode_B | 0.3701550884 | 0.3701550884 | 1e-9 |
| moderation: path CUSA*SC -> CUSL | seminr two_stage interaction | -0.0713551884 | -0.0713551884 | 1e-9 |
| moderation: interaction loading | seminr outer_loadings | 1.1846473613 | 1.1846473613 | 1e-9 |
| HOC: path Image -> Perception | seminr higher_composite two_stage | 0.6136108714 | 0.6136108714 | 1e-9 |
| HOC: loading of Quality on Perception | seminr outer_loadings | 0.9243172672 | 0.9243172672 | 1e-9 |
| centroid: path CUSA -> CUSL (corp simple) | R plspm get_weights centroid | 0.5018027260 | 0.5018027260 | 1e-8 |
| PLSpredict LOO DA: RMSE PLS cusl_2 | seminr predict_pls | 1.2399829632 | 1.2399829632 | 1e-10 |
| PLSpredict LOO DA: RMSE LM cusl_2 | seminr predict_pls | 1.2545144907 | 1.2545144907 | 1e-10 |
| PLSpredict LOO DA: Q2_predict cusl_2 | from seminr predict_pls residuals | 0.4914475465 | 0.4914475465 | 1e-10 |

Bootstrap (plausibility within Monte Carlo error; random numbers differ from seminr): corp simple, 1,000 resamples
(seed 11) vs seminr 2,000 (seed 123): SD of the five paths within 12% (e.g. COMP -> CUSA 0.066 vs 0.0666),
interval bounds within 0.03, the same paths significant (COMP -> CUSL not significant); HTMT COMP-LIKE one-sided 95%
upper bound within 0.02 of seminr's 0.8467; indirect COMP -> CUSA -> CUSL SD within 15% of 0.0345. Formative weight
qual_1 SD within 20% of 0.0600; HOC and moderation path SDs within 25% of seminr's (0.052, 0.028; 0.032). Percentile
intervals use R's default quantile (type 7); `p_boot` is seminr's `2 * min(mean(b <= 0), mean(b > 0))`.

## 8. Gaps

- **Q2 by blindfolding** (omission distance D = 7, construct cross-validated redundancy): not included. seminr has no
  blindfolding and no other installed reference implements it, so it could not be verified. PLSpredict's
  Q2_predict (Shmueli et al., 2019), which is verified, covers out-of-sample predictive relevance.
- **SRMR** (model fit): not included; no installed reference (seminr does not report it for PLS, cSEM is not
  installed); Hair et al. (2022) also note that fit measures are of limited use in PLS-SEM.
- **BCa bootstrap intervals**: not included; seminr offers only percentile intervals, which Hair et al. (2022)
  recommend, so BCa could not be matched to a reference.
- **PLSpredict for models with higher-order constructs or interaction terms**: refused with a clear message (seminr
  also refuses HOC; for interactions run PLSpredict on the main-effects model). In-sample PLSpredict metrics are not
  reported (only the out-of-sample metrics the guidelines use).
- **Higher-order constructs**: only the disjoint two-stage approach and two levels; the repeated indicators and
  embedded two-stage approaches are not included. Combining higher-order constructs with interaction terms in one
  model is refused.
- **Moderation**: two-way interactions with the two-stage approach only (no product-indicator or orthogonalizing
  approaches, no three-way interactions). Multigroup analysis (MICOM, PLS-MGA) is not included.
- **Consistent PLS (PLSc)** for common-factor models (seminr's `reflective()`) is not included; `=~` estimates
  composite mode A, as the PLS-SEM primer and SmartPLS default do.
- The Python `plspm` port in `/tmp/refenv` disagrees with seminr and with R plspm for all schemes, so it was not used
  as a reference (R plspm's own algorithm from GitHub was used for the centroid scheme instead).
- The docs could not be built with `mkdocs build --strict` (mkdocs is not installed here); all relative links in the
  four pages were checked to point to existing files.

## 9. Tests, coverage and checks

- `tests/test_pls_sem.py`: 111 tests, about 10-18 seconds.
- Coverage (`--cov=plainmetrics`): `pls_sem.py` 100% of lines (99% with branches), `_pls_sem_core.py` 100% of lines
  (99% with branches). (`--cov=plainmetrics.pls_sem` makes coverage import numpy twice in this environment; use
  `--cov=plainmetrics`.)
- `ruff check src tests`, `ruff format --check src tests`: pass. `mypy` (project config) and
  `mypy --disallow-untyped-defs --disallow-incomplete-defs` on both modules: no errors.
- Full suite `PYTHONPATH=$PWD/src /tmp/pmenv414/bin/python -m pytest -q`: all pass (2 warnings come from
  existing statsmodels tests).
- Also run in a separate "oldest-like" venv (numpy 2.2, scipy 1.15, pandas 2.3, statsmodels 0.14, no matplotlib):
  the PLS-SEM tests pass (matplotlib tests skipped), and the module imports without matplotlib.
