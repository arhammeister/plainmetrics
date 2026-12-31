# Changelog

All notable changes to plainmetrics are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

**Group comparisons, nonparametric tests and post-hoc tests** (all checked against R)

- t-tests: `ttest()`, `one_sample_ttest()`, `independent_ttest()` (Welch by default, Student on request) and
  `paired_ttest()`, with mean differences and CIs, Cohen's d (or d_z) and Hedges' g with CIs, one- or two-sided.
- ANOVA family: `anova_oneway()` (classic, Welch, Brown-Forsythe; eta, omega and epsilon squared, Cohen's f),
  `anova()` (factorial, Type I/II/III, ANCOVA), `ancova()` (slopes check, adjusted means), `rm_anova()`
  (repeated measures and mixed designs; Mauchly, Greenhouse-Geisser, Huynh-Feldt; generalized eta squared),
  `manova()` (Pillai, Wilks, Hotelling-Lawley, Roy) and checks `box_m()`, `levene()`, `bartlett()`,
  `group_assumptions()`.
- Counts and categories: `chi_square()`, `chi_square_gof()`, `fisher_exact()` (exact r x c), `mcnemar()`,
  `bowker()`, `stuart_maxwell()`, `cochran_q()`, `cochran_armitage()`, `linear_by_linear()`,
  `cochran_mantel_haenszel()`, `binomial_test()`.
- Nonparametric tests (37): sign, Wilcoxon signed-rank, Mann-Whitney, Brunner-Munzel, Kruskal-Wallis,
  van der Waerden, Savage, Mood's median, Jonckheere-Terpstra, Friedman, Quade, Page, Kendall's W,
  Fligner-Killeen, Ansari-Bradley, Mood, Siegel-Tukey, Klotz, Conover squared ranks, Kolmogorov-Smirnov,
  Cramer-von Mises, Anderson-Darling k-sample, runs, Wald-Wolfowitz, Mann-Kendall, Cox-Stuart, Spearman,
  Kendall (tau-b, tau-c), Goodman-Kruskal gamma, Somers' d, permutation, bootstrap test and CI, Theil-Sen,
  with Hodges-Lehmann estimates, rank-biserial correlation, Cliff's delta and Vargha-Delaney A.
- Post-hoc tests: `posthoc()` with 27 methods (Tukey, LSD, Bonferroni, Sidak, Holm, Hochberg, Hommel, BH, BY,
  Scheffe, SNK, Duncan, REGWQ, GT2, Gabriel, Dunnett, Games-Howell, Tamhane T2, Dunnett T3, Welch t, Dunn,
  Conover-Iman, Nemenyi, DSCF, van der Waerden, pairwise Mann-Whitney, Dunn vs control), `posthoc_blocks()`
  (7 methods), `posthoc_cochran()`, `posthoc_proportions()` (Marascuilo, pairwise z) and `p_adjust()`.
- Choosing: `which_test()`, `which_posthoc()` and one-call `compare()`; `advise()` now weighs
  `group_assumptions()` results and suggests the comparison to run.
- Plots: `plot_groups()`, `plot_interaction()`, `plot_posthoc()`.
- Every result explains itself in English and Bahasa Indonesia, with effect sizes and next steps; when a
  result is not significant, it points to `power_ttest()` or `power_anova()` for the sample size needed.
- Docs: a tutorial, how-to recipes, a reference with the R function behind each number, an explanation page
  and a Bahasa Indonesia page.

- Scale reliability for questionnaire scales, in one call: `pm.reliability(df, scales)` gives
  Cronbach's alpha (raw and standardized, Feldt confidence interval, alpha if item deleted,
  corrected item-total correlations), McDonald's omega, composite reliability rho_C, rho_A
  (Dijkstra & Henseler), AVE and item loadings for every scale, plus HTMT and HTMT2 between scales.
  `report.table()`, `report.items()` and `report.htmt()` give the tables. Single measures:
  `pm.cronbach_alpha`, `pm.omega`, `pm.composite_reliability`, `pm.rho_a`, `pm.ave`, `pm.htmt`.
  Reverse-coding with `reverse=` and `scale_range=`, and a warning that names items running against
  the rest of their scale. Checked against R psych, lavaan and semTools.
- Reusable number functions in `plainmetrics.scales` (`alpha_value`, `rho_a_value`, `rho_c_value`,
  `ave_value`, `omega_value`, `htmt_value`, `one_factor_loadings`) for PLS-SEM and your own code.
- `pm.advise()` weighs reliability results: what to do when alpha and omega disagree, when every
  measure is low, when it is above 0.95, when AVE is below 0.50, and when HTMT flags two scales.
- `pm.datasets`: two small real datasets that work offline, `holzinger()` (Holzinger & Swineford,
  1939) and `political_democracy()` (Bollen, 1989).
- Docs: how-to, reference and explanation pages for reliability, and a page in Bahasa Indonesia.
- Mediation, moderation and conditional process analysis (the regression models of Hayes' PROCESS),
  explained in plain English and Bahasa Indonesia: `pm.mediation` (simple, parallel and serial),
  `pm.moderation` (one moderator, two moderators, three-way), `pm.moderated_mediation` (first stage,
  second stage, both stages, with or without the direct path, and two moderators), `pm.mediated_moderation`
  and `pm.process(model=...)` for PROCESS models 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 21, 58 and 59. Percentile or
  bias-corrected bootstrap intervals (seeded), the Sobel test as a second check, contrasts between indirect
  effects, standardized indirect effects, the index of moderated mediation, conditional indirect and direct
  effects, simple slopes, Johnson-Neyman regions with a plot, R-squared change and f2 for interactions,
  mean-centering, robust standard errors, covariates, the type of mediation (Zhao et al., 2010), the
  regression checks of every equation, a results paragraph, and a plain note on what data cannot show.
  Checked against R `lm` and lavaan.
- Context-aware advice: `pm.context(field, theme, outcome=..., predictors=..., mediators=...,
  moderators=..., controls=...)` describes your study (eight fields, named in English or Indonesian).
  `pm.explain(model, context=ctx)` then judges each predictor's partial correlation and f2 against your
  field's benchmarks (Cohen; Gignac & Szodorai; Kraft; Bosco et al.), adds field notes (economic and
  clinical significance, common method bias, grouped students) and warns about role mix-ups: a mediator
  entered as a predictor, a moderator without a product term, controls read as effects, an outcome that
  differs from your plan. `pm.advise(model, context=ctx)` adds a "Next analyses for your study" decision
  with code and treats overlap among control variables as needing no action.
- Dummy variables: `pm.make_dummies(df, column, reference=...)` builds 0/1 columns with a chosen reference
  group, `pm.seasonal_dummies()` builds quarter, month or weekday dummies, `pm.dummy_trap()` catches a full set
  of dummies next to a constant, and `pm.chow_test()` tests for a structural break (checked against R
  strucchange).
- Power analysis and sample size: `pm.power_ttest` (two-sample, one-sample, paired, unequal groups),
  `pm.power_anova`, `pm.power_regression` (whole model or a tested subset), `pm.power_correlation` and
  `pm.power_chisq` solve for n, power or the smallest detectable effect, checked against R pwr and G*Power.
- `pm.advise()` weighs mediation and moderation findings: Sobel and bootstrap disagreeing, an indirect effect
  that is not supported, conditional indirect effects without a significant index, and an interaction that
  is not significant.
- Survival analysis: `pm.kaplan_meier()` (curves, medians with confidence intervals, survival at chosen
  times, log, log-log or plain intervals), `pm.logrank()` (log-rank and Peto-Peto), `pm.cox()` (hazard
  ratios, likelihood ratio test, Harrell's concordance, Efron or Breslow ties, strata) and
  `pm.proportional_hazards()` (Grambsch-Therneau test per term and global, km, rank, identity or log
  time). `pm.explain()` reads statsmodels `PHReg` fits. `pm.survival_regression()` fits Weibull,
  exponential, log-normal and log-logistic models, read as time ratios (and hazard ratios for Weibull),
  and compares the four shapes by AIC. Checks: events and censoring, events per predictor. Checked against
  R survival (`survfit`, `survdiff`, `coxph`, `cox.zph`, `concordance`, `survreg`).
- Difference-in-differences: `pm.did()` (2x2 or two-way fixed effects, covariates, clustered standard
  errors with fixest's small-sample correction, the 2x2 table of means) with a parallel pre-trend test,
  a staggered-timing check and a cluster-count check; `pm.event_study()` (effects period by period, binned
  end points, joint F test of the leads). Checked against R `lm` + `sandwich`.
- Propensity score matching and weighting: `pm.match()` (1:k nearest neighbour with or without
  replacement and caliper, or inverse probability weights for the ATT or ATE), balance table with
  standardised mean differences and variance ratios before and after, overlap and extreme-weight checks,
  effective sample size, and the effect with pair-clustered or robust standard errors. Checked against
  R MatchIt.
- Spatial models: `pm.morans_i()` (randomisation or normality, one or two-sided), `pm.spatial_diagnostics()`
  (Moran's I of OLS residuals and the LM-error, LM-lag, robust and SARMA tests) and
  `pm.spatial_regression()` (maximum likelihood spatial lag and spatial error models, likelihood ratio test,
  direct, indirect and total effects, LM test on the lag model's residuals). Weights from any n x n array,
  DataFrame or libpysal `W`. Checked against R spdep and spatialreg.
- `pm.ppml()`: Poisson pseudo-maximum likelihood for gravity models, with any number of fixed effects
  (repeated fixed-effect columns and all-zero groups dropped, as fixest does), clustered or robust standard
  errors, elasticities and percentage changes, and the RESET test for PPML. Checked against R `glm` +
  `sandwich`.
- Every new report has `.plot()` (survival curves, hazard drift over time, event study, love plot),
  `.tables`, `.estimates` and Bahasa Indonesia text. `pm.advise()` weighs six new families: Cox
  assumptions, survival shape, difference-in-differences design, balance, spatial dependence and PPML shape.
- Docs: a tutorial, how-to, reference and explanation pages for these models, and a page in Bahasa
  Indonesia. The R code behind every reference number is in `tests/reference/survival_designs.R`.

## [0.3.0] - 2026-12-31

This release adds a decision advisor: when checks disagree, it weighs them
together and says what to do. Everything from 0.1.0 and 0.2.0 works as before.

### Added

**Decision advisor**

- `advise(obj)`: one call that weighs all check results together, family by
  family. For each family that found a problem, gave mixed results or needs a
  choice between models, it explains why the checks disagree and which to
  trust, lists the options (A, B, C, D) with when each fits, what it gains,
  what it costs and code to try it, and suggests the option that suits the
  data, with the textbook or article behind the advice.
- Takes a fitted model (runs its checks first), a `Report`, a `Result`, a list
  of them, a fixed and a random effects model (runs the Hausman test),
  Bayesian posterior samples, a Series or a DataFrame. `model=` passes the
  model behind results you already have; `goal="predict"` tunes the advice for
  prediction.
- Covers every family of checks: functional form, multicollinearity,
  influential rows, heteroskedasticity, autocorrelation, normality, yes/no
  models, count models, panel models, instrumental variables, stationarity,
  cointegration, and Bayesian sampling and fit.
- Weighs results across families, for example: fix the model's shape first
  when RESET fails; use Newey-West standard errors when the spread is uneven
  and errors are linked over time; look at influential rows when the errors
  are not bell-shaped; try negative binomial first when there is extra spread
  and extra zeros.
- New numbers behind the advice: a joint F test of the overlapping predictors
  (checked against the restricted and unrestricted sums of squares), the
  strongest correlated pair, an exact-collinearity check by matrix rank, and
  the Newey-West (1994) lag rule for HAC standard errors.
- `DecisionReport`, `Decision` and `Option` objects with `summary()`,
  `explain(level=..., language=...)`, `to_markdown()`, `to_dict()`, Jupyter
  display, `decision(issue)`, `mixed`, `clear`, `references` and
  `write_up()`, which adds wording for the suggested choices to the methods
  paragraph.
- All advice in English and Bahasa Indonesia, with 35 cited sources.
- `suggest()` now points to `advise()`.

**Explanations and translations**

- Bahasa Indonesia for Cook's distance, the overall verdict of
  `normality_tests()`, the robust standard errors note of `explain()`, the
  skipped-White note, and the names of more statistics.

**Docs and examples**

- Docs are grouped in four parts: tutorial, how-to recipes, reference and
  explanation. New pages: how to decide when checks disagree, the advisor
  reference, how the advisor weighs mixed results, and a Bahasa Indonesia page.
- `examples/advise_real_data.py` on the Longley, Engel and US macro data that
  ship with statsmodels.
- Tests: Longley VIFs checked against R's `car::vif`, the joint F test against
  the textbook formula, the HAC lag rule against its formula, every advice path
  in every family, Indonesian completeness and reading level.

### Changed

- `influence()` results now carry the numbers behind the verdict in `params`,
  so the explanation can be translated. The English text is unchanged.

## [0.2.0] - 2026-12-31

This release reads whole regression models, frequentist and Bayesian, in
plain English. Everything from 0.1.0 works as before.

### Added

**Explain a whole model**

- `explain(model)`: one call that says what kind of model it is, what each
  coefficient means on a scale people can picture, how well the model fits,
  and runs the checks that suit that model. Reads OLS, WLS, GLS, logit,
  probit, Poisson, negative binomial, GLM (any family and link), quantile
  regression, robust regression (RLM), lasso/ridge/elastic net, linearmodels
  panel models (fixed effects, random effects, pooled) and IV models, and
  Bayesian posterior samples.
- Coefficients are explained as percent changes when y is logged,
  elasticities when both sides are logged, odds ratios and average changes
  in percentage points for logit, percentage points for probit, rate ratios
  for counts, changes at the chosen percentile for quantile regression,
  and within-entity changes for fixed effects. Dummies read as "going from
  0 to 1", categories against the reference group, interactions as "the
  effect of x changes with z".
- `ModelReport` and `Coefficient` objects, with `coefficient(name)`,
  `coefficients_frame()`, `to_dict()`, `to_markdown()` and Jupyter display.
  `ModelReport` is a `Report`, so `.results`, `.problems`, `.summary()` and
  `.write_up()` work as before.
- `model_kind(model)`: which kind of model plainmetrics takes it for.

**New checks**

- Yes/no models: `hosmer_lemeshow()`, `link_test()`, `classification()`
  (AUC, accuracy, sensitivity, specificity, against always guessing the
  common outcome), `separation()`.
- Count models: `overdispersion()` (Cameron-Trivedi) and `excess_zeros()`.
- `influence()`: Cook's distance, naming the most influential rows.
- `poolability()`: F test for fixed effects against pooled OLS.
- Normality: `anderson_darling()`, `lilliefors()`, `dagostino()`,
  `shapiro_francia()`, and `normality_tests()`, which runs all six tests
  with one overall verdict. Works on residuals of statsmodels and
  linearmodels models, and explains why normality is not checked for
  logit, probit, count, quantile and robust models.

**Bayesian models (`plainmetrics.bayes`)**

- `bayes.diagnose(idata)`: R-hat, effective sample size (bulk and tail),
  divergences, E-BFMI, tree depth, posterior predictive check and PSIS-LOO,
  for ArviZ InferenceData or DataTree from PyMC, Bambi and others.
- `explain(idata)`: posterior mean, highest density interval, probability
  of direction and, with `rope=`, the probability that an effect is too
  small to matter.
- R-hat, ESS, E-BFMI and HDI are computed with NumPy and match ArviZ to
  many decimal places in the tests. ArviZ is an optional extra
  (`pip install "plainmetrics[bayes]"`), needed only for PSIS-LOO.

**Explanations and output**

- Write-up sentences for the new tests, and "How to read it" lines at the
  student level.
- Bahasa Indonesia names for every new check, and full translations for
  the new normality tests, Hosmer-Lemeshow, link test, overdispersion and
  the fixed effects F test.
- `suggest()` now points to `explain()` for any fitted model and to the
  Bayesian checks for posterior samples.

**Notebooks for students**

- Two Google Colab notebooks in `notebooks/`, in Bahasa Indonesia and
  English, for a thesis regression on the student's own CSV or Excel file:
  upload, regression table in plain words, classic assumption checks,
  common fixes, plots, write-up and an Excel export. They pin the version
  released on PyPI, and a test runs every cell.

**Project and release standards**

- Releases now carry SLSA build provenance (GitHub artifact attestations),
  PyPI attestations (PEP 740), a CycloneDX software bill of materials and
  SHA-256 checksums. The publish workflow checks that the tag matches the
  package version.
- CI adds a 90% coverage floor, mypy type checking and a strict docs build.
- Pre-commit hooks (ruff, mypy and basic file checks), CODEOWNERS, Read the
  Docs settings, a test for the reading level of explanations, and a
  written quality standard, git workflow and release checklist in
  CONTRIBUTING.md.
- New docs pages: explaining a whole model, Bayesian models, yes/no and
  count checks, and all normality tests.
- A Sponsor button and a "Support plainmetrics" section in the README.

### Changed

- A report with no checks now says "No checks were run" instead of "No
  problems found".

### Fixed

- `vif()` no longer fails on negative binomial models, whose parameter
  list includes alpha.

## [0.1.0] - 2026-12-30

First release.

**Regression checks**

- `diagnose()`: runs the standard regression checks in one call and returns
  a `Report` with a one-line summary per test.
- Heteroskedasticity: `breusch_pagan()`, `white()`, `goldfeld_quandt()`.
- Autocorrelation: `durbin_watson()`, `breusch_godfrey()`, `ljung_box()`.
- Normality: `jarque_bera()`, `shapiro_wilk()`.
- Multicollinearity: `vif()`.
- Functional form: `reset()`, computed with standardised fitted values so it
  stays accurate when y is large.

**Time series, panel data and IV**

- Stationarity: `adf()`, `kpss()`, and `stationarity()` for both together.
- Cointegration: `engle_granger()`, `johansen()`.
- Granger causality: `granger()`.
- Panel data: `hausman()` for linearmodels or statsmodels results.
- Instrumental variables: `weak_instruments()`, `overidentification()`,
  `endogeneity()` and `diagnose_iv()` for linearmodels results.

**Output**

- `Result` and `Report` objects with `to_dict()`, `to_frame()` and
  `to_markdown()`, and a tidy table display in Jupyter.
- Reading levels: `set_options(level="student" | "standard" | "researcher")`.
- Bahasa Indonesia: `set_options(language="id")`, covering 14 tests and the
  report summaries.
- `Report.write_up()`: a methods paragraph for a thesis or paper.
- `plot()`: four diagnostic panels titled with each test's verdict.
- `suggest()`: lists the checks that fit a model, series or DataFrame.
- `set_options(show_guide_links=False)` hides links to longer guides.

**Project**

- Tested on Python 3.10 to 3.13 on Linux, Windows and macOS, and on the
  oldest supported statsmodels (0.14).
- Security policy, test policy, ruff linting, CodeQL and OpenSSF Scorecard,
  GitHub Actions pinned to exact versions, and Dependabot updates.
