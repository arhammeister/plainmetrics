# Changelog

All notable changes to plainmetrics are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.5.0] - 2027-01-01

The "for every field" release. plainmetrics now has a no-code app in Google Colab, split into modules so each
student opens only what their field needs, and it adds tools for engineering (including space), quality,
laboratories, logistics, operations, project management, geology, geophysics and actuarial science. It helps plan
a questionnaire and check its validity, reads messy machine logs, and tells one student's thesis as a story from
the questionnaire to chapter 4. Every number is checked against R, statsmodels or SciPy, or a textbook's worked
example, and every result explains itself in English and Bahasa Indonesia. Nothing from 0.1 to 0.4 was removed:
existing calls give the same answers.

### Added

**No-code app in Google Colab**

- `pm.gui(modules=[...])`: menus only (upload, column check, roles, Run, explained results and plots, Word report,
  English/Indonesian/both). Core module plus management and marketing, econometrics, engineering and quality,
  civil and environmental, electrical and signals, mechanical and materials, petroleum and mining, aerospace and
  space, geology, geophysics, chemistry and lab, logistics, operations, project management, and actuarial. One
  Open-in-Colab notebook per module (English and Indonesian) and an optional install extra per module, for example
  `pip install "plainmetrics[engineering]"`. Each form shows the one line of code that gives the same result.
- A "Kirim masukan / Send feedback" button and a "Give a star on GitHub" link. The feedback form's address is one
  setting (`plainmetrics.gui.FEEDBACK_FORM_URL`) and stays empty until the Google Form is ready.
- `pm.describe` and `pm.correlation` (Pearson, Spearman, Kendall with intervals).

**Machine logs and messy exports**

- `pm.read_log(file)`: CSV, TSV, fixed-width and delimited text, Excel, JSON/JSONL and key=value logs from machines
  and PLCs. Finds the delimiter, header, time stamps, units, status codes and readings, and shows "What I read"
  (unread rows, missing time stamps, duplicates, gaps, impossible values) before any analysis. Saveable per-machine
  recipes (JSON or YAML), tidy long tables, downtime, MTBF, MTTR and availability, event-code Pareto, trends, and a
  one-page Word report. `pm.read_whatsapp` and `pm.read_google_form` read chat and form exports. Files are treated
  as untrusted: size and row limits, safe zip handling, nothing is run and nothing goes to the network.

**Questionnaires and validity**

- `pm.questionnaire(method, constructs=[...])`: from a method to a questionnaire: scale, items per construct, freshly
  written example statements (never copied from published scales; the original scale is named so you can cite it),
  minimum sample size, coding, and a Word file or Google-Forms-friendly sheet, in English, Indonesian or both.
- `pm.read_questionnaire(file)`: from a questionnaire or its answers to the methods that fit, with what is missing.
- Content validity from expert ratings: `pm.content_validity` (I-CVI, S-CVI/Ave, S-CVI/UA, modified kappa),
  `pm.lawshe_cvr` (exact critical values of Ayre and Scally) and `pm.aikens_v` (score interval, exact p).
- `pm.criterion_validity` (concurrent or predictive, incremental validity) and `pm.nomological_validity`.
- PLS-SEM: `fit.fit_indices()` (SRMR and d_ULS, as R cSEM), `fit.blindfolding()` (Q-squared, as R semPLS) and
  `fit.bca()` (BCa intervals for paths, total and indirect effects, as R boot).
- Storytelling guide: Sari's coffee-shop loyalty thesis, from the research question to chapter 4, in English and
  Indonesian, as web pages, PDF and Word; every code block runs in the tests. Practice data set `coffee_shop`.

**Engineering, quality, laboratory, logistics and operations**

- Control charts (X-bar R/S, I-MR, p, np, c, u, CUSUM, EWMA) with Western Electric and Nelson rules, phase I/II and
  ARL; process capability (Cp, Cpk, Pp, Ppk, Cpm, Box-Cox and percentile methods); DPMO; gage R&R and linearity;
  Pareto.
- Reliability: Weibull (MLE, median ranks, 3-parameter, censoring), exponential and lognormal life, B-life, system
  reliability (series, parallel, k-of-n), availability, Crow-AMSAA.
- Laboratory: calibration curves with inverse prediction, LOD/LOQ, Bland-Altman, Deming and Passing-Bablok
  regression, Grubbs, spike recovery, GUM uncertainty budget. Acceptance sampling plans with OC curves, tolerance
  intervals. Design of experiments: full and fractional factorial, Plackett-Burman, central composite and
  Box-Behnken designs, effects, Lenth's method and response-surface optimum.
- Logistics: forecasting (naive to Holt-Winters and Croston) with MAD, MAPE, RMSE, bias and tracking signal; EOQ,
  quantity discounts, production order quantity, safety stock, order-up-to, newsvendor, ABC/XYZ, risk pooling,
  bullwhip; queues (M/M/c, M/D/1, M/G/1, M/M/c/K) and Little's law; transportation and assignment problems.
- Operations and decisions: linear and integer programming with shadow prices, break-even, capacity, decision tables
  (EMV, EVPI and the classic criteria), job sequencing and Johnson's rule, line balancing, learning curves, OEE,
  FMEA, centre of gravity, time study, work sampling, overbooking, SERVQUAL; AHP (group and fuzzy), TOPSIS, SAW and
  weight sensitivity; Monte Carlo simulation and tornado charts.

**Engineering fields, including space, and geoscience**

- Extreme values (Gumbel, GEV, GPD, return levels, peaks over threshold), flood frequency and IDF curves;
  variograms, ordinary and universal kriging, IDW and cross-validation; signals (spectra, Welch, filters in Hz,
  autocorrelation, SNR); Kalman filter and least squares for known models, trajectory fitting; uncertainty
  propagation, Latin hypercube, Sobol indices, FORM, stress-strength, fault trees; fatigue (S-N, Basquin, Miner,
  rainflow); decline curves, porosity and permeability; censored data below a detection limit; seasonal Kendall;
  ROC and diagnostic tests, agreement; benchmark comparisons.
- Geology: circular and orientation statistics with stereonets and poles, compositional data (alr, clr, ilr,
  ternary diagrams, Folk classes), grain size, Markov facies chains, diversity, geochemical thresholds and
  pollution indices, point counts, weighted means with MSWD and York isochrons, pumping tests (Theis,
  Cooper-Jacob), water chemistry, grade-tonnage, b-values, Omori, recurrence, basic PSHA, probabilistic slope
  stability.
- Geophysics: linear and regularised inversion with roughening matrices, regional-residual separation, spectral
  depth, upward continuation, Euler deconvolution (profile), apparent resistivity and two-layer sounding,
  refraction, STA/LTA, event location, well logs (Archie, density and sonic porosity, shale volume), wavelet
  energy. Seven simulated practice data sets.

**Project management and actuarial science**

- Project management: `pm.cpm`, `pm.pert` (chance of finishing by a date), `pm.crash`, `pm.gantt`,
  `pm.schedule_risk` (Monte Carlo, criticality, P50/P80), `pm.earned_value` (SPI, CPI, EAC, TCPI, earned schedule),
  `pm.resource_plan`, `pm.critical_chain`, `pm.risk_register`, `pm.compare_projects`, `pm.npv`, `pm.irr`,
  `pm.cost_estimate`.
- Actuarial: life tables, survival probabilities, graduation, Lee-Carter and CBD models, multiple decrements,
  actual-versus-expected studies; annuities, life insurance values, net premiums, reserves and pensions; chain
  ladder with Mack standard errors, Bornhuetter-Ferguson, Cape Cod and bootstrap reserving; loss distributions,
  deductibles and limits, aggregate losses (Panjer and simulation); pricing GLMs, rate indications and credibility;
  VaR, TVaR, copulas and ruin probability.

**Quality of the package**

- Property-based (fuzz) tests with Hypothesis, and a nightly run against the newest and pre-release versions of
  numpy, pandas, SciPy and statsmodels.
- New modules pass `mypy --strict`; test coverage stays above 90%.

### Moved to 0.6.0

Listed in the release notes and the coverage map: among them SRMR and blindfolding for higher-order and
interaction PLS-SEM models, OCR of scanned logs, app forms for the remaining older methods, Taguchi and mixture
designs, accelerated life tests, MRP and aggregate planning, vehicle routing, Bingham fabric fits, MCMC and
multi-layer inversion, start-to-start project links, reserving tails, and Jewell and Hachemeister credibility.

## [0.4.0] - 2027-01-01

The New Year release. plainmetrics now reads your study's context, covers every common mediation and
moderation model, measures scale reliability, fits PLS-SEM, CFA and covariance SEM, multilevel models,
factor, component, cluster and conjoint analysis, and adds group tests, nonparametric tests, normality and
collinearity tests, categorical and limited outcomes, survival and policy-evaluation designs, time series,
dynamic panels, systems, filters and efficiency analysis. Every number is checked against R or a textbook
example, and every result explains itself in English and Bahasa Indonesia. Nothing from 0.1 to 0.3 was
removed: existing calls give the same answers.

### Added

**The easiest way in (no coding needed)**

- `pm.load(file)` reads a CSV or Excel file (sheet by name or position) and prints each column, the kind
  of values it holds and its empty cells. It tidies column names, drops empty rows and columns left over
  from Excel, and reads decimal-comma numbers (`3,5`) as numbers. In Google Colab, `pm.load()` opens an
  upload button; `pm.load("sample")` loads practice data. Only CSV and Excel files are read, nothing in
  them is run, and files over 100 MB are refused.
- `pm.analyze(data, y=..., x=...)` runs a whole analysis from column names, with no formula: it picks the
  method (linear regression for a number, logistic regression for yes/no, text predictors as groups),
  fits it, explains it, runs the checks and says what to do next. `group=` compares groups through
  `pm.compare`; `mediator=` and `moderator=` run the PROCESS models. It returns an `Analysis` with the
  method and why, what was done to the data, the full report, the model, the `which_method` options, the
  equivalent code and `.save("results.xlsx")`. Column names only reach a formula after a strict name
  check.
- `pm.check_data(df)`, `pm.start()` (a four-step guide) and `pm.language("id")` (every explanation in
  Bahasa Indonesia in one line).
- Plain error messages with the fix, in English and Bahasa Indonesia (`pm.DataProblem`): a misspelled
  column or file name comes with the closest match, text where a number is needed says how to make 0/1
  columns, and left-out rows are counted. The column checks in `compare`, the group and crosstab tests,
  `make_dummies`, `plot_interaction`, the PROCESS functions and the one-call model fitters now also
  suggest the closest column name.
- Two short Colab notebooks (four steps each): `notebooks/quick_start_en.ipynb` and
  `notebooks/mulai_cepat_id.ipynb`. A 5-minute quick start opens the README and the docs, with a how-to,
  a reference page, an explanation and an Indonesian page.
- One-click **Open in Colab** buttons for both quick starts at the top of the README and the quick-start
  pages. The quick-start notebooks now also ask a question in plain words and save a Word report.
- `pm.ask(data, "does price affect loyalty through trust?")`: a research question in plain words, in
  English or Bahasa Indonesia. It finds the column names in the question, gives each a role (outcome,
  predictor, mediator, moderator, groups) from linking words such as *affects*, *on*, *affected by*,
  *through*, *depends on*, *differ by*, *terhadap*, *memengaruhi*, *melalui* and *dimoderasi oleh*, says
  what it understood and runs `pm.analyze`. When it is not sure (a word fits two columns, no outcome, no
  predictor, a relationship with no direction) it runs nothing and lists the calls to choose from. Simple
  word rules only: nothing is sent over the network and the question is never run as code.
- A thesis-ready **Word report** in one call: `result.save_word("report.docx")` or
  `pm.word_report(result_or_report, "report.docx")`. It holds the research question and how it was read,
  the method and why, an APA-style table and write-up paragraph for a linear or logistic regression
  (numbers checked against R `lm` and `glm` on mtcars), the write-up of the checks, a table of the checks,
  the check plots and the plain-language explanation, in English, Bahasa Indonesia or both. Needs the new
  optional extra `pip install "plainmetrics[report]"` (python-docx). The file is written to a temporary
  file and moved into place, the name must end in `.docx`, and characters Word cannot hold are removed.
- **English and Bahasa Indonesia together**: `pm.language("both")` (or `set_options(language="both")`)
  shows every printed result, explanation, summary, Markdown and write-up in English and then in Bahasa
  Indonesia. One call can ask for it too: `result.explain(language="both")`. `"en"` and `"id"` work as
  before.
- The whole reading of a regression from `pm.explain` is now in Bahasa Indonesia: what the model is, each
  coefficient, how to read them and the fit, for OLS, WLS, GLS, logit, probit, Poisson, negative
  binomial, GLM, quantile, robust, penalised, panel and IV models. So are the separation, classification
  (AUC) and excess-zeros checks and the notes that `explain` adds. `Coefficient.sentence_id` holds each
  coefficient's Indonesian sentence. The English text is unchanged.

**Choosing a method**

- Research-question method picker: `pm.which_method(outcome, goal=, data_type=, groups=, repeated=,
  predictors=, mediator=, moderator=, latent=, clustered=, design=, outcomes=, n=, y=, x=, context=)`
  turns a student's research question into a method. It returns a `Decision` like `pm.advise()`: options
  A, B, C with when each fits, what it gains and costs, a suggested option with the reason and textbook
  sources, the checks to run before trusting the result, and runnable code with the student's own column
  names. It covers every family in plainmetrics: regression for numbers, ratings, yes/no, categories,
  counts, shares and survival times; several outcomes (SUR); mediation and moderation (PROCESS);
  questionnaire constructs; clustered and panel data; time series; spatial data; causal designs (DiD,
  event study, matching, cutoff, one treated unit, instruments, experiments); group comparisons (through
  `pm.which_test`); efficiency (DEA, SFA); reliability; and sample size. Methods that are planned but not
  in plainmetrics yet (automatic-bandwidth RDD, synthetic control, Callaway-Sant'Anna, SARAR and
  Durbin) are named with their planned version and never pointed at
  missing code. `pm.which_method(ask=True)` asks the questions one at a time for Colab and Jupyter. English
  and Bahasa Indonesia; answers are checked strictly and nothing typed is run as code. Docs: how-to,
  reference, explanation and an Indonesian page.

**Context-aware advice**

- Context-aware advice: `pm.context(field, theme, outcome=..., predictors=..., mediators=...,
  moderators=..., controls=...)` describes your study (eight fields, named in English or Indonesian).
  `pm.explain(model, context=ctx)` then judges each predictor's partial correlation and f2 against your
  field's benchmarks (Cohen; Gignac & Szodorai; Kraft; Bosco et al.), adds field notes (economic and
  clinical significance, common method bias, grouped students) and warns about role mix-ups: a mediator
  entered as a predictor, a moderator without a product term, controls read as effects, an outcome that
  differs from your plan. `pm.advise(model, context=ctx)` adds a "Next analyses for your study" decision
  with code and treats overlap among control variables as needing no action.

**Scale reliability**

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

**Mediation, moderation and conditional process analysis**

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
- `pm.advise()` weighs mediation and moderation findings: Sobel and bootstrap disagreeing, an indirect effect
  that is not supported, conditional indirect effects without a significant index, and an interaction that
  is not significant.

**Dummy variables and power analysis**

- Dummy variables: `pm.make_dummies(df, column, reference=...)` builds 0/1 columns with a chosen reference
  group, `pm.seasonal_dummies()` builds quarter, month or weekday dummies, `pm.dummy_trap()` catches a full set
  of dummies next to a constant, and `pm.chow_test()` tests for a structural break (checked against R
  strucchange).
- Power analysis and sample size: `pm.power_ttest` (two-sample, one-sample, paired, unequal groups),
  `pm.power_anova`, `pm.power_regression` (whole model or a tested subset), `pm.power_correlation` and
  `pm.power_chisq` solve for n, power or the smallest detectable effect, checked against R pwr and G*Power.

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
- `cramer_von_mises()` now covers every version in one call: the bell-shape check (one series or a model), one
  sample against a named distribution (`dist=`, `params=`) and two samples.
- Every result explains itself in English and Bahasa Indonesia, with effect sizes and next steps; when a
  result is not significant, it points to `power_ttest()` or `power_anova()` for the sample size needed.
- Docs: a tutorial, how-to recipes, a reference with the R function behind each number, an explanation page
  and a Bahasa Indonesia page.

**Every common normality test** (each matches R to at least nine digits;
script in `tests/reference/normality_more.R`)

- `kolmogorov_smirnov(x, mean=None, sd=None)`: against a bell curve you
  give (as R's `ks.test`), or with the data's own mean and spread and the
  Lilliefors p-value (as `nortest::lillie.test`).
- `cramer_von_mises(x)` (as `nortest::cvm.test`) and
  `pearson_chi_square(x, n_classes=None, adjust=True)` (as
  `nortest::pearson.test`).
- `skewness_test(x)` (D'Agostino) and `kurtosis_test(x)` (Anscombe-Glynn),
  as `fBasics::dagoTest` and `moments::agostino.test`/`anscombe.test`. They
  say which way the shape leans, and the next step fits that direction.
- `bonett_seier(x)`: a tail test based on Geary's measure, as
  `moments::bonett.test`.
- `ryan_joiner(x, alpha=0.05)`: Minitab's correlation test, with Ryan and
  Joiner's (1976) critical values and a p-value range.
- `normality_tests(x, include="all")` runs these after the main six. The
  default, `include="main"`, is unchanged.

**Multivariate normality** (matches the published iris example of R's MVN
package, and `psych::mardia`)

- `mardia(df)` (skewness and kurtosis), `henze_zirkler(df)`, `royston(df)`
  and `multivariate_normality(df)`, which runs them all and gives one verdict.

**Collinearity beyond VIF** (matches `car::vif`, `psych::cortest.bartlett`
and Belsley's diagnostics as `perturb::colldiag`; script in
`tests/reference/collinearity.R`)

- `tolerance(m)`, `condition_index(m)` (eigenvalues, condition indices and
  variance-decomposition proportions), `farrar_glauber(m)` (chi-square,
  F per predictor, t per partial correlation), `klein(m)`, `gvif(m)`
  (generalized VIF for factors, as `car::vif`) and
  `collinearity_indicators(m)` (determinant, red indicator, sum of
  1/eigenvalue, Leamer, Theil).
- `collinearity(m)`: one call that runs them all, with an overall verdict
  that counts only the size checks as serious.

**Categorical and limited outcome models** (each one call, each read by
`explain()` and weighed by `advise()`, in English and Bahasa Indonesia, and
each checked in the tests against the R package named here)

- `ordered()`: ordered logit and probit (R `MASS::polr`), with `brant()`, the
  Brant test of parallel lines, overall and per predictor (R `brant`). Odds
  ratios, cut points and average effects on the top and bottom categories.
- `multinomial()`: multinomial logit with a chosen base option (R
  `nnet::multinom`), with `iia()`, the Hausman-McFadden test (R
  `mlogit::hmftest`). Relative risk ratios and average effects on each option.
- `conditional_logit()` and `fe_logit()`: conditional (fixed effects) logit for
  matched sets, choice sets and panels (R `survival::clogit`).
- `tobit()` with lower, upper or both limits (R `AER::tobit`), and its
  conditional moment tests `tobit_normality()`, `tobit_heteroskedasticity()`
  and `tobit_reset()` (R `micsr::cmtest`). Effects on the hidden outcome, the
  observed outcome and the chance of being inside the limits.
- `truncated()`: truncated normal regression (R `truncreg`).
- `heckman()`: Heckman selection by maximum likelihood or two steps (R
  `sampleSelection`), with `selection_test()` and `heckman_identification()`
  (exclusion restriction and Mills ratio collinearity).
- `beta_regression()` with an optional precision formula (R `betareg`) and
  `precision_test()`; `fractional()` logit or probit with robust standard
  errors (R `glm` quasibinomial with `sandwich` HC0) and `fractional_reset()`.
- `zero_inflated()` and `hurdle()` Poisson and negative binomial models (R
  `pscl`), with `vuong()` (raw, AIC and BIC corrected) and
  `zero_overdispersion()`.
- `gee()` with independence, exchangeable or AR(1) working correlation (R
  `geepack::geeglm`), with `qic()`, `working_correlation()` and
  `gee_clusters()`.
- `re_logit()` and `re_probit()`: random intercept panel logit and probit (R
  `lme4::glmer`), with `random_effect_test()` and the intraclass correlation.
- `explain()` reads statsmodels `OrderedModel`, `MNLogit`, `ConditionalLogit`,
  `BetaModel`, zero-inflated models, `GEE` and fractional GLMs you fit
  yourself, not only the ones made by these functions.
- `advise()` covers eight new families: ordinal, multinomial, censored,
  selection, proportion, zeros, GEE and random effects, with cited sources.
- Docs: a tutorial, how-to recipes, a reference page, an explanation of which
  model fits which outcome, and a Bahasa Indonesia page.

**Survival, difference-in-differences, matching, spatial models and gravity**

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

**Time series, dynamic panels, systems, filters and efficiency**

- Time series models read by `pm.explain()`: ARIMA and SARIMA (each AR, MA and seasonal term in words,
  forecasts with intervals), VAR (Granger causality for every pair, impulse responses, forecast error
  variance decomposition, lag length by AIC, BIC and HQIC), VECM (long-run links and adjustment speeds),
  ARDL and UECM (long-run effects with intervals, speed of adjustment), GARCH, GJR, TARCH and EGARCH
  from the `arch` package (persistence, half-life, long-run volatility, volatility forecasts) and Markov
  switching (regime means, spreads, expected durations). Fits on plain NumPy arrays work too.
- New time series checks: `pm.stability()` (roots, with seasonal factors measured per season),
  `pm.portmanteau()`, `pm.var_normality()`, `pm.var_granger()`, `pm.coint_rank()` (Johansen trace test
  with a restricted constant), `pm.bounds_test()` (Pesaran-Shin-Smith, cases 1 to 5), `pm.arch_lm()`,
  `pm.mcleod_li()`, `pm.sign_bias()` (Engle-Ng), `pm.garch_persistence()` and `pm.regime_clarity()`.
  `pm.ljung_box()` gains `model_df=` for the degrees of freedom an ARMA model used.
- Systems and panels: `pm.explain()` reads SUR and 3SLS from linearmodels with
  `pm.equation_independence()` (Breusch-Pagan LM test), LIML fits (with kappa), and first-difference
  panels with `pm.fd_serial_correlation()` (Wooldridge's test). `pm.arellano_bond()` fits
  Arellano-Bond difference GMM, one- or two-step with Windmeijer standard errors and period dummies,
  with `pm.ab_ar_test()`, `pm.overid_test()` (Sargan or Hansen) and `pm.instrument_count()`.
- Filters, each with what it keeps, what it removes, when to use it and a plot: `pm.hp_filter()`
  (two- or one-sided), `pm.hamilton_filter()`, `pm.bk_filter()`, `pm.cf_filter()`, `pm.butterworth()`,
  `pm.beveridge_nelson()`, `pm.stl()`, `pm.classical_decompose()`, `pm.moving_average()`,
  `pm.exp_smoothing()` (simple, Holt, Holt-Winters, damped), `pm.ets()` and `pm.kalman()` (local level,
  local linear trend, seasons and cycles). `pm.explain()` also reads statsmodels unobserved components
  and exponential smoothing fits.
- Efficiency and curves: `pm.dea()` (CRS, VRS, NIRS, NDRS; input or output; slacks, peers, targets,
  scale efficiency), `pm.sfa()` (half-normal or exponential, production or cost frontier, Battese-Coelli
  and JLMS efficiency) with `pm.inefficiency_test()` and `pm.skewness_check()`, and `pm.nls()`
  (nonlinear least squares from a Python function, never from a text formula) with a runs test.
- `pm.advise()` weighs eleven more families: model stability, cointegration rank, leftover time series
  patterns, volatility, ARDL long-run link, regime clarity, links between equations, first-difference
  panels, Arellano-Bond instruments, frontier gap and curve shape.
- All of these were checked against R (`arima`, `urca`, `fGarch`, `systemfit`, `plm`, `stl`, `decompose`,
  `StructTS`, `lpSolve`, `nls`, and the filter formulas written out in R) or published examples; the R code is in
  `tests/reference/time_series.R`, `systems.R`, `filters.R`, `efficiency.R` and `dynamic_panel.R`.
- New optional extra `garch` (`pip install plainmetrics[garch]`) installs `arch`.
- Docs: a tutorial, how-to, reference and explanation pages for these models, and a page in Bahasa
  Indonesia.

**Whole-analysis reports and datasets**

- `pm.MethodReport`: whole analyses (PLS-SEM, CFA/SEM, multilevel models, factor, component, cluster and
  conjoint analysis) return one readable report in English and Bahasa Indonesia, with sections, tables and
  checks. `pm.explain(fit)` and `pm.advise(fit)` work on all of them, and on a statsmodels MixedLM fit.
- `pm.datasets.available()`, `pm.datasets.describe(name)` and `pm.datasets.load(name)`, with 14 new real
  datasets: `corp_rep`, `mobi`, `sleepstudy`, `hsb`, `pastes`, `usarrests`, `mtcars`, `yarn`, `oliveoil`,
  `bfi`, `harman74`, `iris`, `tea_conjoint` and `train_choice`, each with its source.

**PLS-SEM** (matches R seminr 2.6.0)

- `pm.pls_sem()`: PLS-SEM in one call, with lavaan-style model text (`=~` reflective, `<~` formative, `~`
  paths) or dicts, single-item constructs, path, factor or centroid weighting, and mean replacement or
  dropping of missing answers.
- Measurement model: outer loadings and weights, indicator reliability, Cronbach's alpha, rho_A, rho_C, AVE,
  HTMT with bootstrap intervals and the one-sided upper bound, Fornell-Larcker table, cross-loadings, outer
  VIF and the significance of formative weights and loadings.
- Structural model: path coefficients with bootstrap SE, t, p and percentile intervals (5,000 resamples by
  default), R2 and adjusted R2, f2, inner VIF, AIC/BIC, total effects and every specific indirect effect
  with its interval and type of mediation (Zhao, Lynch & Chen, 2010).
- `fit.plspredict()`: PLSpredict (Shmueli et al., 2019) with Q2_predict, RMSE and MAE against a linear
  benchmark.
- Higher-order constructs (disjoint two-stage) and moderation (two-stage interaction with simple slopes).
- Checks with thresholds and sources (Hair et al., 2022; Henseler et al., 2015; Kock & Hadaya, 2018), advice
  for weak indicators, discriminant validity, formative collinearity and weak structural results, plots and a
  write-up paragraph.

**CFA and covariance-based SEM** (matches R lavaan 0.6 and semTools)

- `pm.cfa()` and `pm.sem()` with lavaan syntax (`=~`, `~`, `~~`, fixed values, labels, equal labels, `:=`
  defined effects), including path analysis with observed variables.
- Estimators ML, MLR (Huber-White SEs, Yuan-Bentler scaled chi-square) and MLM (Satorra-Bentler), and full
  information maximum likelihood for missing data (`missing="ml"`).
- Every common fit measure (chi-square, CFI, TLI, RMSEA with 90% CI and p-close, SRMR, AIC, BIC, GFI, NFI and
  more), the standardised solution with delta-method SEs, R2, modification indices with EPC, residuals,
  factor scores, omega, AVE, HTMT, HTMT2 and Fornell-Larcker.
- Indirect effects with delta-method SEs and percentile or bias-corrected bootstrap intervals, the
  Bollen-Stine bootstrap, and `fit.compare()` for nested models.
- `pm.measurement_invariance()`: configural, metric, scalar and strict invariance, partial invariance,
  chi-square difference tests and the change-in-CFI and RMSEA rules.
- Checks (fit with Hu & Bentler cutoffs, loadings, Heywood cases, identification, reliability, validity,
  Mardia's normality, sample size), advice, plots and a write-up paragraph.

**Multilevel (mixed) models** (matches R lme4, lmerTest and performance)

- `pm.multilevel(formula, data, groups)`: random intercepts, random slopes, uncorrelated slopes and nested
  groups, by REML or ML; it also explains an existing statsmodels MixedLM fit.
- Fixed effects with Satterthwaite degrees of freedom and p-values, variance components with confidence
  intervals, `fit.profile_ci()`, `fit.anova()`, BLUPs, ICC, design effect, marginal and conditional R2, and
  variance explained at each level.
- `pm.compare_multilevel()` (likelihood-ratio tests with the boundary correction), `pm.icc()` and
  `pm.group_center()`.
- Checks (convergence, singular fit, number of groups, small ICC, random slopes, residuals, centring), advice
  and plots.

**Exploratory factor analysis** (matches R psych and GPArotation)

- `pm.efa()`: minres, ULS, ML or principal axis extraction with oblimin, promax, geomin, varimax, quartimax
  or no rotation; loadings, communalities, factor correlations, variance explained and fit statistics.
- `pm.kmo()`, `pm.bartlett_sphericity()`, `pm.parallel_analysis()` and `pm.map_test()`; the number of factors
  is chosen by parallel analysis when you leave it out.
- Checks, advice, factor scores, scree and loading plots and a write-up paragraph.

**PCA, principal component regression and PLS regression** (matches R prcomp, psych and pls)

- `pm.pca()` with Kaiser, broken-stick and variance-target rules, varimax or promax rotation, Hotelling T2
  and Q outlier limits and bootstrap intervals.
- `pm.pcr()` and `pm.pls_regression()` with cross-validated choice of components (one-sigma rule, minimum or
  randomization test), VIP scores, jackknife standard errors and predictions.
- Checks, advice and plots.

**Cluster analysis** (matches R kmeans, hclust, cluster and factoextra)

- `pm.kmeans()`, `pm.hierarchical()` (all eight R linkages) and `pm.pam()`, with plain profiles of each
  cluster, silhouette widths, stability across seeds, Gower and Mahalanobis distances.
- `pm.choose_k()`: elbow, silhouette, gap statistic, Calinski-Harabasz and Davies-Bouldin, with a recommended
  k and reasons when they disagree.
- `fit.compare()` validates clusters on outside variables; checks, advice and plots.

**Path diagrams**

- `pm.path_diagram(fit)` (also `fit.plot("diagram")`) draws the path diagram of a PLS-SEM, CFA or SEM fit
  with matplotlib only: constructs as ovals, indicators as boxes, loadings, weights and path coefficients
  with significance stars, R² on endogenous constructs, mediators lifted above the direct path,
  interaction terms dashed, covariances as curved arrows. Save it as PNG or SVG for a thesis or paper.

**Conjoint analysis** (matches R conjoint and survival::clogit)

- `pm.conjoint()`: rating or ranking conjoint with part-worths, importance, holdout validation and a market
  simulator.
- `pm.choice_conjoint()`: choice-based conjoint with conditional logit, willingness to pay with delta-method
  intervals and share simulation.
- `pm.conjoint_design()`: full factorial or D-efficient fractional designs; checks, advice and plots.

**Quality**

- All new results in Bahasa Indonesia, docs in four parts (reference,
  how-to, explanation, and a Bahasa Indonesia page), and a readability test
  for the new explanations.
- The three new modules are fully typed and pass `mypy --strict`; CI
  enforces this through a per-module mypy override.

### Changed

- `explain()` on a multinomial logit now gives a full reading instead of
  stopping with "table of coefficients"; other models with a table of
  coefficients still stop with that message.
- `ordered()` warns when text categories are put in alphabetical order.
- `pm.cramer_von_mises()` is now one entry point for every version of the test: one series or a model runs
  the bell-shape check as before; `dist=`, `params=` or a second sample run the goodness-of-fit and
  two-sample tests.
- Harrell's concordance (`pm.cox()`) now treats risk scores that differ only by rounding as ties, so the
  answer is the same on every operating system.
- The minimum SciPy version is now 1.11, the first version with Dunnett's test (`scipy.stats.dunnett`).
- The two student notebooks now install plainmetrics 0.4.0 (they installed 0.1.0), so the method picker
  and every new feature work in Colab.

- `pm.which_method()` now offers PLS-SEM, CFA and CB-SEM, and multilevel models with code to run (they were
  listed as planned for 0.5.0), and suggests a path diagram for construct models.

### Fixed

- The chi-square difference test of `fit.compare()` treats a tiny negative difference (optimizer rounding)
  as zero, so equal-fitting nested models are compared on every SciPy version.
- `pm.advise()` no longer fails when a family or source has no short title or citation registered.
- `pm.explain()` no longer stops with an OverflowError on a logistic or count model whose coefficient is
  huge (perfect prediction); the ratio reads as infinite instead.

### Security and quality audit of 0.1 to 0.3

- The whole package was checked against the project's principles: as simple as possible, secure from day
  one, quality above the usual standard. No `eval`, `exec`, `pickle`, `subprocess` or network calls exist in
  the package; `nls()` takes a Python function, never a text formula.
- Stricter type checking (`check_untyped_defs`) now covers all older code. It found and fixed ten loose
  spots, including a text match in `explain()` for log outcomes that could fail, optional model attributes
  in `models.py` and `count.py`, and the coordinate typing in `bayes.py`.
- CI now runs `pip-audit` on the core dependencies in strict mode, and pins the versions of ruff and mypy so
  results do not change between runs. GitHub Actions stay pinned by commit with least-privilege permissions.

### Not yet included

- Doornik-Hansen (univariate and multivariate) and Watson's U-squared: no
  second reference was available to check them against, so they wait for a
  later daily version.
- Mixed (random parameters) logit, nested logit, partial proportional odds and
  plots for these models move to later versions.
- Content validity (CVI, Lawshe's CVR, Aiken's V), nomological and criterion validity summaries, Q2 by
  blindfolding, SRMR and BCa intervals for PLS-SEM, Kenward-Roger degrees of freedom for multilevel models,
  polychoric EFA and hierarchical Bayes conjoint.
- Mediation and moderation: a binary or count outcome, PROCESS models other than the 13 listed, serial
  mediation with more than four mediators, and power analysis for mediation.
- Power analysis for proportions and for multilevel designs.
- `pm.rho_a()` on its own uses weights from one scale; inside a full PLS-SEM model it uses the model's weights.
- Regression discontinuity, synthetic control, GAM, spatial Durbin and SARAR models, the wild cluster
  bootstrap and Callaway-Sant'Anna staggered difference-in-differences.
- Blundell-Bond system GMM, threshold regression, truncated-normal SFA, X-13 seasonal adjustment, a particle
  filter, an exact R match for Holt-Winters and a multivariate ARCH test for VAR.
- Skillings-Mack, aligned rank transform ANOVA, Durbin and Durbin-Conover, Moses, Steel, Dunnett's C,
  Waller-Duncan, REGWF, Peritz, Shaffer, exact all-pairs tests, Cucconi, Lepage, Epps-Singleton,
  Chatterjee's xi, Yuen's trimmed-means test, compact letter displays and a confidence interval for omega
  squared.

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
