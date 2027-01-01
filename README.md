# plainmetrics

[![tests](https://github.com/arhammeister/plainmetrics/actions/workflows/tests.yml/badge.svg)](https://github.com/arhammeister/plainmetrics/actions/workflows/tests.yml)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/arhammeister/plainmetrics/badge)](https://securityscorecards.dev/viewer/?uri=github.com/arhammeister/plainmetrics)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/thesis_guide_en.ipynb)

Econometrics tests that explain their results in plain English.

**Try it in one click, nothing to install:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/quick_start_en.ipynb) English · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb) Bahasa Indonesia

## Quick start: 5 minutes, no coding

Open the **[quick start notebook](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/quick_start_en.ipynb)**
(Bahasa Indonesia: **[mulai cepat](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb)**)
in Google Colab and press ▶ on each cell. Nothing to install. Or in any Python:

```python
import plainmetrics as pm

data = pm.load("my_data.xlsx")  # CSV or Excel; in Colab, pm.load() opens an upload button
pm.analyze(data, y="loyalty", x=["price", "trust"])  # picks the method, runs it, explains it, checks it
```

That is the whole analysis. `pm.load` prints each column and the kind of values it holds. `pm.analyze`
says which method it ran and why, what each result means and what to do next. Other questions use
the same call:

```python
pm.analyze(data, y="score", group="class")  # compare groups
pm.analyze(data, y="loyalty", x="price", mediator="trust")  # mediation
pm.analyze(data, y="loyalty", x="price", moderator="age")  # moderation
pm.which_method(ask=True)  # not sure which method fits? answer one question at a time
pm.language("id")  # every explanation in Bahasa Indonesia
pm.language("both")  # English and Bahasa Indonesia together
pm.start()  # this guide, printed
```

Or write your research question as a sentence, and save a Word report for your thesis:

```python
result = pm.ask(data, "does price affect loyalty through trust?")  # also in Bahasa Indonesia
result.save_word("report.docx")  # method, APA table and write-up, checks, plots, explanation
```

`pm.ask` says what it understood (outcome, predictors, mediator) and, when it is not sure, runs
nothing and lists the choices. The Word report needs `pip install "plainmetrics[report]"`.

Typing mistakes get a plain answer, not a traceback: `There is no column called 'Loyality'. Did you
mean 'loyalty'?` Practise first with `data = pm.load("sample")`.

Most statistics packages give you a test statistic and a p-value and stop
there. Students and applied researchers then have to work out what the
numbers mean, whether they matter, and what to do about them. plainmetrics
runs the standard tests (through statsmodels) and tells you, for each one:

- **what the test checks**, in one sentence
- **the verdict**, with the p-value that led to it
- **what it means** for your analysis
- **the next step**, often with the exact code to run

Here it is on the Engel food spending data that ships with statsmodels
(food spending against household income, 235 households):

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

data = sm.datasets.engel.load_pandas().data
model = smf.ols("foodexp ~ income", data=data).fit()
report = pm.diagnose(model)

print(report.summary())
print(report[0])  # full explanation of the first test
```

```text
Regression check (n = 235, 1 predictor)

[!!] Breusch-Pagan test (heteroskedasticity): The spread of the errors is not
     constant (p < 0.001, below 0.05). This is heteroskedasticity.
[!!] White test (heteroskedasticity): The spread of the errors is not constant
     (p < 0.001, below 0.05). This is heteroskedasticity.
[!!] Jarque-Bera test (normality): The errors (residuals) are not bell-shaped
     (skew -0.67, kurtosis 12.64; p < 0.001, below 0.05).
[!!] Ramsey RESET test (functional form): The model may be the wrong shape (p
     < 0.001, below 0.05).

4 checks point to a problem. Details below.
Note: VIF was skipped because the model has only one predictor.
Note: Autocorrelation checks were skipped because the rows are not marked as
      time ordered. Use diagnose(model, time_series=True) if they are.

[!!] Breusch-Pagan test (heteroskedasticity)
Checks: Whether the errors (residuals) spread out evenly, or fan out as some
        values get larger. Even spread is called homoskedasticity.
Numbers: statistic = 109.263, p-value < 0.001, alpha = 0.05
Verdict: The spread of the errors is not constant (p < 0.001, below 0.05).
         This is heteroskedasticity.
What it means: Your coefficients are still unbiased, but the usual standard
               errors are wrong, so the p-values and confidence intervals in
               the regression table cannot be trusted as they are.
Next step: Refit with robust standard errors, for example
           .fit(cov_type='HC3'), and read the p-values from that table. If the
           spread grows with the size of y, a log of y may also help.
```

(Guide links hidden here with `pm.set_options(show_guide_links=False)`.)

## New in 0.5.0: an app for every field, no coding

Open the module for your field in Google Colab, press ▶ once, and work with menus: upload your file, pick the
columns, press Run, read the explained result and download a Word report. Each form also shows the one line of
code that gives the same result. English, Bahasa Indonesia, or both.

| Module | Notebook |
|---|---|
| Core | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_core.ipynb) |
| Management & marketing research | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_management.ipynb) |
| Econometrics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_econometrics.ipynb) |
| Engineering & quality | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_engineering.ipynb) |
| Civil & environmental | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_civil.ipynb) |
| Electrical & signals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_electrical.ipynb) |
| Mechanical & materials | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_mechanical.ipynb) |
| Petroleum & mining | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_petroleum_mining.ipynb) |
| Aerospace & space | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_aerospace.ipynb) |
| Geology | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_geology.ipynb) |
| Geophysics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_geophysics.ipynb) |
| Chemistry & lab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_chemistry.ipynb) |
| Logistics & supply chain | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_logistics.ipynb) |
| Operations management | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_operations.ipynb) |
| Project management | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_project_management.ipynb) |
| Actuarial & insurance | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/app_actuarial.ipynb) |

In any Python: `pm.gui(modules=["management"])`. Also new in 0.5.0:

- **Questionnaires:** `pm.questionnaire("pls_sem", constructs=["trust", "price", "loyalty"])` plans the
  questionnaire with freshly written example items; `pm.read_questionnaire(file)` suggests methods from the answers;
  `pm.content_validity`, `pm.lawshe_cvr`, `pm.aikens_v`, `pm.criterion_validity` and `pm.nomological_validity` check
  validity.
- **A thesis told as a story:** [Sari's coffee-shop thesis](docs/guide/coffee-shop-story.md) from the question to
  chapter 4 ([PDF](docs/guide/coffee-shop-story.pdf), [Word](docs/guide/coffee-shop-story.docx)); in Bahasa
  Indonesia: [Skripsi Sari](docs/guide/kisah-kedai-kopi.md) ([PDF](docs/guide/kisah-kedai-kopi.pdf),
  [Word](docs/guide/kisah-kedai-kopi.docx)).
- **Machine logs:** `pm.read_log("line3.csv")` turns a machine or PLC log into a neat table, shows what it read
  and what looks wrong, then gives downtime, MTBF, event codes, trends and a one-page Word report.
- **Engineering, quality, logistics, operations, project management, geology, geophysics and actuarial tools:**
  control charts, capability, Weibull, DOE, EOQ, queues, AHP, CPM/PERT, earned value, kriging, extreme values,
  stereonets, inversion, chain ladder, life tables and many more. See the
  [engineering and operations](docs/how-to/engineering-operations.md),
  [fields and geoscience](docs/how-to/fields-geoscience.md), [project management](docs/how-to/project-management.md)
  and [reserving](docs/how-to/reserving.md) recipes.

## Try it in your browser

Two ready-to-run Google Colab notebooks walk a student through a thesis
regression on their own CSV or Excel file: upload the data, run the
regression, run the classic assumption checks in one call, read each
verdict and next step, try the usual fixes, draw the plots and save the
results to Excel. Nothing needs installing.

- Quickest start (4 cells): [Quick start](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/quick_start_en.ipynb) and [Mulai cepat](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/mulai_cepat_id.ipynb)
- Bahasa Indonesia: [Panduan skripsi](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/panduan_skripsi_id.ipynb)
- English: [Thesis guide](https://colab.research.google.com/github/arhammeister/plainmetrics/blob/main/notebooks/thesis_guide_en.ipynb)

## Install

```bash
pip install plainmetrics            # core
pip install "plainmetrics[panel]"   # adds linearmodels for panel and IV examples
pip install "plainmetrics[plots]"   # adds matplotlib for pm.plot()
pip install "plainmetrics[bayes]"   # adds ArviZ for Bayesian leave-one-out checks
pip install "plainmetrics[all]"     # everything above
pip install "plainmetrics[engineering]"   # one app module and what it needs (0.5.0); see the table above
```

Needs Python 3.10 or newer, with numpy, pandas, scipy and statsmodels 0.14 or newer.

## What is included

| Question | Function | Test |
|---|---|---|
| Analyse my file in one call, no formulas | `load(file)`, `analyze(data, y=..., x=...)` | picks, runs and explains the method |
| All the usual regression checks at once | `diagnose(model)` | runs the ones below that fit |
| Is the spread of the errors constant? | `breusch_pagan(model)`, `white(model)` | Breusch-Pagan, White |
| Do errors follow each other over time? | `durbin_watson(model)`, `breusch_godfrey(model)` | Durbin-Watson, Breusch-Godfrey |
| Are the errors bell-shaped? | `jarque_bera(model_or_series)` | Jarque-Bera |
| Do predictors overlap too much? | `vif(model_or_dataframe)` | Variance inflation factors |
| Is the model the wrong shape? | `reset(model)` | Ramsey RESET |
| Does a series wander or stay steady? | `adf(s)`, `kpss(s)`, `stationarity(s)` | ADF, KPSS, both together |
| Are wandering series tied together? | `engle_granger(y, x)`, `johansen(df)` | Engle-Granger, Johansen |
| Fixed or random effects? | `hausman(fixed, random)` | Hausman |
| Is the spread larger for high values of one variable? | `goldfeld_quandt(model)` | Goldfeld-Quandt |
| Bell shape, small samples | `shapiro_wilk(model_or_series)` | Shapiro-Wilk |
| Patterns over time in a series or residuals | `ljung_box(x)` | Ljung-Box |
| Does the past of x help predict y? | `granger(y, x)` | Granger causality |
| Are my instruments strong and valid? Was IV needed? | `diagnose_iv(result)` | First-stage F, Sargan, Wu-Hausman |
| Which checks fit my data? | `suggest(obj)` | |
| **What does my whole model say, and is it sound?** | `explain(model)` | reads 15 kinds of model, frequentist and Bayesian (new in 0.2.0) |
| **The checks disagree. What should I do?** | `advise(model)` | weighs all results, gives options A, B, C with a pick and its source (new in 0.3.0) |
| Do predicted probabilities match outcomes? (logit, probit) | `hosmer_lemeshow(model)` | Hosmer-Lemeshow |
| Is a yes/no model's form right? | `link_test(model)` | Pregibon link test |
| How well does it tell yes from no? | `classification(model)` | AUC, accuracy, sensitivity, specificity |
| Does a predictor predict the outcome perfectly? | `separation(model)` | separation check |
| Do counts vary more than Poisson allows? Too many zeros? | `overdispersion(model)`, `excess_zeros(model)` | Cameron-Trivedi, zero-inflation score test |
| Do a few rows steer the results? | `influence(model)` | Cook's distance |
| Do fixed effects matter, or would pooled OLS do? | `poolability(fixed)` | F test for fixed effects |
| Is it bell-shaped, by every common test? | `normality_tests(x)`, `anderson_darling`, `lilliefors`, `dagostino`, `shapiro_francia` | six normality tests with one overall verdict |
| Did my Bayesian sampler work? Does the model fit? | `bayes.diagnose(idata)` | R-hat, ESS, divergences, E-BFMI, tree depth, posterior predictive check, PSIS-LOO |
| Do my questionnaire items hang together? Are my scales distinct? | `reliability(df, scales)`, `cronbach_alpha`, `omega`, `rho_a`, `composite_reliability`, `ave`, `htmt` | Cronbach's alpha (with Feldt interval, alpha if item deleted), McDonald's omega, rho_A, rho_C, AVE, loadings, HTMT and HTMT2 (new in 0.4.0) |
| Does X work through M? Does its effect depend on W? | `mediation(df, x, m, y)`, `moderation(df, x, w, y)`, `moderated_mediation(...)`, `mediated_moderation(...)`, `process(..., model=)` | PROCESS models 1-8, 14, 15, 21, 58, 59: bootstrap indirect effects, Sobel, index of moderated mediation, simple slopes, Johnson-Neyman (new in 0.4.0) |
| Judge results by my field's standards and my variables' roles | `context(field, theme, outcome=, predictors=, mediators=, moderators=, controls=)`, then `explain(model, context=)`, `advise(model, context=)` | field effect-size benchmarks, role checks, next analyses (new in 0.4.0) |
| Groups as dummies, seasons, the dummy trap, a structural break | `make_dummies(df, col, reference=)`, `seasonal_dummies(dates)`, `dummy_trap(model)`, `chow_test(df, formula, split=)` | dummy variables, Chow test (new in 0.4.0) |
| How many respondents do I need? How much power do I have? | `power_regression`, `power_ttest`, `power_anova`, `power_correlation`, `power_chisq` | sample size, power or smallest detectable effect, as R pwr and G*Power (new in 0.4.0) |
| How long until the event? Do groups differ? | `kaplan_meier(df, time, event, group)`, `logrank(...)` | Kaplan-Meier, log-rank, Peto-Peto (new in 0.4.0) |
| What raises the risk of the event, and does its effect hold over time? | `cox(formula, df, time, event)`, `proportional_hazards(model)` | Cox model, hazard ratios, Grambsch-Therneau test (new in 0.4.0) |
| How much does each factor stretch the time to the event? | `survival_regression(formula, df, time, event, dist=)` | Weibull, exponential, log-normal, log-logistic (new in 0.4.0) |
| Did the policy work? Were the trends parallel before? | `did(df, y, treated, post, unit, time)`, `event_study(...)` | difference-in-differences, event study, pre-trend test (new in 0.4.0) |
| Compare like with like | `match(df, treatment, covariates, outcome)` | propensity score matching or weighting, balance (new in 0.4.0) |
| Are nearby places alike? Which spatial model? | `morans_i(x, w)`, `spatial_diagnostics(model, w)`, `spatial_regression(...)` | Moran's I, LM tests, spatial lag and error models (new in 0.4.0) |
| Trade between countries, with zeros | `ppml(formula, df, fixed_effects)` | PPML gravity model, RESET (new in 0.4.0) |
| **Which method fits my research question?** | `which_method("number", x=, y=, mediator=, ...)`, `which_method(ask=True)` | asks about your outcome, data, design and constructs; gives options A, B, C with a pick, the checks to run and the code, for every family in plainmetrics (new in 0.4.0) |
| Which test compares my groups? | `which_test(df, y, group)`, `compare(df, y, group)` | picks the test from your data, runs it and the right post-hoc test (new in 0.4.0) |
| Do two or more group means differ? | `ttest(...)`, `anova_oneway(...)`, `anova(...)`, `ancova(...)`, `rm_anova(...)`, `manova(...)` | t-tests, one-way (classic, Welch, Brown-Forsythe), factorial, ANCOVA, repeated measures, mixed, MANOVA, with effect sizes and CIs (new in 0.4.0) |
| Are group spreads equal? | `group_assumptions(...)`, `levene(...)`, `bartlett(...)`, `box_m(...)` | Levene, Bartlett, Box's M, Shapiro-Wilk per group (new in 0.4.0) |
| Are counts or categories linked? | `chi_square(...)`, `fisher_exact(...)`, `mcnemar(...)`, `cochran_q(...)` and 7 more | chi-square, exact r x c Fisher, McNemar, Cochran's Q, CMH and more (new in 0.4.0) |
| Groups differ but the data are not bell-shaped | `mann_whitney(...)`, `kruskal_wallis(...)`, `friedman(...)` and 34 more | 37 nonparametric tests with Hodges-Lehmann, rank-biserial, Cliff's delta (new in 0.4.0) |
| Which pairs of groups differ? | `posthoc(df, y, group, method=)`, `posthoc_blocks(...)`, `p_adjust(...)` | 27 post-hoc methods (Tukey, Games-Howell, Dunnett, Dunn, Nemenyi and more) (new in 0.4.0) |
| Is it bell-shaped, by every test there is? Which way is it off? | `normality_tests(x, include="all")`, `kolmogorov_smirnov`, `cramer_von_mises`, `pearson_chi_square`, `skewness_test`, `kurtosis_test`, `bonett_seier`, `ryan_joiner` | 12 normality tests, each matching R (new in 0.4.0) |
| Are several variables bell-shaped together (before SEM, MANOVA, factor analysis)? | `multivariate_normality(df)`, `mardia`, `henze_zirkler`, `royston` | Mardia, Henze-Zirkler, Royston (new in 0.4.0) |
| Which predictors overlap, how much, and where? | `collinearity(model)`, `tolerance`, `condition_index`, `farrar_glauber`, `klein`, `gvif`, `collinearity_indicators` | tolerance, Belsley condition indices and variance proportions, Farrar-Glauber, Klein, GVIF, Theil (new in 0.4.0) |
| A 1-5 rating or other ordered categories | `ordered(formula, df)`, `brant(model)` | ordered logit or probit, Brant test of parallel lines (new in 0.4.0) |
| A choice among options (bus, car, train) | `multinomial(formula, df)`, `conditional_logit(...)`, `iia(model)` | multinomial and conditional logit, Hausman-McFadden IIA test (new in 0.4.0) |
| An outcome piled at a limit, cut off, or seen for some rows only | `tobit(...)`, `truncated(...)`, `heckman(selection, outcome, df)` | Tobit with conditional moment tests, truncated regression, Heckman with selection test (new in 0.4.0) |
| A share or proportion | `beta_regression(...)`, `fractional(...)` | beta and fractional regression, precision and RESET tests (new in 0.4.0) |
| Counts with many zeros | `zero_inflated(...)`, `hurdle(...)`, `vuong(a, b)` | zero-inflated and hurdle models, Vuong test (new in 0.4.0) |
| The same people measured again and again | `gee(formula, df, group)`, `re_logit(...)`, `re_probit(...)`, `fe_logit(...)` | GEE with QIC, random and fixed effects panel logit and probit (new in 0.4.0) |
| What does my ARIMA, VAR, VECM, ARDL, GARCH or Markov switching model say? | `explain(model)` | forecasts, Granger causality, impulse responses, long-run effects, volatility half-life, regimes (new in 0.4.0) |
| Is my time series model stable? Are patterns left? | `stability(model)`, `portmanteau(var)`, `mcleod_li(garch)`, `sign_bias(garch)` | roots, Lütkepohl portmanteau, McLeod-Li, Engle-Ng sign bias (new in 0.4.0) |
| Is there a long-run link? How many? | `bounds_test(ardl)`, `coint_rank(vecm)` | Pesaran-Shin-Smith bounds test, Johansen trace test (new in 0.4.0) |
| Panel with a lagged outcome | `arellano_bond(df, y, exog, entity, time)` | difference GMM, AR(2), Sargan/Hansen, instrument count (new in 0.4.0) |
| Groups of equations; first differences | `explain(sur)`, `equation_independence(sur)`, `fd_serial_correlation(fd)` | SUR, 3SLS, LIML, Breusch-Pagan LM, Wooldridge test (new in 0.4.0) |
| Trend, cycle and season | `hp_filter`, `hamilton_filter`, `bk_filter`, `cf_filter`, `butterworth`, `beveridge_nelson`, `stl`, `classical_decompose`, `moving_average`, `exp_smoothing`, `ets`, `kalman` | twelve filters, each says what it keeps and when to use it (new in 0.4.0) |
| Who is efficient? | `dea(inputs, outputs)`, `sfa(y, X)` | DEA (CRS, VRS), stochastic frontier (new in 0.4.0) |
| Fit my own curve | `nls(func, x, y, start)` | nonlinear least squares, runs test (new in 0.4.0) |
| Do my constructs measure what they should, and how do they affect each other? (PLS) | `pls_sem(df, measurement, structural)`, `fit.plspredict()` | PLS-SEM: loadings, alpha, rho_A, rho_C, AVE, HTMT with bootstrap intervals, Fornell-Larcker, cross-loadings, VIF, bootstrapped paths, R2, f2, indirect effects, PLSpredict, higher-order constructs, moderation, as R seminr (new in 0.4.0) |
| Does my measurement model fit? Does my theory's model fit? | `cfa(model, df)`, `sem(model, df)`, `measurement_invariance(model, df, group)` | CFA and SEM with lavaan syntax: ML, MLR, MLM, FIML, CFI, TLI, RMSEA, SRMR, modification indices, omega, AVE, HTMT, bootstrap indirect effects, invariance, as R lavaan; `path_diagram(fit)` draws the model (new in 0.4.0) |
| Students in classes, repeated measures, people in firms | `multilevel(formula, df, groups)`, `compare_multilevel(...)`, `icc(...)`, `group_center(...)` | random intercepts and slopes, Satterthwaite p-values, ICC, R2 by level, likelihood-ratio tests, as R lme4 and lmerTest (new in 0.4.0) |
| Which factors lie behind my items? | `efa(df)`, `kmo(df)`, `bartlett_sphericity(df)`, `parallel_analysis(df)`, `map_test(df)` | exploratory factor analysis with rotations, KMO, Bartlett, parallel analysis, MAP, as R psych (new in 0.4.0) |
| Many overlapping predictors; summarise many variables | `pca(df)`, `pcr(formula, df)`, `pls_regression(formula, df)` | PCA, principal component regression, PLS regression with cross-validation and VIP, as R prcomp and pls (new in 0.4.0) |
| Which groups (segments) are in my data? | `kmeans(df)`, `hierarchical(df)`, `pam(df)`, `choose_k(df)` | k-means, hierarchical, k-medoids, silhouette, gap statistic, as R cluster (new in 0.4.0) |
| Which product features do people value? | `conjoint(...)`, `choice_conjoint(...)`, `conjoint_design(...)` | rating and choice-based conjoint, importance, willingness to pay, market simulator, designs (new in 0.4.0) |

## Tell it about your study

New in 0.4.0: `pm.context()` describes your field, theme and the role of each
variable, and `pm.explain()` then judges effect sizes against your field's
benchmarks and warns about role mix-ups. Here it is on the Holzinger and
Swineford (1939) school test scores that ship with plainmetrics:

```python
hs = pm.datasets.holzinger()
hs["speed"] = hs[["x7", "x8", "x9"]].mean(axis=1)
hs["verbal"] = hs[["x4", "x5", "x6"]].mean(axis=1)
hs["visual"] = hs[["x1", "x2", "x3"]].mean(axis=1)
model = smf.ols("speed ~ verbal + visual + ageyr", data=hs).fit()
ctx = pm.context(
    "education", "mental ability tests", outcome="speed", predictors=["verbal", "visual"], controls=["ageyr"]
)
print(pm.explain(model, context=ctx))
```

```text
[->] Effect sizes in education: verbal: partial r = 0.208 (small), f2 = 0.045;
     visual: partial r = 0.210 (small), f2 = 0.046.
[ok] Control variables: ageyr are controls: they are in the model to make the
     effects of your predictors fairer, and their own coefficients are not the
     effects you study.
```

Field names work in Bahasa Indonesia too, for example `pm.context("pendidikan", ...)`.

## When the checks disagree

New in 0.3.0: `pm.advise()` weighs mixed or conflicting results together and
says what to do. Here it is on the Longley (1967) data that ships with
statsmodels, a classic case where five of six predictors overlap:

```python
longley = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=longley).fit()
print(pm.advise(model, time_series=True).summary())
```

```text
Decision advisor: 3 decisions to make (2 with mixed results).

[~~] Overlapping predictors (multicollinearity) (mixed results). Suggested: B.
     Combine them into one measure
[..] Rows with an outsized pull (influential observations) (worth a look).
     Suggested: A. Refit without them and compare
[~~] Errors linked over time (autocorrelation) (mixed results). Suggested: D.
     Keep the usual standard errors
```

Each decision, printed in full, explains why the checks disagree and which to
trust, then lists the options (A, B, C...) with when each fits, what you gain,
what it costs and code to try it, and gives the pick for your data with the
textbook source (Wooldridge, Gujarati and Porter, Hair et al. and others). It
covers every family of checks plainmetrics has, works in Bahasa Indonesia, and
`.write_up()` gives wording for your thesis. See
[docs/how-to/advise.md](docs/how-to/advise.md).

## Explain a whole model

New in 0.2.0: `pm.explain()` reads any common regression and says what it
means. Here it is on the Spector and Mazzeo (1980) data that ships with
statsmodels: did a new teaching method (PSI) raise the chance of a better
grade?

```python
spector = sm.datasets.spector.load_pandas().data
model = smf.logit("GRADE ~ GPA + TUCE + PSI", data=spector).fit()
print(pm.explain(model).summary())
```

Each coefficient comes back as a sentence on a scale people can picture,
for example (from the output):

```text
- PSI: going from 0 to 1 multiplies the odds that GRADE is 1 by 10.791,
  that is 979.1% higher, holding the other predictors fixed (95%
  confidence interval 1.339 to 86.938). On average that makes GRADE = 1
  about 35.8 percentage points more likely. The evidence that it is not
  zero is clear (p = 0.025).
```

followed by the fit and the checks that suit a logit model (separation,
Hosmer-Lemeshow, link test, AUC). It works the same way for OLS, WLS,
probit, Poisson, negative binomial, GLM, quantile, robust and penalised
regression, panel and IV models from linearmodels, and Bayesian models
from PyMC or Bambi. See [docs/explain.md](docs/explain.md) and
[docs/bayes.md](docs/bayes.md).

## More ways to see the results

- **Reading level:** `pm.set_options(level="student")` adds how each verdict
  follows from the numbers; `"researcher"` keeps only the numbers, verdict and
  next step.
- **Bahasa Indonesia:** `pm.set_options(language="id")`. Fourteen tests are
  translated so far.
- **Jupyter:** results show as a tidy coloured table.
- **Thesis write-up:** `pm.diagnose(model).write_up()` gives a methods
  paragraph to edit into your work.
- **Plots:** `pm.plot(model)` draws four diagnostic panels, each titled with
  its verdict (`pip install "plainmetrics[plots]"`).

See [Output, languages and write-ups](docs/output-options.md).

## Using the results in code

Every function returns a `Result`. Printing it gives the explanation; its
fields give you the raw numbers.

```python
r = pm.adf(df["price"])
r.problem  # True, False, or None when unclear
r.p_value  # the raw number, for example 0.41
r.verdict  # "The series looks like it wanders (unit root not ruled out, ...)"
r.next_step  # "Use the change in the series instead, ..."
r.to_dict()  # everything, ready for JSON or a table
```

`diagnose()` and `stationarity()` return a `Report`, which holds several
results. `report.summary()` gives one line per test, `report.problems` lists
only the results that found a problem, and `report.to_frame()` gives a
pandas DataFrame.

## How we word things

- A test that does not reject its null hypothesis is reported as "no clear
  sign of" a problem, never as proof that the problem is absent.
- Every verdict names the p-value and the significance level it used.
- Rules of thumb (Durbin-Watson, VIF) are labelled as rules of thumb.
- When a test is unreliable for your data (too few rows, a covariance matrix
  that is not positive definite), the explanation says so.

## Longer guides

Each explanation ends with a link to a longer step-by-step PDF guide on the
same topic from our "Econometrics, Simply Explained" series. The guides are
paid and entirely optional; the package works fully without them. To hide
the links:

```python
pm.set_options(show_guide_links=False)
```

## Support plainmetrics

plainmetrics is free and stays free, under the MIT License. If it saves you
time, you can support its upkeep by buying one of our step-by-step guides at
[Numbers Simply Explained](https://arhamster74.gumroad.com), or with the
Sponsor button at the top of this page. Every purchase helps us add new
techniques and keep the explanations accurate. Bug reports, wording fixes and
a star on GitHub help too.

## Documentation

See the [docs folder](docs/index.md): a getting-started page and one page per
group of tests, with what each test assumes and how to read it.

## Contributing

New tests, clearer wording, translations and bug reports are all welcome.
See [CONTRIBUTING.md](CONTRIBUTING.md). Issues marked "good first issue" are
a gentle place to start.

## License

MIT. See [LICENSE](LICENSE).

plainmetrics is built on [statsmodels](https://www.statsmodels.org/), which
does the statistics. Our part is the explanation layer.
