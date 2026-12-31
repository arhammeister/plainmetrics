# Reference: the decision advisor

## `advise(obj, *, model=None, time_series=False, goal="explain", alpha=0.05)`

Weighs check results together, family by family, and returns a
`DecisionReport`.

| Argument | What it is |
|---|---|
| `obj` | A fitted model, a `Report` or `Result`, a list of them, Bayesian posterior samples (InferenceData), a pandas Series or a DataFrame. |
| `model` | The fitted model behind the results you pass, so the advice can use its p-values, sample size and outcome. Not needed when `obj` is the model. |
| `time_series` | `True` if rows are in time order. Adds the autocorrelation checks for a model, and stationarity (plus cointegration for a DataFrame) for data. |
| `goal` | `"explain"` (read single effects) or `"predict"`. |
| `alpha` | Significance level for the checks that are run. |

What it runs for each kind of input:

| Input | Checks run before weighing |
|---|---|
| Fitted model | As `explain(model)`; for OLS also all six normality tests. |
| List with a fixed and a random effects model | Their checks plus `hausman(fixed, random)`. |
| `Report`, `Result` or list of them | None: it weighs what you pass. |
| InferenceData | `bayes.diagnose(idata)`. |
| Series | `normality_tests(series)`, or with `time_series=True`, `stationarity(series)`. |
| DataFrame | `vif(df)`, or with `time_series=True`, `stationarity` for each column, `engle_granger` (two columns) and `johansen`. |

## `DecisionReport`

A `Report` (so `.results`, `.problems`, `.notes` work as before) with:

| Attribute or method | What it gives |
|---|---|
| `decisions` | One `Decision` per family that needs one. |
| `clear` | Families where every check was fine. |
| `mixed` | Only the decisions with mixed results. |
| `decision(issue)` | One decision by family name. Raises `KeyError` if there is none. |
| `summary(language=None)` | One line per decision. |
| `explain(level=None, language=None)` | The summary and every decision in full. |
| `to_markdown(level=None, language=None)` | The same as Markdown. |
| `to_dict(language=None)` | Plain dictionaries. |
| `write_up(language=None)` | Methods paragraph plus wording for the suggested choices. |

## `Decision`

| Field | What it holds |
|---|---|
| `issue` | Family name (see the table below). |
| `status` | `"mixed"`, `"problem"`, `"watch"`, `"unclear"` or `"choice"`. |
| `results` | The checks this decision weighs. |
| `options` | The `Option`s, labelled A, B, C, D. |
| `recommended` | Letter of the suggested option, or `None` when the data cannot settle it. |
| `title`, `situation`, `why`, `next_step` | The text, in the current language. `text(part, language)` for another. |
| `links` | Notes on how another family's result changes this one. |
| `sources`, `references` | Source keys, and their full references. |
| `details` | Numbers the advice used, for example `joint_f` or `hac_lags`. |
| `option(letter=None)` | One option; the suggested one by default. |
| `short()`, `explain()`, `to_markdown()`, `to_dict()` | Output forms. |

Status marks in the printed output: `[~~]` mixed, `[!!]` problem found,
`[..]` worth a look, `[??]` unclear, `[>>]` a choice to make. In the options
list, `*` marks the suggested option.

## `Option`

| Field | What it holds |
|---|---|
| `letter` | "A", "B", "C" or "D". |
| `label`, `when`, `gains`, `costs` | The text, in the current language. `text(part, language)` for another. |
| `code` | Python code to try the option, when there is a simple one. |

## Families

| `issue` | Checks it weighs | Options |
|---|---|---|
| `functional_form` | RESET | A squared term, B logs, C interaction or missing variable, D keep |
| `multicollinearity` | VIF | A keep, B combine, C drop one, D centre (when squares or interactions cause it) |
| `influence` | Cook's distance | A refit without the rows, B check for errors, C robust regression |
| `heteroskedasticity` | Breusch-Pagan, White, Goldfeld-Quandt | A robust SE (HC3, or Newey-West with autocorrelation), B WLS, C log y, D keep |
| `autocorrelation` | Durbin-Watson, Breusch-Godfrey, Ljung-Box | A Newey-West, B add dynamics, C feasible GLS, D keep |
| `normality` | Shapiro-Wilk, Shapiro-Francia, Anderson-Darling, Lilliefors, D'Agostino-Pearson, Jarque-Bera | Model: A keep, B bootstrap, C log y, D look at rows. Data: A keep, B rank-based, C log |
| `binary` | separation, Hosmer-Lemeshow, link test, AUC | A keep, B curved terms, C stronger predictors, D Firth (with separation) |
| `count` | overdispersion, excess zeros | A Poisson + robust SE, B negative binomial, C zero-inflated |
| `panel` | Hausman, F test for fixed effects | A pooled OLS, B fixed effects, C random effects, D Mundlak |
| `iv` | first-stage F, Sargan, Wu-Hausman | A 2SLS, B LIML, C OLS, D rethink instruments |
| `stationarity` | ADF, KPSS (one decision per series) | A difference, B test with a trend, C cointegration, D levels |
| `cointegration` | Engle-Granger, Johansen | A error correction, B differences, C other settings |
| `bayes_sampling` | R-hat, ESS, divergences, E-BFMI, tree depth | A run longer, B raise target_accept, C reparameterise, D stronger priors |
| `bayes_fit` | posterior predictive check, PSIS-LOO | A keep, B change the likelihood, C K-fold |

Granger causality answers a research question rather than checking a model,
so the advisor leaves it out.
