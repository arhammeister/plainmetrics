# Reference: time series, dynamic panels, systems, filters and efficiency

## Models read by `pm.explain()`

Fit the model with its own package, then call `pm.explain(model, alpha=0.05)`.
The report is a `ModelReport`: `print()`, `.summary(language="id")`,
`.coefficients`, `.results`, `.sections`, `.to_markdown()`, `.to_dict()`, and
`pm.advise(model)` all work.

| Model | Package | `model_kind()` | What the reading adds | Checks run | Checked against |
|---|---|---|---|---|---|
| ARIMA, SARIMA (`ARIMA`, `SARIMAX`) | statsmodels | `arima` | Each AR, MA and seasonal term in words, exogenous effects, forecast with interval, start-up residuals left out | Ljung-Box (fitdf = p + q + P + Q), Jarque-Bera, ARCH LM, stability (seasonal roots per season) | R `arima` |
| VAR | statsmodels | `var` | All lag coefficients, Granger causality for every pair, impulse responses, FEVD, lag length by AIC, BIC, HQIC | Portmanteau (adjusted), multivariate Jarque-Bera, ARCH LM per equation, stability (companion eigenvalues) | Lütkepohl (2005) formulas coded in R with `lm` |
| VECM | statsmodels | `vecm` | Long-run link (beta), adjustment speeds (alpha), short-run terms | Johansen trace test against the rank used, portmanteau, multivariate Jarque-Bera | R `urca::ca.jo` |
| ARDL, UECM | statsmodels | `ardl`, `uecm` | Short-run effects, long-run effects with intervals (delta method), speed of adjustment and half-life | Bounds test (case 1 to 5), Breusch-Godfrey, Jarque-Bera, ARCH LM, stability | R `lm` + PSS (2001) tables |
| GARCH, GJR, TARCH, EGARCH | arch | `garch` | Mean and variance terms, persistence, half-life, long-run volatility, volatility forecasts | Ljung-Box, McLeod-Li, ARCH LM (standardised errors), persistence, Engle-Ng sign bias, Jarque-Bera (normal errors only) | R `fGarch::garchFit` |
| Markov switching (`MarkovRegression`, `MarkovAutoregression`) | statsmodels | `markov` | Each regime's mean and spread, staying probabilities, expected duration, share of time | Regime classification measure | Stata 14 `mswitch` manual |
| SUR | linearmodels | `sur` | Coefficients by equation, error correlations | Breusch-Pagan LM test of independent equations | R `systemfit` (SUR) |
| 3SLS (`IV3SLS`) | linearmodels | `3sls` | Same, with instruments | Same | R `systemfit` (3SLS) |
| LIML (`IVLIML`) | linearmodels | `iv` | kappa sentence added to the IV reading | Usual IV checks (first stage, Sargan, Wu-Hausman) | k-class formula coded in R |
| First differences (`FirstDifferenceOLS`) | linearmodels | `panel_other` | Coefficients on changes | Wooldridge test for first-difference panels | R `plm::pwfdtest` |
| Unobserved components | statsmodels | `unobserved_components` | Level, slope, season and cycle variances | | R `StructTS` |
| Exponential smoothing, ETS | statsmodels | `exp_smoothing`, `ets` | Smoothing weights, AIC | | R `HoltWinters` (simple), `forecast::ets` |
| `pm.arellano_bond()` result | plainmetrics | `dynamic_panel` | Lagged outcome and predictor effects | Arellano-Bond AR(1), AR(2), Sargan / Hansen, instrument count | R `plm::pgmm` |
| `pm.sfa()` result | plainmetrics | `sfa` | Frontier coefficients, gamma, lambda, mean efficiency | Skewness of OLS errors, likelihood ratio test for inefficiency | R `optim` on the same likelihood |
| `pm.nls()` result | plainmetrics | `nls` | Parameters with intervals | Runs test, Shapiro-Wilk | R `nls` |

## Check functions

All return a `Result` (`.problem`, `.statistic`, `.p_value`, `.details`,
`.summary(language=)`).

| Function | What it checks | Notes |
|---|---|---|
| `stability(model)` | Roots inside (or outside) the unit circle | ARIMA (seasonal factors per season), VAR, VECM, ARDL |
| `portmanteau(model, lags=None, adjusted=True, alpha=0.05)` | Leftover autocorrelation in a VAR or VECM | Lütkepohl's adjusted Q; df = K²(h − p) |
| `var_normality(model, alpha=0.05)` | Multivariate Jarque-Bera | Lütkepohl's version, through statsmodels `test_normality` |
| `var_granger(model, effect, cause, alpha=0.05)` | Does `cause` help predict `effect`? | F test, informational |
| `coint_rank(model, alpha=0.05)` | Trace test against the rank used | Restricted constant (`ci`) with Osterwald-Lenum tables |
| `bounds_test(model, case=None, alpha=0.05)` | Long-run link in an ARDL/UECM | Case defaults from the trend: n → 1, c → 3, ct → 5 |
| `ljung_box(model_or_series, lags=None, alpha=0.05, model_df=0)` | Autocorrelation | `model_df` is new in 0.4.0 |
| `arch_lm(model_or_series, lags=None, alpha=0.05, name=None)` | Volatility clustering | Standardised errors for arch models |
| `mcleod_li(model_or_series, lags=None, alpha=0.05)` | Ljung-Box on squared errors | |
| `sign_bias(model, alpha=0.05)` | Engle-Ng sign, negative and positive size bias | Joint F test |
| `garch_persistence(model)` | Persistence, half-life, long-run variance | Within 0.001 of 1 is read as integrated GARCH |
| `regime_clarity(model)` | Regime classification measure (Ang & Bekaert, 2002) | 0 is perfectly clear, 100 is no information; 50 or more is weak |
| `equation_independence(model, alpha=0.05)` | Breusch-Pagan LM test for SUR/3SLS | Uses equation-by-equation residuals |
| `fd_serial_correlation(model, alpha=0.05)` | Wooldridge's test for first differences | Also reports the fixed-effects version in `details` |
| `ab_ar_test(model, order=2, alpha=0.05)` | Arellano-Bond test | Robust form, matches `plm::mtest` |
| `overid_test(model, alpha=0.05)` | Sargan (one-step) or Hansen (two-step) | p above 0.99 is flagged as too good |
| `instrument_count(model)` | Instruments against units | Roodman (2009) rule |
| `inefficiency_test(model, alpha=0.05)` | Likelihood ratio test, sigma_u = 0 | Mixed chi-square (half 0, half 1 df) |
| `skewness_check(model)` | Sign of the OLS skewness | Wrong sign means no frontier gap |

## Estimators added by plainmetrics

| Function | Main arguments | Returns |
|---|---|---|
| `arellano_bond(data, y, exog=None, *, entity, time, y_lags=1, gmm_lags=(2, None), two_step=True, time_effects=True)` | `exog`: dict of variable → list of lags; `gmm_lags`: first and last lag of y used as instruments | `DynamicPanelResults` (`params`, `bse`, `pvalues`, `sargan`, `ar1`, `ar2`, `wald`, `n_instruments`) |
| `sfa(y, X, dist="half-normal", cost=False, add_constant=True)` | `dist`: "half-normal", "exponential" | `SFAResults` (`params`, `gamma`, `lambda_`, `efficiency`, `efficiency_jlms`) |
| `dea(inputs, outputs, rts="crs", orientation="input", names=None)` | `rts`: "crs", "vrs", "drs", "irs"; `orientation`: "input", "output" | `DEAResult` (`efficiency`, `frame` with slacks and peers, `lambdas`, `targets`, `scale_efficiency`, `.explain()`) |
| `nls(func, x, y, start, *, bounds=None, max_nfev=2000, y_name=None)` | `func(x, **params)`, a Python function | `NLSResults` (`params`, `bse`, `pvalues`, `conf_int()`, `ssr`, `converged`) |

## Filters

All return a `FilterResult` with `.frame` (all parts), `.trend`, `.cycle`,
`.params`, `.plot()`, `.explain(language=)` and `print()`.

| Function | Main arguments | Parts | Checked against |
|---|---|---|---|
| `hp_filter(x, lamb=None, one_sided=False, freq=None)` | `lamb` from `freq`: annual 6.25, quarterly 1600, monthly 129600 | trend, cycle | The HP formula, trend = (I + lambda D'D)^-1 y, coded in R; one-sided: the last point of the two-sided filter on data up to each date |
| `hamilton_filter(x, h=None, p=4, freq=None)` | `h` two years ahead by default (8 quarterly, 24 monthly, 2 annual) | trend, cycle | R `lm` on the same regression |
| `bk_filter(x, low=6, high=32, K=12)` | Periods in the band, lead/lag length | trend, cycle | Baxter-King weights coded in R |
| `cf_filter(x, low=6, high=32, drift=True)` | Asymmetric full-sample filter | trend, cycle | statsmodels `cffilter` |
| `butterworth(x, low=6, high=32, order=4)` | Zero-phase band pass | trend, cycle | SciPy `butter` + `sosfiltfilt` |
| `beveridge_nelson(x, p=2)` | AR(p) on the differences | trend, cycle | Morley (2002) formula in R |
| `stl(x, period=None, seasonal=7, robust=False)` | Season window, robust weights | trend, seasonal, remainder | R `stl` |
| `classical_decompose(x, period=None, multiplicative=False)` | | trend, seasonal, remainder | R `decompose` |
| `moving_average(x, window, centered=True)` | | smoothed, remainder (`.trend` gives the smoothed part) | R `stats::filter` |
| `exp_smoothing(x, trend=None, seasonal=None, period=None, damped=False)` | Simple, Holt, Holt-Winters | smoothed, remainder | R `HoltWinters` for simple smoothing; Holt-Winters follows statsmodels (Hyndman's form) |
| `ets(x, error="add", trend=None, seasonal=None, period=None, damped=False)` | State space ETS | smoothed, remainder | Built on statsmodels `ETSModel` (no R match yet) |
| `kalman(x, level="local level", seasonal=None, cycle=False, smoothed=True)` | "local level", "local linear trend", "smooth trend", "random walk", "random walk with drift", "deterministic trend" | level (also `.trend`), slope, seasonal, cycle, remainder | R `StructTS` |

## Errors you may see

- `TypeError` when a check gets the wrong kind of model, naming the model it
  needs (for example `garch_persistence() needs a fitted model from the arch
  package`).
- `ValueError` for impossible settings: `alpha` outside (0, 1), a `case`
  outside 1 to 5, a band with `low >= high`, a series too short for the
  filter, missing values, `start` not matching the function's arguments.
- A check that cannot run on a model becomes a note in the report instead of
  stopping it.
