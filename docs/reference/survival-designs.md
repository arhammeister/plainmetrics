# Reference: survival, causal designs, spatial and gravity models

All functions return an `EstimateReport`: a `ModelReport` (so `print()`,
`.summary(language=)`, `.results`, `.coefficients`, `.to_dict()`,
`.to_markdown()` and `pm.advise()` work) with three extras:

| Attribute | What it holds |
|---|---|
| `.estimates` | The main numbers by name, for example `att`, `se`, `p_value`, `low`, `high`. |
| `.tables` | Tables, read with `.table(name)`. |
| `.fitted` | The fitted model underneath, when there is one. |
| `.plot()` | The matching picture (needs matplotlib). |

## Survival

| Function | Main arguments | Tables | Checks | Matches R |
|---|---|---|---|---|
| `kaplan_meier(data, time, event, group=None, alpha=0.05, conf_type="log", at=None)` | `conf_type`: "log", "log-log", "plain" | `survival`, `medians`, `at` | log-rank (with groups), events and censoring | `survfit`, `survdiff` |
| `logrank(data, time, event, group, rho=0, alpha=0.05)` | `rho=1`: Peto-Peto | in `details["table"]` | | `survdiff` |
| `cox(formula, data, time, event, ties="efron", strata=None, alpha=0.05, checks=True)` | `ties`: "efron", "breslow" | `hazard_ratios` | proportional hazards per term and global, events per predictor | `coxph`, `cox.zph`, `concordance` |
| `proportional_hazards(model, transform="km", alpha=0.05)` | `transform`: "km", "rank", "identity", "log" | | one result per term + GLOBAL | `cox.zph` (survival 3.x) |
| `survival_regression(formula, data, time, event, dist="weibull", alpha=0.05, checks=True)` | `dist`: "weibull", "exponential", "lognormal", "loglogistic" | `coefficients` | distribution by AIC, Weibull vs exponential | `survreg` |
| `concordance(model)` (in `plainmetrics.survival`) | | | | Harrell's C, `concordance` |

`time` must be 0 or more (above 0 for `survival_regression`); `event` is 1 for
the event, 0 for censored. Late entry (start-stop data) is not supported yet.

## Research designs

| Function | Main arguments | Tables | Checks | Checked against |
|---|---|---|---|---|
| `did(data, outcome, treated, post, unit=None, time=None, covariates=None, cluster=None, alpha=0.05)` | With `unit` and `time`: two-way fixed effects | `means` | parallel pre-trends (linear trend test), staggered timing, number of clusters | `lm` + `sandwich::vcovCL` with fixest's correction |
| `event_study(data, outcome, unit, time, treat_time, window=(-4, 4), reference=-1, covariates=None, cluster=None, bin_ends=True, alpha=0.05)` | `treat_time` empty for never-treated units | `event_study` | joint F test of the leads, staggered timing, clusters | same |
| `match(data, treatment, covariates, outcome=None, method="nearest", estimand="ATT", ratio=1, caliper=None, replace=False, alpha=0.05)` | `method`: "nearest", "weighting"; `estimand`: "ATT", "ATE" | `balance`, `matched` | balance (SMD < 0.1), overlap and extreme weights, unmatched cases | `MatchIt`, `lm` + `sandwich` |

Clustered standard errors use `G/(G-1) * (n-1)/(n-K)` with fixed effects
nested in the clusters left out of K, and t with G - 1 degrees of freedom
(the defaults of R's fixest and Stata's `xtreg, fe vce(cluster)`).

## Spatial

| Function | Main arguments | Output | Matches R |
|---|---|---|---|
| `morans_i(x, w, style="W", randomisation=True, alternative="greater", alpha=0.05)` | | `Result` with `details["I"]`, `expected`, `variance` | `spdep::moran.test` |
| `spatial_diagnostics(model, w, style="W", alpha=0.05)` | OLS model, one row per area | `Report`: Moran's I of residuals, LMerr, LMlag, RLMerr, RLMlag, SARMA | `lm.morantest`, `lm.LMtests` |
| `spatial_regression(formula, data, w, model="lag", style="W", alpha=0.05, checks=True)` | `model`: "lag", "error" | `coefficients`, `impacts` (lag); `estimates["rho"]` or `["lambda"]`, LR test | `lagsarlm`, `errorsarlm`, `impacts` |
| `weights_matrix(w, n=None, style="W")` (in `plainmetrics.spatial`) | | checked numpy array | `nb2listw` |

## Gravity

| Function | Main arguments | Checks | Checked against |
|---|---|---|---|
| `ppml(formula, data, fixed_effects=None, cluster=None, alpha=0.05, checks=True)` | outcome 0 or more | RESET for PPML | `glm(quasipoisson)` + `sandwich` with fixest's correction |

## Advisor families

`pm.advise()` weighs these checks in six new families: `survival`,
`survival_shape`, `did`, `matching`, `spatial` and `gravity`, each with
options, a pick, and sources.
