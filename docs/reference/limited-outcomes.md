# Reference: categorical and limited outcome models

Every fitter takes a formula (`"y ~ x1 + x2"`) and a pandas DataFrame and
returns a fitted statsmodels-style result (`.params`, `.bse`, `.pvalues`,
`.llf`, `.summary()`). Pass it to `pm.explain()` for a plain reading with its
checks, or to `pm.advise()` for options when a check fails. Every check returns
a `Result` (`.passed`, `.statistic`, `.p_value`, `.explain()`, `.details`).

The outcome in a formula must be a plain column name. Rows with a missing
value in any column the model uses are dropped. A wrong argument stops with a
message that says what to change.

Each number below is checked in the tests against the R package named in the
last column. R is not needed to run plainmetrics: the R results are stored in
`tests/data/r_reference.json`, made by `tests/r/reference.R`.

## Ordered and unordered categories

| Function | What it fits | Checked against |
|---|---|---|
| `ordered(formula, data, link="logit")` | Ordered logit (`"logit"`) or ordered probit (`"probit"`). The outcome is an ordered Categorical, or whole numbers that keep their order. Other text is put in alphabetical order with a warning, because that order is a guess. | `MASS::polr` (coefficients, cut points, standard errors, log-likelihood) |
| `multinomial(formula, data, base=None)` | Multinomial logit. `base` is the option the others are compared with; by default the first in sorted order. | `nnet::multinom` |
| `conditional_logit(formula, data, group)` | Conditional (fixed effects) logit. `group` is the column of matched sets or choice sets; the outcome is 0/1. | `survival::clogit`, `mlogit::mlogit` |
| `fe_logit(formula, data, group)` | Panel logit with person fixed effects, fitted as a conditional logit. Groups where the outcome never changes add nothing to the estimates. | `survival::clogit` |

| Check | What it tests | Checked against |
|---|---|---|
| `brant(model, alpha=0.05)` | Parallel lines (proportional odds) for an ordered logit, overall and for each predictor. `details["variables"]` has one row per predictor; `details["binary_coefficients"]` the effect at each cut point. Needs at least 5 cases on each side of every cut point. | `brant::brant` (per predictor). The overall test uses the symmetric covariance matrix; `brant` 0.3 leaves its lower blocks untransposed, so the tests compare with a symmetric version of the same R code. |
| `iia(model, alpha=0.05, drop=None)` | Independence of irrelevant alternatives (Hausman-McFadden). Drops each option in turn, or only `drop`. When the dropped option is the base, the model is refitted with another base, as R does after `relevel`. | `mlogit::hmftest` |

## Outcomes piled at a limit, cut off, or seen for some rows only

| Function | What it fits | Checked against |
|---|---|---|
| `tobit(formula, data, left=0.0, right=None)` | Tobit (censored normal) model. Values at or beyond a limit are treated as at the limit. Set `left=None` for a top limit only. | `AER::tobit` |
| `truncated(formula, data, left=0.0, right=None)` | Truncated normal regression: rows beyond the limit were never collected. Rows outside the limits are refused. | `truncreg::truncreg` (plainmetrics converges further; its log-likelihood is never lower) |
| `heckman(selection, outcome, data, method="ml")` | Heckman sample selection. `selection` is the 0/1 formula (who is observed), `outcome` the formula for the observed rows. `method="ml"` (full maximum likelihood) or `"two-step"` (Heckit with corrected standard errors). | `sampleSelection::selection` and `heckit` (coefficients, standard errors, sigma, rho, log-likelihood) |

| Check | What it tests | Checked against |
|---|---|---|
| `tobit_normality(model, alpha=0.05)` | Conditional moment test of normal errors. | `micsr::cmtest(test="normality")` |
| `tobit_heteroskedasticity(model, alpha=0.05)` | Conditional moment test of equal spread. | `micsr::cmtest(test="heterosc")` |
| `tobit_reset(model, alpha=0.05)` | Conditional moment RESET for missing curves. | `micsr::cmtest(test="reset")` |
| `selection_test(model, alpha=0.05)` | Is there selection bias? A likelihood ratio test of rho = 0 (ML) or a z test on the Mills ratio term (two-step). | `sampleSelection` (`lrtest`, `summary`) |
| `heckman_identification(model)` | Does the selection formula have a variable the outcome formula lacks, and is the Mills ratio too close to the outcome predictors (VIF over 10)? | Rule from Puhani (2000) |

The three conditional moment tests are written for one limit; a two-limit
Tobit stops with a message. `heckman_sigma_rho(model)` returns sigma and rho
with standard errors for an ML Heckman model.

## Proportions

| Function | What it fits | Checked against |
|---|---|---|
| `beta_regression(formula, data, precision=None, link="logit")` | Beta regression for an outcome strictly between 0 and 1. `precision="~ x2"` lets the spread depend on `x2`. Standard errors use expected information, as `betareg` does. Exact 0s and 1s are refused with advice. | `betareg::betareg` |
| `fractional(formula, data, link="logit")` | Fractional logit or probit (Papke and Wooldridge) for an outcome from 0 to 1, with 0 and 1 allowed. Robust (HC0) standard errors. | `glm(quasibinomial)` with `sandwich::vcovHC(type="HC0")` |

| Check | What it tests | Checked against |
|---|---|---|
| `precision_test(model, precision=None, alpha=0.05)` | Likelihood ratio test of fixed against varying spread. With a fixed-spread model, `precision` names the formula to try (by default every mean predictor). | `lmtest::lrtest` on two `betareg` fits |
| `fractional_reset(model, alpha=0.05)` | Robust RESET for a fractional model. | `lmtest::waldtest` with HC0 |

## Counts with many zeros

| Function | What it fits | Checked against |
|---|---|---|
| `zero_inflated(formula, data, inflate="~ 1", dist="poisson")` | Zero-inflated Poisson or negative binomial (`"negbin"`). `inflate` is the formula for the extra zeros. | `pscl::zeroinfl` |
| `hurdle(formula, data, zero=None, dist="poisson", zero_link="logit")` | Hurdle model: a logit or probit for zero against any, then a zero-truncated Poisson or negative binomial for the positive counts. `zero` defaults to the count formula. | `pscl::hurdle` |

| Check | What it tests | Checked against |
|---|---|---|
| `vuong(model_a, model_b, alpha=0.05, correction="none")` | Vuong test of two non-nested models fitted to the same rows. `correction` is `"none"`, `"aic"` or `"bic"`. | `pscl::vuong` |
| `zero_overdispersion(model, alpha=0.05)` | For a Poisson zero-inflated or hurdle model: likelihood ratio test against its negative binomial version (half chi-squared p-value). | `lmtest::lrtest` on `pscl` fits |

## Repeated and clustered outcomes

| Function | What it fits | Checked against |
|---|---|---|
| `gee(formula, data, group, family="binomial", cov_struct="exchangeable", time=None)` | Generalized estimating equations with robust standard errors. `family` is `"binomial"`, `"poisson"` or `"gaussian"`; `cov_struct` is `"independence"`, `"exchangeable"` or `"ar1"` (needs `time`). | `geepack::geeglm` |
| `re_logit(formula, data, group, points=40)` | Random intercept logit, by Gauss-Hermite quadrature with `points` nodes (R's glmer uses adaptive quadrature; both agree to 4 digits in the tests). | `lme4::glmer(nAGQ=…)` |
| `re_probit(formula, data, group, points=40)` | Random intercept probit. | `lme4::glmer(family=binomial("probit"))` |

| Check | What it tests | Checked against |
|---|---|---|
| `qic(model)` | QIC and QICu for a GEE model, as a dict. | `geepack::QIC` |
| `working_correlation(model, alpha=0.05)` | Fits each working correlation and compares their QIC; flags a gap of more than 2. | `geepack::QIC` |
| `gee_clusters(model)` | Are there enough clusters (40 or more) for robust standard errors? | Rule from Mancl and DeRouen (2001) |
| `random_effect_test(model, alpha=0.05)` | Likelihood ratio test of no random effect (half chi-squared) and the intraclass correlation. | `glmer` against `glm` |

## What `explain()` shows for each model

| Model | Reading |
|---|---|
| Ordered logit/probit | Odds ratios (logit), cut points, average effect on the chance of the top and bottom categories, how often the top pick is right. |
| Multinomial logit | Relative risk ratios against the base option, average effect on each option's chance. |
| Conditional logit | Odds ratios within a group. |
| Tobit | Effect on the hidden outcome, on the observed outcome, and on the chance of being inside the limits; how many rows sit at each limit. |
| Truncated | Effect on the hidden outcome and on the observed mean. |
| Heckman | Outcome and selection coefficients, the selection term rho (and lambda for two-step) with its test. |
| Beta, fractional | Average effect on the mean proportion, in percentage points. |
| Zero-inflated, hurdle | Count part (rate ratios), zero part (odds ratios), and the overall average effect. |
| GEE | Odds ratios, rate ratios or slopes (population average), the working correlation. |
| Random effects logit/probit | Effects within a person, the intraclass correlation. |

Average effects are averages over the rows; for a 0/1 predictor they are the
change from 0 to 1. Every reading is in English and Bahasa Indonesia
(`summary(language="id")`).

## How `advise()` covers them

`pm.advise(model)` runs the checks above and weighs them in eight families:
`ordinal`, `multinomial`, `censored`, `selection`, `proportion`, `zeros`,
`gee` and `random_effects`. Each decision gives options (A, B, C) with when to
use them, what you gain and what it costs, and the sources they rest on.
