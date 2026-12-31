# Reference: which_method

```python
pm.which_method(
    outcome=None, *, goal=None, data_type=None, groups=None, repeated=False,
    predictors=None, mediator=False, moderator=False, latent=False, clustered=False,
    design=None, outcomes=1, n=None, y=None, x=None, context=None, ask=False,
) -> Decision
```

Returns a `Decision`, the same object `pm.advise()` and `pm.which_test()`
return: `.options`, `.recommended`, `.option()` (the suggested option, with
`.label` and `.code`), `.why`, `.next_step`, `.references`, `.details`
(`"answers"` and `"checks"`), `.explain()`, `.to_markdown()`, `.to_dict()`.

| Parameter | Values | Meaning |
|---|---|---|
| `outcome` | `"number"`, `"rating"`, `"yes_no"`, `"category"`, `"count"`, `"share"`, `"time_to_event"` | What Y looks like. Indonesian words work too: `"angka"`, `"peringkat"`, `"ya_tidak"`, `"kategori"`, `"cacah"`, `"proporsi"`, `"waktu_kejadian"`. |
| `goal` | `"relationship"`, `"compare"`, `"effect"`, `"forecast"`, `"efficiency"`, `"reliability"`, `"sample_size"` | What you want to find out. Default: `"compare"` with `groups`, `"effect"` with `design`, otherwise `"relationship"`. |
| `data_type` | `"one_time"`, `"panel"`, `"time_series"`, `"spatial"` | Measured once, the same units over several periods, one series over time, or neighbouring places. |
| `groups` | 2 to 1000 | How many groups you compare. |
| `repeated` | bool | The same people are measured more than once. |
| `predictors` | 0 to 1000 | How many predictors. Default: the number of `x` names, or 1 (0 for forecasts). |
| `mediator`, `moderator` | `True`, a name or a list | Variables that carry (up to 4) or change (up to 2) the effect of X. |
| `latent` | bool | Questionnaire constructs measured by several items. |
| `clustered` | bool | People nested in groups. |
| `design` | `"before_after"`, `"staggered"`, `"treated_untreated"`, `"cutoff"`, `"one_treated_unit"`, `"instrument"`, `"experiment"` | How you study a causal effect. Short names work too: `"did"`, `"event_study"`, `"matching"`, `"rdd"`, `"synthetic_control"`, `"iv"`. |
| `outcomes` | 1 to 50 | How many outcomes together (outputs, for efficiency). |
| `n` | whole number | Cases you have, if known. |
| `y`, `x` | column names | Used in the code. Must be plain names (letters, digits, `_`). |
| `context` | `pm.context(...)` | Fills in the outcome, predictors, mediators, moderators and data type you leave out. |
| `ask` | bool | Ask the questions one at a time with `input()`. |

## Which family each answer leads to

| Your answers | Suggested first | Alternatives |
|---|---|---|
| number, measured once | OLS (`smf.ols`) | HC3 errors, Tobit, Heckman, Spearman |
| rating | ordered logit (`pm.ordered`) | OLS, multinomial |
| yes/no | logit (`smf.logit`) | probit, linear probability |
| category | multinomial (`pm.multinomial`) | conditional logit, separate logits |
| count | Poisson (`smf.poisson`) | negative binomial, zero-inflated or hurdle, PPML |
| share | fractional logit (`pm.fractional`) | beta regression, OLS |
| time to event | Cox (`pm.cox`) | Kaplan-Meier and log-rank, Weibull |
| several number outcomes | SUR (linearmodels) | one OLS per outcome |
| mediator, moderator | `pm.mediation`, `pm.moderation`, `pm.moderated_mediation` | parallel, serial, two moderators, three-way, mediated moderation |
| latent constructs | `pm.reliability`, then scores | CB-SEM and CFA (`pm.cfa`, `pm.sem`), PLS-SEM (`pm.pls_sem`) |
| clustered | cluster-robust OLS | GEE, multilevel (`pm.multilevel`, number and rating outcomes) |
| panel | fixed effects (`PanelOLS`) | random effects, Arellano-Bond GMM; RE logit, FE logit, GEE |
| time series | ARIMA (forecast), VAR (forecast with other series), ARDL bounds test (effects) | ETS, GARCH |
| spatial | OLS, `pm.spatial_diagnostics`, `pm.spatial_regression` | Moran's I, SARAR and Durbin (planned) |
| before/after with control | `pm.did` | `pm.event_study`, `pm.match` then DiD |
| staggered treatment | `pm.event_study` | DiD, Callaway-Sant'Anna (planned) |
| treated vs untreated | `pm.match` | weighting, regression with controls |
| cutoff | local linear OLS near the cutoff | regression discontinuity with automatic bandwidth (planned) |
| one treated unit | no single pick | synthetic control (planned), DiD |
| instrument | 2SLS (`IV2SLS`) | LIML, OLS |
| compare groups, experiment | `pm.which_test` | `pm.compare`, `pm.ancova`, `pm.manova` |
| efficiency | SFA (one output, 50+ units) or DEA | the other one |
| reliability | `pm.reliability` | `pm.cronbach_alpha`, CFA (`pm.cfa`) |
| sample size | `pm.power_ttest`, `power_anova`, `power_regression`, `power_correlation`, `power_chisq` | |

Methods marked planned are named, not pointed at code: the option has no
code until the method ships.

## Errors

Every answer is checked: an unknown word, a number out of range, `True` where
a number belongs, or a column name with spaces or symbols gives a clear error
that says what to type instead. Nothing you type is run as code.
