# Reference: mediation, moderation and conditional process models

## `process(data, x, y, *, model=None, m=None, w=None, z=None, covariates=None, center=True, boot=5000, ci=0.95, ci_type="percentile", seed=2027, probe="percentiles", values=None, hc=None, checks=True, context=None)`

| Argument | What it is |
|---|---|
| `data` | DataFrame. Rows with a missing value in any variable used are left out (the report says how many). |
| `x`, `y` | The cause and the outcome. `y` must be a measured variable, not 0/1. |
| `model` | PROCESS model number (table below). If left out: mediators only gives 4, one moderator gives 1, two give 2. |
| `m` | Mediator name, or a list (in causal order for model 6, up to four). |
| `w`, `z` | Moderators. A 0/1 moderator is probed at both values. |
| `covariates` | Control variables, added to every equation. |
| `center` | Mean-center the variables in products (Aiken & West, 1991). Effects at moderator values are always on the original scale. |
| `boot` | Bootstrap samples for indirect effects; at least 1000, or 0 to skip. |
| `ci` | Confidence level. |
| `ci_type` | `"percentile"` (PROCESS default) or `"bc"` (bias-corrected). |
| `seed` | Random seed, so results repeat exactly. |
| `probe` | `"percentiles"` (16th, 50th, 84th, as PROCESS) or `"meansd"`. |
| `values` | Your own probe values, `{"w": [1, 2, 3]}`. |
| `hc` | Robust standard errors for coefficients, for example `"HC3"`. |
| `checks` | Run `diagnose()` on every equation. |
| `context` | A `Context` from `pm.context()` (field and roles), used to judge effect sizes. |

### Models

| Model | Paths the moderator changes | Shortcut |
|---|---|---|
| 1 | X->Y by W | `moderation(data, x, w, y)` |
| 2 | X->Y by W and by Z | `moderation(..., z=...)` |
| 3 | X->Y by W, and that by Z (three-way) | `moderation(..., z=..., three_way=True)` |
| 4 | none: simple or parallel mediation | `mediation(data, x, m, y)` |
| 5 | direct path X->Y by W | `moderated_mediation(..., stage="c")` |
| 6 | none: serial mediation | `mediation(..., serial=True)` |
| 7 | X->M by W | `moderated_mediation(..., stage="a")` |
| 8 | X->M and X->Y by W | `moderated_mediation(..., stage="ac")`, `mediated_moderation(...)` |
| 14 | M->Y by W | `moderated_mediation(..., stage="b")` |
| 15 | M->Y and X->Y by W | `moderated_mediation(..., stage="bc")` |
| 21 | X->M by W, M->Y by Z | `moderated_mediation(..., z=...)` |
| 58 | X->M and M->Y by W | `moderated_mediation(..., stage="ab")` |
| 59 | X->M, M->Y and X->Y by W | `moderated_mediation(..., stage="abc")` |

## `ProcessReport`

A `Report`: `results` holds the regression checks of every equation.

| Member | What it gives |
|---|---|
| `findings` | The main findings, explained, as `Result` objects (mark `[->]`). |
| `effects` | Every `Effect` (below). `effects_frame(kind=None)` gives them as a table. |
| `effect(kind, label=None)` | One effect. |
| `paths()` | Every regression coefficient: outcome, term, coef, se, t, p, interval. |
| `equations` | Outcome -> fitted statsmodels OLS results (and the total-effect model). |
| `johnson_neyman` | Regions of significance: `bounds`, `significant_share`, `grid`, `moderator`. |
| `settings` | `boot`, `ci`, `ci_type`, `seed`, `centered`, `hc`, `n`, `probes`. |
| `write_up(language=None)` | A results paragraph. |
| `plot()` | Conditional effect of X across W with its band and Johnson-Neyman points. |

## `Effect`

| Field | Meaning |
|---|---|
| `kind` | `indirect`, `total_indirect`, `contrast`, `standardized_indirect`, `partially_standardized_indirect`, `direct`, `total`, `conditional_indirect`, `conditional_direct`, `index`, `interaction`, `conditional_effect`, `conditional_interaction`, `total_interaction`, `direct_interaction`. |
| `estimate`, `se`, `ci` | Estimate, standard error (bootstrap or usual), interval. |
| `p_value` | For effects tested with a t test; `None` for bootstrap-only effects. |
| `at` | Moderator values, original scale. |
| `significant` | The interval leaves out zero. |
| `extra` | For indirect effects: `sobel_se`, `sobel_z`, `sobel_p`. For interactions: `r2_change`, `f2`, `term`. |

## How the numbers were checked

`tests/test_process.py` compares, to 8 decimals, indirect effects, Sobel standard errors, direct and
total effects, the index of moderated mediation, conditional indirect effects, simple slopes and their
standard errors, R-squared change, the Johnson-Neyman point and the mediated-moderation decomposition
with R 4.3.3 (`lm`), and the bootstrap intervals with lavaan 0.6.17 (`sem(..., se = "bootstrap")`).
The script is `tests/reference/process.R`. The test also checks that the t statistic at the
Johnson-Neyman point equals the critical value, and that total = direct + indirect exactly.
