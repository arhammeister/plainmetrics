# Insurance pricing reference

Module `plainmetrics.insurance_pricing`. Recipes: [how-to](../how-to/insurance-pricing.md). Background:
[explanation](../explanation/insurance-pricing.md). Bahasa Indonesia:
[penetapan tarif asuransi](../id/penetapan-tarif-asuransi.md).

Every function returns a `CalcResult`: `print(result)` gives the plain reading, `result.explain(language="id")`
the Indonesian one, `result.tables` the tables, `result.values` the numbers for code, `result.to_dict()`,
`result.to_markdown()` and `result.plot()`.

All numbers are checked against R 4.3.3 (`stats::glm`), statmod 1.5.0 (`tweedie`) and actuar 3.3.4 (`cm`), and
against hand-computed textbook examples; see `tests/test_insurance_pricing.py` and
`tests/reference/insurance_pricing.R`.

## `pricing_glm(data, rating_factors, kind="frequency", *, claims=None, exposure=None, amount=None, base=None, var_power=1.5, level=0.95)`

A rating GLM with a log link, so each coefficient becomes a multiplier (relativity) `exp(coef)`.

| Argument | Meaning |
|---|---|
| `data` | DataFrame, dict of columns or list of dicts; one row per policy or per cell of policies. At most 2,000,000 rows. |
| `rating_factors` | One column name or a list (at most 10). Each is used as categories (at most 60 levels each); group number columns into bands first, e.g. `pandas.cut`. |
| `kind` | `"frequency"`: Poisson, response = claim count, offset `log(exposure)`. `"severity"`: Gamma, response = amount / claims on rows with claims, weights = claims. `"pure_premium"`: Tweedie with `var_power`, response = amount / exposure, weights = exposure. |
| `claims`, `exposure`, `amount` | Column names; found by themselves when called `claims`, `exposure`, `amount` (or `klaim`, `eksposur`, `losses`, `incurred`, ...). Claim counts must be whole numbers; exposure must be above 0. |
| `base` | Dict of base levels, e.g. `{"age_group": "25_39"}`. Default: the level with the most exposure (claims for severity). |
| `var_power` | Tweedie power p, strictly between 1 and 2 (pure premium only). |
| `level` | Confidence level of the intervals (0.5 to 0.999). |

Returns: table `relativities` (`factor`, `level`, `relativity`, `lower`, `upper`, `coef`, `se`, `p_value`,
`exposure` or `claims`, `base`); `values`: `base_value` (fitted value of the base group), `relativities`
(nested dict), `base_levels`, `readings` (plain sentences, `"en"` and `"id"`), `coefficients`, `deviance`,
`null_deviance`, `aic` (Poisson and Gamma; `None` for Tweedie, as R gives `NA`), `dispersion`, `n`, `kind`,
`var_power`, `converged`.

Errors explain what to do: a missing column, a factor with one level or too many levels, two factors that carry
the same information, a level with no claims at all (its relativity would be 0: merge it), too few rows.

Matches R:

```r
glm(claims ~ age_group + region + use + offset(log(exposure)), family = poisson, data = d)
glm(amount / claims ~ age_group + region + use, family = Gamma(link = "log"), weights = claims,
    data = subset(d, claims > 0))
glm(amount / exposure ~ age_group + region + use, family = statmod::tweedie(var.power = 1.5, link.power = 0),
    weights = exposure, data = d)
```

Intervals are Wald intervals on the log scale, `exp(confint.default(fit))`; p-values use the normal
distribution (R's `summary.glm` uses t for Gamma and Tweedie; with hundreds of rows they agree to about 3
decimals). The Gamma AIC follows R's `Gamma()$aic`. Fitted by statsmodels' IRLS with a tight tolerance.

## `rate_indication(earned_premium, losses, *, method="loss_ratio", exposures=None, development_factors=1.0, loss_trend=1.0, premium_trend=1.0, lae_factor=1.0, fixed_expense_ratio=0.0, fixed_expense_per_exposure=0.0, variable_expense_ratio=0.0, profit=0.0, credibility=1.0, complement=0.0, year_weights=None, years=None)`

| Argument | Meaning |
|---|---|
| `earned_premium` | Number or list per year, at current rates (on-level). Required for the loss ratio method; optional (`None`) for the pure premium method. |
| `losses` | Number or list per year (up to 100 years), reported losses with LAE. |
| `method` | `"loss_ratio"` or `"pure_premium"`. |
| `exposures` | Number or list per year; required for the pure premium method. |
| `development_factors`, `loss_trend`, `premium_trend` | One number or one per year, above 0. |
| `lae_factor` | Multiplier for loss adjustment expense not in `losses` (1 to 10). |
| `fixed_expense_ratio` | Loss ratio method: fixed expenses / premium. |
| `fixed_expense_per_exposure` | Pure premium method: fixed expenses per exposure. |
| `variable_expense_ratio`, `profit` | Shares of premium; their sum must be below 1. |
| `credibility`, `complement` | Z between 0 and 1; the complement is a rate change (0.03 = +3%). |
| `year_weights` | Weights for the yearly loss ratios (or pure premiums); default pools the years. |
| `years` | Labels for the table. |

Formulas (Werner & Modlin, *Basic Ratemaking*, ch. 8):

- projected losses = losses x development x LAE factor x loss trend; trended premium = premium x premium trend;
- loss ratio method: change = (projected loss & LAE ratio + F) / (1 - V - Q) - 1;
- pure premium method: indicated average rate = (projected pure premium + fixed expense per exposure) /
  (1 - V - Q); change = indicated rate / current average premium - 1;
- credibility weighting: Z x change + (1 - Z) x complement.

Returns: table `years`; `values`: `indicated_change`, `credibility_weighted_change` (the answer),
`projected_loss_ratio` or `projected_pure_premium`, `indicated_average_rate`, `current_average_premium`,
`permissible_loss_ratio` (1 - V - Q), `credibility`, `complement`, `method`.

## `credibility(data, method="buhlmann", *, group=None, value=None, weight=None, ratios=None, weights=None, estimator="unbiased", claims=None, p=0.90, k=0.05, target="frequency", cv=None, observed=None, complement=None)`

**Buhlmann and Buhlmann-Straub** (`method="buhlmann"` / `"buhlmann_straub"`). Data as

- a long table: `group`, `value` and (Buhlmann-Straub) `weight` columns, found by themselves when named
  `group`/`state`/`class`, `value`/`ratio`, `weight`/`exposure`;
- a wide table: `ratios=[...]` and `weights=[...]` column lists (like `actuar::cm(ratios = ratio.1:ratio.12,
  weights = weight.1:weight.12)`); a missing ratio must have a missing weight and is skipped;
- a 2-D array (rows = groups, columns = years), with `weights=` an array of the same shape.

Estimators, exactly as `actuar:::bstraub`: group means X_i = sum(w_ij x_ij) / w_i;
s^2 = sum w_ij (x_ij - X_i)^2 / (number of values - number of groups);
a = W (sum w_i (X_i - X_w)^2 - (I - 1) s^2) / (W^2 - sum w_i^2); Z_i = w_i / (w_i + s^2 / a);
collective mean = sum Z_i X_i / sum Z_i; premium = collective + Z_i (X_i - collective). If a <= 0, every Z = 0 and
the collective mean is the weighted mean. `estimator="iterative"` uses the Bichsel-Straub pseudo-estimator of a
(`cm(..., method = "iterative")`). Plain Buhlmann is the same with every weight 1.

Returns: table `groups` (`group`, `periods`, `weight`, `individual_mean`, `credibility_factor`,
`credibility_premium`); `values`: `collective_mean`, `within_variance` (s^2), `between_variance` (a), `k`
(s^2 / a), `credibility_factor`, `credibility_premium`, `individual_mean`, `weights`, `groups`, `estimator`,
`iterations`.

**Limited fluctuation** (`method="limited_fluctuation"`). `data` is the number of claims: a number, a list, a
Series, a dict `{group: claims}` or a table with a `claims` column (and `group`). Full credibility standard
n_full = (z / k)^2 with z = the (1 + p) / 2 normal quantile, times CV^2 for `target="severity"` and (1 + CV^2) for
`target="pure_premium"` (`cv` required). Z = min(1, sqrt(n / n_full)). With `observed` and `complement` (one
number or one per group), the blended estimate is Z x observed + (1 - Z) x complement. p = 0.90, k = 0.05 gives
1,082.2 claims (`values["full_standard_rounded"]` = 1082).

Returns: table `groups`; `values`: `full_standard`, `full_standard_rounded`, `n0`, `z`, `p`, `k`, `target`,
`cv`, `credibility_factor` (a number for one group, an array for several) and, with a complement,
`credibility_premium`.
