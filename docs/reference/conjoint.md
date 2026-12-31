# Reference: conjoint analysis

Three functions: [`conjoint`](#conjoint), [`choice_conjoint`](#choice_conjoint) and
[`conjoint_design`](#conjoint_design). Recipes are in the [how-to page](../how-to/conjoint.md) and the reasoning
behind each number in the [explanation](../explanation/conjoint.md).

## `conjoint`

```python
pm.conjoint(data, response, attributes, *, respondent=None, coding="effects", levels=None, ordered=None,
            holdout=None, response_type="rating", robust=False, alpha=0.05) -> ConjointResult
```

Rating- or ranking-based (traditional, full-profile) conjoint analysis by least squares: one regression for the
whole sample and, with `respondent`, one per person (as R's `conjoint::caPartUtilities`).

| Argument | What it is |
|---|---|
| `data` | DataFrame in long form: one row per person and profile. |
| `response` | Column with the rating (higher = more liked) or the rank (1 = best, with `response_type="rank"`). |
| `attributes` | List of attribute columns (a single name is also accepted). Each distinct value is a level. |
| `respondent` | Column that identifies the person. Gives individual part-worths, importance per person, fit per person and the test of differences between people. |
| `coding` | `"effects"` (default; part-worths of each attribute add up to zero, as R's conjoint package) or `"dummy"` (first level = 0). |
| `levels` | Dict of attribute -> list of levels in the order to use. Otherwise: categorical columns keep their categories, numbers are sorted, text keeps the order it first appears in. |
| `ordered` | Dict of attribute -> `"increasing"` or `"decreasing"`: the expected direction of utility along the levels. Adds the reversal check. |
| `holdout` | A True/False (or 1/0) column; True rows are left out of estimation and used to test predictions. |
| `response_type` | `"rating"` or `"rank"`. Ranks become scores: number of profiles of the person + 1 - rank. |
| `robust` | Base the whole-sample intervals and p-values on cluster-robust standard errors (by respondent; CR1, as R's `sandwich::vcovCL`). Needs `respondent`. The robust errors are always reported in `coefficients["se_robust"]` when `respondent` is given. |
| `alpha` | Significance level for tests and confidence intervals (default 0.05). |

Errors: `TypeError` if `data` is not a DataFrame; `KeyError` naming any missing column and listing the columns
that exist (also for unknown names in `levels` or `ordered`); `ValueError` for missing or non-numeric
ratings, missing attribute values, an attribute with one level, a value not listed in `levels`, a bad holdout
column, every row marked holdout, a design whose part-worths cannot be estimated, or a bad `coding`,
`response_type` or `ordered` direction.

### `ConjointResult`

| Attribute | What it holds |
|---|---|
| `constant` | Intercept of the whole-sample model. |
| `coefficients` | Pooled regression: `coef`, `se` (least squares), `se_robust` (cluster-robust, with `respondent`), `t`, `p`, `ci_low`, `ci_high` (rows `constant` and `attr[level]`; t, p and CI use `se_robust` when `robust=True`). |
| `partworths` | Every level: `attribute`, `level`, `part_worth`, `se`, `ci_low`, `ci_high` (t-based CI). With dummy coding the baseline's `se` is NaN. |
| `individual_partworths` | DataFrame, one row per respondent: `constant` and `"attr: level"` columns. `None` without `respondent` or when a person has too few profiles. |
| `importance` | DataFrame indexed by attribute: `average` (per person, then averaged; R's `caImportance`) and `aggregate` (from the whole-sample part-worths), in %. |
| `individual_importance` | Importance per respondent (%). |
| `fit_stats` | `r2`, `adj_r2`, `f`, `f_p`, `df_model`, `df_resid` (pooled model); `pearson`, `pearson_p`, `kendall`, `kendall_p` (mean rating of each profile against its predicted utility); `n_profiles`; `mean_individual_r2`. |
| `respondent_fit` | Per respondent: `n`, `df`, `r2`, `adj_r2`, `pearson`, `kendall`, `straight_liner`, `poor`. |
| `heterogeneity` | F test of one set of part-worths for everyone (with a constant per person) against one set per person: `f`, `df1`, `df2`, `p`, `rss_common`, `rss_individual`. |
| `holdout_stats` | `n_rows`, profile-level `pearson`, `pearson_p`, `kendall`, `kendall_p`; with `respondent` also `mean_pearson`, `mean_kendall`, `hit_rate`. |
| `ideal_profile`, `worst_profile` | Dict of attribute -> best / worst level. |
| `ideal_utility`, `worst_utility` | Their total utilities. |
| `poor_fit` | Respondents flagged by the fit check. |
| `levels`, `n_obs`, `n_respondents`, `n_parameters`, `alpha`, `ordered` | As used. |
| `checks` | The checks (see below). |

| Method | What it does |
|---|---|
| `explain(level=None, language=None)` / `print(fit)` | Full reading and every check. `language="id"` for Bahasa Indonesia. |
| `summary(language=None)` | Reading plus one line per check. |
| `report(alpha=None, checks=True)` | The `MethodReport` (sections, `tables`, `results`). |
| `to_markdown()`, `_repr_html_()` | For notebooks and reports. |
| `utility(profiles, individual=False)` | Total utility of profiles (DataFrame, list of dicts, dict of name -> dict, or one dict). |
| `simulate(products, rules=("first_choice","btl","logit"), scale=1.0, exclude_negative_logit=False)` | Market simulator; returns a `SimulationResult`. |
| `partworths_of(attribute)` | Rows of one attribute. |
| `without_poor_fit()` | Refit without the flagged respondents. |
| `plot(kind="partworths" \| "importance" \| "fit", ax=None)` | Matplotlib figure (partworths) or axes. |
| `write_up(language=None)` | Methods-and-results paragraph. |

### Checks (keys)

| Key | Flags a problem when |
|---|---|
| `conjoint_df` | Fewer profiles per person than values to estimate, or fewer than 1.5 times as many (Orme, 2010). Without `respondent`, the same rule on the distinct profiles. |
| `conjoint_fit` | More than 20% of respondents have adjusted R2 of 0 or less, or anyone gives one rating to every profile. Unclear (`None`) when no degrees of freedom are left. |
| `conjoint_heterogeneity` | The F test of differences between people is significant. |
| `conjoint_reversals` | With `ordered`: the whole-sample part-worths go the wrong way, or 25% or more of respondents reverse. |
| `conjoint_balance` | A level is shown more than twice as often as another of the same attribute, or two attributes correlate at 0.5 or more. Also reports the D-efficiency of the distinct profiles (`details["d_efficiency"]`). |
| `conjoint_levels` | Information (`None`) when attributes have different numbers of levels (Wittink et al., 1990). |
| `conjoint_dominance` | One attribute carries 50% or more of the importance. |
| `conjoint_holdout` | With `holdout`: the predicted order of the holdouts does not clearly match (Kendall's tau not positive with p < 0.05). |

## `choice_conjoint`

```python
pm.choice_conjoint(data, choice, attributes, *, choice_set, respondent=None, price=None, coding="effects",
                   levels=None, linear=None, ordered=None, holdout=None, none=None, robust=None, alpha=0.05)
    -> ChoiceConjointResult
```

Choice-based conjoint with McFadden's conditional logit (Newton-Raphson; the same model as
`survival::clogit` in R).

| Argument | What it is |
|---|---|
| `data` | Long form: one row per alternative shown. |
| `choice` | 1/0 (or True/False) column; exactly one alternative per set is 1. |
| `attributes` | Attribute columns. |
| `choice_set` | Column numbering the choice sets. With `respondent`, sets are told apart within each person. |
| `respondent` | Column identifying the person. |
| `price` | Numeric price column; entered as a number and used for willingness to pay. Added to `attributes` if missing. |
| `coding`, `levels`, `ordered`, `holdout`, `alpha` | As in `conjoint`; `holdout` marks whole choice sets. The first level is the baseline for dummy coding and for WTP. |
| `linear` | Other numeric attributes entered with one coefficient each. |
| `none` | True/False column marking a "none of these" alternative (at most one per set; its attribute values are ignored and may be empty). Adds a `none` constant. |
| `robust` | Cluster-robust (sandwich) standard errors by respondent, as `clogit(..., cluster = id)`. Default: True when `respondent` is given. |

Errors: `KeyError` for missing columns; `TypeError` for a non-numeric `price` or `linear` attribute;
`ValueError` when the choice column is not 0/1, a set does not have exactly one chosen alternative, a set has one
alternative, `robust=True` without `respondent`, a bad holdout or none column (not True/False, two 'none' rows in
a set, a set with only 'none', or no 'none' rows at all), or the attribute columns are perfectly related.

### `ChoiceConjointResult`

| Attribute | What it holds |
|---|---|
| `coefficients` | `coef`, `se` (model), `se_robust` (when clustered), `z`, `p`, `ci_low`, `ci_high` (from the SE in use); a `none` row with `none=`. |
| `params`, `cov` | Coefficients and their covariance (robust when `robust`). |
| `partworths` | Every level with SE and CI. |
| `importance` | Series of importance (%); for a numeric attribute, abs(coef) x its range. |
| `wtp` | `term`, `attribute`, `level`, `wtp`, `se`, `ci_low`, `ci_high`: each level against the first level of its attribute, and +1 unit of each linear attribute. `None` without `price`. |
| `fit_stats` | `loglik`, `loglik0`, `lr`, `lr_df`, `lr_p`, `rho2`, `adj_rho2`, `aic`, `bic`, `hit_rate`, `chance_rate`, `iterations`, `converged`. |
| `holdout_stats` | `n_sets`, `hit_rate`, `chance_rate`, `loglik`. |
| `n_sets`, `n_respondents`, `n_alternatives`, `levels`, `linear`, `robust`, `none` | As used (`n_alternatives` counts a 'none' row). |

Methods: `explain`, `summary`, `report`, `to_markdown`, `utility(profiles)`,
`simulate(products, rules=("logit", "first_choice"), scale=1.0, include_none=False)` (logit shares with
delta-method `logit_se`, `logit_ci_low`, `logit_ci_high`; `include_none=True` adds the 'none' alternative), `partworths_of`, `plot(kind="partworths" | "importance" | "wtp")`,
`write_up`.

Checks: `conjoint_cbc_sample` (Johnson & Orme's n x t x a / c of 500 or more), `conjoint_cbc_fit` (likelihood-ratio
test; also flags non-convergence), `conjoint_cbc_price` (unclear without price; problem when the price
coefficient is not clearly negative), `conjoint_cbc_reversals`, `conjoint_cbc_balance` (over the alternatives
shown), `conjoint_cbc_levels`, `conjoint_cbc_dominance`, `conjoint_cbc_holdout` (one-sided binomial test of the
holdout hit rate against chance).

## `SimulationResult`

Returned by `simulate()`. `shares` has one row per product: `utility` (mean total utility) and the share in %
for each rule; `n_used` gives the respondents each rule used (BTL leaves out anyone with a negative utility, as
R's `caBTL`); `products`, `rules`, `scale`, `individual`, `kind`. Methods: `explain`, `summary`,
`plot(rule=None)`.

## `conjoint_design`

```python
pm.conjoint_design(attributes, n_profiles=None, *, seed=0, n_starts=20) -> ConjointDesign
```

| Argument | What it is |
|---|---|
| `attributes` | Dict of attribute -> list of levels (at least 2, no repeats). |
| `n_profiles` | `None` for the full factorial; otherwise a D-efficient fraction chosen by Fedorov exchange. Must be at least the number of values to estimate and at most the full factorial. |
| `seed`, `n_starts` | Random seed and number of random starts of the search. |

Errors: `TypeError` if `attributes` is not a non-empty dict; `ValueError` for fewer than 2 levels, repeated
levels, a bad `n_profiles`, `n_starts` below 1, or a full factorial over 100,000 profiles.

`ConjointDesign` holds `profiles` (with a `profile` number column), `attributes`, `kind`, `n_full`,
`n_parameters`, `d_efficiency` (%), `balance`, `max_correlation` and `seed`, with `explain()`, `summary()` and
the check `conjoint_design` (problem with fewer than 1.5 times as many profiles as values, or D-efficiency
below 80%).

## Advice

`pm.advise(fit)` weighs the conjoint checks (family `"conjoint"`) and gives one decision with options A/B/C:
for example aggregate or individual results and segments, keeping or removing poorly fitting respondents,
what to do with reversed part-worths, reporting willingness to pay or not, rating versus choice conjoint
when profiles are too few.
