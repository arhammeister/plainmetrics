# Reference: validity

Added in 0.5.0. Every function returns a `MsgResult`: print it for the reading (English or Bahasa Indonesia, see
`pm.language()`), and read the numbers from `.details`.

## `content_validity(ratings, *, relevant=(3, 4), scale=4)`

| Argument | What it is |
|---|---|
| `ratings` | DataFrame (or NumPy array): one row per expert, one column per item; whole numbers 1..`scale`; empty cells allowed. |
| `relevant` | Ratings that count as "relevant" (default 3 and 4 on a 4-point scale). |
| `scale` | Highest rating. |

`details["items"]`: `experts`, `relevant`, `i_cvi`, `pc` (chance agreement), `kappa` (modified kappa),
`kappa_rating` (excellent > 0.74, good 0.60-0.74, fair 0.40-0.59, poor), `meets_cutoff`.
Also `s_cvi_ave`, `s_cvi_ua`, `weak_items`, `cutoff`.
Cut-offs: I-CVI 1.00 with 3-5 experts, 0.78 with 6 or more (Lynn, 1986; Polit & Beck, 2006); S-CVI/Ave 0.90.
Checked against Polit, Beck & Owen (2007), Table 4.

## `lawshe_cvr(ratings, *, essential=3, scale=3, alpha=0.05)`

`details["items"]`: `ne`, `N`, `cvr`, `ne_needed`, `cvr_critical`, `keep`; `details["cvi"]` is the mean CVR of
kept items. Critical values are exact one-tailed binomial values (Ayre & Scally, 2014), which correct Lawshe's
(1975) table. Needs at least 5 experts at alpha = 0.05.

## `aikens_v(ratings, *, low=1, high=5, ci=0.95, cutoff=0.5)`

`details["items"]`: `n`, `V`, `ci_low`, `ci_high` (score interval of Penfield & Giacobbi, 2004), `p` (exact
right-tail probability, Aiken, 1985), `keep` (lower limit above `cutoff`).

## `criterion_validity(data, measure, criterion, *, controls=None, kind="concurrent", ci=0.95, alpha=0.05)`

`measure` is one column or a list of item columns (averaged). `details`: `r`, `ci_low`, `ci_high` (Fisher z),
`p`, `n`, `kind`; with `controls` also `delta_r2`, `f`, `p_incremental` (nested-model F-test). Matches R
`cor.test` and `anova(lm, lm)`.

## `nomological_validity(data, constructs, expected, *, alpha=0.05, adjust="holm")`

`constructs`: name -> column or item columns. `expected`: `{("A", "B"): "+"}` or `[("A", "B", "-")]`.
`details["relations"]`: `from`, `to`, `expected`, `r`, `p`, `n`, `p_adjusted` (`"holm"`, `"bonferroni"` or
`"none"`, as R `p.adjust`), `supported`.

## Errors

Text columns raise `TypeError`; ratings outside the scale, too few experts or rows, unknown constructs and bad
arguments raise `ValueError` or `KeyError` with the fix in the message.
