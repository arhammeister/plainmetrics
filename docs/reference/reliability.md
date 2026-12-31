# Reference: scale reliability

All functions take a pandas DataFrame with one column per item and one row per person. Rows with
a missing answer are left out (listwise), and the report says how many.

## `reliability(data, scales=None, *, reverse=None, scale_range=None, ci=0.95, htmt_threshold=0.85)`

Returns a `ReliabilityReport` (a `Report`) with five results per scale (alpha, omega, rho_A,
rho_C, AVE) and, for two or more scales, an HTMT result.

| Argument | What it is |
|---|---|
| `data` | The items of one scale, or all your data together with `scales=`. |
| `scales` | Scale name -> list of item columns. Each item belongs to one scale. |
| `reverse` | Items to reverse-code first. |
| `scale_range` | `(min, max)` of the answers, for example `(1, 5)`, used to reverse items. By default the lowest and highest answer seen. |
| `ci` | Confidence level for alpha's interval. |
| `htmt_threshold` | 0.85 by default; 0.90 for ideas that are close by nature. |

`ReliabilityReport` adds:

| Member | What it gives |
|---|---|
| `table()` | One row per scale: `items`, `n`, `alpha`, `alpha_std`, `omega`, `rho_A`, `rho_C`, `AVE`. |
| `items()` | One row per item: `loading`, `item_total_r` (corrected), `alpha_if_deleted`. |
| `htmt()` | The HTMT table (lower triangle) or `None`. |
| `scales` | The scale definitions used. |

## Single measures

| Function | Returns (`statistic`) | Extra `details` |
|---|---|---|
| `cronbach_alpha(items, *, ci=0.95, reverse=None, scale_range=None, name="scale")` | raw alpha | `standardized`, `ci`, `ci_level`, `if_deleted`, `item_total`, `negative_items` |
| `omega(items, ...)` | McDonald's omega (unstandardized loadings) | `loadings` (standardized), `heywood` |
| `composite_reliability(items, ...)` | rho_C from standardized loadings | `loadings` |
| `rho_a(items, *, weights=None, ...)` | rho_A | `weights` (scaled to unit variance), `weights_from` ("given" or "one_block") |
| `ave(items, ...)` | AVE | `loadings`, `weak_items` (below 0.708), `drop_items` (below 0.40) |
| `htmt(data, scales, *, threshold=0.85, kind="htmt")` | the highest HTMT | `table`, `pairs`, `threshold`, `kind` |

Every result has `details["band"]`: `"good"` (0.70 to 0.95), `"low"` (0.60 to 0.70, `problem`
is `None`), `"poor"` (below 0.60), `"too_high"` (above 0.95) or, if an item runs against the
others, `outcome == "reversed"`.

## Number functions (for your own code or a PLS-SEM model)

In `plainmetrics.scales`:

| Function | Formula |
|---|---|
| `alpha_value(cov)` | k/(k-1) * (1 - trace(cov) / sum(cov)) |
| `standardized_alpha_value(corr)` | k * mean r / (1 + (k - 1) * mean r) |
| `omega_value(loadings, uniquenesses)` | (sum lambda)^2 / ((sum lambda)^2 + sum theta) |
| `rho_c_value(loadings)` | (sum lambda)^2 / ((sum lambda)^2 + sum (1 - lambda^2)), standardized loadings |
| `ave_value(loadings)` | mean of lambda^2 |
| `rho_a_value(corr, weights)` | (w'w)^2 * w'(S - diag S)w / w'(ww' - diag(ww'))w, with w scaled so w'Sw = 1 |
| `htmt_value(corr, block_a, block_b, kind="htmt")` | mean between-block r / sqrt(product of mean within-block r), absolute values |
| `one_factor_loadings(corr)` | standardized loadings of a one-factor maximum-likelihood model, and whether a Heywood case occurred |

## How the numbers were checked

The tests compare every value with R 4.3.3 on the Holzinger and Swineford data: alpha,
standardized alpha, alpha if item deleted, corrected item-total correlations and the Feldt
interval with `psych::alpha` and `psych::alpha.ci`; loadings with `lavaan::cfa(std.lv = TRUE)`;
omega with `semTools::compRelSEM`; HTMT and HTMT2 with `semTools::htmt`. rho_A is checked against
its known property: with equal loadings it equals standardized alpha (Dijkstra & Henseler, 2015).
The R script is in `tests/reference/reliability.R`.

## Thresholds used

| Measure | Rule | Source |
|---|---|---|
| alpha, omega, rho_A, rho_C | 0.70 or more; 0.60-0.70 exploratory only; above 0.95 items may repeat | Nunnally & Bernstein (1994); Hair et al. (2022) |
| AVE | 0.50 or more | Fornell & Larcker (1981) |
| Loadings | 0.708 or more; drop below 0.40; 0.40-0.708 only if AVE or rho_C rises | Hair et al. (2022) |
| HTMT | below 0.85 (0.90 for close ideas) | Henseler, Ringle & Sarstedt (2015) |
