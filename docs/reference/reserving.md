# Reference: claims reserving

All functions live in `plainmetrics.reserving`. Every function except `as_triangle` returns a
`CalcResult`: `print(result)`, `result.explain(language="id")`, `result.values` (numbers for code),
`result.tables` (DataFrames), `result.to_dict()`, `result.to_markdown()` and `result.plot()`.

A **triangle** here is a cumulative claims table: one row per origin (accident) year, oldest first;
one column per development period; empty cells below the diagonal. Any function below accepts a
DataFrame, a 2-D numpy array or a list of rows; use `as_triangle` first for long or incremental data.
Rows and columns without names (a plain list or array) are numbered 1, 2, 3, ... There may be more
origin years than development periods (older years fully developed) or the other way round.

Safety limits: at most 200 origin and 200 development periods, 1,000,000 rows of long data, and
amounts (claims and premiums) up to 1,000,000,000,000,000; for bigger amounts work in thousands or
millions. A development factor of 0 or less (claims that fall to nothing) is an error.

## as_triangle

```text
as_triangle(data, origin=None, dev=None, value=None, cumulative=True) -> pandas.DataFrame
```

| Parameter | Meaning |
| --- | --- |
| `data` | A wide triangle (the first column may hold the origin years) or long data with one row per cell or per payment. |
| `origin`, `dev`, `value` | Column names in long data. Found by themselves when named like `origin`/`accident_year`/`tahun_kejadian`, `dev`/`development`/`lag`, `value`/`paid`/`incurred`/`klaim`. |
| `cumulative` | `True` for totals to date, `False` for the amount of each period alone. Incremental rows that share a cell are added up. |

Returns the cumulative triangle as floats (index `origin`, columns `dev`). Errors: fewer than 3
origins or 2 development periods, text in a cell, a gap inside a row, a row longer than an older
one. Warnings: an empty row (left out), a cumulative amount that goes down (kept).
Same layout as `ChainLadder::as.triangle` in R.

## chain_ladder

```text
chain_ladder(triangle, tail=1.0, method="volume", se=True) -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `tail` | Growth after the last column, from 1 to 10 (1.05 = 5% more). |
| `method` | `"volume"` (volume-weighted factors, the usual chain ladder) or `"simple"` (plain average of the link ratios). |
| `se` | Work out Mack's standard errors. |

`values`: `ibnr`, `ultimate`, `latest`, `mack_se`, `cv`, `process_se`, `parameter_se` (totals);
`origin_ibnr`, `origin_ultimate`, `origin_mack_se`, `origin_process_se`, `origin_parameter_se`,
`origin_cv` (per origin); `factors`, `cumulative_factors`, `sigma`, `factor_se`; `tail_se`,
`tail_sigma`; `full_triangle` (the completed triangle). Tables: `by_origin` (with a Total row) and
`factors`. `plot(kind="both" | "development" | "ultimate")`.

Matches `ChainLadder::MackChainLadder(triangle, est.sigma = "Mack")` in R, with `alpha = 0` for
`method="simple"` and `tail = ...` for a tail (the tail's standard error is extrapolated
log-linearly, as R does). Checked on RAA and GenIns (with and without a tail) and on RAA cut to
6 development periods (10 origins x 6 periods) to 1e-9. R refuses triangles with fewer origins
than development periods; `chain_ladder` accepts them.

## bornhuetter_ferguson

```text
bornhuetter_ferguson(triangle, premium, loss_ratio, *, tail=1.0, method="volume") -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `premium` | Earned premium (or exposure): one number, a list in row order, or a dict/Series keyed by origin. |
| `loss_ratio` | Expected loss ratio as a share (0.65 = 65%): one number or one per origin. |
| `tail`, `method` | As in `chain_ladder`, used for the cumulative development factors (CDF). |

IBNR = premium x loss ratio x (1 - 1/CDF); ultimate = latest + IBNR. `values`: `ibnr`, `ultimate`,
`latest`, `loss_ratio`, `chain_ladder_ibnr`, `origin_ibnr`, `origin_ultimate`, `cumulative_factors`,
`chain_ladder_ultimate`. Table `by_origin`. R's ChainLadder has no BF function; checked by hand
(Friedland, *Estimating Unpaid Claims Using Basic Techniques*, ch. 9).

## cape_cod

```text
cape_cod(triangle, premium, trend=0.0, decay=1.0, *, tail=1.0, method="volume") -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `premium` | As in `bornhuetter_ferguson`. |
| `trend` | Yearly claims inflation as a share, between -0.5 and 1. Claims of origin j are moved to origin i's cost level by (1 + trend)^(i - j). |
| `decay` | Between 0 and 1. Origin j counts decay^\|i - j\| towards origin i's loss ratio. 1 = one loss ratio for all years (classic Stanard-Buhlmann); 0 = the chain ladder. |

Loss ratio = sum(latest) / sum(premium / CDF), then BF with it. `values` as BF plus `trend`,
`decay`, `used_up_premium`, `origin_loss_ratio`. Checked by hand (Friedland, ch. 10; Gluck 1997 for
trend and decay).

## bootstrap_reserve

```text
bootstrap_reserve(triangle, n=1000, seed=20270101, process="gamma") -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `n` | Number of simulations, 100 to 100,000. |
| `seed` | Whole number so the result repeats, or `None`. |
| `process` | `"gamma"` or `"od_poisson"`: how future claims vary around their mean (variance phi x mean). |

`values`: `mean_ibnr`, `prediction_error`, `quantiles` (75%, 90%, 95%, 99.5% of the total), `phi`,
`chain_ladder_ibnr`, `origin_mean_ibnr`, `origin_prediction_error`, `origin_quantiles`,
`simulated_ibnr` (one total per simulation), `residuals` (the scaled Pearson residuals),
`n_residuals` (how many are resampled: cells whose fitted increment is 0 are left out, as in R). Table `by_origin` (with a Total row).
`plot(bins=50)` draws a histogram.

Follows `ChainLadder::BootChainLadder(triangle, R = n, process.distr = "gamma")` (England & Verrall
2002). The random numbers differ from R's, so results agree within simulation error: for RAA with
20,000 simulations the mean IBNR is within 2% of R's (about 53,800) and the prediction error within
4% (about 18,900). The simulations are capped at 100,000 and 10,000,000 random draws.
