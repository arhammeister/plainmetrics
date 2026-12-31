# Reference: dummy variables, Chow test and power analysis

## Dummy variables

| Function | What it does |
|---|---|
| `make_dummies(data, column, *, reference=None, prefix=None, keep_original=True)` | Copy of the data with one 0/1 column per group except the reference (default: the most common group). Refuses missing labels, so no row is silently put in the reference group. Names are made safe and unique. `df.attrs["dummies"]` records what was built. |
| `seasonal_dummies(index, period=None, *, reference=1, prefix=None)` | 0/1 columns per season except the reference, from dates (quarters, months or weekdays, found from the spacing of the dates) or a number of rows with `period=`. |
| `dummy_trap(model_or_data, *, constant=None)` | `Result`; `problem` is True when a set of 0/1 columns adds up to 1 in every row while the model has a constant. `details["sets"]` lists them. |
| `chow_test(data, formula, *, split, alpha=0.05)` | `Result` with the Chow (1960) F test. `split` is a row position, an index label, a 0/1 column name or a boolean array. `details`: `ssr_pooled`, `ssr_parts`, `n1`, `n2`, `k`, `df`. |

## Power analysis

Give exactly two of effect size, sample size and power; the third is solved. Every function also takes
`alpha=0.05`.

| Function | Effect size | `n` means | Checked against |
|---|---|---|---|
| `power_ttest(d, n, power, *, kind="two_sample", alternative="two-sided", ratio=1.0)` | Cohen's d | per group (two-sample), people (one-sample), pairs (paired) | `pwr.t.test`, `pwr.t2n.test` |
| `power_anova(f, n, power, *, groups)` | Cohen's f | per group | `pwr.anova.test` |
| `power_regression(f2, n, power, *, predictors, tested=None)` | Cohen's f2 | total | `pwr.f2.test` (whole model), G*Power's f2 x N (tested subset) |
| `power_correlation(r, n, power)` | r (two-sided) | total | `pwr.r.test` |
| `power_chisq(w, n, power, *, df)` | Cohen's w | total | `pwr.chisq.test` |

Each returns a `Result` whose `details` hold `effect_size`, `n`, `power`, `alpha` and `solved`
(`"n"`, `"power"` or `"effect"`). A computed power below 0.80 is flagged as a problem.

Values were compared with R 4.3.3 (pwr 1.3-0, strucchange 1.5-3); the script is
`tests/reference/power_and_chow.R`.
