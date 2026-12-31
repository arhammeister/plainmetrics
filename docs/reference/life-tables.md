# Reference: life tables, life insurance and pensions

The functions live in `plainmetrics.mortality` (life tables, graduation, forecasting, decrements,
A/E) and `plainmetrics.life_insurance` (annuities, insurance, premiums, reserves, pensions). Every
function returns a `CalcResult`: `print(result)`, `result.explain(language="id")`,
`result.values` (numbers for code), `result.tables` (DataFrames), `result.to_dict()`,
`result.to_markdown()` and, where a chart helps, `result.plot()`.

Data can be a pandas DataFrame, a dict of columns or a list of rows. Columns are found by name in
any case: age (`age`, `umur`, `usia`, `x`), `qx`, `lx`, `mx`, deaths (`deaths`, `kematian`, `dx`)
and exposure (`exposure`, `eksposur`, `etr`); pass your own names when they differ. Ages are whole
numbers, one year apart, from 0 to 200.

Wherever a function asks for a `table`, give a result of `life_table` or a table with age and `qx`
(or `lx`). Rates are decimals: `rate=0.06` is 6% a year (from above -0.5 up to 1).

Safety limits: 100,000 rows, ages 0 to 200, 300 years in a mortality surface, forecasts of up to
100 years, amounts up to 1e15. Wrong input raises `ValueError` or `TypeError` with a message that
says what to fix.

## life_table

```text
life_table(data, age="age", qx=None, lx=None, deaths=None, exposure=None, radix=100000, *,
           mx=None, assumption="udd") -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `data` | One row per age with one of: `qx`, `lx`, `mx`, or `deaths` and `exposure` (central exposure). |
| `qx`, `lx`, `mx`, `deaths`, `exposure` | Your column names; give only one kind. Left out, they are found in the order qx, lx, mx, deaths. |
| `radix` | The number alive at the first age when the table is built from qx or rates. |
| `assumption` | How a rate m becomes q: `"udd"` q = m / (1 + m/2), or `"constant_force"` q = 1 - exp(-m). |

Table `life_table`: age, lx, dx, qx, px, mx, Lx, Tx, ex (complete) and ex_curtate. Values:
`life_expectancy`, `half_alive_age`, `first_age`, `last_age`, `closed` (True when a last age with
q = 1 was added), `source`. `plot(what="lx")` (or `"dx"`, `"qx"`, `"ex"`). Matches lifecontingencies'
`probs2lifetable`, `exn` (curtate and complete), `Tx`, `Lxt`, `mxt`.

## survival_probability

```text
survival_probability(table, age, t=1, deferral=0) -> CalcResult
```

`age`, `t` and `deferral` may be fractions (straight-line survivors within each year, UDD).
Values: `tpx` (alive after t years), `tqx` (dead within t years), `upx` and `deferred_tqx`
(u|tqx: alive after u = `deferral` years, then dead in the next t). Matches lifecontingencies'
`pxt` and `qxt` with `fractional = "linear"`.

## graduate

```text
graduate(data, method="whittaker", *, age="age", deaths=None, exposure=None, rate=None,
         weights=None, h=10.0, order=2, log_scale=True) -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `method` | `"whittaker"` (Whittaker-Henderson smoothing), `"gompertz"` (mu = B c^x) or `"makeham"` (mu = A + B c^x), the laws fitted by Poisson maximum likelihood. |
| `data` | deaths and exposure per age; Whittaker also takes a column of crude rates (`rate`). |
| `weights` | Whittaker: a column or numbers; default the deaths (log scale) or exposure. Rescaled to mean 1. |
| `h`, `order` | Whittaker: smoothness (0 to 1e12) and difference order (2 or 3). |
| `log_scale` | Whittaker: smooth log rates (default) or the rates themselves. |

Table `graduation`: age, deaths, exposure, crude_rate, graduated_rate, graduated_qx,
expected_deaths, std_deviation (z). Laws add table `parameters` (estimate and standard error).
Values: `chi2`, `df`, `p_value`, `large_deviations`, `signs_p_value`, `edf` (Whittaker), `A`,
`B`, `c` (laws). Gompertz = R's `glm(D ~ I(x + 0.5), family = poisson, offset = log(E))`; Makeham
= the Poisson maximum of `optim`; Whittaker = `solve(W + h K'K, W u)`. A Makeham fit with A below
0 is an error (use Gompertz).

## lee_carter and cbd_model

```text
lee_carter(rates, *, age="age", year="year", rate=None, deaths=None, exposure=None,
           horizon=10, conf=0.95) -> CalcResult
cbd_model(rates, *, age="age", year="year", rate=None, deaths=None, exposure=None,
          horizon=10, conf=0.95) -> CalcResult
```

`rates` is wide (ages as index, years as columns) or long (age, year and rate, or deaths and
exposure). Lee-Carter: log m(x,t) = a(x) + b(x) k(t) by SVD, sum(b) = 1, sum(k) = 0; tables
`parameters`, `k_index`, `forecast`; values `a`, `b`, `k`, `drift`, `sigma`, `explained`,
`forecast_rates`. CBD: logit q(x,t) = k1(t) + k2(t)(x - mean age) by least squares each year;
values `k1`, `k2`, `drift` (two numbers), `cov`, `forecast_rates`. Both forecast with a random
walk with drift; intervals include the drift's uncertainty. Checked against R's `svd()` and
`lm()`.

## multiple_decrement

```text
multiple_decrement(data, causes, *, age="age", lx=None, radix=100000, counts=False) -> CalcResult
```

`causes` is a list of column names, each holding the dependent rate q(j) (or counts with
`counts=True`). An `lx` column, when there is one, sets the starting number (rates) or is checked
against the counts. Table `decrement_table`: age, lx, d_<cause>, d_total, q_<cause>, q_total,
p_total and q_single_<cause> = 1 - p_total^(q(j)/q_total) (UDD in the multiple-decrement table).
Matches lifecontingencies' `qxt.prime.fromMdt`.

## actual_vs_expected

```text
actual_vs_expected(actual, expected=None, by=None, conf=0.95, *, actual_column=None) -> CalcResult
```

`actual` is a count, a list of counts or a DataFrame (then `expected` and `by` are column names).
Table `actual_vs_expected`: group, actual, expected, ae_ratio, lower, upper, p_value (with a total
row when `by` is given). The interval is Garwood's exact Poisson interval; the p-value is the exact
two-sided test, as R's `poisson.test(x, T = expected)`.

## annuity

```text
annuity(table, age, rate, term=None, deferral=0, timing="due", frequency=1, payment=1, *,
        method="udd") -> CalcResult
```

| Parameter | Meaning |
| --- | --- |
| `term` | Years of payments; left out, for life. |
| `deferral` | Years before payments start. |
| `timing` | `"due"` (start of each period) or `"immediate"` (end). |
| `frequency` | Payments per year (12 = monthly), each `payment / frequency`. |
| `method` | For `frequency` above 1: `"udd"` (exact under uniform deaths in each year) or `"woolhouse"` (three-term Woolhouse formula). |

Values: `apv` (value today), `factor` (value of 1 a year). Table `cash_flows` (yearly payments
only). Matches lifecontingencies' `axn` (with `n`, `m`, `k`, `payment = "arrears"`,
`woolhouse = TRUE`).

## life_insurance

```text
life_insurance(table, age, rate, kind="whole", term=None, benefit=1, *, timing="year_end") -> CalcResult
```

`kind`: `"whole"`, `"term"`, `"pure_endowment"` or `"endowment"` (all but whole need `term`, and
the policy must end at an age in the table). `timing="continuous"` pays at the moment of death
(i / delta times the year-end value). Values: `apv`, `per_unit` (A), `death_part`,
`survival_part`. Table `cash_flows`. Matches `Axn`, `Exn`, `AExn` and `Axn(k = Inf)`.

## net_premium

```text
net_premium(table, age, rate, kind="whole", term=None, premium_term=None, benefit=1, *,
            timing="year_end") -> CalcResult
```

The level premium paid at the start of each year while alive, for `premium_term` years (default:
the whole cover): P = benefit x A / a-due. Values: `premium`, `single_premium`,
`premium_annuity`, `premium_term`. Matches lifecontingencies' `premium()`.

## policy_reserve

```text
policy_reserve(table, age, rate, kind="whole", term=None, premium_term=None, benefit=1, *,
               timing="year_end") -> CalcResult
```

Table `reserves`: policy_year, age, reserve (prospective, just before that year's premium) and
retrospective (the same from the past; left blank where fewer than one in a million of the
starting group are alive). Values: `premium`, `reserves` (array). `plot()` draws the reserve.
Matches lifecontingencies' `reserve()` (both methods).

## pension_value

```text
pension_value(table, age, retirement_age, rate, annual_pension, *, frequency=12, method="udd") -> CalcResult
```

Values: `lump_sum_at_retirement` (pension x a-due at retirement), `value_now` (the deferred
annuity today), `yearly_contribution` (paid at the start of each year until retirement while
alive), `chance_to_retire`. No pay rises, inflation, costs or refunds on death. Matches
`axn(m = r - x, k = 12)` and `premium(product = "annuity")` in lifecontingencies.

## Verified numbers

At 6% on the Illustrative Life Table (Makeham A = 0.0007, B = 0.00005, c = 10^0.04): a-due_50 =
13.2668 and 1000 A_50 = 249.05 (Bowers et al. 1997), the same as lifecontingencies 1.7.0 on
`soa08Act`. All the numbers are in `tests/test_mortality.py` and `tests/test_life_insurance.py`;
the R scripts that produced them are in `tests/reference/mortality.R` and
`tests/reference/life_insurance.R`.
