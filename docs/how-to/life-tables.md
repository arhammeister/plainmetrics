# How to work with life tables, life insurance and pensions

A **life table** shows how a group of people gets smaller as they grow older. Insurers and pension
funds use it to put a price on promises that depend on whether someone is alive. These recipes use
`plainmetrics.mortality` and `plainmetrics.life_insurance`; each task is one call.

Words you will meet:

- **qx**: the chance that a person aged x dies before their next birthday.
- **lx**: how many of a starting group are still alive at age x.
- **ex**: life expectancy, the average number of years still to live at age x.
- **exposure**: the years lived by a group at one age (two people watched for half a year each
  give 1 year of exposure). Deaths divided by exposure is the **death rate**.
- **interest rate**: money paid later is worth less today. At 6% a year, 106 paid in a year is
  worth 100 today.
- **present value**: what future payments are worth today, after interest and the chance of being
  alive (or dead) to receive them.

## Build a life table from death probabilities

Give one row per age with the chance of dying in that year. The last qx here is 1: everyone has
died by age 96. If your last qx is below 1, plainmetrics closes the table by adding one age where
everyone dies, and says so.

```python
from plainmetrics.mortality import life_table

old = life_table({"age": [90, 91, 92, 93, 94, 95], "qx": [0.17, 0.19, 0.21, 0.24, 0.27, 1.0]})
print(old.summary())
print(old.tables["life_table"][["age", "lx", "qx", "ex"]].round(3))
```

```text
[=] Life table: Life expectancy at age 90 is 3.23 more years. Half of the 100,000 people who start at age 90 are still alive at age 93.2.
   age          lx    qx     ex
0   90  100000.000  0.17  3.232
1   91   83000.000  0.19  2.791
2   92   67230.000  0.21  2.329
3   93   53111.700  0.24  1.815
4   94   40364.892  0.27  1.230
5   95   29466.371  1.00  0.500
```

A table with survivors (an `lx` column), central death rates (`mx`), or `deaths` and `exposure`
works the same way. Columns named in Indonesian (`umur`, `kematian`, `eksposur`) are found too.
`print(old)` shows the full reading; `old.explain(language="id")` gives it in Bahasa Indonesia.

## A full table from a mortality law

Textbooks often use the **Illustrative Life Table**: the Makeham law with A = 0.0007,
B = 0.00005 and c = 10^0.04 (Bowers et al., *Actuarial Mathematics*). The recipes below use it.

```python
import numpy as np
import pandas as pd

ages = np.arange(13, 141)
a, b, c = 0.0007, 0.00005, 10**0.04
s = np.exp(-a * ages - b / np.log(c) * (c**ages - 1))  # chance of living from birth to each age
ilt = life_table(pd.DataFrame({"age": ages, "lx": 100000 * s / s[0]}))
print(round(ilt.tables["life_table"].set_index("age").loc[50, "ex"], 2))
```

```text
27.09
```

A person aged 50 lives about 27 more years on average.

## The chance of living (or dying within) a number of years

```python
from plainmetrics.mortality import survival_probability

sp = survival_probability(ilt, age=50, t=10)
print(round(sp.values["tpx"], 4), round(sp.values["tqx"], 4))
later = survival_probability(ilt, age=50, t=10, deferral=5)
print(round(later.values["deferred_tqx"], 4))
```

```text
0.9148 0.0852
0.1237
```

A 50-year-old has a 91.5% chance of reaching 60. The second number is the chance of living 5 years
and then dying in the 10 years after that (between ages 55 and 65). Fractional ages and years such
as `age=50.5, t=0.25` work too.

## Smooth rough death rates (graduation)

Death rates worked out from real data jump up and down by chance. **Graduation** makes them smooth
and then tests whether the smooth rates still fit the deaths that were seen.

```python
from plainmetrics.mortality import graduate

data = pd.DataFrame(
    {
        "age": range(60, 70),
        "exposure": [1200, 1150, 1100, 1040, 980, 920, 860, 800, 730, 660],
        "deaths": [12, 15, 13, 18, 17, 22, 21, 27, 26, 31],
    }
)
wh = graduate(data, h=10)
print(wh.tables["graduation"][["age", "crude_rate", "graduated_rate"]].round(4).head(3))
print(round(wh.values["chi2"], 2), round(wh.values["p_value"], 3))
```

```text
   age  crude_rate  graduated_rate
0   60      0.0100          0.0101
1   61      0.0130          0.0118
2   62      0.0118          0.0137
1.15 0.992
```

The default method is Whittaker-Henderson: `h` sets how smooth (larger = smoother). The p-value of
the chi-square test is 0.992, far above 0.05, so the smooth rates fit the deaths well. To fit a
mortality law instead, use `method="gompertz"` (mu = B c^x) or `method="makeham"`
(mu = A + B c^x):

```python
gom = graduate(data, method="gompertz")
print(f"{gom.values['B']:.3g}", round(gom.values["c"], 4), round(gom.values["p_value"], 3))
smooth = life_table(wh.tables["graduation"], qx="graduated_qx")
print(round(smooth.values["life_expectancy"], 2))
```

```text
3.56e-07 1.184 0.996
9.59
```

Here the death rate grows by 18.4% with each year of age. The second line builds a life table
from the smooth rates (it is closed at age 70, as the reading explains).

## Forecast death rates: Lee-Carter and CBD

Death rates fall over the years as health care improves. Give a table of rates with ages as rows
and years as columns (or a long table with age, year and rate columns).

```python
from plainmetrics.mortality import cbd_model, lee_carter

years = np.arange(2010, 2020)
ages6 = np.arange(60, 66)
trend = -0.015 * (years - 2010) + 0.03 * np.sin(1.7 * years)  # falling, with good and bad years
wiggle = 0.01 * np.sin(ages6[:, None] + years[None, :])
logm = -4.6 + 0.09 * (ages6[:, None] - 60) + trend[None, :] + wiggle
rates = pd.DataFrame(np.exp(logm), index=ages6, columns=years)
lc = lee_carter(rates, horizon=10)
print(round(lc.values["drift"], 3), round(lc.values["explained"], 3))
print(lc.tables["forecast"].round(2).head(2))
```

```text
-0.052 0.976
   year     k  lower  upper
0  2020 -0.28  -0.70   0.14
1  2021 -0.33  -0.96   0.29
```

The time index k falls by about 0.05 a year on average, so death rates keep falling; one pattern
explains 97.6% of the changes. `lower` and `upper` give a 95% range for k, which widens with each
year ahead. `lc.values["forecast_rates"]` holds the forecast rate for every age and year.
For older ages, the CBD model works with death probabilities q:

```python
q = 1 - np.exp(-rates)
cbd = cbd_model(q, horizon=10)
print(np.round(cbd.values["drift"], 4))
```

```text
[-0.0087 -0.0003]
```

The first number is the yearly change of k1, the general level of logit q: it falls, so death
probabilities fall at every age. The second is the change of k2, the slope across ages.

## Several ways of leaving a group (multiple decrement)

Staff can leave a pension plan by death, disability or resigning. Give the chance of each cause
(all causes acting together). `q_single_<cause>` is the chance if that cause acted alone.

```python
from plainmetrics.mortality import multiple_decrement

staff = pd.DataFrame(
    {
        "age": [30, 31, 32],
        "death": [0.001, 0.001, 0.0012],
        "disability": [0.002, 0.002, 0.0025],
        "resign": [0.08, 0.07, 0.06],
    }
)
md = multiple_decrement(staff, causes=["death", "disability", "resign"], radix=1000)
print(md.tables["decrement_table"][["age", "lx", "q_resign", "q_single_resign"]].round(5))
```

```text
   age        lx  q_resign  q_single_resign
0   30  1000.000      0.08          0.08012
1   31   917.000      0.07          0.07011
2   32   850.059      0.06          0.06011
```

Counts of people leaving work too: add `counts=True`.

## Check a table against your own deaths (A/E)

**A/E** is actual deaths divided by the deaths the table expects. 1 means the table fits; above 1
means more deaths than expected.

```python
from plainmetrics.mortality import actual_vs_expected

ae = actual_vs_expected(37, 29.4)
print(round(ae.values["ae_ratio"], 3), round(ae.values["lower"], 3), round(ae.values["upper"], 3))
claims = pd.DataFrame({"sex": ["F", "M"], "deaths": [18, 41], "expected": [22.5, 33.0]})
by_sex = actual_vs_expected(claims, expected="expected", by="sex")
print(by_sex.tables["actual_vs_expected"][["group", "ae_ratio", "lower", "upper", "p_value"]].round(3))
```

```text
1.259 0.886 1.735
   group  ae_ratio  lower  upper  p_value
0      F     0.800  0.474  1.264    0.399
1      M     1.242  0.892  1.685    0.163
2  total     1.063  0.809  1.371    0.638
```

37 deaths where 29.4 were expected gives A/E = 1.26, but the 95% range (0.89 to 1.73) includes 1,
so the difference may be chance.

## Value a life annuity (a pension that pays while alive)

```python
from plainmetrics.life_insurance import annuity

ann = annuity(ilt, age=65, rate=0.05, payment=12_000, frequency=12)
print(round(ann.values["apv"]), round(ann.values["factor"], 4))
```

```text
121601 10.1334
```

Paying 12,000 a year (1,000 at the start of each month) for life to a 65-year-old is worth
121,601 today at 5% interest. Add `term=20` to stop after 20 years, `deferral=5` to start in 5
years, or `timing="immediate"` to pay at the end of each period.

## Value life insurance and find the yearly premium

```python
from plainmetrics.life_insurance import life_insurance, net_premium

whole = life_insurance(ilt, age=50, rate=0.06, benefit=1000)
print(round(whole.values["apv"], 2))
endow = life_insurance(ilt, age=40, rate=0.06, kind="endowment", term=20, benefit=100_000)
print(round(endow.values["apv"]))
term = net_premium(ilt, age=40, rate=0.06, kind="term", term=20, benefit=100_000)
print(round(term.values["premium"], 2))
```

```text
249.05
33427
511.27
```

1,000 paid on the death of a 50-year-old is worth 249.05 today: the textbook value of 1000 A_50.
`kind` can be `"whole"`, `"term"` (pays only on death within the term), `"pure_endowment"` (pays
only if alive at the end) or `"endowment"` (pays either way). A 20-year term policy of 100,000 for
a 40-year-old costs 511.27 a year, paid at the start of each year while alive.

## How much the insurer must hold (reserve)

```python
from plainmetrics.life_insurance import policy_reserve

res = policy_reserve(ilt, age=40, rate=0.06, kind="endowment", term=20, benefit=100_000)
print(res.tables["reserves"].iloc[[0, 5, 10, 20]].round(0))
```

```text
    policy_year  age   reserve  retrospective
0             0   40       0.0            0.0
5             5   45   15342.0        15342.0
10           10   50   35605.0        35605.0
20           20   60  100000.0       100000.0
```

The reserve grows until it equals the 100,000 paid at the end. The retrospective column works it
out from the past (premiums in, benefits out) and gives the same numbers. `res.plot()` draws it.

## Plan a pension

```python
from plainmetrics.life_insurance import pension_value

pen = pension_value(ilt, age=40, retirement_age=60, rate=0.05, annual_pension=24_000)
print(round(pen.values["lump_sum_at_retirement"]), round(pen.values["yearly_contribution"]))
```

```text
278258 7296
```

To get 24,000 a year (paid monthly) from age 60, a 40-year-old needs 278,258 at 60, and saving
7,296 at the start of each year until then pays for it. The model has no pay rises, inflation or
costs, so a real plan needs more.
