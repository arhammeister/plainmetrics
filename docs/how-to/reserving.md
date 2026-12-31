# How to estimate claims reserves

An insurer does not pay every claim in the year it happens. Some claims are reported late, and
many are paid bit by bit over several years. The **reserve** is the money kept aside for what is
still to be paid. These recipes use `plainmetrics.reserving`; each task is one call.

Words you will meet:

- **origin year** (accident year): the year the claims happened.
- **development period**: how many periods after the origin year the amount was measured.
- **IBNR**: claims that have happened but are not yet reported or fully paid. It is the extra
  money still needed on top of what is already known.
- **development factor**: how much the claims of one origin year grow from one period to the next.
- **ultimate**: the final amount once every claim is settled (latest + IBNR).

## Make a triangle from your data

Payments often come as a long list: one row per origin year and development period. Give the
amounts of each period alone (incremental) with `cumulative=False`; plainmetrics adds them up.

```python
import pandas as pd
from plainmetrics.reserving import as_triangle

payments = pd.DataFrame({
    "accident_year": [2020] * 5 + [2021] * 4 + [2022] * 3 + [2023] * 2 + [2024],
    "dev": [1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
    "paid": [820, 610, 240, 90, 30,
             900, 700, 260, 130,
             950, 760, 220,
             1010, 870,
             1100],
})
tri = as_triangle(payments, cumulative=False)
print(tri)
```

```text
dev          1       2       3       4       5
origin
2020     820.0  1430.0  1670.0  1760.0  1790.0
2021     900.0  1600.0  1860.0  1990.0     NaN
2022     950.0  1710.0  1930.0     NaN     NaN
2023    1010.0  1880.0     NaN     NaN     NaN
2024    1100.0     NaN     NaN     NaN     NaN
```

A wide table (one row per origin year, empty cells below the diagonal) works too, straight from
`pm.load("claims.xlsx")`. If the table is not a triangle (a gap inside a row, fewer than 3 origin
years, text in a cell) you get an error that says what to fix. A cumulative amount that goes down
only gives a warning: it can be right (salvage, recoveries), but check it.

## Chain ladder with Mack's standard error

```python
from plainmetrics.reserving import chain_ladder

cl = chain_ladder(tri)
print(cl.summary())
print(round(cl.values["ibnr"]), round(cl.values["mack_se"]))
```

```text
[=] Chain ladder reserve (Mack): Claims are expected to grow from 8,690 today to 10,702 in the end, so the IBNR reserve (claims that have happened but are not yet reported or fully paid) is 2,012, give or take 137 (Mack standard error), which is 6.8% of the IBNR.
2012 137
```

`print(cl)` shows the full reading, the reserve for each origin year and the development factors.
In Bahasa Indonesia: `print(cl.explain(language="id"))`. The tables are in `cl.tables`:

```python
print(cl.tables["factors"][["period", "factor", "cumulative_factor"]].round(3))
```

```text
  period  factor  cumulative_factor
0    1-2   1.799              2.239
1    2-3   1.152              1.245
2    3-4   1.062              1.080
3    4-5   1.017              1.017
```

Use `method="simple"` for a plain average of the link ratios instead of the volume-weighted one.

## Add a tail factor

If claims still grow after the last column, give a tail factor (1.02 = 2% more):

```python
cl_tail = chain_ladder(tri, tail=1.02)
print(round(cl_tail.values["ibnr"]), round(cl_tail.values["mack_se"]))
```

```text
2226 157
```

## Bornhuetter-Ferguson for young years

The newest year has only a little data, so its chain ladder estimate swings a lot. BF mixes the
claims so far with what you expected from the premium (premium x expected loss ratio).

```python
from plainmetrics.reserving import bornhuetter_ferguson

premium = {2020: 2600, 2021: 2800, 2022: 3000, 2023: 3200, 2024: 3400}
bf = bornhuetter_ferguson(tri, premium=premium, loss_ratio=0.65)
print(round(bf.values["ibnr"]))
print(bf.tables["by_origin"][["origin", "ibnr", "ultimate", "chain_ladder_ultimate"]].round(0))
```

```text
1807
  origin    ibnr  ultimate  chain_ladder_ultimate
0   2020     0.0    1790.0                 1790.0
1   2021    31.0    2021.0                 2024.0
2   2022   145.0    2075.0                 2085.0
3   2023   409.0    2289.0                 2340.0
4   2024  1223.0    2323.0                 2463.0
5  Total  1807.0   10497.0                10702.0
```

## Cape Cod: let the data choose the loss ratio

```python
from plainmetrics.reserving import cape_cod

cc = cape_cod(tri, premium=premium)
print(round(cc.values["loss_ratio"], 3), round(cc.values["ibnr"]))
```

```text
0.711 1977
```

Give `trend=0.03` if claims costs rise 3% a year, and `decay=0.75` (between 0 and 1) to let nearby
years count more than distant ones.

## The whole range: bootstrap

```python
from plainmetrics.reserving import bootstrap_reserve

boot = bootstrap_reserve(tri, n=5000, seed=1)
print(round(boot.values["mean_ibnr"]), round(boot.values["prediction_error"]))
print({k: round(v) for k, v in boot.values["quantiles"].items()})
```

```text
2012 138
{'75%': 2105, '90%': 2187, '95%': 2235, '99.5%': 2357}
```

The **prediction error** is how far the real IBNR is likely to land from the average, like a
standard deviation. Here the bootstrap agrees with the chain ladder (2,012 and 137), as it should.

## Charts

```python
import matplotlib
matplotlib.use("Agg")

cl.plot()                        # development by origin + ultimates with error bars
cl.plot(kind="ultimate")         # only the ultimates
bf.plot()                        # BF beside the chain ladder
boot.plot()                      # histogram of the simulated total IBNR
```

## Check against R

The numbers match R's ChainLadder package. For the RAA triangle,
`MackChainLadder(RAA, est.sigma = "Mack")` gives Latest 160,987, Ultimate 213,122.2,
IBNR 52,135.23 and Mack S.E. 26,909.01; `chain_ladder` gives the same to every printed digit.

## What to do next

- Compare the chain ladder with BF or Cape Cod for the young years; a big gap needs a reason.
- Check the triangle for changes in how claims are handled or reserved (for example, compare a
  paid triangle with an incurred one). Such changes break every method here.
- Report the reserve with its uncertainty (Mack standard error or bootstrap percentiles).
