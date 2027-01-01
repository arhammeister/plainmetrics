# How to price insurance: rating factors, rate changes and credibility

Recipes for `pricing_glm()`, `rate_indication()` and `credibility()`. Each one is a single call. For every
argument see the [reference](../reference/insurance-pricing.md); for what the numbers mean see the
[explanation](../explanation/insurance-pricing.md). Bahasa Indonesia:
[penetapan tarif asuransi](../id/penetapan-tarif-asuransi.md).

The functions live in `plainmetrics.insurance_pricing`:

```python
import pandas as pd
from plainmetrics.insurance_pricing import credibility, pricing_glm, rate_indication
```

## A small motor portfolio

One row per group of policies ("cell"): the rating factors, the exposure (policy years: a car insured for half
a year counts 0.5), the number of claims and their total cost. One row per policy works the same way.

```python
cells = pd.DataFrame(
    {
        "age_group": ["under_25", "under_25", "25_59", "25_59", "60_plus", "60_plus"],
        "region": ["city", "village", "city", "village", "city", "village"],
        "exposure": [310.0, 190.0, 1450.0, 1120.0, 420.0, 380.0],
        "claims": [62, 29, 160, 98, 41, 30],
        "amount": [181000.0, 80500.0, 392000.0, 228000.0, 107000.0, 69500.0],
    }
)
```

## How often do people claim? (frequency)

```python
freq = pricing_glm(cells, ["age_group", "region"], kind="frequency")
print(freq)  # the base group, every relativity with its interval, and what to do next
print(freq.values["readings"]["en"][1])
```

```text
Policies with age_group = under_25 claim 1.79 times as often as the base group (age_group = 25_59): 79% more.
```

The table `freq.tables["relativities"]`:

| factor | level | relativity | lower | upper |
|---|---|---|---|---|
| age_group | 25_59 | 1.000 | 1.000 | 1.000 |
| age_group | 60_plus | 0.892 | 0.686 | 1.160 |
| age_group | under_25 | 1.790 | 1.409 | 2.273 |
| region | city | 1.000 | 1.000 | 1.000 |
| region | village | 0.790 | 0.648 | 0.962 |

The base group (most exposure: 25-59 year olds in the city) makes 0.1105 claims per policy year
(`freq.values["base_value"]`). A young driver in a village: 0.1105 x 1.790 x 0.790 = 0.156 claims a year.

To choose the base group yourself: `pricing_glm(cells, ["age_group", "region"], base={"region": "village"})`.

## How much does a claim cost? (severity)

```python
sev = pricing_glm(cells, ["age_group", "region"], kind="severity")
print(sev.summary())
```

```text
[=] Rating GLM: claim severity (average cost of one claim): Base group (age_group = 25_59, region = city): claim severity (average cost of one claim) = 2,461. Biggest effect: Policies with age_group = under_25 have claims that cost 1.19 times as much as the base group (age_group = 25_59): 19% more.
```

## Cost per policy year in one model (pure premium, Tweedie)

```python
pp = pricing_glm(cells, ["age_group", "region"], kind="pure_premium", var_power=1.5)
print(pp.summary())
```

```text
[=] Rating GLM: pure premium (claim cost per unit of exposure): Base group (age_group = 25_59, region = city): pure premium (claim cost per unit of exposure) = 272. Biggest effect: Policies with age_group = under_25 cost 2.13 times as much per unit of exposure as the base group (age_group = 25_59): 113% more.
```

`freq.plot()` (and `sev.plot()`, `pp.plot()`) draws the relativities with their intervals.

## By how much should prices change overall?

Three years of experience, losses grown to their final value (development factors, for example from
`pm.chain_ladder`) and moved to the future (trend):

```python
r = rate_indication(
    earned_premium=[1_150_000, 1_230_000, 1_310_000],  # at current rates
    losses=[690_000, 760_000, 700_000],
    development_factors=[1.00, 1.03, 1.12],
    loss_trend=[1.08, 1.05, 1.03],
    fixed_expense_ratio=0.06,
    variable_expense_ratio=0.22,
    profit=0.05,
    credibility=0.8,
    complement=0.03,
    years=[2023, 2024, 2025],
)
print(r.summary())
```

```text
[=] Rate indication (loss ratio method): Lower rates by 2.3%. The experience alone says -3.6%; with credibility 0.8 it is blended with the complement 3.0%: 0.8 x -3.6% + 0.2 x 3.0%.
```

The textbook example (Werner & Modlin, *Basic Ratemaking*, chapter 8): loss & LAE ratio 65%, fixed expenses 6.5%,
variable expenses 25%, profit 5%:

```python
print(
    rate_indication(1000, 650, fixed_expense_ratio=0.065, variable_expense_ratio=0.25, profit=0.05).summary()
)
```

```text
[=] Rate indication (loss ratio method): Raise rates by 2.1%.
```

The same with the pure premium method (pure premium 65 per exposure, fixed expense 6.50 per exposure):

```python
p = rate_indication(
    None,
    6500,
    method="pure_premium",
    exposures=100,
    fixed_expense_per_exposure=6.5,
    variable_expense_ratio=0.25,
    profit=0.05,
)
print(round(p.values["indicated_average_rate"], 2))  # 102.14; give earned_premium to get the % change
```

## How much can I trust each group's own data? (Buhlmann-Straub)

One row per group and year: the loss ratio (`value`) and its weight (for example exposure).

```python
long = pd.DataFrame(
    {
        "group": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
        "value": [0.62, 0.70, 0.66, 0.74, 0.55, 0.52, 0.60, 0.57, 0.81, 0.95, 0.70, 0.88],
        "weight": [120, 130, 125, 140, 900, 950, 980, 1000, 40, 35, 45, 50],
    }
)
c = credibility(long, method="buhlmann_straub")
print(c.summary())
```

```text
[=] Buhlmann-Straub credibility: Collective mean 0.681. Credibility Z runs from 0.782 (group C) to 0.988 (group B); each group's premium is Z x its own mean + (1 - Z) x 0.681.
```

Credibility premiums (`c.values["credibility_premium"]`): A 0.682, B 0.562, C 0.798. Without weights,
`credibility(long.drop(columns="weight"))` is the plain Buhlmann model (every group then has Z = 0.934). A wide
table works too, like R's `actuar::cm()`: `credibility(df, "buhlmann_straub", ratios=[...], weights=[...])`.

## How many claims for full credibility? (limited fluctuation)

```python
print(credibility(1082, method="limited_fluctuation").values["full_standard_rounded"])  # 1082
blend = credibility(
    {"motor": 1500, "home": 400, "travel": 90},
    method="limited_fluctuation",
    observed=[0.64, 0.71, 0.48],
    complement=0.60,
)
print(blend.tables["groups"][["group", "credibility_factor", "credibility_premium"]].round(3))
```

```text
    group  credibility_factor  credibility_premium
0   motor               1.000                0.640
1    home               0.608                0.667
2  travel               0.288                0.565
```

For claim cost (severity) or pure premium, give the coefficient of variation of one claim's cost:
`credibility(300, method="limited_fluctuation", target="pure_premium", cv=3)` needs 10,822 claims and gives
Z = 0.166.
