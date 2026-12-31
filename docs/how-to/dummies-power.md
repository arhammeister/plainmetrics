# How to work with dummy variables and plan your sample size

For every option see the [reference](../reference/dummies-power.md); for the ideas behind them, see the
[explanation](../explanation/dummies-power.md).

## Build dummies from a text column

```python
import plainmetrics as pm

df2 = pm.make_dummies(df, "region", reference="Java")  # region_Bali, region_Sumatra, ...
df2.attrs["dummies"]  # the column, the reference group and the new columns
```

Without `reference=`, the most common group is the reference.

## Catch the dummy variable trap

```python
pm.dummy_trap(model)  # or a DataFrame of predictors
```

It flags a full set of 0/1 columns that adds up to the constant, and tells you which one to drop.

## Seasonal dummies

```python
seasons = pm.seasonal_dummies(df.index)  # quarterly dates -> Q2, Q3, Q4
seasons = pm.seasonal_dummies(len(df), period=12, reference=12)  # months, December as reference
```

## Test for a structural break (Chow test)

```python
pm.chow_test(df, "sales ~ price + income", split=60)  # rows before position 60 vs from 60 on
pm.chow_test(df, "sales ~ price + income", split="after_covid")  # a 0/1 column marks the second group
```

## How many respondents do I need?

```python
pm.power_regression(f2=0.15, power=0.80, predictors=5)  # multiple regression, total n
pm.power_ttest(d=0.5, power=0.80)  # two groups, n per group
pm.power_ttest(d=0.4, power=0.80, kind="paired")  # before and after
pm.power_anova(f=0.25, power=0.80, groups=3)  # n per group
pm.power_correlation(r=0.3, power=0.80)
pm.power_chisq(w=0.3, power=0.80, df=1)
```

## How much power does my sample have, or what can it detect?

```python
pm.power_regression(f2=0.05, n=120, predictors=4, tested=1)  # power to detect one predictor
pm.power_correlation(n=80, power=0.80)  # the smallest r you can reliably detect
```
