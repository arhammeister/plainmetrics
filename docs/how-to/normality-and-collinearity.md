# How to check normality and collinearity fully

Recipes for the tests added in 0.4.0. For every function, see the reference
pages on [normality](../tests/normality.md) and
[collinearity](../tests/collinearity.md); for which test to trust, see the
[explanation](../explanation/normality-and-collinearity.md).

## Run every normality test on a model's errors

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

engel = sm.datasets.engel.load_pandas().data
model = smf.ols("foodexp ~ income", data=engel).fit()

print(pm.normality_tests(model, include="all"))  # 12 tests and one verdict
```

## Find out which way the shape is off

```python
print(pm.skewness_test(model))  # leans left or right?
print(pm.kurtosis_test(model))  # heavy or light tails?
print(pm.bonett_seier(model))  # tails, without being swayed by one outlier
```

## Test against a bell curve you already know

```python
pm.kolmogorov_smirnov(engel.income, mean=1000, sd=500)
```

Leave out `mean` and `sd` to use the data's own; the p-value is then the
Lilliefors one.

## Use Minitab's test (Ryan-Joiner)

```python
r = pm.ryan_joiner(model, alpha=0.05)  # alpha must be 0.10, 0.05 or 0.01
r.details["p_range"], r.details["critical_values"]
```

## Check several variables together before SEM, MANOVA or factor analysis

```python
crime = sm.datasets.statecrime.load_pandas().data
print(pm.multivariate_normality(crime[["violent", "murder", "poverty"]]))
pm.mardia(crime[["violent", "murder", "poverty"]]).results[1]  # Mardia's kurtosis, key for SEM
```

## Run every collinearity check

```python
longley = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=longley).fit()
print(pm.collinearity(model))
```

## See which coefficients a hidden overlap harms

```python
ci = pm.condition_index(model)
ci.details["condition_indices"]  # one per dimension
ci.details["proportions"][-1]  # share of each coefficient's variance in the worst dimension
ci.details["harmful"]  # (index, names) for every serious dimension
```

## Check a factor as a whole

```python
import pandas as pd

longley["era"] = pd.cut(longley.YEAR, 3, labels=["early", "middle", "late"])  # a factor with 3 levels
model = smf.ols("TOTEMP ~ GNP + UNEMP + C(era)", data=longley).fit()
pm.gvif(model).details["gvif"]  # GVIF, df and GVIF^(1/(2*df)) per term, as car::vif
```

## Report the numbers in Bahasa Indonesia

```python
print(pm.collinearity(model).summary(language="id"))
```
