# More tests

## Shapiro-Wilk (normality)

```python
pm.shapiro_wilk(model_or_series, alpha=0.05)
```

Often more powerful than Jarque-Bera in small samples. Null hypothesis: the
data are normally distributed. Refuses samples above 5,000, where scipy's
p-value is unreliable; use `jarque_bera` there.

## Goldfeld-Quandt (heteroskedasticity)

```python
pm.goldfeld_quandt(model, sort_by="income", alpha=0.05)
```

Sorts the rows by one predictor, drops the middle, and asks whether the
error spread is larger in the high group. Useful when you suspect the spread
grows with one particular variable.

## Ljung-Box (autocorrelation)

```python
pm.ljung_box(model_or_series, lags=None, alpha=0.05)
```

Works on a plain series or a model's residuals, so it suits ARIMA-type
models. Null hypothesis: no autocorrelation up to `lags`.

## Granger causality

```python
pm.granger(y, x, maxlag=4, alpha=0.05)
```

Does the past of `x` help predict `y`, beyond the past of `y` itself? Both
series should be stationary. The explanation says plainly that "Granger
causes" means "helps predict", not "causes". `details["by_lag"]` gives the
F test for every lag up to `maxlag`.

## Instrumental variables (IV / 2SLS)

```python
from linearmodels.iv import IV2SLS

res = IV2SLS.from_formula("y ~ 1 + [x ~ z1 + z2]", df).fit(cov_type="unadjusted")

print(pm.diagnose_iv(res))  # all three below
pm.weak_instruments(res)  # first-stage F, rule of thumb 10
pm.overidentification(res)  # Sargan test, needs more instruments than endogenous variables
pm.endogeneity(res)  # Wu-Hausman: was IV needed?
```
