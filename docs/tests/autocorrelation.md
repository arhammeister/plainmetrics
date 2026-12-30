# Autocorrelation: Durbin-Watson and Breusch-Godfrey

```python
pm.durbin_watson(model)
pm.breusch_godfrey(model, nlags=None, alpha=0.05)
```

**Question:** is each error linked to the errors before it? Only meaningful
when rows are in time order.

**Durbin-Watson** runs from 0 to 4; 2 means no first-order autocorrelation.
It has no simple p-value, so plainmetrics uses the common rule of thumb:
below 1.5 or above 2.5 is a warning sign. It is not valid when the model
includes a lag of y.

**Breusch-Godfrey** tests up to `nlags` periods back and gives a p-value.
Null hypothesis: no autocorrelation up to `nlags`. The default is
`min(10, n // 5)`; for monthly data, 12 covers a year.

**If a problem is found:** standard errors are usually too small. Options:

```python
model = smf.ols("y ~ x", data=df).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
```

or add lags, a trend or season terms to the model.
