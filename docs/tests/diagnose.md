# Regression checks: `diagnose`

```python
report = pm.diagnose(model, time_series=False, alpha=0.05, nlags=None)
```

Runs the standard checks on a fitted statsmodels OLS model:

| Always | Only with `time_series=True` |
|---|---|
| Breusch-Pagan, White (uneven spread) | Durbin-Watson |
| Jarque-Bera (bell shape) | Breusch-Godfrey |
| VIF (needs 2+ predictors) | |
| RESET (wrong shape) | |

A test that cannot run on your data is skipped, and `report.notes` says why.
For example, the White test needs more rows than it has terms, so it is
skipped on small samples.

Autocorrelation tests are off by default because they only make sense when
the rows are in time order. On cross-section data (people, firms, countries
in no particular order) their results depend on how the rows happen to be
sorted.
