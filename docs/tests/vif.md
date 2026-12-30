# Multicollinearity: variance inflation factors

```python
pm.vif(model_or_dataframe, warn_at=5.0, serious_at=10.0)
```

**Question:** do some predictors overlap so much that the model cannot tell
their effects apart?

VIF is a rule of thumb, not a test, so there is no p-value. A VIF of 1 means
no overlap. plainmetrics mentions values above 5 and counts values above 10
as a problem. Both cut-offs can be changed.

Pass a fitted model, or a DataFrame of predictors only (a constant is added
for you, because VIF is only meaningful with one). Each predictor's value is
in `result.details["vif"]`. An infinite VIF means one predictor is an exact
combination of others.

**If a problem is found:** drop or combine overlapping predictors, or centre
variables before building squares or interactions. Overlap does not harm
predictions, so if you only care about forecasts you can leave it.
