# Heteroskedasticity: Breusch-Pagan and White

```python
pm.breusch_pagan(model, alpha=0.05)
pm.white(model, alpha=0.05)
```

**Question:** do the errors spread out evenly, or fan out as values grow?

**Null hypothesis:** the error variance is constant (homoskedasticity).

**Breusch-Pagan** regresses the squared residuals on the model's predictors.
**White** adds their squares and cross-products, so it can catch curved
patterns, but it needs more data: with k columns (including the constant)
it uses k(k+1)/2 terms.

**If a problem is found:** coefficients stay unbiased, but the usual
standard errors are wrong. The usual fix is robust standard errors:

```python
model = smf.ols("y ~ x1 + x2", data=df).fit(cov_type="HC3")
```

Both functions report the LM version of the test. The F version is in
`result.details["f_statistic"]` and `result.details["f_p_value"]`.
