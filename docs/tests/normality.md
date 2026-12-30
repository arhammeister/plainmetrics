# Normality: Jarque-Bera

```python
pm.jarque_bera(model_or_series, alpha=0.05)
```

**Question:** are the errors (or a variable) bell-shaped?

**Null hypothesis:** the data are normally distributed. The test looks at
skew (0 for a bell) and kurtosis (3 for a bell).

Pass a fitted model to test its residuals, or any series of numbers.

**Reading it:** in large samples, non-normal errors matter less than people
often think, because t-tests and F-tests are still close to right. The
explanation changes with sample size: below 100 observations it warns that
p-values may be off. Jarque-Bera itself relies on large samples and can be
too eager to reject below about 30 observations.

**If a problem is found:** look at a histogram or Q-Q plot of the residuals,
check for outliers, try `np.log(y)` for a skewed positive outcome, or use
bootstrap confidence intervals.
