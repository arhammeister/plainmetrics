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

# More normality tests (added in 0.2.0)

Different normality tests look at different things, so plainmetrics now
offers the main ones and a call that runs them together.

```python
pm.normality_tests(model_or_series)  # runs all that suit the sample size
```

| Function | Looks at | Reference |
|---|---|---|
| `shapiro_wilk` | overall shape; strong in small samples | scipy |
| `shapiro_francia(x)` | overall shape; good up to 5,000 values | Royston (1993), as R's `nortest::sf.test` |
| `anderson_darling(x)` | the tails, where outliers live | statsmodels `normal_ad`, as R's `nortest::ad.test` |
| `lilliefors(x)` | the largest gap between the data and a bell curve | statsmodels `lilliefors` (Kolmogorov-Smirnov with estimated mean and spread) |
| `dagostino(x)` | skew and kurtosis together; needs 20+ values | scipy `normaltest` |
| `jarque_bera` | skew and kurtosis; large samples | statsmodels |

`normality_tests()` adds one overall verdict, and says when the tests
disagree. With a fitted model it tests the residuals, including panel and
IV models from linearmodels. For logit, probit, count, quantile and robust
models, bell-shaped errors are not an assumption, so it says so and names
the checks to use instead.
