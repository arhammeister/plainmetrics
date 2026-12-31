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

# Even more normality tests (added in 0.4.0)

Every test below matches R to at least nine digits on six data sets; the R
script is `tests/reference/normality_more.R`.

| Function | Looks at | Matches in R |
|---|---|---|
| `kolmogorov_smirnov(x, mean=None, sd=None)` | the largest gap between the data and a bell curve. Give `mean` and `sd` to test against a bell curve you already know; leave them out to use the data's own (then the Lilliefors p-value is used, because the classic one is far too large) | `ks.test(x, "pnorm", mean, sd, exact = TRUE)`; `nortest::lillie.test` |
| `cramer_von_mises(x)` | all the gaps between the data and a bell curve, added up | `nortest::cvm.test` |
| `pearson_chi_square(x, n_classes=None, adjust=True)` | counts in equally likely bins; the weakest test, kept for completeness | `nortest::pearson.test` |
| `skewness_test(x)` | lopsidedness only, and which way it leans | `fBasics::dagoTest` (Z3), `moments::agostino.test` |
| `kurtosis_test(x)` | heavy or light tails only (needs 20+ values) | `fBasics::dagoTest` (Z4), `moments::anscombe.test` |
| `bonett_seier(x)` | heavy or light tails, using Geary's measure that one outlier does not sway much | `moments::bonett.test` (Bonett and Seier, 2002) |
| `ryan_joiner(x, alpha=0.05)` | how straight the normal probability plot is; Minitab's default test. Critical values exist only for alpha 0.10, 0.05 and 0.01, so it gives a p-value range | Ryan and Joiner (1976), as Minitab |

`pm.normality_tests(x, include="all")` runs these six (all but
Kolmogorov-Smirnov, which `lilliefors` already covers) after the main six.
The default, `include="main"`, is unchanged.

The skewness, kurtosis and Bonett-Seier tests say which way the shape leans
(a long right or left tail; heavy or light tails), and their next step
depends on it. For two-humped data, Anscombe and Glynn's z can come out
positive although the tails are light; plainmetrics reads the direction from
the kurtosis itself, so the verdict stays right.

# Multivariate normality (added in 0.4.0)

MANOVA, discriminant analysis, CB-SEM with maximum likelihood and factor
analysis assume that several variables are bell-shaped **together**, which
is more than each one being bell-shaped.

```python
pm.multivariate_normality(df[["x1", "x2", "x3"]])  # all four tests and one verdict
```

| Function | Looks at | Matches |
|---|---|---|
| `mardia(df)` | joint skew (chi-square) and joint tails (z); returns a Report with two results | MVN's published iris example; `psych::mardia` (which divides by n - 1) |
| `henze_zirkler(df)` | a smooth distance from a joint bell shape; the best all-round test | MVN's published iris example (three species) |
| `royston(df)` | a Shapiro-Wilk test of each variable, joined (4 to 2,000 rows) | MVN's published iris example |

Rows with a missing value are dropped. The Doornik-Hansen multivariate test
is not included yet: MVN's published numbers do not match the 2008 paper's
formula, so it waits for a second reference.
