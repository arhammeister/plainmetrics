# Collinearity: beyond VIF (added in 0.4.0)

```python
pm.collinearity(model_or_dataframe)  # every check below and one verdict
```

**Question:** do some predictors overlap so much that the model cannot tell
their effects apart, and which ones?

Pass a fitted model, or a DataFrame of predictors only (a constant is added
for you). Every number matches R; the script is
`tests/reference/collinearity.R`.

| Function | What it gives | Rule of thumb | Matches in R |
|---|---|---|---|
| `vif(m)` | variance inflation factor per predictor (since 0.1) | above 5 worth a look, above 10 serious | `car::vif` |
| `tolerance(m)` | 1 / VIF, the share of a predictor the others cannot explain; also each predictor's R-squared on the others | below 0.2 worth a look, below 0.1 serious | `1 / car::vif` |
| `condition_index(m)` | eigenvalues, condition indices and variance-decomposition proportions (Belsley, Kuh and Welsch, 1980); the constant is kept and columns are scaled to length 1 | index above 10 weak, above 30 serious when two or more coefficients have more than half their variance in that dimension | `olsrr::ols_eigen_cindex`, `perturb::colldiag`, `kappa(X, exact = TRUE)` |
| `farrar_glauber(m)` | chi-square test that the predictors are linked at all, an F test per predictor, a t test of each partial correlation | p below alpha; in large samples read it with VIF | `psych::cortest.bartlett` for the chi-square; partial correlations by regression |
| `klein(m)` | each predictor's R-squared on the others against the model's R-squared (needs a fitted model) | troublesome when a predictor's is higher | `summary(lm(x_j ~ others))$r.squared` |
| `gvif(m)` | generalized VIF for formula terms, so a factor's dummies count as one (needs a formula model) | squared GVIF^(1/(2 df)) read like a VIF | `car::vif` on a model with factors |
| `collinearity_indicators(m)` | a dict of overall numbers: determinant of the correlation matrix, Kovacs et al.'s red indicator, sum of 1/eigenvalue (= sum of VIFs), eigenvalues, Leamer's measure, and Theil's measure for a fitted model | determinant near 0, red near 1 and Theil near R-squared mean strong overlap | base R |

`collinearity()` runs VIF, tolerance, condition indices, Farrar-Glauber,
Klein's rule (for a fitted model) and GVIF (when a formula term has several
columns). Its first note gives the overall verdict: only the size checks
(VIF, tolerance, condition indices, Klein, GVIF) count as serious, because
the Farrar-Glauber test flags even small links in large samples. Its last
note gives the overall indicators.

**If a problem is found:** drop or combine the predictors named together, or
centre variables before building squares or interactions. If the constant is
part of a strong condition index, centring usually fixes it. Overlap does
not harm predictions.
