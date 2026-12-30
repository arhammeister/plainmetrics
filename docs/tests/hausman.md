# Panel data: the Hausman test

```python
pm.hausman(fixed, random, alpha=0.05)
```

**Question:** should you use fixed effects or random effects?

**Null hypothesis:** random effects is consistent (the unit-level effects
are not linked to the predictors). If the two sets of estimates differ in
a systematic way, random effects is likely biased, so fixed effects is the
safer choice.

Pass two fitted models. Results from linearmodels (`PanelOLS`,
`RandomEffects`) and from statsmodels both work; anything with `.params`
and `.cov` or `.cov_params()` does. The constant is left out of the
comparison.

```python
from linearmodels import PanelOLS, RandomEffects

fixed = PanelOLS.from_formula("y ~ 1 + x + EntityEffects", df).fit()
random = RandomEffects.from_formula("y ~ 1 + x", df).fit()
print(pm.hausman(fixed, random))
```

Fit both with the usual (non-robust) standard errors. The classic Hausman
test assumes random effects is the efficient estimator, which robust or
clustered errors break. If the difference of the covariance matrices is not
positive definite, plainmetrics uses a generalised inverse and warns in the
explanation, since the test can be unreliable then.
