# Explain a whole model: `pm.explain()`

```python
pm.explain(model, alpha=0.05, time_series=False, checks=True)
```

One call for any common regression. It tells you, in plain English:

1. **What kind of model it is** and what that kind of model is for.
2. **What each coefficient says**, on a scale people can picture: units,
   percentages, odds, rates or percentage points, with the confidence
   interval and whether the evidence is clear.
3. **How well the model fits.**
4. **The checks that suit that kind of model**, each with a verdict, what it
   means and what to do next.

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plainmetrics as pm

spector = sm.datasets.spector.load_pandas().data
model = smf.logit("GRADE ~ GPA + TUCE + PSI", data=spector).fit()
print(pm.explain(model))
```

## Which models it reads

| Model | How coefficients are explained | Checks it runs |
|---|---|---|
| OLS | change in y per unit of x; percent change if y is logged; elasticity if both are logged | everything in `diagnose()` plus Cook's distance |
| WLS, GLS | as OLS | VIF, Cook's distance (WLS) |
| Logit | odds ratio and average change in percentage points | separation, Hosmer-Lemeshow, link test, AUC, VIF |
| Probit | average change in percentage points | separation, Hosmer-Lemeshow, link test, AUC, VIF |
| Poisson | rate ratio (how much x multiplies the expected count) | overdispersion, excess zeros, VIF |
| Negative binomial | rate ratio, plus the dispersion parameter | VIF |
| GLM (any family) | by link: identity as OLS, log as a ratio, logit as an odds ratio | binomial and Poisson families get the logit and Poisson checks |
| Quantile regression | change at the chosen percentile of y | VIF |
| Robust regression (RLM) | as OLS, plus how many rows were down-weighted | VIF |
| Lasso, ridge, elastic net | which predictors were kept or dropped, and their direction | none: p-values do not apply after a penalty |
| Fixed effects panel (linearmodels) | change within the same entity over time | F test for fixed effects |
| Random effects, pooled panel | as OLS | a reminder to run the Hausman test |
| IV / 2SLS (linearmodels) | as OLS, causal if the instruments are valid | first-stage F, Sargan, Wu-Hausman |
| Bayesian (PyMC, Bambi, ArviZ) | posterior mean, credible interval, probability of direction | see [Bayesian models](bayes.md) |

Categorical predictors (`C(group)`) are read against the reference group,
interactions (`x:z`) as "the effect of x changes with z", and squared terms
as a curve.

## Using the result

```python
report = pm.explain(model)
report.coefficients  # one Coefficient per predictor
report.coefficient("GPA")  # one of them, by name
report.coefficients_frame()  # a pandas DataFrame
report.results  # the checks, as Result objects
report.problems  # only the checks that found a problem
report.write_up()  # a methods paragraph for your thesis
report.to_markdown()  # for a notebook or README
report.to_dict()  # for JSON
```

`pm.model_kind(model)` tells you which kind of model plainmetrics took it
for.

## Honest limits

- Coefficients describe associations. They show cause and effect only if
  the study design supports it; the report says so.
- Average marginal effects for logit and probit come from statsmodels'
  `get_margeff()`; for GLM binomial models only odds ratios are given.
- Models with one column of coefficients per outcome (multinomial logit)
  and ordered models are not read yet. The individual checks still work.
