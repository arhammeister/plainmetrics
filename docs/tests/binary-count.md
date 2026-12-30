# Yes/no and count models

These checks run automatically inside `pm.explain()`, and each can be run
on its own.

## Yes/no outcomes (logit, probit, GLM binomial)

| Function | Question | Reference |
|---|---|---|
| `separation(model)` | Does a predictor predict the outcome perfectly for some cases? If so, coefficients run off to infinity. | Albert and Anderson (1984) |
| `hosmer_lemeshow(model, groups=10)` | Do predicted probabilities match what happened? | Hosmer and Lemeshow (2013); groups as in R's `ResourceSelection::hoslem.test` |
| `link_test(model)` | Is the model's form right? | Pregibon (1980); Stata's `linktest` |
| `classification(model, threshold=0.5)` | How well does it tell yes from no? AUC, accuracy, sensitivity, specificity, and the accuracy of always guessing the common outcome | Hosmer and Lemeshow (2013) rule of thumb |

## Counts (Poisson)

| Function | Question | Reference |
|---|---|---|
| `overdispersion(model)` | Do the counts vary more than Poisson allows? | Cameron and Trivedi (1990), via statsmodels |
| `excess_zeros(model)` | Are there more zeros than Poisson expects? | score test, via statsmodels `test_poisson_zeros` |

## Any linear regression

| Function | Question | Reference |
|---|---|---|
| `influence(model)` | Do a few rows steer the results? | Cook's distance; rule of thumb 1 (Cook and Weisberg, 1982) |

## Panel data

| Function | Question | Reference |
|---|---|---|
| `poolability(fixed)` | Do the fixed effects matter, or would pooled OLS do? | linearmodels' `f_pooled` |
