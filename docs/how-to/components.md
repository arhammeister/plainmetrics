# How to use principal components, PCR and PLS regression

Recipes for `pm.pca()`, `pm.pcr()` and `pm.pls_regression()`. Each is a few lines you can copy. For every
argument and attribute, see the [reference](../reference/components.md); for what the numbers mean and where
the thresholds come from, see the [explanation](../explanation/components.md). Ada juga
[tutorial dalam Bahasa Indonesia](../id/components.md).

All examples use real datasets shipped with plainmetrics:

| Name | What it is | Good for |
|---|---|---|
| `usarrests` | Four crime measures for the 50 US states, 1973 (R's `USArrests`) | PCA |
| `mtcars` | Fuel use and design of 32 cars (R's `mtcars`) | PCR and PLS with overlapping predictors |
| `yarn` | 268 near-infrared readings and the density of 28 yarns (R package `pls`) | more predictors than rows |
| `oliveoil` | 5 chemical and 6 sensory measures of 16 olive oils (R package `pls`) | PLS with several outcomes |

## Summarise many variables with PCA

```python
import plainmetrics as pm

arrests = pm.datasets.load("usarrests")
fit = pm.pca(arrests)  # scaled, components kept by the Kaiser rule
print(fit)  # what PCA is, how many components, what each is made of, checks
```

Text columns (here `State`) are left out and, when their values are unique, used to name rows. Rows with a
missing value are left out and counted in the reading.

## Choose how many components to keep

```python
fit.explained  # eigenvalue, % variance, cumulative %, broken-stick %, Kaiser pass
fit.kaiser_n, fit.broken_stick_n, fit.variance_n[80]
pm.pca(arrests, n_components=2)  # your choice
pm.pca(arrests, n_components=0.8)  # fewest components reaching 80% of the variance
fit.plot("scree")  # eigenvalues, the Kaiser line and the broken-stick line
print(pm.advise(fit))  # when the rules disagree: options A/B/C and a suggestion
```

## Name the components (loadings, rotation)

```python
fit = pm.pca(arrests, n_components=2)
fit.correlations  # correlation of each variable with each component (SPSS "component matrix")
fit.loadings  # eigenvectors (R's rotation)
fit.communalities  # share of each variable carried by the kept components
rot = pm.pca(arrests, n_components=2, rotation="varimax")  # or "promax" (correlated components)
rot.rotated_loadings, rot.rotated_variance, rot.rotated_scores
fit.plot("loadings"); fit.plot("biplot")
```

## Use component scores in another analysis

```python
scores = fit.scores  # one column per component (PC1, PC2, ...)
new_scores = fit.transform(new_rows)  # same means, scaling and loadings
ci = fit.bootstrap(n_boot=1000, seed=1)  # bootstrap intervals for eigenvalues and % variance
```

## Find unusual rows

```python
fit.outliers()  # Hotelling T2 and Q residual of each row, flags for the 99% limits
fit.limits  # the 95% and 99% limits
fit.plot("outliers")
```

## Predict with overlapping predictors: PLS regression

```python
cars = pm.datasets.load("mtcars")
fit = pm.pls_regression("mpg ~ cyl + disp + hp + drat + wt + qsec", data=cars, cv=10, seed=1)
print(fit)
```

The number of components is chosen by 10-fold cross-validation and the one-sigma rule. Give `seed` so the
random folds, and so the numbers, are the same each run. Other ways to give the data:

```python
pm.pls_regression("mpg ~ . - model", data=cars)  # all other numeric columns
pm.pls_regression("mpg", data=cars, X=["cyl", "disp", "hp"])  # names
pm.pls_regression(cars["mpg"], X=cars[["cyl", "disp", "hp"]])  # values
```

## Principal component regression instead

```python
fit = pm.pcr("mpg ~ cyl + disp + hp + drat + wt + qsec", data=cars, cv="loo")
```

`pcr()` takes the same arguments as `pls_regression()` (except `algorithm`).

## Several outcomes at once (PLS2)

```python
oil = pm.datasets.load("oliveoil")
fit = pm.pls_regression("yellow + green + brown ~ Acidity + Peroxide + K232 + K270 + DK", data=oil, cv="loo")
fit.q2()  # cross-validated R2 of each outcome
```

## Control cross-validation and the choice of components

```python
pm.pls_regression(..., cv="loo")  # leave-one-out: no randomness at all
pm.pls_regression(..., cv=5, segments="consecutive")  # folds laid out exactly as R's pls package
pm.pls_regression(..., cv=group_labels)  # your own folds, one label per row
pm.pls_regression(..., select="min")  # lowest CV error instead of the one-sigma rule
pm.pls_regression(..., select="randomization", seed=1)  # van der Voet's randomization test
pm.pls_regression(..., n_components=3)  # your choice (CV is still shown)
pm.pls_regression(..., cv=None, n_components=3)  # no cross-validation
pm.pls_regression(..., algorithm="nipals")  # R's oscorespls; same coefficients as "kernel"
pm.pls_regression(..., algorithm="simpls")  # SIMPLS; differs slightly from kernel only with several outcomes
```

## Read the results

```python
fit.validation  # RMSEP (train, CV, adjCV), its standard error, R2 and Q2 for 0, 1, 2, ... components
fit.explained  # % of X and of each outcome explained by each component
fit.coefficients()  # intercept and coefficients on the original units (use these to predict)
fit.coefficients(scale="beta")  # standardized, comparable across predictors
fit.coefficient_path()  # coefficients for 1, 2, ... components
fit.vip  # variable importance in projection (PLS only)
fit.jackknife()  # approximate standard errors, t, p-values and 95% intervals
fit.r2(), fit.q2(), fit.rmsep()
fit.x_loadings, fit.weights, fit.y_loadings, fit.x_scores, fit.y_scores
```

## Predict new rows

```python
yarn = pm.datasets.load("yarn")
train, test = yarn[yarn["train"]], yarn[~yarn["train"]]
spectra = [c for c in yarn.columns if c.startswith("NIR")]
fit = pm.pls_regression(train["density"], X=train[spectra], cv="loo", scale=False)
fit.predict(test[spectra])  # with the chosen number of components
fit.predict(test[spectra], n_components=3)
fit.transform(test[spectra])  # component scores of the new rows
```

## Plots

```python
fit.plot("cv")  # CV error by number of components, with one-standard-error bars
fit.plot("predicted")  # observed against fitted and cross-validated predictions
fit.plot("vip"); fit.plot("coefficients"); fit.plot("variance")
fit.plot("scores"); fit.plot("loadings"); fit.plot("outliers")
```

Each returns a matplotlib Axes (install matplotlib for plots).

## Get advice and a write-up

```python
print(pm.advise(fit))  # PCR vs PLS vs ridge, CV minimum vs one-sigma, keep or drop low-VIP predictors...
print(fit.write_up())  # a methods-and-results paragraph
print(fit.write_up("id"))  # in Bahasa Indonesia
print(fit.explain(language="id"))
fit.to_markdown()  # for a notebook or report
```
