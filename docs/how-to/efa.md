# How to run an exploratory factor analysis (EFA)

Recipes for `pm.efa()` and its helpers. Each one is a few lines you can copy.
For every argument and attribute, see the [reference](../reference/efa.md);
for what the numbers mean and where the thresholds come from, see the
[explanation](../explanation/efa.md). Bahasa Indonesia:
[tutorial EFA](../id/efa.md).

The numbers match R's `psych` package (version 2.4.1): `fa()`, `KMO()`,
`cortest.bartlett()`, `fa.parallel()`, `VSS()$map` and `factor.scores()`.

## Run an EFA on questionnaire answers

```python
import plainmetrics as pm

bfi = pm.datasets.load("bfi")  # 25 personality items, 2,800 people
items = [c for c in bfi.columns if c[0] in "ACENO" and c[1:].isdigit()]

fit = pm.efa(bfi, columns=items)  # number of factors chosen by parallel analysis
print(fit)  # the reading, the loadings table and every check
```

With no `n_factors`, parallel analysis chooses the number of factors. The
printout also shows what the Kaiser rule and the MAP test suggest, so you can
see whether the rules agree.

## Choose the number of factors yourself

```python
fit = pm.efa(bfi, n_factors=5, columns=items)
```

Compare neighbouring solutions when the rules disagree:

```python
for k in (4, 5, 6):
    print(pm.efa(bfi, n_factors=k, columns=items).summary())
```

## Pick the extraction method and the rotation

```python
pm.efa(bfi, 5, columns=items, method="ml", rotation="varimax")  # maximum likelihood, orthogonal
pm.efa(bfi, 5, columns=items, method="pa", rotation="promax")   # principal axis, oblique
pm.efa(bfi, 5, columns=items, rotation="geomin")                # oblique geomin
pm.efa(bfi, 5, columns=items, rotation="none")                  # unrotated
```

`method`: `"minres"` (default, like psych), `"uls"`, `"ml"`, `"pa"`.
`rotation`: oblique `"oblimin"` (default), `"promax"`, `"geomin"`; orthogonal
`"varimax"`, `"quartimax"`, `"geominT"`; or `"none"`.

## Check suitability first (KMO and Bartlett)

```python
print(pm.kmo(bfi[items]))  # overall KMO and the lowest item MSA
pm.kmo(bfi[items]).details["msa_table"]  # MSA of every item
print(pm.bartlett_sphericity(bfi[items]))
```

## Decide how many factors (parallel analysis, MAP, scree plot)

```python
pa = pm.parallel_analysis(bfi[items], n_iter=100, seed=1)
print(pa)  # suggested factors and components, with the Kaiser count
pa.table  # observed and random eigenvalues
pa.plot()  # scree plot with the parallel-analysis lines

print(pm.map_test(bfi[items]))  # Velicer's MAP test
```

## Read the loadings

```python
fit.loadings_table()  # sorted by factor, loadings below 0.3 hidden, with h2, u2, com
fit.loadings_table(cut=0.4)  # hide more
fit.loadings_table(cut=0, sort=False)  # everything, original order
fit.items_of("MR2")  # items that belong to factor MR2
fit.structure  # item-factor correlations (oblique rotations)
fit.phi  # factor correlations (oblique rotations)
```

Factor names follow psych: `MR` for minres, `ML`, `PA`, `ULS`. The number is
the order before rotation, so `MR2` can come first after sorting, exactly as
in R.

## Get fit statistics, reliability and factor scores

```python
fit.fit_table()  # chi-square, RMSR, TLI, RMSEA with 90% CI, BIC, ...
fit.reliability  # Cronbach's alpha per factor (raw and standardised)
fit.scores  # one row per person (regression scores by default)
pm.efa(bfi, 5, columns=items, scores="bartlett").scores
pm.efa(bfi, 5, columns=items, scores="tenberge").scores  # keeps the factor correlations
```

## Use a correlation matrix from a book or article

Give the number of people with `n_obs`; without it the chi-square, TLI, RMSEA,
BIC and parallel analysis cannot be computed.

```python
harman = pm.datasets.load("harman74")  # 24 tests, 145 children
fit = pm.efa(harman, n_factors=4, n_obs=145)
```

A covariance matrix works too; it is turned into correlations first.

## Missing answers, Spearman correlations

```python
pm.efa(bfi, 5, columns=items, missing="listwise")  # only people who answered every item
pm.efa(bfi, 5, columns=items, correlation="spearman")  # rank correlations
```

The default `missing="pairwise"` uses every answer, like psych.

## Plots

```python
fit.plot("scree")  # eigenvalues, random-data lines, Kaiser line at 1
fit.plot("loadings")  # heat map of the sorted loadings
```

Both return a matplotlib Axes (install with `pip install "plainmetrics[plots]"`).

## Write it up and get advice

```python
print(fit.write_up())  # methods-and-results paragraph
print(fit.write_up(language="id"))  # in Bahasa Indonesia
print(pm.advise(fit))  # what to do about the problems found, with options A, B, C
print(fit.explain(language="id", level="student"))
```
