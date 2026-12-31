"""Principal components, principal component regression and PLS regression on shipped real data.

Run:  python examples/components_example.py
"""

import plainmetrics as pm
from plainmetrics.components import pca as run_pca
from plainmetrics.components import pcr as run_pcr
from plainmetrics.components import pls_regression

# (After 0.4.0 these are also pm.pca, pm.pcr and pm.pls_regression.)

# 1. PCA: four crime measures for the 50 US states (R's USArrests), scaled, Kaiser rule
arrests = pm.datasets.load("usarrests")
pca = run_pca(arrests)
print(pca)  # what PCA is, how many components, what they are made of, checks
print(pca.write_up())

# Two components rotated with varimax, as many SPSS-based theses report them
rotated = run_pca(arrests, n_components=2, rotation="varimax")
print(rotated.rotated_loadings.round(3))
print(rotated.communalities.round(3))

# 2. PLS regression with overlapping predictors: fuel use of 32 cars (R's mtcars)
cars = pm.datasets.load("mtcars")
pls = pls_regression("mpg ~ cyl + disp + hp + drat + wt + qsec", data=cars, cv="loo")
print(pls)
print(pls.coefficients())  # intercept and coefficients on the original units
print(pls.vip.round(2))  # variable importance in projection
print(pls.jackknife().round(4))  # approximate standard errors and p-values
print(pm.advise(pls))  # the choices that remain, with options A/B/C

# 3. PCR on near-infrared spectra: 268 predictors, 21 training rows (pls package's yarn)
yarn = pm.datasets.load("yarn")
train, test = yarn[yarn["train"]], yarn[~yarn["train"]]
spectra = [c for c in yarn.columns if c.startswith("NIR")]
pcr = run_pcr(train["density"], X=train[spectra], cv="loo", scale=False)
print(pcr.summary())
print(pcr.predict(test[spectra]).round(2))  # predictions for the 7 test yarns

# 4. Bahasa Indonesia
print(pls.explain(language="id"))
