"""Exploratory factor analysis (EFA) on real questionnaire data, explained in plain words.

Data: 25 Big Five personality items answered by 2,800 people (psych::bfi from
the SAPA project), shipped with plainmetrics. A second part uses a published
correlation matrix (Harman, 1976: 24 ability tests, 145 children).

Run:  python examples/efa_example.py
"""

import plainmetrics as pm
from plainmetrics.efa import efa, kmo, map_test, parallel_analysis

bfi = pm.datasets.load("bfi")
items = [c for c in bfi.columns if c[0] in "ACENO" and c[1:].isdigit()]  # A1 ... O5

# 1. Are the items fit for factor analysis?
print(kmo(bfi[items]))
print()

# 2. How many factors? Parallel analysis and Velicer's MAP test.
print(parallel_analysis(bfi[items], n_iter=20, seed=1).summary())
print()
print(map_test(bfi[items]).summary())
print()

# 3. The factor analysis itself: five factors, minimum residual extraction and
#    oblimin rotation (the defaults of R's psych::fa).
fit = efa(bfi, n_factors=5, columns=items)
print(fit)
print()

# 4. A paragraph for the methods/results chapter, in English and Indonesian.
print(fit.write_up())
print()
print(fit.write_up(language="id"))
print()

# 5. What to do about the problems the checks found.
print(pm.advise(fit))
print()

# 6. A correlation matrix from a book: give the number of people with n_obs.
harman = pm.datasets.load("harman74")
fit_h = efa(harman, n_factors=4, n_obs=145, method="ml", rotation="promax")
print(fit_h.summary(language="id"))
