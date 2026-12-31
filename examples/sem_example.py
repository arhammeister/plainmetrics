"""Confirmatory factor analysis and a structural equation model on real data.

Run with:  python examples/sem_example.py
"""

import plainmetrics as pm
from plainmetrics.sem import cfa, measurement_invariance, sem  # after the 0.4.0 release also pm.cfa, ...

# 1. CFA: three mental abilities measured by three tests each (Holzinger & Swineford, 1939)
hs = pm.datasets.load("holzinger_swineford_1939")
fit = cfa(
    """
    visual  =~ x1 + x2 + x3
    textual =~ x4 + x5 + x6
    speed   =~ x7 + x8 + x9
    """,
    hs,
)
print(fit)  # the plain-language reading and every check
print(pm.advise(fit))  # what to do about the mixed fit and the weak item x2
print(fit.write_up())  # a paragraph for the methods section

# Robust ML for non-normal data (Mardia's test flags these data)
robust = cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9", hs, estimator="MLR")
print(robust.fit_measures[["chisq.scaled", "cfi.robust", "tli.robust", "rmsea.robust", "srmr"]])

# 2. SEM with an indirect effect (Bollen, 1989; the lavaan tutorial model)
pd_data = pm.datasets.load("political_democracy")
model = """
  ind60 =~ x1 + x2 + x3
  dem60 =~ y1 + y2 + y3 + y4
  dem65 =~ y5 + y6 + y7 + y8
  dem60 ~ a*ind60
  dem65 ~ c*ind60 + b*dem60
  y1 ~~ y5
  y2 ~~ y4 + y6
  y3 ~~ y7
  y4 ~~ y8
  y6 ~~ y8
  indirect := a*b
  total := c + a*b
"""
fit2 = sem(model, pd_data)
print(fit2.explain(language="id"))  # in Bahasa Indonesia
print(fit2.defined)  # indirect and total effects with delta-method SEs
print(fit2.bootstrap(n_boot=500, seed=1).loc[["indirect", "total"]])  # percentile bootstrap intervals

# 3. Measurement invariance across the two schools (lavaan: cfa(..., group = "school", group.equal = ...))
inv = measurement_invariance(
    "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9", hs, group="school"
)
print(inv.fits[["chisq", "df", "cfi", "rmsea", "srmr"]])
print(inv.comparisons[["chisq diff", "df diff", "pvalue", "delta cfi", "delta rmsea", "holds"]])
print(inv.explain(language="id"))
