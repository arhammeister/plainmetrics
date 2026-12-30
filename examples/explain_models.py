"""Explain whole models with pm.explain(), on datasets that ship with statsmodels.

Run:  python examples/explain_models.py
"""

import numpy as np  # noqa: F401  (used inside the formulas)
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm

# 1. Logit: did a new teaching method (PSI) raise the chance of a better grade?
#    Spector and Mazzeo (1980), 32 students.
spector = sm.datasets.spector.load_pandas().data
logit = smf.logit("GRADE ~ GPA + TUCE + PSI", data=spector).fit(disp=0)
print(pm.explain(logit).summary())
print()

# 2. OLS with a logged outcome: food spending and income (Engel data).
engel = sm.datasets.engel.load_pandas().data
ols = smf.ols("np.log(foodexp) ~ np.log(income)", data=engel).fit(cov_type="HC3")
print(pm.explain(ols).summary())
print()

# 3. Poisson: doctor visits in the RAND Health Insurance Experiment.
rand = sm.datasets.randhie.load_pandas().data
poisson = smf.poisson("mdvis ~ lncoins + idp + lpi + fmde + physlm + disea", data=rand).fit(disp=0)
report = pm.explain(poisson)
print(report.summary())
print()

# 4. The same data at the median, with quantile regression.
median = smf.quantreg("np.log(foodexp) ~ np.log(income)", data=engel).fit(q=0.5)
print(pm.explain(median).summary())
print()

# 5. All six normality tests on the Engel residuals.
print(pm.normality_tests(smf.ols("foodexp ~ income", data=engel).fit()).summary())
