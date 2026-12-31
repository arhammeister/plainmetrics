"""Decide what to do when checks disagree, with pm.advise(), on real data.

All three data sets ship with statsmodels, so this runs without a download.

Run:  python examples/advise_real_data.py
"""

import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm

# 1. Longley (1967): US employment 1947-1962, a classic case of overlapping
#    predictors. Five of six predictors have a huge VIF; ARMED does not.
longley = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=longley).fit()
advice = pm.advise(model, time_series=True)
print(advice.summary())
print()
print(advice.decision("multicollinearity"))
print()

# 2. Engel (1857): food spending and income for 235 Belgian households.
#    Several checks fail at once; the advisor sees that one change (logs)
#    can fix the shape and the uneven spread together.
engel = sm.datasets.engel.load_pandas().data
model = smf.ols("foodexp ~ income", data=engel).fit()
advice = pm.advise(model)
print(advice.summary())
print()

# 3. US macro data (1959-2009): do real GDP and consumption wander, and do
#    they share a long-run link?
macro = sm.datasets.macrodata.load_pandas().data
print(pm.advise(macro[["realgdp", "realcons"]], time_series=True).summary())
print()

# The same advice in Bahasa Indonesia.
print(pm.advise(model).summary(language="id"))
print()

# Wording for a thesis: what the checks found, then the suggested choices.
print(pm.advise(model).write_up())
