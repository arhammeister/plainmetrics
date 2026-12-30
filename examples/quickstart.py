"""Check a regression in one call.

Uses the Longley data that ships with statsmodels, so no download is needed.
Run:  python examples/quickstart.py
"""

import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm

data = sm.datasets.longley.load_pandas().data
model = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=data).fit()

# The rows are years, so the autocorrelation checks make sense here.
report = pm.diagnose(model, time_series=True)

print(report.summary())      # one line per test
print()
for result in report.problems:  # full explanation, problems only
    print(result)
    print()
