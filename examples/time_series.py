"""Stationarity and cointegration on US macro data (ships with statsmodels).

Run:  python examples/time_series.py
"""

import numpy as np
import statsmodels.api as sm

import plainmetrics as pm

macro = sm.datasets.macrodata.load_pandas().data
log_gdp = np.log(macro["realgdp"])
log_cons = np.log(macro["realcons"])

# 1. Does log GDP wander? ADF and KPSS together.
print(pm.stationarity(log_gdp, trend="ct"))
print()

# 2. Do consumption and GDP stay tied together in the long run?
print(pm.engle_granger(log_cons, log_gdp))
print()

# 3. Same question for three series at once.
print(pm.johansen(np.log(macro[["realcons", "realgdp", "realinv"]])))
