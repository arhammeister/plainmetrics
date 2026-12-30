"""Fixed or random effects? The Hausman test on the Grunfeld investment data.

Needs linearmodels:  pip install "plainmetrics[panel]"
Run:  python examples/panel_hausman.py
"""

import statsmodels.api as sm
from linearmodels import PanelOLS, RandomEffects

import plainmetrics as pm

data = sm.datasets.grunfeld.load_pandas().data
data["year"] = data["year"].astype(int)
data = data.set_index(["firm", "year"])

fixed = PanelOLS.from_formula("invest ~ 1 + value + capital + EntityEffects", data).fit()
random = RandomEffects.from_formula("invest ~ 1 + value + capital", data).fit()

print(pm.hausman(fixed, random))
