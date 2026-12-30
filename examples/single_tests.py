"""Run tests one at a time and use the results in your own code.

Run:  python examples/single_tests.py
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import plainmetrics as pm

rng = np.random.default_rng(1)
n = 300
x = rng.uniform(1, 10, size=n)
df = pd.DataFrame({"x": x, "y": 3 + 2 * x + rng.normal(scale=x)})  # spread grows with x
model = smf.ols("y ~ x", data=df).fit()

result = pm.breusch_pagan(model)
print(result)          # plain-English explanation
print()
print(result.problem)  # True: uneven spread found
print(result.p_value)  # the raw number, for your own tables
print(result.to_dict()["verdict"])

if result.problem:
    robust = smf.ols("y ~ x", data=df).fit(cov_type="HC3")
    print()
    print(robust.summary().tables[1])
