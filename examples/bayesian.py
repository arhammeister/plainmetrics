"""Read a Bayesian model with plainmetrics.

Needs PyMC (pip install pymc) and ArviZ (pip install "plainmetrics[bayes]").

Run:  python examples/bayesian.py
"""

import numpy as np
import pymc as pymc
import statsmodels.api as sm

import plainmetrics as pm

engel = sm.datasets.engel.load_pandas().data
x = (np.log(engel.income) - np.log(engel.income).mean()).to_numpy()
y = np.log(engel.foodexp).to_numpy()

with pymc.Model():
    alpha = pymc.Normal("Intercept", 0, 10)
    beta = pymc.Normal("log_income", 0, 2)
    sigma = pymc.HalfNormal("sigma", 1)
    pymc.Normal("y", alpha + beta * x, sigma, observed=y)
    idata = pymc.sample(1000, tune=1000, chains=4, random_seed=1, idata_kwargs={"log_likelihood": True})
    pymc.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=1)

# Each parameter in plain English, then every check the samples allow.
print(pm.explain(idata, rope=(-0.05, 0.05)))
