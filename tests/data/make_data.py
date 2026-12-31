"""Make the small simulated data sets that the 0.4.0 model tests use.

The CSV files are committed, so the tests never depend on random numbers.
tests/r/reference.R fits the same data in R and writes r_reference.json.
Run from the repository root:  python tests/data/make_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(20261231)


def save(df, name):
    df.to_csv(HERE / name, index=False, float_format="%.6f")


# Ordered outcome: 4 levels, latent logistic model.
n = 600
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
d = (rng.random(n) < 0.4).astype(int)
lat = 0.8 * x1 - 0.5 * x2 + 0.6 * d + rng.logistic(size=n)
y = np.digitize(lat, [-1.0, 0.5, 2.0]) + 1
save(pd.DataFrame({"y": y, "x1": x1, "x2": x2, "d": d}), "ordinal.csv")

# Ordered outcome where x1 breaks parallel lines (its effect grows at higher cuts).
n = 800
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
u = rng.random(n)
cuts = np.array([-1.0, 0.0, 1.0])
slopes = np.array([0.2, 0.8, 1.6])
p_above = 1 / (1 + np.exp(-(-cuts[None, :] + slopes[None, :] * x1[:, None] + 0.5 * x2[:, None])))
p_above = np.sort(p_above, axis=1)[:, ::-1]
y = 1 + (u[:, None] < p_above).sum(axis=1)
save(pd.DataFrame({"y": y, "x1": x1, "x2": x2}), "ordinal_nonparallel.csv")

# Multinomial outcome with 3 unordered options.
n = 700
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
eta = np.column_stack([np.zeros(n), 0.3 + 0.9 * x1 - 0.4 * x2, -0.2 - 0.6 * x1 + 0.8 * x2])
pr = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
choice = np.array(["bus", "car", "train"])[(rng.random(n)[:, None] > pr.cumsum(axis=1)).sum(axis=1)]
save(pd.DataFrame({"choice": choice, "x1": x1, "x2": x2}), "multinom.csv")

# Matched case-control: 150 sets of 1 case and 3 controls.
rows = []
for s in range(150):
    xa = rng.normal(size=4)
    xb = (rng.random(4) < 0.5).astype(int)
    w = np.exp(0.7 * xa + 0.9 * xb)
    case = rng.choice(4, p=w / w.sum())
    for k in range(4):
        rows.append({"set": s + 1, "case": int(k == case), "x1": xa[k], "x2": xb[k]})
save(pd.DataFrame(rows), "clogit.csv")

# Censored outcome (Tobit, censored at 0 from below).
n = 500
x1 = rng.normal(size=n)
x2 = rng.uniform(0, 2, size=n)
ystar = -0.5 + 1.2 * x1 + 0.8 * x2 + rng.normal(scale=1.5, size=n)
save(pd.DataFrame({"y": np.maximum(ystar, 0), "x1": x1, "x2": x2}), "tobit.csv")

# Truncated outcome: only rows with y > 0 are ever seen.
n = 900
x1 = rng.normal(size=n)
x2 = rng.uniform(0, 2, size=n)
ystar = 0.2 + 1.0 * x1 + 0.6 * x2 + rng.normal(scale=1.2, size=n)
keep = ystar > 0
save(pd.DataFrame({"y": ystar[keep], "x1": x1[keep], "x2": x2[keep]}), "truncreg.csv")

# Sample selection (Heckman): wages seen only for people who work.
n = 1000
z = rng.normal(size=n)
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)
s = (0.3 + 0.8 * z + 0.5 * x1 + e[:, 0] > 0).astype(int)
wage = 1.0 + 0.7 * x1 - 0.4 * x2 + 0.9 * e[:, 1]
save(
    pd.DataFrame({"s": s, "wage": np.where(s == 1, wage, np.nan), "z": z, "x1": x1, "x2": x2}), "heckman.csv"
)

# Proportions strictly between 0 and 1 (beta regression).
n = 400
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
mu = 1 / (1 + np.exp(-(0.2 + 0.6 * x1 - 0.3 * x2)))
phi = np.exp(2.0 + 0.4 * x2)
save(pd.DataFrame({"y": rng.beta(mu * phi, (1 - mu) * phi), "x1": x1, "x2": x2}), "beta.csv")

# Fractions that include exact 0s and 1s (fractional logit).
n = 500
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
mu = 1 / (1 + np.exp(-(-0.3 + 0.8 * x1 + 0.4 * x2)))
frac = rng.binomial(10, mu) / 10
save(pd.DataFrame({"y": frac, "x1": x1, "x2": x2}), "fractional.csv")

# Counts with extra zeros (zero-inflated and hurdle models).
n = 800
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
z = rng.normal(size=n)
never = rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 1.0 * z)))
mu = np.exp(0.6 + 0.5 * x1 - 0.3 * x2)
lam = rng.gamma(shape=2.0, scale=mu / 2.0)
save(pd.DataFrame({"y": np.where(never, 0, rng.poisson(lam)), "x1": x1, "x2": x2, "z": z}), "zeroinfl.csv")

# Repeated yes/no outcomes: 120 people, 5 waves (GEE and random effects logit/probit).
rows = []
for i in range(120):
    ui = rng.normal(scale=1.0)
    female = int(rng.random() < 0.5)
    for t in range(5):
        x = rng.normal()
        eta = -0.4 + 0.8 * x + 0.5 * female + 0.15 * t + ui
        rows.append(
            {
                "id": i + 1,
                "time": t + 1,
                "x": x,
                "female": female,
                "y": int(rng.random() < 1 / (1 + np.exp(-eta))),
                "count": int(rng.poisson(np.exp(0.3 + 0.4 * x + 0.3 * ui))),
            }
        )
save(pd.DataFrame(rows), "panel_binary.csv")
print("done")
