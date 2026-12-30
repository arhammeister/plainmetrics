import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def clean_model(rng):
    """A well-behaved regression: no problems built in."""
    n = 400
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 1 + 2 * df.x1 - 1 * df.x2 + rng.normal(size=n)
    return smf.ols("y ~ x1 + x2", data=df).fit()


@pytest.fixture
def het_model(rng):
    """Errors whose spread grows with x."""
    n = 400
    x = rng.uniform(1, 10, size=n)
    y = 1 + 2 * x + rng.normal(scale=x, size=n)
    return smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit()


@pytest.fixture
def ar_model(rng):
    """Time-ordered data with AR(1) errors (rho = 0.7)."""
    n = 300
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    x = rng.normal(size=n)
    y = 1 + 0.5 * x + e
    return smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit()


@pytest.fixture
def random_walk(rng):
    return np.cumsum(rng.normal(size=300))


@pytest.fixture
def white_noise(rng):
    return rng.normal(size=300)
