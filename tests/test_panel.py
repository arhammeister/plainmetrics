import numpy as np
import pandas as pd
import pytest
from scipy import stats

import plainmetrics as pm


class _Fit:
    """Minimal stand-in for a fitted model (like linearmodels results)."""

    def __init__(self, params, cov):
        self.params = pd.Series(params)
        self.cov = pd.DataFrame(cov, index=self.params.index, columns=self.params.index)


class _SmFit:
    """Stand-in with a statsmodels-style cov_params() method."""

    def __init__(self, params, cov):
        self.params = pd.Series(params)
        self._cov = pd.DataFrame(cov, index=self.params.index, columns=self.params.index)

    def cov_params(self):
        return self._cov


def test_hausman_formula():
    fe = _Fit({"x1": 1.0, "x2": 2.0}, [[0.04, 0.0], [0.0, 0.09]])
    re = _Fit({"const": 5.0, "x1": 0.8, "x2": 2.1}, np.diag([1.0, 0.02, 0.05]))
    r = pm.hausman(fe, re)
    d = np.array([0.2, -0.1])
    v = np.diag([0.02, 0.04])
    expected = float(d @ np.linalg.inv(v) @ d)
    assert r.statistic == pytest.approx(expected)
    assert r.p_value == pytest.approx(stats.chi2.sf(expected, 2))
    assert r.details["coefficients_compared"] == ["x1", "x2"]


def test_hausman_statsmodels_style():
    fe = _SmFit({"x": 1.5}, [[0.01]])
    re = _SmFit({"Intercept": 0.0, "x": 1.0}, np.diag([1.0, 0.005]))
    r = pm.hausman(fe, re)
    assert r.problem is True
    assert "fixed effects" in r.verdict


def test_hausman_no_common_coefficients():
    with pytest.raises(ValueError):
        pm.hausman(_Fit({"a": 1.0}, [[1.0]]), _Fit({"b": 1.0}, [[1.0]]))


def test_hausman_warns_when_not_positive_definite():
    fe = _Fit({"x": 1.0}, [[0.01]])
    re = _Fit({"x": 0.9}, [[0.02]])
    r = pm.hausman(fe, re)
    assert r.details["warnings"]


linearmodels = pytest.importorskip("linearmodels")


def _panel(rng, correlated):
    n_ids, n_t = 100, 8
    ids = np.repeat(np.arange(n_ids), n_t)
    t = np.tile(np.arange(n_t), n_ids)
    alpha = rng.normal(size=n_ids)[ids]
    x = rng.normal(size=ids.size) + (1.5 * alpha if correlated else 0)
    y = 1 + 2 * x + alpha + rng.normal(size=ids.size)
    df = pd.DataFrame({"id": ids, "t": t, "x": x, "y": y}).set_index(["id", "t"])
    from linearmodels import PanelOLS, RandomEffects

    fe = PanelOLS.from_formula("y ~ 1 + x + EntityEffects", df).fit()
    re = RandomEffects.from_formula("y ~ 1 + x", df).fit()
    return fe, re


def test_hausman_linearmodels_correlated(rng):
    fe, re = _panel(rng, correlated=True)
    assert pm.hausman(fe, re).problem is True


def test_hausman_linearmodels_uncorrelated(rng):
    fe, re = _panel(rng, correlated=False)
    assert pm.hausman(fe, re).problem is False
