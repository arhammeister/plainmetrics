import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller, coint

import plainmetrics as pm
from plainmetrics._compat import call_tuple


def test_adf_matches_statsmodels(random_walk):
    out = call_tuple(adfuller, random_walk, regression="c", autolag="AIC")
    r = pm.adf(random_walk)
    assert r.statistic == pytest.approx(out[0])
    assert r.p_value == pytest.approx(out[1])


def test_adf_verdicts(random_walk, white_noise):
    assert pm.adf(random_walk).problem is True
    assert pm.adf(white_noise).problem is False
    assert "diff()" in pm.adf(random_walk).next_step


def test_kpss_verdicts():
    rng = np.random.default_rng(0)
    assert pm.kpss(np.cumsum(rng.normal(size=1000))).problem is True
    assert pm.kpss(rng.normal(size=1000)).problem is False


def test_kpss_reports_bound(white_noise):
    r = pm.kpss(white_noise)
    if r.details["p_value_bound"] == "larger":
        assert "at least" in r.verdict


def test_kpss_emits_no_warning(white_noise):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pm.kpss(white_noise)


def test_stationarity_report():
    rng = np.random.default_rng(0)
    rep = pm.stationarity(np.cumsum(rng.normal(size=1000)))
    assert len(rep) == 2
    assert rep.notes[0].startswith("Both tests agree: the series wanders")
    rep2 = pm.stationarity(rng.normal(size=1000))
    assert rep2.notes[0].startswith("Both tests agree: the series is stationary")


def test_trend_option(rng):
    t = np.arange(300)
    trending = 0.05 * t + rng.normal(size=300)
    assert pm.adf(trending, trend="ct").problem is False
    with pytest.raises(ValueError):
        pm.adf(trending, trend="x")


def test_series_input_handling(rng):
    s = pd.Series(np.cumsum(rng.normal(size=200)))
    s.iloc[5] = np.nan
    assert pm.adf(s).details["nobs"] <= 199
    with pytest.raises(ValueError):
        pm.adf([1, 2, 3])


def _cointegrated_pair(rng, n=400):
    x = np.cumsum(0.2 + rng.normal(size=n))  # random walk with drift
    y = 2 + 0.8 * x + rng.normal(size=n)
    return y, x


def test_engle_granger(rng):
    y, x = _cointegrated_pair(rng)
    r = pm.engle_granger(y, x)
    assert r.problem is False
    assert "error correction" in r.next_step
    out = coint(y, x, trend="c")
    assert r.statistic == pytest.approx(out[0])
    assert r.p_value == pytest.approx(out[1])


def test_engle_granger_independent_walks():
    rng = np.random.default_rng(7)
    a = np.cumsum(rng.normal(size=400))
    b = np.cumsum(rng.normal(size=400))
    assert pm.engle_granger(a, b).problem is True


def test_johansen_rank_one(rng):
    y, x = _cointegrated_pair(rng)
    r = pm.johansen(pd.DataFrame({"y": y, "x": x}))
    assert r.details["rank"] == 1
    assert r.problem is False
    assert "coint_rank=1" in r.next_step


def test_johansen_no_link():
    rng = np.random.default_rng(3)
    data = np.cumsum(0.2 + rng.normal(size=(400, 2)), axis=0)
    r = pm.johansen(data)
    assert r.details["rank"] == 0
    assert r.problem is True


def test_johansen_full_rank(rng):
    r = pm.johansen(rng.normal(size=(400, 2)))
    assert r.details["rank"] == 2
    assert r.problem is None


def test_johansen_alpha_limits(rng):
    with pytest.raises(ValueError):
        pm.johansen(rng.normal(size=(100, 2)), alpha=0.02)
    assert pm.johansen(rng.normal(size=(100, 2)), alpha=0.01).alpha == 0.01


def test_cointegration_needs_data(rng):
    with pytest.raises(ValueError):
        pm.engle_granger(rng.normal(size=10), rng.normal(size=10))
    with pytest.raises(ValueError):
        pm.johansen(rng.normal(size=(100, 1)))
