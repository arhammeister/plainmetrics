"""Time series filters (0.4.0).

Reference numbers come from R 4.x (base algebra for Hodrick-Prescott, Hamilton,
Beveridge-Nelson and Baxter-King; stats::stl, decompose, StructTS, HoltWinters
and filter). The script is tests/reference/filters.R.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def lgdp():
    return pd.read_csv(DATA / "macro_lgdp.csv")["lgdp"]


@pytest.fixture(scope="module")
def air():
    return pd.read_csv(DATA / "airpassengers.csv")["passengers"].astype(float)


@pytest.fixture(scope="module")
def nile():
    return pd.read_csv(DATA / "nile.csv")["flow"].astype(float)


def test_hp_two_and_one_sided_match_r(lgdp):
    r = pm.hp_filter(lgdp)
    # R: solve(diag(n) + 1600 * crossprod(diff(diag(n), differences = 2)), y)
    assert r.trend.iloc[[0, 99, 202]].to_numpy() == pytest.approx(
        [789.6154322, 875.8741213, 949.7860675], abs=1e-6
    )
    assert (r.trend + r.cycle).to_numpy() == pytest.approx(lgdp.to_numpy())
    one = pm.hp_filter(lgdp, one_sided=True)
    # R: last point of the two-sided filter on y[1:t].
    assert one.trend.iloc[[9, 99, 202]].to_numpy() == pytest.approx(
        [795.9219524, 872.3507129, 949.7860675], abs=1e-6
    )
    assert one.params["one_sided"] is True and "one-sided" in one.method
    assert "Keeps:" in str(r) and "Yang dipertahankan" in r.explain("id")


def test_hp_lambda_from_dates_and_inputs(lgdp):
    monthly = pd.Series(lgdp.to_numpy()[:60], index=pd.date_range("2000-01-01", periods=60, freq="MS"))
    assert pm.hp_filter(monthly).params["lamb"] == 129600.0
    quarterly = pd.Series(lgdp.to_numpy()[:60], index=pd.period_range("2000Q1", periods=60, freq="Q"))
    assert pm.hp_filter(quarterly).params["lamb"] == 1600.0
    assert pm.hp_filter(lgdp, freq="annual").params["lamb"] == 6.25
    with pytest.raises(ValueError, match="freq"):
        pm.hp_filter(lgdp, freq="weekly")
    with pytest.raises(ValueError, match="positive"):
        pm.hp_filter(lgdp, lamb=0)
    with pytest.raises(ValueError, match="missing"):
        pm.hp_filter([1.0, np.nan] * 10)
    with pytest.raises(ValueError, match="infinite"):
        pm.hp_filter([1.0, np.inf] * 10)
    with pytest.raises(ValueError, match="at least"):
        pm.hp_filter([1.0, 2.0])


def test_hamilton_filter_matches_r(lgdp):
    r = pm.hamilton_filter(lgdp)
    # R: lm-style regression of y[t+8] on 1, y[t], ..., y[t-3].
    assert r.params["coefficients"] == pytest.approx(
        [31.47779874, 1.232191497, -0.2813819863, -0.2614797169, 0.2820948125], rel=1e-7
    )
    c = r.cycle.dropna()
    assert c.iloc[[0, 49, -1]].to_numpy() == pytest.approx(
        [-1.514186211, 0.4843492452, -6.983234852], abs=1e-6
    )
    assert r.cycle.isna().sum() == 8 + 4 - 1
    with pytest.raises(ValueError):
        pm.hamilton_filter(lgdp, h=0)
    with pytest.raises(ValueError, match="at least"):
        pm.hamilton_filter(lgdp.iloc[:15])
    assert pm.hamilton_filter(lgdp, freq="annual").params["h"] == 2


def test_beveridge_nelson_matches_r(lgdp):
    r = pm.beveridge_nelson(lgdp, p=2)
    # R: AR(2) on demeaned growth by OLS, Morley (2002): phi = (0.2687114517, 0.1593275766).
    assert r.params["ar_coefficients"] == pytest.approx([0.2687114517, 0.1593275766], rel=1e-8)
    c = r.cycle.dropna()
    assert c.iloc[[0, 99, -1]].to_numpy() == pytest.approx(
        [0.1911822358, -1.019466946, 0.3347252278], abs=1e-8
    )
    with pytest.raises(ValueError):
        pm.beveridge_nelson(lgdp, p=0)
    explosive = np.cumsum(np.cumsum(np.ones(60)) ** 1.5)
    with pytest.raises(ValueError, match="stable"):
        pm.beveridge_nelson(np.cumsum(explosive), p=1)


def test_band_pass_filters(lgdp):
    bk = pm.bk_filter(lgdp)
    # R: symmetric weights summing to zero, 6 to 32 periods, K = 12.
    c = bk.cycle.dropna()
    assert c.iloc[[0, 99, -1]].to_numpy() == pytest.approx(
        [0.1780011544, -0.3582411592, 1.03448185], abs=1e-7
    )
    assert bk.cycle.isna().sum() == 24
    cf = pm.cf_filter(lgdp)
    from statsmodels.tsa.filters.cf_filter import cffilter

    ref_cycle, _ = cffilter(lgdp.to_numpy(), low=6, high=32, drift=True)
    assert cf.cycle.to_numpy() == pytest.approx(np.asarray(ref_cycle).ravel())
    bw = pm.butterworth(lgdp)
    assert bw.cycle.notna().all()
    # A pure sine of 16 periods sits inside the 6 to 32 band and passes almost untouched.
    t = np.arange(400)
    wave = np.sin(2 * np.pi * t / 16)
    kept = pm.butterworth(wave).cycle.to_numpy()[50:-50]
    assert np.max(np.abs(kept - wave[50:-50])) < 0.05
    for fn in (pm.bk_filter, pm.cf_filter, pm.butterworth):
        with pytest.raises(ValueError):
            fn(lgdp, low=40, high=32)
    with pytest.raises(ValueError):
        pm.butterworth(lgdp, order=0)


def test_stl_and_classical_match_r(air):
    s = pm.stl(np.log(air), period=12)
    # R: stl(log(AirPassengers), s.window = 7, s.degree = 1, s.jump = 1, t.jump = 1, l.jump = 1).
    assert s["seasonal"].iloc[:3].to_numpy() == pytest.approx(
        [-0.09389244, -0.02698662, 0.07581899], abs=1e-7
    )
    assert s["trend"].iloc[99] == pytest.approx(5.873009, abs=1e-6)
    rob = pm.stl(np.log(air), period=12, robust=True)
    assert rob["seasonal"].iloc[:3].to_numpy() == pytest.approx(
        [-0.07522808, -0.0375515, 0.06655063], abs=1e-5
    )
    d = pm.classical_decompose(air, period=12, multiplicative=True)
    # R: decompose(AirPassengers, type = "multiplicative"): figure 0.9102303674, 0.8836253207, 1.007366288.
    assert d["seasonal"].iloc[:3].to_numpy() == pytest.approx(
        [0.9102303674, 0.8836253207, 1.007366288], abs=1e-9
    )
    assert d["trend"].iloc[6] == pytest.approx(126.7916667, abs=1e-6)
    a = pm.classical_decompose(air, period=12)
    assert a["seasonal"].iloc[:3].to_numpy() == pytest.approx(
        [-24.74873737, -36.18813131, -2.241161616], abs=1e-7
    )
    assert "Seasonal strength" in str(s)
    monthly = pd.Series(air.to_numpy(), index=pd.date_range("1949-01-01", periods=144, freq="MS"))
    assert pm.stl(monthly).params["period"] == 12
    with pytest.raises(ValueError, match="period"):
        pm.stl(air.to_numpy())
    with pytest.raises(ValueError, match="odd"):
        pm.stl(air, period=12, seasonal=8)
    with pytest.raises(ValueError, match="two full seasons"):
        pm.stl(air.iloc[:20], period=12)
    with pytest.raises(ValueError, match="above zero"):
        pm.classical_decompose(air - 200, period=12, multiplicative=True)


def test_kalman_local_level_matches_structts(nile):
    k = pm.kalman(nile)
    # R: StructTS(Nile, "level"): level 1469.146619, epsilon 15098.57715 (Durbin and Koopman, 2012).
    params = k.params["model"].params
    assert params[0] == pytest.approx(15098.57715, rel=1e-3)
    assert params[1] == pytest.approx(1469.146619, rel=1e-3)
    assert list(k.frame.columns) == ["observed", "level", "remainder"]
    filtered = pm.kalman(nile, smoothed=False)
    assert "filter" in filtered.method and filtered.frame["level"].iloc[50] != k.frame["level"].iloc[50]
    # At the last date the filter and the smoother agree, as they must.
    assert filtered.frame["level"].iloc[-1] == pytest.approx(k.frame["level"].iloc[-1])
    rep = pm.explain(k.params["model"])
    assert pm.model_kind(k.params["model"]) == "unobserved_components"
    assert "how much the level moves each period" in rep.coefficient("sigma2.level").sentence
    with pytest.raises(ValueError, match="level must be"):
        pm.kalman(nile, level="wiggly")
    with pytest.raises(ValueError):
        pm.kalman(nile, seasonal=1)


def test_kalman_trend_seasons_and_cycle(air, lgdp):
    k = pm.kalman(np.log(air), level="local linear trend", seasonal=12)
    assert {"level", "slope", "seasonal", "remainder"} <= set(k.frame.columns)
    c = pm.kalman(lgdp, level="smooth trend", cycle=True)
    assert "cycle" in c.frame.columns
    rep = pm.explain(c.params["model"])
    assert any("repeats about every" in x.sentence for x in rep.coefficients)


def test_smoothing_matches_r(nile, air):
    ma = pm.moving_average(nile, 5)
    # R: stats::filter(Nile, rep(1/5, 5), sides = 2) at t = 3 and 50: 1122.6, 806.
    assert ma["smoothed"].iloc[[2, 49]].to_numpy() == pytest.approx([1122.6, 806.0])
    trailing = pm.moving_average(nile, 5, centered=False)
    assert trailing["smoothed"].iloc[4] == pytest.approx(nile.iloc[:5].mean())
    with pytest.raises(ValueError):
        pm.moving_average(nile, 1)
    # R: HoltWinters(Nile, alpha = 0.25, beta = FALSE, gamma = FALSE, l.start = 1120): SSE = 2038891.315.
    # R starts one period later, so the same recursion runs on Nile[2:100].
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(nile.to_numpy()[1:], initialization_method="known", initial_level=1120).fit(
        smoothing_level=0.25, optimized=False
    )
    assert model.sse == pytest.approx(2038891.315, rel=1e-9)
    rep = pm.explain(model)
    assert pm.model_kind(model) == "exp_smoothing"
    assert "25% of the way" in rep.coefficient("smoothing_level").sentence
    hw = pm.exp_smoothing(air, trend="add", seasonal="mul", period=12)
    assert hw.method == "Holt-Winters exponential smoothing"
    holt = pm.exp_smoothing(air, trend="add", damped=True)
    assert holt.method == "Holt's linear trend smoothing"
    assert "damping_trend" in [c.name for c in pm.explain(holt.params["model"]).coefficients]
    with pytest.raises(ValueError):
        pm.exp_smoothing(air, trend="up")
    with pytest.raises(ValueError, match="damped"):
        pm.exp_smoothing(air, damped=True)
    e = pm.ets(air, error="mul", trend="add", seasonal="mul", period=12)
    assert e.method.startswith("ETS(M,A,M)")
    assert pm.model_kind(e.params["model"]) == "ets"
    assert pm.explain(e.params["model"]).model.startswith("ETS model")
    with pytest.raises(ValueError):
        pm.ets(air, error="x")
    with pytest.raises(ValueError):
        pm.ets(air, seasonal="x")


def test_filter_result_helpers(lgdp):
    r = pm.hp_filter(lgdp)
    assert r["cycle"] is not None and r.to_frame().shape == (len(lgdp), 3)
    assert "<table>" in r._repr_html_()
    assert pm.moving_average(lgdp, 4).trend is not None and pm.moving_average(lgdp, 4).cycle is None
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    fig = r.plot()
    assert len(fig.axes) == 3


def test_trend_property_finds_the_smooth_part():
    y = pd.Series(np.linspace(1, 10, 48) + np.sin(np.arange(48)))
    assert pm.moving_average(y, window=4).trend.equals(pm.moving_average(y, window=4).frame["smoothed"])
    k = pm.kalman(y)
    assert k.trend.equals(k.frame["level"])
    assert pm.hp_filter(y).trend.equals(pm.hp_filter(y).frame["trend"])
    assert pm.moving_average(y, window=4).cycle is None
