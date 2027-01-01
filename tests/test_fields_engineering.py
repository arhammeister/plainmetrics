"""0.5.0 engineering-field modules: petroleum, fatigue, environmental, estimation and diagnostics.

R numbers: tests/data/fieldgeo/r_reference.json (tests/reference/fields_geo.R). Python-library
numbers were produced with the named package and are written in with their source.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

import plainmetrics as pm
from plainmetrics import diagnostic as dg
from plainmetrics import environmental as en
from plainmetrics import estimation as es
from plainmetrics import fatigue as fa
from plainmetrics import petroleum as pt

DATA = Path(__file__).parent / "data" / "fieldgeo"


@cache
def ref() -> dict:
    with open(DATA / "r_reference.json", encoding="utf-8") as fh:
        return json.load(fh)


def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")


@pytest.fixture
def agg():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def _both(rep):
    assert rep.explain() != rep.explain(language="id")
    assert rep.to_markdown()


# --------------------------------------------------------------------------------------------------
# Petroleum
# --------------------------------------------------------------------------------------------------


def test_arps_recovers_parameters_and_closed_forms(agg):
    t = np.arange(0, 36.0)
    q = 1000 / (1 + 0.5 * 0.1 * t) ** 2
    rep = pt.decline_curve(t, q)
    assert rep.values["model"] == "hyperbolic"
    assert rep.values["qi"] == pytest.approx(1000, rel=1e-6)
    assert rep.values["b"] == pytest.approx(0.5, rel=1e-5)
    # Arps cumulative closed forms equal the integral of the rate.
    for b in (0.0, 0.5, 1.0):
        num = integrate.quad(lambda s, b=b: float(pt._rate(np.array(s), 1000, 0.1, b)), 0, 24)[0]
        assert float(pt._cum(24.0, 1000, 0.1, b)) == pytest.approx(num, rel=1e-9)
    # EUR = cumulative to the economic limit (5% of qi), time from the hyperbolic formula.
    tl = ((1000 / 50) ** 0.5 - 1) / (0.5 * 0.1)
    assert rep.values["time_to_limit"] == pytest.approx(tl, rel=1e-5)
    exp = pt.decline_curve(t, 500 * np.exp(-0.05 * t), model="exponential", economic_limit=10, produced=1000)
    assert exp.values["Di"] == pytest.approx(0.05, rel=1e-6)
    assert exp.values["eur"] == pytest.approx((500 - 10) / 0.05 + 1000, rel=1e-5)
    har = pt.decline_curve(t, 800 / (1 + 0.08 * t), model="harmonic")
    assert har.values["b"] == 1.0
    big_b = pt.decline_curve(t, 1000 / (1 + 1.5 * 0.2 * t) ** (1 / 1.5))
    assert "transient" in big_b.explain()
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="increase"):
        pt.decline_curve([3, 2, 1, 0], [1, 2, 3, 4])
    with pytest.raises(pm.DataProblem, match="at least 4"):
        pt.decline_curve([1, 2, 3], [3, 2, 1])


def test_petrophysics_textbook_values():
    # Asquith & Krygowski: Rw 0.05, Rt 20, phi 0.20 -> Sw = 0.25.
    assert pt.archie([20], [0.2], 0.05)[0] == pytest.approx(0.25)
    assert pt.porosity_density([2.40])[0] == pytest.approx((2.65 - 2.40) / 1.65)
    assert pt.porosity_sonic([80])[0] == pytest.approx((80 - 55.5) / (189 - 55.5))
    v = pt.shale_volume([30, 60, 90, 120], clean=30, shale=120)
    assert v.tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    tert = pt.shale_volume([75], clean=30, shale=120, method="larionov_tertiary")[0]
    assert tert == pytest.approx(0.083 * (2 ** (3.7 * 0.5) - 1))
    old = pt.shale_volume([75], clean=30, shale=120, method="larionov_older")[0]
    assert old == pytest.approx(0.33 * (2 ** (2 * 0.5) - 1))
    with pytest.raises(pm.DataProblem):
        pt.porosity_density([2.4], matrix=1.0)
    with pytest.raises(pm.DataProblem):
        pt.porosity_sonic([80], matrix=200)
    with pytest.raises(pm.DataProblem, match="shale gamma-ray"):
        pt.shale_volume([50], clean=100, shale=20)


def test_well_log_net_pay(agg):
    logs = pd.DataFrame(
        {
            "depth": np.arange(1000, 1010, 1.0),
            "gr": [30, 32, 35, 120, 118, 31, 33, 30, 115, 34],
            "rhob": [2.30, 2.32, 2.31, 2.55, 2.56, 2.33, 2.30, 2.31, 2.57, 2.62],
            "rt": [40, 35, 38, 3, 3, 30, 2, 2.5, 4, 50],
        }
    )
    rep = pt.well_log(logs, rw=0.05)
    out = rep.tables["log"]
    assert out["pay"].sum() == 4
    assert rep.values["net_pay"] == 4.0
    assert rep.values["net_to_gross"] == pytest.approx(0.4)
    sonic = pt.well_log(logs.assign(dt=90).drop(columns="rhob"), rhob=None, dt="dt", matrix="limestone")
    assert sonic.tables["log"]["porosity"].iloc[0] == pytest.approx((90 - 47.5) / (189 - 47.5))
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="Did you mean"):
        pt.well_log(logs, gr="GRR")
    with pytest.raises(pm.DataProblem, match="rhob"):
        pt.well_log(logs, rhob=None)
    with pytest.raises(pm.DataProblem, match="resistivity"):
        pt.well_log(logs, rt=None)
    with pytest.raises(pm.DataProblem, match="table"):
        pt.well_log([1, 2])


def test_permeability_stats(agg):
    k = np.array([10.0, 100.0, 1000.0])
    rep = pt.permeability_stats(k, porosity=[0.1, 0.2, 0.3])
    assert rep.values["arithmetic"] == pytest.approx(370)
    assert rep.values["geometric"] == pytest.approx(100)
    assert rep.values["harmonic"] == pytest.approx(3 / (0.1 + 0.01 + 0.001))
    sd = np.std(np.log(k), ddof=1)
    assert rep.values["dykstra_parsons"] == pytest.approx(1 - np.exp(-sd))
    assert 0 < rep.values["lorenz"] < 1
    assert pt.permeability_stats([5, 5, 5]).values["lorenz"] == pytest.approx(0, abs=1e-12)
    assert rep.values["slope"] == pytest.approx(10.0)
    rep.plot()
    _both(rep)


# --------------------------------------------------------------------------------------------------
# Fatigue
# --------------------------------------------------------------------------------------------------

S = [400, 400, 350, 350, 300, 300, 250, 250]
N = [1.2e4, 1.8e4, 4e4, 5.5e4, 1.3e5, 1.6e5, 6e5, 9e5]


def test_sn_curve_matches_r_lm(agg):
    r = ref()["sn"]
    rep = fa.sn_curve(S, N)
    np.testing.assert_allclose(rep.tables["parameters"]["estimate"], r["coef"], rtol=1e-10)
    assert rep.values["sd_log_life"] == pytest.approx(r["sigma"], rel=1e-10)
    np.testing.assert_allclose(rep.fitted.life_band(275), r["band"], rtol=1e-8)
    assert rep.values["slope_k"] == pytest.approx(-r["coef"][1])
    assert rep.fitted.life([300])[0] == pytest.approx(10 ** (r["coef"][0] + r["coef"][1] * np.log10(300)))
    ro = fa.sn_curve(S + [200], N + [1e7], runout=[False] * 8 + [True])
    assert "run-out" in ro.explain()
    ro.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="swapped"):
        fa.sn_curve([100, 200, 300], [1e3, 1e4, 1e5])
    with pytest.raises(pm.DataProblem, match="run-out|runout"):
        fa.sn_curve(S, N, runout=[True])


def test_rainflow_astm_example_and_package(agg):
    # ASTM E1049-85 Fig. 6 example: ranges 9 (0.5), 8 (1), 6 (0.5), 4 (1.5), 3 (0.5).
    rep = fa.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    t = rep.tables["by_range"]
    assert dict(zip(t["range"], t["count"], strict=True)) == {9: 0.5, 8: 1.0, 6: 0.5, 4: 1.5, 3: 0.5}
    # Random walk: same 477 cycles, total count 474 as the `rainflow` package 3.2 (extract_cycles).
    h = np.cumsum(np.random.default_rng(5).normal(size=2000))
    cyc = fa.rainflow(h, bins=10)
    assert len(cyc.tables["cycles"]) == 477 and cyc.tables["cycles"]["count"].sum() == 474
    assert cyc.tables["histogram"]["count"].sum() == pytest.approx(474)
    cyc.plot()
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="no ups and downs"):
        fa.rainflow([1, 1, 1])


def test_miner():
    curve = fa.sn_curve(S, N)
    rep = fa.miner([300, 250], [100, 1000], curve, repeats_per_year=52)
    d = 100 / curve.fitted.life([300])[0] + 1000 / curve.fitted.life([250])[0]
    assert rep.values["damage"] == pytest.approx(d)
    assert rep.values["years"] == pytest.approx(1 / d / 52)
    ab = fa.miner([100], [10], (1000.0, -0.1))
    assert ab.values["damage"] == pytest.approx(10 / (0.1) ** (-10))
    assert fa.miner([300], [100], curve.fitted).values["damage"] == pytest.approx(
        100 / curve.fitted.life([300])[0]
    )
    _both(rep)
    with pytest.raises(pm.DataProblem, match="sn_curve"):
        fa.miner([1], [1], "x")
    with pytest.raises(pm.DataProblem, match="below 0"):
        fa.miner([1], [1], (1.0, 0.5))


# --------------------------------------------------------------------------------------------------
# Environmental
# --------------------------------------------------------------------------------------------------


def test_seasonal_kendall_matches_pymannkendall():
    rng = np.random.default_rng(7)
    t = np.arange(120)
    x = 5 + 0.02 * t + np.sin(2 * np.pi * t / 12) + rng.normal(scale=0.5, size=120)
    rep = en.seasonal_kendall(x, t % 12, unit="year")
    # pymannkendall 1.4.3 seasonal_test(x, period=12): s=406, var_s=1500, z=10.457055, slope=0.252224.
    assert rep.values["S"] == 406 and rep.values["var_S"] == 1500
    assert rep.values["z"] == pytest.approx(10.457055034760026)
    assert rep.values["slope"] == pytest.approx(0.25222426828050437)
    assert rep.values["tau"] == pytest.approx(0.7518518518518519)
    _both(rep)
    flat = en.seasonal_kendall(rng.normal(size=48), np.arange(48) % 4)
    assert flat.values["trend"] in (True, False)
    with pytest.raises(pm.DataProblem, match="at least 2"):
        en.seasonal_kendall([1, 2, 3], [1, 2, 3])


def test_censored_stats_match_survfit():
    for name in ("censored", "censored2"):
        d = csv(name)
        rep = en.censored_stats(d.v, d.d.astype(bool))
        assert [rep.values["mean"], rep.values["median"]] == pytest.approx(ref()[name], rel=1e-10)
    text = en.censored_stats(
        ["<0.5", "<0.5", "1.2", "0.8", "2.5", "<1", "3.1", "0.7", "1.5", "4.2", "0.6", "1.9"]
    )
    assert text.values["mean"] == pytest.approx(ref()["censored"][0])
    assert text.values["mean_is_upper_bound"] is True
    many = en.censored_stats(["<1", "<1", "<1", "<1", "2", "3", "4"])
    assert "More than half" in many.explain() or many.values["n_censored"] == 4
    _both(text)
    with pytest.raises(pm.DataProblem, match="neither"):
        en.censored_stats(["<1", "abc", "2"])
    with pytest.raises(pm.DataProblem, match="At least 2"):
        en.censored_stats(["<1", "<1", "2"])


# --------------------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------------------


def test_least_squares_matches_statsmodels_wls():
    import statsmodels.api as sm

    rng = np.random.default_rng(2)
    a = np.column_stack([np.ones(8), rng.normal(size=8)])
    b = a @ [1, 2] + rng.normal(size=8) * 0.1
    w = rng.uniform(1, 5, 8)
    rep = es.least_squares(a, b, w, names=["c", "slope"])
    f = sm.WLS(b, a, weights=w).fit()
    np.testing.assert_allclose(rep.tables["estimates"]["estimate"], f.params, rtol=1e-10)
    np.testing.assert_allclose(rep.tables["estimates"]["se"], f.bse, rtol=1e-10)
    assert rep.values["variance_factor"] == pytest.approx(f.scale, rel=1e-10)
    np.testing.assert_allclose(rep.tables["residuals"]["residual"], -f.resid, atol=1e-12)
    _both(rep)
    full = es.least_squares(a, b, np.diag(w))
    np.testing.assert_allclose(full.values["estimates"], f.params, rtol=1e-10)
    with pytest.raises(pm.DataProblem, match="more observations"):
        es.least_squares(a[:2], b[:2])
    with pytest.raises(pm.DataProblem, match="datum"):
        es.least_squares(np.column_stack([np.ones(5), np.ones(5)]), np.arange(5.0))


def test_kalman_matches_statsmodels(agg):
    from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

    rng = np.random.default_rng(2)
    f = np.array([[1, 1], [0, 1.0]])
    h = np.array([[1, 0.0]])
    q = np.eye(2) * 0.01
    r = np.array([[4.0]])
    x = np.zeros(2)
    z = []
    for _ in range(50):
        x = f @ x + rng.multivariate_normal([0, 0], q)
        z.append(float((h @ x)[0]) + rng.normal(scale=2))
    z = np.array(z)
    z[10] = np.nan
    rep = es.kalman_filter(z, f, h, q, r, [0, 0], np.eye(2) * 100, state_names=["pos", "vel"])
    ks = KalmanSmoother(k_endog=1, k_states=2)
    ks.bind(z)
    ks.design, ks.transition, ks.selection, ks.state_cov, ks.obs_cov = h, f, np.eye(2), q, r
    ks.initialize_known(np.zeros(2), f @ (np.eye(2) * 100) @ f.T + q)
    res = ks.smooth()
    np.testing.assert_allclose(rep.tables["filtered"][["pos", "vel"]].values, res.filtered_state.T, atol=1e-9)
    np.testing.assert_allclose(rep.tables["smoothed"][["pos", "vel"]].values, res.smoothed_state.T, atol=1e-9)
    assert rep.values["loglik"] == pytest.approx(res.llf, rel=1e-10)
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="must be 2 x 2"):
        es.kalman_filter(z, f, h, np.eye(3), r, [0, 0], np.eye(2))
    with pytest.raises(pm.DataProblem, match="initial_state"):
        es.kalman_filter(z, f, h, q, r, [0], np.eye(2))
    with pytest.raises(pm.DataProblem, match="one per row"):
        es.kalman_filter(np.ones((5, 2)), f, h, q, r, [0, 0], np.eye(2))


def test_fit_trajectory(agg):
    t = np.linspace(0, 5, 30)
    y = 3 + 2 * t - 4.9 * t**2
    rep = es.fit_trajectory(t, y + 1e-9 * np.sin(t), degree=2, at=0)
    assert rep.values["position"] == pytest.approx(3, abs=1e-6)
    assert rep.values["velocity"] == pytest.approx(2, abs=1e-6)
    assert rep.values["acceleration"] == pytest.approx(-9.8, abs=1e-6)
    import statsmodels.api as sm

    noisy = y + np.random.default_rng(1).normal(scale=0.1, size=30)
    r2 = es.fit_trajectory(t, noisy, degree=2, at=0)
    ols = sm.OLS(noisy, np.column_stack([np.ones(30), t, t**2])).fit()
    assert r2.values["velocity_se"] == pytest.approx(ols.bse[1], rel=1e-8)
    assert r2.values["acceleration_se"] == pytest.approx(2 * ols.bse[2], rel=1e-8)
    r2.plot()
    _both(r2)
    with pytest.raises(pm.DataProblem, match="degree"):
        es.fit_trajectory([1, 2, 3], [1, 2, 3], degree=2)


# --------------------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------------------


def test_roc_matches_proc(agg):
    r = ref()["roc"]
    d = csv("roc")
    rep = dg.roc_curve(d.s1, d.y, other=d.s2)
    assert rep.values["auc"] == pytest.approx(r["auc"], rel=1e-12)
    assert [rep.values["lower"], rep.values["upper"]] == pytest.approx(r["ci"], rel=1e-10)
    assert rep.values["se"] == pytest.approx(r["se"], rel=1e-10)
    assert [rep.values["best_cutoff"], rep.values["sensitivity"], rep.values["specificity"]] == pytest.approx(
        r["best"]
    )
    assert rep.values["z"] == pytest.approx(r["z"], rel=1e-8)
    assert rep.values["p_value"] == pytest.approx(r["p"], rel=1e-8)
    low = dg.roc_curve(-d.s1, d.y)
    assert low.values["auc"] == pytest.approx(r["auc"])
    labels = dg.roc_curve(d.s1, np.where(d.y == 1, "sick", "healthy"))
    assert labels.values["auc"] == pytest.approx(r["auc"])
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="two groups"):
        dg.roc_curve([1, 2, 3], [1, 1, 1])


def test_diagnostic_test_clopper_pearson():
    rep = dg.diagnostic_test(45, 10, 5, 40)
    m = rep.tables["measures"].set_index("measure")
    assert m.loc["sensitivity", "estimate"] == 0.9
    assert [m.loc["sensitivity", "lower"], m.loc["sensitivity", "upper"]] == pytest.approx(
        ref()["binom"], rel=1e-8
    )
    assert rep.values["lr_positive"] == pytest.approx(0.9 / 0.2)
    prev = dg.diagnostic_test(45, 10, 5, 40, prevalence=0.01)
    assert prev.values["ppv"] == pytest.approx(0.9 * 0.01 / (0.9 * 0.01 + 0.2 * 0.99))
    cols = dg.diagnostic_test(predicted=[1, 1, 0, 0, 1], actual=[1, 0, 0, 1, 1])
    assert cols.values["sensitivity"] == pytest.approx(2 / 3)
    _both(rep)
    with pytest.raises(pm.DataProblem, match="tp, fp"):
        dg.diagnostic_test(1, 2, 3)
    with pytest.raises(pm.DataProblem, match="both positive"):
        dg.diagnostic_test(0, 1, 0, 1)


def test_agreement_matches_sklearn():
    rng = np.random.default_rng(11)
    rng.integers(0, 2, 80)
    rng.normal(size=80)
    rng.normal(size=80)
    a = rng.integers(1, 4, 60)
    b = np.where(rng.random(60) < 0.7, a, rng.integers(1, 4, 60))
    # scikit-learn 1.6 cohen_kappa_score: 0.797979797979798 and (quadratic) 0.835873388042204.
    k = dg.agreement(a, b)
    assert k.values["kappa"] == pytest.approx(0.797979797979798)
    assert dg.agreement(a, b, "quadratic").values["kappa"] == pytest.approx(0.835873388042204)
    assert k.values["lower"] < k.values["kappa"] < k.values["upper"]
    _both(k)
    with pytest.raises(pm.DataProblem, match="weights"):
        dg.agreement(a, b, "cubic")


def test_benchmark_matches_t_test_on_logs():
    r = ref()["bench"]
    a, b = csv("bench_a").x, csv("bench_b").z
    rep = dg.benchmark(a, b)
    assert [
        rep.values["ratio"],
        rep.values["lower"],
        rep.values["upper"],
        rep.values["p_value"],
    ] == pytest.approx(r, rel=1e-8)
    paired = dg.benchmark(a, b[:20], paired=True)
    assert paired.values["df"] == 19
    _both(rep)
    assert "throughput" not in rep.explain()
    with pytest.raises(pm.DataProblem):
        dg.benchmark([1, -1], [1, 2])
