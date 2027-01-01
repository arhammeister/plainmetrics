"""0.5.0 shared field techniques: extremes, geostatistics, signals and uncertainty.

Reference numbers: tests/data/fieldgeo/r_reference.json, written by tests/reference/fields_geo.R
(evd, gstat, stats, waveslim). Others are closed forms or published values, cited at each test.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import plainmetrics as pm
from plainmetrics import extremes as ex
from plainmetrics import geostat as gs
from plainmetrics import spectral as sp
from plainmetrics import uncertainty as uq
from plainmetrics._field_core import FieldReport, numbers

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


def _both_languages(rep: FieldReport) -> None:
    en = rep.explain()
    idn = rep.explain(language="id")
    assert en and idn and en != idn
    assert rep.to_markdown()
    assert rep._repr_html_()


# --------------------------------------------------------------------------------------------------
# Shared core
# --------------------------------------------------------------------------------------------------


def test_numbers_cleans_and_explains():
    assert numbers([1, "2", np.nan, 3]).tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(pm.DataProblem, match="text"):
        numbers("abc")
    with pytest.raises(pm.DataProblem, match="only numbers"):
        numbers(["1 kg", 2])
    with pytest.raises(pm.DataProblem, match="infinite"):
        numbers([1, np.inf])
    with pytest.raises(pm.DataProblem, match="missing"):
        numbers([1, np.nan], drop_missing=False)
    with pytest.raises(pm.DataProblem, match="at least 3"):
        numbers([1, 2], min_n=3)
    with pytest.raises(pm.DataProblem, match="above 0"):
        numbers([1, 0], positive=True)
    with pytest.raises(pm.DataProblem, match="negative"):
        numbers([1, -1], nonnegative=True)
    pm.set_options(language="id")
    with pytest.raises(pm.DataProblem, match="angka"):
        numbers("abc")


def test_field_report_values_and_plot_errors():
    rep = ex.fit_gumbel(csv("portpirie").sea_level)
    assert rep["loc"] == rep.values["loc"]
    assert rep[0] is rep.results[0]
    with pytest.raises(KeyError, match="This result has"):
        rep["nope"]
    no_plot = sp.snr([1.0, 2.0, 3.0, 4.0], reference=[1.1, 2.0, 2.9, 4.1])
    with pytest.raises(pm.DataProblem, match="no picture"):
        no_plot.plot()


# --------------------------------------------------------------------------------------------------
# Extremes (evd; Coles 2001 Example 3.4.1)
# --------------------------------------------------------------------------------------------------


def test_gev_matches_evd_and_coles():
    r = ref()["gev"]
    rep = ex.fit_gev(csv("portpirie").sea_level, unit="m")
    par = rep.tables["parameters"]
    np.testing.assert_allclose(par["estimate"], r["est"], atol=1e-4)
    np.testing.assert_allclose(par["se"], r["se"], rtol=1e-2)
    # Where the two differ in the 5th decimal, ours has the higher likelihood (evd stops earlier).
    x = csv("portpirie").sea_level.to_numpy()
    assert -ex._gev_nll(np.array(r["est"]), x) <= rep.values["loglik"] + 1e-9
    lv = rep.tables["return_levels"].set_index("return_period")
    np.testing.assert_allclose(lv.loc[10.0, ["level", "se"]], r["rl10"], rtol=5e-3)
    np.testing.assert_allclose(lv.loc[100.0, ["level", "se"]], r["rl100"], rtol=5e-3)
    # Coles (2001): mu = 3.87, sigma = 0.198, xi = -0.050; 10- and 100-year levels 4.30 and 4.69.
    assert round(rep.values["loc"], 2) == 3.87 and round(rep.values["level_100"], 2) == 4.69
    assert rep.results[0].problem is False
    _both_languages(rep)


def test_gumbel_matches_evd():
    r = ref()["gumbel"]
    rep = ex.flood_frequency(csv("portpirie").sea_level, method="gumbel", unit="m")
    np.testing.assert_allclose(rep.tables["parameters"]["estimate"], r["est"], rtol=1e-4)
    np.testing.assert_allclose(rep.tables["parameters"]["se"], r["se"], rtol=1e-2)
    np.testing.assert_allclose(rep.values["level_100"], r["rl100"][0], rtol=1e-3)
    np.testing.assert_allclose(ex.return_levels(rep, 100)["se"].iloc[0], r["rl100"][1], rtol=1e-2)


def test_gpd_matches_evd():
    r = ref()["gpd"]
    rain = csv("daily_rain").rain
    rep = ex.fit_gpd(rain, threshold=25, rate_uncertainty=False, unit="mm")
    np.testing.assert_allclose(rep.tables["parameters"]["estimate"], r["est"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(rep.tables["parameters"]["se"], r["se"], rtol=1e-2)
    # Return level from Coles (2001) eq. 4.13 with the fitted values; evd's reparameterised
    # optimisation stops at a slightly different shape on this flat likelihood, so allow 5%.
    lvl = ex.return_levels(rep.fitted, [100]).iloc[0]
    p = rep.values
    m_zeta = 100 * 365.25 * rep.fitted.rate
    exact = 25 + p["scale"] / p["shape"] * (m_zeta ** p["shape"] - 1)
    assert lvl["level"] == pytest.approx(exact, rel=1e-10)
    assert lvl["level"] == pytest.approx(r["rl100"][0], rel=0.01)
    with_rate = ex.fit_gpd(rain, threshold=25)
    assert with_rate.tables["return_levels"]["se"].iloc[-1] > rep.tables["return_levels"]["se"].iloc[-1]
    _both_languages(with_rate)


def test_gpd_threshold_and_mean_excess():
    rain = csv("daily_rain").rain
    with pytest.raises(pm.DataProblem, match="lower threshold"):
        ex.fit_gpd(rain, threshold=1000)
    me = ex.mean_excess(rain)
    assert {"threshold", "mean_excess", "n_above"} <= set(me.columns)
    assert ex.mean_excess(rain, [5, 10]).shape[0] == 2


def test_lp3_and_frequency_factor():
    # Gumbel frequency factor K_100 = 3.137 and K_10 = 1.305 (Chow et al., 1988, Table 12.3.?).
    assert ex.gumbel_frequency_factor(100) == pytest.approx(3.137, abs=1e-3)
    assert ex.gumbel_frequency_factor([10])[0] == pytest.approx(1.305, abs=1e-3)
    peaks = np.exp(stats.norm.ppf((np.arange(1, 41) - 0.5) / 40, 5, 0.4))
    rep = ex.flood_frequency(peaks, method="lp3")
    # log values are symmetric, so skew ~ 0 and the 100-year flood is 10^(mean + 2.326 sd).
    y = np.log10(peaks)
    k = stats.pearson3.ppf(0.99, rep.values["skew_log10"])
    assert rep.values["level_100"] == pytest.approx(10 ** (y.mean() + k * y.std(ddof=1)))
    assert abs(rep.values["skew_log10"]) < 0.05
    _both_languages(rep)
    with pytest.raises(pm.DataProblem, match="above 1"):
        ex.fit_gev(peaks, return_periods=(0.5,))


def test_plotting_positions():
    pp = ex.plotting_positions([3, 1, 2], "weibull")
    assert pp["value"].tolist() == [3, 2, 1]
    assert pp["exceedance"].tolist() == pytest.approx([0.25, 0.5, 0.75])
    g = ex.plotting_positions([3, 1, 2], "gringorten")
    assert g["exceedance"].iloc[0] == pytest.approx(0.56 / 3.12)
    with pytest.raises(pm.DataProblem, match="Did you mean"):
        ex.plotting_positions([1, 2], "weibul")


def test_idf_curves_recover_sherman_formula():
    rng = np.random.default_rng(1)
    dur = [5, 10, 15, 30, 60, 120]
    base = 900 / (np.array(dur) + 12) ** 0.75
    years = rng.gumbel(1.0, 0.25, size=(25, 1))
    data = pd.DataFrame(base * years, columns=dur)
    rep = ex.idf_curves(data)
    assert (rep.tables["formula"]["r_squared"] > 0.99).all()
    i = rep.tables["intensity"]
    assert (i.iloc[0] > i.iloc[-1]).all() and (i["T100"] > i["T2"]).all()
    depth = ex.idf_curves(data * np.array(dur) / 60, depth=True)
    np.testing.assert_allclose(depth.tables["intensity"].values, i.values)
    with pytest.raises(pm.DataProblem, match="minutes"):
        ex.idf_curves(data.rename(columns={5: "five"}))


def test_extremes_errors_and_plots(agg):
    x = csv("portpirie").sea_level
    with pytest.raises(pm.DataProblem, match="same"):
        ex.fit_gev([1.0] * 12)
    with pytest.raises(pm.DataProblem, match="fit_gev"):
        ex.return_levels("nope")
    for rep in (ex.fit_gev(x), ex.fit_gpd(csv("daily_rain").rain, 25), ex.flood_frequency(x * 100, "lp3")):
        assert rep.plot() is not None
    ex.idf_curves(pd.DataFrame(np.outer(np.linspace(1, 2, 10), [5, 4, 3]), columns=[10, 30, 60])).plot()


# --------------------------------------------------------------------------------------------------
# Geostatistics (gstat)
# --------------------------------------------------------------------------------------------------

VM = {"model": "exponential", "nugget": 0.2314993, "psill": 0.6802843, "range": 195.9672}
NEW = pd.DataFrame({"x": [100, 500, 900, 250], "y": [100, 400, 700, 650]})


def test_variogram_matches_gstat():
    r = ref()["variogram"]
    v = gs.variogram(pm.datasets.load("ore_grades"), "grade")
    t = v.tables["variogram"]
    assert t["np"].tolist() == r["np"]
    np.testing.assert_allclose(t["dist"], r["dist"], rtol=1e-10)
    np.testing.assert_allclose(t["gamma"], r["gamma"], rtol=1e-10)
    _both_languages(v)


def test_fit_variogram_matches_or_beats_gstat():
    v = gs.variogram(csv("ore_grades"), "grade")
    f = gs.fit_variogram(v, "exponential")
    r = ref()["fit_exp"]
    assert f.values["nugget"] == pytest.approx(r["nugget"], rel=1e-3)
    assert f.values["psill"] == pytest.approx(r["psill"], rel=1e-3)
    assert f.values["range"] == pytest.approx(r["range"], rel=1e-3)
    assert f.tables["models"]["weighted_sse"].iloc[0] <= r["sserr"] * (1 + 1e-6)
    for m, key in (("spherical", "fit_Sph"), ("gaussian", "fit_Gau")):
        sse = gs.fit_variogram(v, m).tables["models"]["weighted_sse"].iloc[0]
        assert sse <= ref()[key]["sserr"] * (1 + 1e-6)  # gstat stops before the optimum here
    auto = gs.fit_variogram(v)
    assert auto.values["model"] == "exponential"
    assert gs.fit_variogram(v, nugget=False).values["nugget"] == 0
    _both_languages(auto)


def test_kriging_matches_gstat():
    r = ref()["krige"]
    d = csv("ore_grades")
    for method, key in (("ordinary", "ok"), ("universal", "uk")):
        t = gs.krige(d, "grade", NEW, model=VM, method=method).tables["predictions"]
        np.testing.assert_allclose(t["prediction"], r[f"{key}_pred"], rtol=1e-6)
        np.testing.assert_allclose(t["variance"], r[f"{key}_var"], rtol=1e-6)
    s = gs.krige(d, "grade", NEW, model=VM, method="simple", mean=2.5).tables["predictions"]
    np.testing.assert_allclose(s["prediction"], r["sk_pred"], rtol=1e-6)
    np.testing.assert_allclose(s["variance"], r["sk_var"], rtol=1e-6)
    b = gs.krige(d, "grade", NEW, model=VM, block=(50, 40)).tables["predictions"]
    np.testing.assert_allclose(b["prediction"], r["block_pred"], rtol=1e-6)
    np.testing.assert_allclose(b["variance"], r["block_var"], rtol=1e-6)


def test_idw_and_cross_validation_match_gstat():
    r = ref()["krige"]
    d = csv("ore_grades")
    np.testing.assert_allclose(
        gs.idw(d, "grade", NEW).tables["predictions"]["prediction"], r["idw"], rtol=1e-8
    )
    cv = gs.cross_validate(d, "grade", model=VM)
    assert cv.values["mean_error"] == pytest.approx(r["cv_me"], rel=1e-6)
    assert cv.values["rmse"] == pytest.approx(r["cv_rmse"], rel=1e-6)
    assert cv.values["mean_squared_z"] == pytest.approx(r["cv_msz"], rel=1e-6)
    assert "mean_squared_z" not in gs.cross_validate(d, "grade", how="idw").values
    _both_languages(cv)


def test_geostat_inputs_grid_and_comparison(agg):
    d = csv("ore_grades")
    k = gs.krige(None, d.grade, None, d.x, d.y, model=VM)
    assert len(k.tables["predictions"]) == 1600
    k.plot()
    gs.idw(d, "grade").plot()
    gs.variogram(d, "grade").plot()
    gs.fit_variogram(gs.variogram(d, "grade")).plot()
    c = gs.compare_interpolators(d.iloc[:60], "grade", model=VM)
    assert len(c.tables["comparison"]) == 4 and c.values["best"]
    rows = gs.krige(d, "grade", [[100, 100]], model=gs.fit_variogram(gs.variogram(d, "grade")))
    assert rows.values["m"] == 1
    with pytest.raises(pm.DataProblem, match="Did you mean"):
        gs.variogram(d, "grdae")
    with pytest.raises(pm.DataProblem, match="psill"):
        gs.krige(d, "grade", NEW, model={"model": "exponential"})
    with pytest.raises(pm.DataProblem, match="fit_variogram"):
        gs.fit_variogram(d)
    with pytest.raises(pm.DataProblem, match="at least 5"):
        gs.variogram(d.iloc[:3], "grade")
    with pytest.raises(pm.DataProblem, match="block"):
        gs.krige(d, "grade", NEW, model=VM, block=(1, 2, 3))
    with pytest.raises(pm.DataProblem, match="x and y"):
        gs.krige(d, "grade", [[1, 2, 3]], model=VM)


def test_grade_tonnage(agg):
    g = np.array([0.5, 1.0, 2.0, 4.0])
    rep = gs.grade_tonnage(g, tonnage=[10, 10, 10, 10], cutoffs=[0, 1.5])
    t = rep.tables["grade_tonnage"]
    assert t["tonnage"].tolist() == [40, 20]
    assert t["mean_grade"].tolist() == pytest.approx([1.875, 3.0])
    assert rep.values["total_tonnage"] == 40
    gs.grade_tonnage(g).plot()


# --------------------------------------------------------------------------------------------------
# Signals (stats::acf, spec.pgram, waveslim, ObsPy)
# --------------------------------------------------------------------------------------------------


def test_spectrum_power_and_r_periodogram(agg):
    s = csv("signal").x.to_numpy()
    fs = 100
    r = ref()["specpgram"]
    per = sp.spectrum(s, fs, method="periodogram", window="boxcar")
    f = per.tables["spectrum"]
    i = int(f["psd"].idxmax())
    # SciPy's one-sided density = 2 x R's spec.pgram / fs, at the same frequency.
    assert f["frequency"].iloc[i] == pytest.approx(r["freq"] * fs)
    assert f["psd"].iloc[i] == pytest.approx(2 * r["spec"] / fs, rel=1e-10)
    w = sp.spectrum(s, fs)
    assert w.values["dominant_frequency"] == pytest.approx(5, abs=0.1)
    band = f[(f.frequency > 4.9) & (f.frequency < 5.1)]
    assert band["psd"].sum() * (f.frequency[1] - f.frequency[0]) == pytest.approx(2.0, rel=0.05)  # A^2 / 2
    w.plot()
    _both_languages(w)
    with pytest.raises(pm.DataProblem, match="Unknown window"):
        sp.spectrum(s, fs, window="nope")
    with pytest.raises(pm.DataProblem, match="segment"):
        sp.spectrum(s, fs, segment=4)


def test_filter_signal(agg):
    fs = 200
    t = np.arange(2000) / fs
    slow, fast = np.sin(2 * np.pi * 2 * t), 0.5 * np.sin(2 * np.pi * 50 * t)
    low = sp.filter_signal(slow + fast, fs, "lowpass", 10)
    np.testing.assert_allclose(low.values["filtered"][200:-200], slow[200:-200], atol=0.01)
    high = sp.filter_signal(slow + fast, fs, "highpass", 20).values["filtered"]
    np.testing.assert_allclose(high[200:-200], fast[200:-200], atol=0.01)
    stop = sp.filter_signal(slow + fast, fs, "bandstop", (40, 60)).values["filtered"]
    np.testing.assert_allclose(stop[200:-200], slow[200:-200], atol=0.02)
    sp.filter_signal(slow + fast, fs, "bandpass", (40, 60)).plot()
    with pytest.raises(pm.DataProblem, match="half the sampling"):
        sp.filter_signal(slow, fs, "lowpass", 150)
    with pytest.raises(pm.DataProblem, match="band filter"):
        sp.filter_signal(slow, fs, "bandpass", 10)
    with pytest.raises(pm.DataProblem, match="order"):
        sp.filter_signal(slow, fs, "lowpass", 10, order=20)


def test_autocorrelation_matches_r_acf(agg):
    s = csv("signal").x.to_numpy()[:200]
    rep = sp.signal_autocorrelation(s, max_lag=5)
    np.testing.assert_allclose(rep.tables["acf"]["acf"], ref()["acf"], rtol=1e-10)
    rep.plot()
    _both_languages(rep)
    trend = sp.signal_autocorrelation(np.arange(50.0), max_lag=3)
    assert trend.values["decorrelation_lag"] is None
    with pytest.raises(pm.DataProblem, match="constant"):
        sp.signal_autocorrelation(np.ones(20))


def test_snr():
    t = np.linspace(0, 1, 1000)
    clean = np.sin(2 * np.pi * 5 * t)
    noise = 0.1 * np.random.default_rng(1).normal(size=t.size)
    r = sp.snr(clean + noise, reference=clean)
    assert r.values["snr_db"] == pytest.approx(10 * np.log10(np.mean(clean**2) / np.var(noise)), rel=1e-9)
    r2 = sp.snr(clean, noise=noise)
    assert r2.values["snr_db"] > 15
    _both_languages(r2)
    with pytest.raises(pm.DataProblem, match="either"):
        sp.snr(clean)


def test_sta_lta_matches_obspy(agg):
    rng = np.random.default_rng(1)
    s = rng.normal(size=3000)
    s[1500:1600] += rng.normal(scale=10, size=100)
    rep = sp.sta_lta(s, 100, 1, 10)
    assert rep.values["n_events"] == 1
    assert 14.9 < rep.tables["events"]["start"].iloc[0] < 15.2
    # obspy.signal.trigger.classic_sta_lta(s, 100, 1000) at a few samples (ObsPy 1.4).
    ratio = rep.values["ratio"]
    assert ratio[998] == 0
    cs = np.concatenate([[0], np.cumsum(s**2)])
    i = 2000
    assert ratio[i] == pytest.approx(
        ((cs[i + 1] - cs[i + 1 - 100]) / 100) / ((cs[i + 1] - cs[i + 1 - 1000]) / 1000)
    )
    rep.plot()
    with pytest.raises(pm.DataProblem, match="sta window"):
        sp.sta_lta(s, 100, 10, 5)
    with pytest.raises(pm.DataProblem, match="larger than off"):
        sp.sta_lta(s, 100, on=1, off=2)
    tail = sp.sta_lta(np.concatenate([rng.normal(size=1500), 20 * rng.normal(size=100)]), 100, 1, 10)
    assert tail.values["n_events"] == 1


def test_haar_wavelet_matches_waveslim(agg):
    r = ref()["haar"]
    s = csv("signal256").x
    rep = sp.wavelet_energy(s, levels=3)
    np.testing.assert_allclose(rep.values["details"]["d1"][:4], r["d1"], rtol=1e-10)
    np.testing.assert_allclose(rep.tables["levels"]["energy"], r["energy"], rtol=1e-10)
    assert rep.tables["levels"]["share"].sum() == pytest.approx(1.0)
    rep.plot()
    _both_languages(rep)
    with pytest.raises(pm.DataProblem, match="levels"):
        sp.wavelet_energy(s, levels=20)


# --------------------------------------------------------------------------------------------------
# Uncertainty and reliability
# --------------------------------------------------------------------------------------------------


def test_latin_hypercube_stratifies():
    s = uq.latin_hypercube(
        {"a": (0, 1), "b": {"dist": "uniform", "low": 0, "high": 1}, "c": 3.0}, n=50, seed=1
    )
    strata = np.floor(s["b"] * 50).astype(int)
    assert sorted(strata) == list(range(50))
    assert (s["c"] == 3).all()
    tri = uq.latin_hypercube({"t": {"dist": "triangular", "low": 0, "mode": 1, "high": 3}}, n=2000, seed=2)
    assert tri["t"].mean() == pytest.approx(4 / 3, abs=0.01)
    ln = uq.latin_hypercube(
        {"x": {"dist": "lognormal", "mean": 10, "sd": 2}, "g": {"dist": "gumbel", "mean": 5, "sd": 1}},
        n=5000,
        seed=3,
    )
    assert ln["x"].mean() == pytest.approx(10, rel=0.01) and ln["x"].std() == pytest.approx(2, rel=0.03)
    assert ln["g"].mean() == pytest.approx(5, rel=0.01) and ln["g"].std() == pytest.approx(1, rel=0.03)
    for bad in ({"x": "a"}, {"x": {"dist": "weird"}}, {"x": {"dist": "uniform", "low": 2, "high": 1}}, {}):
        with pytest.raises(pm.DataProblem):
            uq.latin_hypercube(bad, n=20)
    with pytest.raises(pm.DataProblem, match="between 10"):
        uq.latin_hypercube({"x": (0, 1)}, n=5)


def test_propagate_taylor_is_gum_product_rule(agg):
    # GUM product rule: u(xy)^2 = y^2 u(x)^2 + x^2 u(y)^2.
    r = uq.propagate(lambda x, y: x * y, {"x": (10, 1), "y": (5, 0.5)}, method="taylor")
    assert r.values["mean"] == pytest.approx(50)
    assert r.values["sd"] == pytest.approx(np.sqrt(25 + 25), rel=1e-6)
    corr = uq.propagate(
        lambda x, y: x + y, {"x": (0, 1), "y": (0, 2)}, method="taylor", correlation=[[1, 0.5], [0.5, 1]]
    )
    assert corr.values["sd"] == pytest.approx(np.sqrt(1 + 4 + 2 * 0.5 * 2), rel=1e-6)
    s = uq.propagate(lambda x, y: x * y, {"x": (10, 1), "y": (5, 0.5)}, n=20000, seed=1, limit=60)
    assert s.values["sd"] == pytest.approx(7.07, rel=0.02)
    assert 0 < s.values["p_exceed"] < 0.2
    s.plot()
    r.plot()
    _both_languages(s)
    bend = uq.propagate(lambda x: np.exp(x), {"x": (0, 1)}, n=5000, seed=2)
    assert "Taylor" in bend.explain()
    c2 = uq.propagate(
        lambda x, y: x + y, {"x": (0, 1), "y": (0, 1)}, n=5000, seed=1, correlation=[[1, 0.9], [0.9, 1]]
    )
    assert c2.values["sd"] == pytest.approx(np.sqrt(3.8), rel=0.05)
    with pytest.raises(pm.DataProblem, match="symmetric"):
        uq.propagate(lambda x, y: x, {"x": (0, 1), "y": (0, 1)}, correlation=[[1, 0.2], [0.3, 1]])
    with pytest.raises(pm.DataProblem, match="NumPy"):
        uq.propagate(lambda x: [1, 2, 3], {"x": (0, 1)}, n=20)
    with pytest.raises(pm.DataProblem, match="input names"):
        uq.propagate(lambda z: z, {"x": (0, 1)}, n=20)
    with pytest.raises(pm.DataProblem, match="division"):
        uq.propagate(lambda x: 1 / (x - x), {"x": (0, 1)}, n=20)


def test_sobol_ishigami():
    # Ishigami (a=7, b=0.1): S1 = 0.3139, 0.4424, 0; ST = 0.5576, 0.4424, 0.2437 (Saltelli et al., 2008).
    def f(x1, x2, x3):
        return np.sin(x1) + 7 * np.sin(x2) ** 2 + 0.1 * x3**4 * np.sin(x1)

    u = {"dist": "uniform", "low": -np.pi, "high": np.pi}
    rep = uq.sobol_indices(
        lambda x1, x2, x3, k: f(x1, x2, x3) * k, {"x1": u, "x2": u, "x3": u, "k": 1.0}, n=2**14, seed=3
    )
    t = rep.tables["indices"].set_index("input")
    assert t.loc["x1", "S1"] == pytest.approx(0.3139, abs=0.02)
    assert t.loc["x2", "S1"] == pytest.approx(0.4424, abs=0.02)
    assert t.loc["x3", "S1"] == pytest.approx(0.0, abs=0.02)
    assert t.loc["x1", "ST"] == pytest.approx(0.5576, abs=0.02)
    assert t.loc["x3", "ST"] == pytest.approx(0.2437, abs=0.02)
    _both_languages(rep)
    with pytest.raises(pm.DataProblem, match="two uncertain"):
        uq.sobol_indices(f, {"x1": u, "x2": 1.0, "x3": 1.0}, n=64)
    with pytest.raises(pm.DataProblem, match="does not vary"):
        uq.sobol_indices(lambda a, b: 0 * a, {"a": u, "b": u}, n=64)


def test_stress_strength_closed_forms():
    # Normal: beta = (100 - 70) / sqrt(10^2 + 15^2) = 1.664, pf = 0.0480.
    n = uq.stress_strength((100, 10), (70, 15))
    assert n.values["beta"] == pytest.approx(30 / np.sqrt(325))
    assert n.values["p_failure"] == pytest.approx(stats.norm.sf(30 / np.sqrt(325)))
    assert n.values["safety_factor"] == pytest.approx(100 / 70)
    ln = uq.stress_strength(
        {"dist": "lognormal", "mean": 100, "sd": 10}, {"dist": "lognormal", "mean": 70, "sd": 15}
    )
    rng = np.random.default_rng(1)
    r = rng.lognormal(np.log(100 / np.sqrt(1.01)), np.sqrt(np.log(1.01)), 400000)
    s = rng.lognormal(np.log(70 / np.sqrt(1 + (15 / 70) ** 2)), np.sqrt(np.log(1 + (15 / 70) ** 2)), 400000)
    assert ln.values["p_failure"] == pytest.approx(np.mean(s > r), abs=0.002)
    mixed = uq.stress_strength({"dist": "gumbel", "mean": 100, "sd": 10}, (70, 15))
    assert mixed.values["method"] == "numerical" and 0 < mixed.values["p_failure"] < 0.1
    data = uq.stress_strength(rng.normal(100, 10, 5000), rng.normal(70, 15, 5000))
    assert data.values["p_failure"] == pytest.approx(0.048, abs=0.01)
    _both_languages(n)


def test_form_textbook_examples():
    lin = uq.form(lambda R, S: R - S, {"R": (100, 10), "S": (70, 15)})  # noqa: N803
    assert lin.values["beta"] == pytest.approx(30 / np.sqrt(325), rel=1e-8)
    # Haldar & Mahadevan (2000): g = Y Z - M, Y~N(40,5), Z~N(50,2.5), M~N(1000,200): beta = 3.049.
    hm = uq.form(lambda Y, Z, M: Y * Z - M, {"Y": (40, 5), "Z": (50, 2.5), "M": (1000, 200)})  # noqa: N803
    assert hm.values["beta"] == pytest.approx(3.049, abs=1e-3)
    # Lognormal R and S: FORM equals the exact lognormal index.
    lg = uq.form(
        lambda R, S: R - S,
        {"R": {"dist": "lognormal", "mean": 100, "sd": 10}, "S": {"dist": "lognormal", "mean": 70, "sd": 15}},
    )  # noqa: N803
    ss = uq.stress_strength(
        {"dist": "lognormal", "mean": 100, "sd": 10}, {"dist": "lognormal", "mean": 70, "sd": 15}
    )
    assert lg.values["beta"] == pytest.approx(ss.values["beta"], rel=1e-6)
    # x1^3 + x2^3 = 18: HL-RF oscillates; the constrained search finds beta = 2.226 (grid check).
    cub = uq.form(lambda x1, x2: x1**3 + x2**3 - 18, {"x1": (10, 5), "x2": (9.9, 5)})
    assert cub.values["beta"] == pytest.approx(2.226, abs=1e-3) and cub.values["converged"]
    _both_languages(hm)
    with pytest.raises(pm.DataProblem, match="does not change"):
        uq.form(lambda a: 0 * a + 1, {"a": (0, 1)})
    with pytest.raises(pm.DataProblem, match="uncertain"):
        uq.form(lambda a: a, {"a": 1.0})


def test_fault_tree():
    tree = ("or", "A", ("and", "B", "C"), ("vote", 2, "D", "E", "F"))
    p = {"A": 0.01, "B": 0.1, "C": 0.2, "D": 0.1, "E": 0.1, "F": 0.1}
    rep = uq.fault_tree(tree, p)
    vote = 3 * 0.1**2 * 0.9 + 0.1**3
    assert rep.values["p_top"] == pytest.approx(1 - 0.99 * (1 - 0.02) * (1 - vote))
    cuts = set(rep.tables["cut_sets"]["cut_set"])
    assert cuts == {"A", "B + C", "D + E", "D + F", "E + F"}
    imp = rep.tables["importance"].set_index("event")
    # Birnbaum of A = P(top | A) - P(top | not A) = 1 - P(rest of the tree) = 0.98 (1 - vote).
    assert imp.loc["A", "birnbaum"] == pytest.approx(0.98 * (1 - vote))
    rep2 = uq.fault_tree(("and", "X", ("or", "X", "Y")), {"X": 0.1, "Y": 0.5})  # repeated event: exact
    assert rep2.values["p_top"] == pytest.approx(0.1)
    assert set(rep2.tables["cut_sets"]["cut_set"]) == {"X"}
    _both_languages(rep)
    with pytest.raises(pm.DataProblem, match="missing"):
        uq.fault_tree(("or", "A", "B"), {"A": 0.1})
    with pytest.raises(pm.DataProblem, match="between 0 and 1"):
        uq.fault_tree(("or", "A", "B"), {"A": 0.1, "B": 2})
    with pytest.raises(pm.DataProblem, match="Gates"):
        uq.fault_tree(("xor", "A", "B"), {"A": 0.1, "B": 0.2})


def test_theis_well_function_table():
    # Standard W(u) table values (Kruseman & de Ridder, 1994, Annex 3.1).
    np.testing.assert_allclose(special.exp1([0.01, 0.1, 1.0]), [4.0379, 1.8229, 0.2194], atol=1e-4)


def test_leave_one_out_shortcut_equals_refitting():
    d = csv("ore_grades")
    xs, ys, zs = gs._xyz(d, "grade", "x", "y")
    vm = gs._model_of(None, xs, ys, zs)
    for method in ("ordinary", "universal"):
        fast = gs._loo_fast(xs, ys, zs, vm, method)
        for i in (0, 57, 149):
            keep = np.arange(zs.size) != i
            p, v = gs._krige_core(
                xs[keep], ys[keep], zs[keep], xs[i : i + 1], ys[i : i + 1], vm, method, None, None
            )
            assert fast["predicted"].iloc[i] == pytest.approx(p[0], abs=1e-10)
            assert fast["variance"].iloc[i] == pytest.approx(v[0], abs=1e-10)
