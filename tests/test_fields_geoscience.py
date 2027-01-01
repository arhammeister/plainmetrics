"""0.5.0 geology and geophysics modules.

R numbers: tests/data/fieldgeo/r_reference.json (circular, vegan, loglin, quantile/mad).
mplstereonet and composition_stats numbers are written in with their source; the rest are
closed forms, published values or exact synthetic data.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import plainmetrics as pm
from plainmetrics import circular as ci
from plainmetrics import compositional as co
from plainmetrics import geochem as gc
from plainmetrics import geophysics as gp
from plainmetrics import hazard as hz
from plainmetrics import hydrogeology as hg
from plainmetrics import inversion as inv
from plainmetrics import orientation as ori
from plainmetrics import sediment as se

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
# Circular statistics (R circular)
# --------------------------------------------------------------------------------------------------


def test_circular_stats_match_r(agg):
    r = ref()["circular"]
    a = csv("circ_a").a
    rep = ci.circular_stats(a)
    assert rep.values["mean_direction"] == pytest.approx(r["mean"], rel=1e-10)
    assert rep.values["mean_resultant_length"] == pytest.approx(r["rho"], rel=1e-10)
    assert rep.values["circular_sd"] == pytest.approx(r["sd"], rel=1e-10)
    assert rep.values["kappa"] == pytest.approx(r["kappa"], rel=1e-10)
    assert ci.circular_stats(csv("circ_u").u).values["p_value"] == pytest.approx(r["rayleigh_u"], rel=1e-10)
    assert rep.values["ci_lower"] < rep.values["mean_direction"] < rep.values["ci_upper"]
    rep.plot()
    _both(rep)
    # 350 and 10 degrees average to north.
    assert ci.circular_stats([350, 10]).values["mean_direction"] == pytest.approx(0, abs=1e-9)
    ax = ci.circular_stats([170, 10, 5, 175], axial=True)
    assert min(ax.values["mean_direction"], 180 - ax.values["mean_direction"]) < 1
    ax.plot()
    rad = ci.circular_stats(np.deg2rad(a), unit="radians")
    assert rad.values["mean_direction"] == pytest.approx(np.deg2rad(r["mean"]))
    tight = ci.circular_stats([10, 11, 12, 9, 10, 10.5])
    assert "ci_half_width" in tight.values
    with pytest.raises(pm.DataProblem, match="unit"):
        ci.circular_stats(a, unit="grads")


def test_kuiper_and_watson_williams_match_r():
    r = ref()["circular"]
    assert ci.kuiper_test(csv("circ_a").a).values["V_star"] == pytest.approx(r["kuiper_a"], rel=1e-10)
    ku = ci.kuiper_test(csv("circ_u").u)
    assert ku.values["V_star"] == pytest.approx(r["kuiper_u"], rel=1e-10)
    assert ku.values["p_value"] > 0.15  # R: "P-value > 0.15"
    ww = ci.watson_williams(csv("circ_a").a, csv("circ_b").b, labels=["A", "B"])
    assert ww.values["F"] == pytest.approx(r["ww_f"], rel=1e-10)
    assert ww.values["p_value"] == pytest.approx(r["ww_p"], rel=1e-10)
    _both(ww)
    _both(ku)
    with pytest.raises(pm.DataProblem, match="two groups"):
        ci.watson_williams([1, 2, 3])


# --------------------------------------------------------------------------------------------------
# Orientation (mplstereonet 0.6)
# --------------------------------------------------------------------------------------------------


def test_orientation_fisher_matches_mplstereonet(agg):
    strikes = [120, 125, 118, 130, 122, 127, 115, 124]
    dips = [40, 45, 38, 50, 42, 47, 36, 44]
    rep = ori.orientation_stats(strikes, dips)
    # mplstereonet.find_fisher_stats on the poles: mean (47.3404 plunge, 33.0042 bearing),
    # R/N = 0.9956329, alpha95 = 3.922773, kappa = 200.36053.
    assert rep.values["mean_plunge"] == pytest.approx(47.34041338716285)
    assert rep.values["mean_trend"] == pytest.approx(33.00418187515045)
    assert rep.values["R"] / 8 == pytest.approx(0.9956328723974264)
    assert rep.values["alpha95"] == pytest.approx(3.922773334640293)
    assert rep.values["k"] == pytest.approx(200.36052976431156)
    assert rep.values["mean_strike"] == pytest.approx(123.00418, abs=1e-4)
    rep.plot()
    _both(rep)
    dd = ori.orientation_stats(np.array(strikes) + 90, dips, convention="dip_direction")
    assert dd.values["mean_trend"] == pytest.approx(rep.values["mean_trend"])


def test_orientation_girdle_finds_fold_axis(agg):
    rng = np.random.default_rng(1)
    axis = ori.to_vectors([30], [20])[0]
    u1 = np.cross(axis, [0, 0, 1])
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(axis, u1)
    poles = np.array([np.cos(a) * u1 + np.sin(a) * u2 for a in rng.uniform(0.3, 2.8, 30)])
    poles += rng.normal(scale=0.03, size=poles.shape)
    t, p = ori._to_trend_plunge(poles)
    planes = ori.pole_to_plane(t, p)
    rep = ori.orientation_stats(planes.strike, planes.dip)
    assert rep.values["girdle_axis_trend"] == pytest.approx(30, abs=1.5)
    assert rep.values["girdle_axis_plunge"] == pytest.approx(20, abs=1.5)
    assert rep.values["woodcock_K"] < 1
    # mplstereonet.eigenvectors on the same planes: (68.961, 187.610), (7.331, 297.150), (19.607, 29.777).
    eig = rep.tables["eigen"]
    np.testing.assert_allclose(eig["plunge"], [68.96091877, 7.33103097, 19.60674104], atol=1e-6)
    np.testing.assert_allclose(eig["trend"], [187.60977699, 297.15019078, 29.77689027], atol=1e-6)
    assert "girdle" in rep.explain()
    rep.plot()
    lines = ori.orientation_stats([30, 32, 28, 31], [20, 22, 19, 21], kind="lines")
    assert lines.values["mean_trend"] == pytest.approx(30.2, abs=0.5)
    back = ori.pole_to_plane(*ori.plane_to_pole([120], [40]).iloc[0])
    assert back.iloc[0]["strike"] == pytest.approx(120) and back.iloc[0]["dip"] == pytest.approx(40)
    with pytest.raises(pm.DataProblem, match="between 0 and 90"):
        ori.plane_to_pole([10], [100])
    with pytest.raises(pm.DataProblem, match="at least 3"):
        ori.orientation_stats([1, 2], [3, 4])
    with pytest.raises(pm.DataProblem, match="Plunges"):
        ori.orientation_stats([1, 2, 3], [3, 4, 95], kind="lines")


# --------------------------------------------------------------------------------------------------
# Compositional data
# --------------------------------------------------------------------------------------------------


def test_logratio_transforms(agg):
    rng = np.random.default_rng(3)
    x = rng.dirichlet([4, 3, 2, 1], 20)
    lx = np.log(x)
    np.testing.assert_allclose(co.clr(x), lx - lx.mean(axis=1, keepdims=True))
    np.testing.assert_allclose(co.alr(x), np.log(x[:, :3] / x[:, [3]]))
    z = co.ilr(x)
    # Pivot coordinate 1 (Filzmoser et al.): sqrt(3/4) ln(x1 / gmean(x2, x3, x4)).
    np.testing.assert_allclose(z[:, 0], np.sqrt(3 / 4) * np.log(x[:, 0] / np.exp(lx[:, 1:].mean(axis=1))))
    # Isometry: Euclidean distances on ilr equal those on clr (the Aitchison distance).
    c = co.clr(x)
    assert np.linalg.norm(z[0] - z[1]) == pytest.approx(np.linalg.norm(c[0] - c[1]))
    np.testing.assert_allclose(co.ilr_inverse(z), x)
    d = pd.DataFrame(x * 100, columns=["SiO2", "Al2O3", "FeO", "MgO"])
    assert list(co.closure(d).sum(axis=1).round(12)) == [1.0] * 20
    assert list(co.clr(d).columns)[0] == "clr_SiO2"
    assert co.alr(d, denominator="SiO2").shape == (20, 3)
    assert co.ilr_inverse(co.ilr(d), parts=list(d.columns)).shape == (20, 4)
    rep = co.compositional_summary(d)
    g = np.exp(lx.mean(axis=0))
    np.testing.assert_allclose(rep.tables["centre"]["centre_percent"], 100 * g / g.sum())
    assert rep.tables["pca_variance"]["share"].sum() == pytest.approx(1)
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="zeros"):
        co.clr([[1, 0, 2]])
    replaced = co.clr([[1, 0, 2], [1, 1, 1]], zeros="replace")
    assert np.isfinite(replaced).all()
    with pytest.raises(pm.DataProblem, match="negative"):
        co.clr([[1, -1, 2]])


def test_ternary_and_folk(agg):
    t = co.ternary(pd.DataFrame({"Q": [100, 0, 0, 1], "F": [0, 100, 0, 1], "R": [0, 0, 100, 1]}))
    c = t.tables["coordinates"]
    assert (c["x"].iloc[0], c["y"].iloc[0]) == pytest.approx((0.5, np.sqrt(3) / 2))
    assert (c["x"].iloc[1], c["y"].iloc[1]) == pytest.approx((0, 0))
    assert (c["x"].iloc[2], c["y"].iloc[2]) == pytest.approx((1, 0))
    t.plot()
    with pytest.raises(pm.DataProblem, match="exactly 3"):
        co.ternary([[1, 2, 3, 4]])
    f = co.folk_sandstone([96, 80, 80, 60, 60, 60, 60], [2, 15, 5, 35, 25, 15, 5], [2, 5, 15, 5, 15, 25, 35])
    assert f.values["classes"] == [
        "quartzarenite",
        "subarkose",
        "sublitharenite",
        "arkose",
        "lithic arkose",
        "feldspathic litharenite",
        "litharenite",
    ]
    _both(f)


# --------------------------------------------------------------------------------------------------
# Sediments, stratigraphy, diversity
# --------------------------------------------------------------------------------------------------


def test_grain_size_normal_in_phi(agg):
    phi = np.arange(-1, 5.0001, 0.05)
    w = np.diff(np.concatenate([[0], stats.norm.cdf(phi, 2, 0.6)]))
    rep = se.grain_size(phi, w, unit="phi")
    # For a normal distribution in phi (Folk & Ward 1957): mean = mu, sorting = 0.9985 sigma,
    # skewness = 0, kurtosis = 1.00; moments: sd = sigma, kurtosis = 3.
    z84, z95, z75 = stats.norm.ppf([0.84, 0.95, 0.75])
    assert rep.values["mean"] == pytest.approx(2, abs=0.005)
    assert rep.values["sorting"] == pytest.approx(0.6 * (2 * z84 / 4 + 2 * z95 / 6.6), abs=0.002)
    assert rep.values["skewness"] == pytest.approx(0, abs=0.005)
    assert rep.values["kurtosis"] == pytest.approx((2 * z95) / (2.44 * 2 * z75), abs=0.005)
    assert rep.values["moment_sd"] == pytest.approx(0.6, abs=0.002)
    assert rep.values["moment_kurtosis"] == pytest.approx(3, abs=0.01)
    assert "fine sand" in rep.explain() or "medium sand" in rep.explain()
    mm = se.grain_size(2.0 ** (-phi), w)
    assert mm.values["mean"] == pytest.approx(rep.values["mean"])
    um = se.grain_size(1000 * 2.0 ** (-phi), w, unit="um")
    assert um.values["sorting"] == pytest.approx(rep.values["sorting"])
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="above 0"):
        se.grain_size([0, 1, 2], [1, 1, 1])


def test_markov_facies_match_loglin():
    r = ref()["markov"]
    emb = se.markov_facies(list("ABCABCABACBCABCACBABCBACABCABCBACABACBCABCAB"))
    assert emb.values["embedded"] is True and emb.values["df"] == 1  # (m - 1)^2 - m (Davis, 2002)
    # R's loglin stops at eps; ours iterates to convergence, so agree to 1e-4.
    assert [emb.values["chi2"], emb.values["g2"]] == pytest.approx(r["emb"], rel=1e-4)
    ordi = se.markov_facies(list("AABBBCAACCBABBACCCABABBCCAAABCCBBAACABCAACBBC"))
    assert ordi.values["df"] == 4
    assert [ordi.values["chi2"], ordi.values["g2"]] == pytest.approx(r["ord"], rel=1e-10)
    _both(emb)
    with pytest.raises(pm.DataProblem, match="embedded=True"):
        se.markov_facies(list("AABBCCABCA"), embedded=True)
    with pytest.raises(pm.DataProblem, match="at least 5"):
        se.markov_facies(["A", "B"])


def test_diversity_matches_vegan():
    r = ref()["diversity"]
    rep = se.diversity(
        {"a": 25, "b": 10, "c": 8, "d": 5, "e": 3, "f": 2, "g": 1, "h": 1, "i": 0}, rarefy_to=50
    )
    assert rep.values["shannon"] == pytest.approx(r["shannon"], rel=1e-12)
    assert rep.values["simpson"] == pytest.approx(r["simpson"], rel=1e-12)
    assert rep.values["inverse_simpson"] == pytest.approx(r["inv"], rel=1e-12)
    assert rep.values["fisher_alpha"] == pytest.approx(r["fisher"], rel=1e-5)
    assert rep.values["rarefied"] == pytest.approx(r["rare"], rel=1e-10)
    assert rep.values["rarefied_se"] == pytest.approx(r["rare_se"], rel=1e-8)
    assert list(rep.tables["species"]["species"]) == list("abcdefgh")
    _both(rep)
    with pytest.raises(pm.DataProblem, match="whole numbers"):
        se.diversity([1.5, 2])


# --------------------------------------------------------------------------------------------------
# Geochemistry and geochronology
# --------------------------------------------------------------------------------------------------


def test_anomaly_thresholds_match_r(agg):
    rep = gc.anomaly_threshold(csv("geochem").v, unit="ppm")
    np.testing.assert_allclose(rep.tables["thresholds"]["threshold"], ref()["thresholds"], rtol=1e-10)
    rep.plot()
    _both(rep)
    raw = gc.anomaly_threshold(csv("geochem").v, log=False)
    assert raw.tables["thresholds"]["threshold"].iloc[3] == pytest.approx(ref()["thresholds"][3])


def test_pollution_and_point_count():
    rep = gc.pollution_indices([20, 40, 120], 20, [5, 5, 6], 8)
    t = rep.tables["samples"]
    np.testing.assert_allclose(t["igeo"], np.log2(np.array([20, 40, 120]) / 30))
    assert t["igeo_class"].tolist() == [0, 1, 2]
    np.testing.assert_allclose(t["enrichment_factor"], [1.6, 3.2, 8.0])
    _both(rep)
    pc = gc.point_count({"quartz": 120, "feldspar": 60, "lithics": 20})
    p = pc.tables["percentages"].set_index("mineral")
    assert [p.loc["quartz", "lower"] / 100, p.loc["quartz", "upper"] / 100] == pytest.approx(
        [0.5285357, 0.6684537], abs=1e-7
    )
    assert p.loc["quartz", "two_sigma"] == pytest.approx(2 * np.sqrt(60 * 40 / 200))
    _both(pc)


def test_weighted_mean_and_mswd():
    v = np.array([100.1, 100.5, 99.8, 100.3, 100.9])
    e = np.array([0.3, 0.4, 0.3, 0.5, 0.6])
    rep = gc.weighted_mean(v, e)
    w = 1 / e**2
    m = np.sum(w * v) / w.sum()
    assert rep.values["mean"] == pytest.approx(m)
    assert rep.values["se"] == pytest.approx(1 / np.sqrt(w.sum()))
    assert rep.values["mswd"] == pytest.approx(np.sum(w * (v - m) ** 2) / 4)
    assert rep.values["mswd_range"][1] == pytest.approx(1 + 2 * np.sqrt(2 / 4))
    two = gc.weighted_mean(v, 2 * e, sigma=2)
    assert two.values["mean"] == pytest.approx(m)
    wide = gc.weighted_mean([100, 110, 90], [0.1, 0.1, 0.1])
    assert wide.values["se_inflated"] > wide.values["se"] and "widened" in wide.explain()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="sigma"):
        gc.weighted_mean(v, e, sigma=3)


def test_york_fit_pearson_york_data(agg):
    # Pearson (1901) data with York (1966) weights: b = -0.48053, a = 5.47991 (York et al., 2004);
    # standard errors agree with SciPy ODR (unscaled covariance): 0.057985 and 0.294971.
    x = np.array([0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4])
    y = np.array([5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5])
    wx = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1])
    wy = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500])
    rep = gc.york_fit(x, 1 / np.sqrt(wx), y, 1 / np.sqrt(wy))
    assert rep.values["slope"] == pytest.approx(-0.480533, abs=1e-6)
    assert rep.values["intercept"] == pytest.approx(5.479910, abs=1e-6)
    assert rep.values["slope_se"] == pytest.approx(0.0579850, rel=1e-5)
    assert rep.values["intercept_se"] == pytest.approx(0.2949707, rel=1e-5)
    corr = gc.york_fit(x, 1 / np.sqrt(wx), y, 1 / np.sqrt(wy), r=0.2)
    assert corr.values["slope"] != rep.values["slope"]
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="between -1 and 1"):
        gc.york_fit(x, 1 / np.sqrt(wx), y, 1 / np.sqrt(wy), r=1)


# --------------------------------------------------------------------------------------------------
# Hydrogeology
# --------------------------------------------------------------------------------------------------


def test_pumping_test_recovers_theis(agg):
    t = np.geomspace(0.001, 1, 20)
    s = hg.theis_drawdown(t, 500, 30, 400, 1.7e-4)
    rep = hg.pumping_test(t, s, 500, 30)
    assert rep.values["T_theis"] == pytest.approx(400, rel=1e-6)
    assert rep.values["S_theis"] == pytest.approx(1.7e-4, rel=1e-6)
    assert rep.values["T_cj"] == pytest.approx(400, rel=0.01)
    rep.plot()
    _both(rep)
    early = hg.pumping_test(
        np.geomspace(1e-5, 1e-3, 10),
        hg.theis_drawdown(np.geomspace(1e-5, 1e-3, 10), 500, 30, 400, 1.7e-4),
        500,
        30,
        method="cooper-jacob",
    )
    assert "not yet valid" in early.explain()


def test_water_chemistry(agg):
    d = pd.DataFrame(
        {
            "Ca": [80, 20],
            "Mg": [15, 10],
            "Na": [20, 250],
            "K": [3, 8],
            "HCO3": [300, 250],
            "Cl": [30, 300],
            "SO4": [25, 40],
        }
    )
    rep = hg.water_chemistry(d)
    t = rep.tables["samples"]
    assert t["ca"].iloc[0] == pytest.approx(80 / (40.078 / 2))
    assert t["water_type"].tolist() == ["Ca-HCO3", "Na-Cl"]
    assert (t["charge_balance_error"].abs() < 5).all()
    meq = hg.water_chemistry(t[["ca", "mg", "na", "k", "hco3", "co3", "cl", "so4"]], unit="meq/L")
    np.testing.assert_allclose(meq.tables["samples"]["Ca%"], t["Ca%"])
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="Missing column"):
        hg.water_chemistry(d.drop(columns="Cl"))


# --------------------------------------------------------------------------------------------------
# Hazards
# --------------------------------------------------------------------------------------------------


def test_b_value_and_recurrence(agg):
    rng = np.random.default_rng(9)
    m = np.round(1.95 + rng.exponential(1 / np.log(10), 5000), 1)
    rep = hz.b_value(m, mc=2.0, years=10)
    sel = m[m >= 2.0 - 1e-9]
    b = np.log10(np.e) / (sel.mean() - 1.95)
    assert rep.values["b"] == pytest.approx(b)
    assert rep.values["b"] == pytest.approx(1.0, abs=0.04)
    assert rep.values["b_se"] == pytest.approx(
        2.30 * b**2 * np.sqrt(np.sum((sel - sel.mean()) ** 2) / (sel.size * (sel.size - 1)))
    )
    auto = hz.b_value(m)
    assert auto.values["mc"] == pytest.approx(2.2)
    rep.plot()
    _both(rep)
    r = hz.recurrence(probability_target=0.10, window=50)
    assert r.values["return_period"] == pytest.approx(474.56, abs=0.01)
    assert hz.recurrence(100, 50).values["probability"] == pytest.approx(1 - np.exp(-0.5))
    _both(r)
    with pytest.raises(pm.DataProblem, match="either"):
        hz.recurrence()
    with pytest.raises(pm.DataProblem, match="at least 10"):
        hz.b_value(m, mc=9)


def test_omori_recovers_simulated_parameters(agg):
    rng = np.random.default_rng(9)
    k, c, p, tmax = 100, 0.05, 1.1, 30
    lam_max = k / c**p
    t, ev = 0.0, []
    while True:
        t += rng.exponential(1 / lam_max)
        if t > tmax:
            break
        if rng.random() < (k / (t + c) ** p) / lam_max:
            ev.append(t)
    rep = hz.omori(ev, end=tmax)
    assert abs(rep.values["p"] - p) < 3 * rep.values["p_se"]
    assert abs(rep.values["c"] - c) < 3 * rep.values["c_se"]
    rep.plot()
    _both(rep)


def test_psha_closed_form(agg):
    # With no scatter and a constant 0.1 g at every magnitude, the rate above 0.05 g is the zone rate.
    def gmpe(m, r):
        return np.log(0.1) + 0 * m + 0 * r, 0 * m

    rep = hz.psha(0.2, 1.0, 5, 7, [10, 20], gmpe, levels=[0.05, 0.2])
    assert rep.tables["hazard_curve"]["yearly_rate"].tolist() == pytest.approx([0.2, 0.0])

    def gm2(m, r):
        return -3.5 + 0.8 * m - 1.1 * np.log(r + 10), 0.6 + 0 * m

    real = hz.psha(0.5, 1.0, 4.5, 7.5, np.linspace(10, 100, 10), gm2)
    assert real.values["level_2475"] > real.values["level_475"]
    real.plot()
    _both(real)


def test_slope_stability(agg):
    b = np.deg2rad(30)
    fs = (10 + (19 * 3 * np.cos(b) ** 2 - 0.3 * 9.81 * 3 * np.cos(b) ** 2) * np.tan(np.deg2rad(30))) / (
        19 * 3 * np.sin(b) * np.cos(b)
    )
    det = hz.slope_stability(10, 30, 19, 3, 30, 0.3)
    assert det.values["fs_mean"] == pytest.approx(fs)
    unc = hz.slope_stability((10, 2), (30, 3), 19, (3, 0.3), (30, 1.5), 0.3)
    assert unc.values["p_failure"] == pytest.approx(unc.values["p_failure_form"], abs=0.01)
    unc.plot()
    _both(unc)


# --------------------------------------------------------------------------------------------------
# Inversion and geophysics
# --------------------------------------------------------------------------------------------------


def test_linear_inversion(agg):
    rng = np.random.default_rng(1)
    g = rng.normal(size=(30, 10))
    d = g @ rng.normal(size=10) + rng.normal(scale=0.1, size=30)
    ls = inv.linear_inversion(g, d, sigma=0.1)
    assert ls.values["alpha"] == 0
    np.testing.assert_allclose(ls.values["model"], np.linalg.lstsq(g, d, rcond=None)[0])
    np.testing.assert_allclose(ls.values["resolution"], 1, atol=1e-10)
    np.testing.assert_allclose(ls.values["model_sd"], 0.1 * np.sqrt(np.diag(np.linalg.inv(g.T @ g))))
    np.testing.assert_allclose(ls.values["model_sd_mc"], ls.values["model_sd"], rtol=0.3)
    g2 = rng.normal(size=(8, 20))
    lmat = inv.roughening_matrix(20, 2)
    ref_m = np.linalg.solve(g2.T @ g2 + 0.25 * lmat.T @ lmat, g2.T @ (g2 @ np.ones(20)))
    np.testing.assert_allclose(
        inv.linear_inversion(g2, g2 @ np.ones(20), alpha=0.5, order=2).values["model"], ref_m
    )
    auto = inv.linear_inversion(g2, g2 @ np.ones(20), order=1)
    assert auto.values["alpha"] > 0 and (auto.values["resolution"] < 1).any()
    auto.plot()
    _both(auto)
    with pytest.raises(pm.DataProblem, match="order"):
        inv.roughening_matrix(5, 3)
    with pytest.raises(pm.DataProblem, match="rows"):
        inv.linear_inversion(g, d[:5])


def _point_mass(n=128, dx=10.0, z=100.0):
    x = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(x, x)
    return xx, yy, lambda depth: depth / (xx**2 + yy**2 + depth**2) ** 1.5


def test_upward_continuation_and_spectral_depth(agg):
    _, _, field = _point_mass()
    up = gp.upward_continuation(field(100), 10.0, 50, pad=False)
    assert np.max(np.abs(up.values["grid"] - field(150))) / field(150).max() < 0.02  # exact field 50 higher
    up.plot()
    gp.upward_continuation(field(100), (10.0, 10.0), 50).plot()
    sd = gp.spectral_depth(field(100), 10.0)
    assert sd.values["depth"] == pytest.approx(100, rel=0.01)
    sd.plot()
    _both(sd)
    with pytest.raises(pm.DataProblem, match="8 x 8"):
        gp.upward_continuation(np.ones((3, 3)), 1, 1)


def test_euler_and_regional_residual(agg):
    xs = np.arange(-500, 501, 5.0)
    t = 80 / ((xs - 30) ** 2 + 80**2)  # horizontal cylinder (gravity, N = 1)
    dz = -(((xs - 30) ** 2 - 80**2) / ((xs - 30) ** 2 + 80**2) ** 2)
    exact = gp.euler_deconvolution(xs, t, vertical_gradient=dz, structural_index=1)
    assert exact.values["x0"] == pytest.approx(30, abs=0.5)
    assert exact.values["depth"] == pytest.approx(80, abs=0.5)
    est = gp.euler_deconvolution(xs, t, structural_index=1)
    assert est.values["x0"] == pytest.approx(30, abs=2) and est.values["depth"] == pytest.approx(80, abs=5)
    est.plot()
    _both(est)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 100, 60), rng.uniform(0, 100, 60)
    plane = 2 + 0.1 * x - 0.05 * y
    rr = gp.regional_residual(x, y, plane + np.exp(-((x - 50) ** 2 + (y - 50) ** 2) / 50))
    assert rr.values["regional_share"] > 0.95
    exact_plane = gp.regional_residual(x, y, plane)
    np.testing.assert_allclose(exact_plane.tables["stations"]["residual"], 0, atol=1e-10)
    rr.plot()
    with pytest.raises(pm.DataProblem, match="degree"):
        gp.regional_residual(x, y, plane, degree=9)


def test_resistivity(agg):
    w = gp.apparent_resistivity([0.1], [0.5], "wenner", [10])
    assert w.values["apparent_resistivity"][0] == pytest.approx(2 * np.pi * 10 * 0.2)
    s = gp.apparent_resistivity([0.1], [0.5], "schlumberger", [10], mn=[2])
    assert s.values["K"][0] == pytest.approx(np.pi * (100 - 1) / 2)
    dd = gp.apparent_resistivity([0.1], [0.5], "dipole-dipole", [5], n=[2])
    assert dd.values["K"][0] == pytest.approx(np.pi * 5 * 2 * 3 * 4)
    assert gp.apparent_resistivity([1], [1], "pole-dipole", [5], n=[1]).values["K"][0] == pytest.approx(
        2 * np.pi * 5 * 2
    )
    assert gp.apparent_resistivity([1], [1], "pole-pole", [5]).values["K"][0] == pytest.approx(2 * np.pi * 5)
    _both(w)
    with pytest.raises(pm.DataProblem, match="mn="):
        gp.apparent_resistivity([1], [1], "schlumberger", [5])
    with pytest.raises(pm.DataProblem, match="n="):
        gp.apparent_resistivity([1], [1], "dipole-dipole", [5])
    # Two-layer limits: very short spacing -> rho1, very long -> rho2.
    lim = gp._two_layer(np.array([1e-3, 1e5]), 50, 500, 8, "wenner")
    assert lim == pytest.approx([50, 500], rel=1e-3)
    spacing = np.geomspace(1, 300, 25)
    for array, (r1, r2, h) in (("schlumberger", (50, 500, 8)), ("wenner", (100, 20, 5))):
        fit = gp.resistivity_sounding(spacing, gp._two_layer(spacing, r1, r2, h, array), array)
        assert (fit.values["rho1"], fit.values["rho2"], fit.values["thickness"]) == pytest.approx(
            (r1, r2, h), rel=1e-6
        )
    fit.plot()
    _both(fit)


def test_refraction_and_location(agg):
    off = np.arange(5, 121, 5.0)
    v1, v2, h = 500, 2000, 10
    ti = 2 * h * np.sqrt(v2**2 - v1**2) / (v1 * v2)
    t = np.minimum(off / v1, ti + off / v2)
    rep = gp.refraction(off, t)
    assert (rep.values["v1"], rep.values["v2"], rep.values["depth"]) == pytest.approx((500, 2000, 10))
    given = gp.refraction(off, t, crossover=27)
    assert given.values["depth"] == pytest.approx(10)
    rep.plot()
    _both(rep)
    with pytest.raises(pm.DataProblem, match="faster refracted|split"):
        gp.refraction(off, off / 2000 + 0.0)
    st = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0], [5, -5, 0], [-5, 5, 0.0]])
    src = np.array([4, 6, 3.0])
    arr = 1.0 + np.linalg.norm(st - src, axis=1) / 6
    loc = gp.locate_event(st, arr, 6)
    assert (loc.values["x"], loc.values["y"], loc.values["z"], loc.values["t0"]) == pytest.approx(
        (4, 6, 3, 1), abs=1e-6
    )
    noisy = gp.locate_event(st, arr + np.random.default_rng(1).normal(scale=0.01, size=6), 6)
    assert noisy.values["z_se"] > 0
    _both(noisy)
    with pytest.raises(pm.DataProblem, match="At least 4"):
        gp.locate_event(st[:3], arr[:3], 6)
