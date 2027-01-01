"""Risk theory: risk_measures, copula_sum and ruin_probability (0.5.0, part m).

Reference numbers come from tests/reference/risk_theory.R (R 4.3.3, actuar 3.3-4, MASS 7.3-60):
quantile(type = 1), integrate() of x f(x) for TVaR, actuar::VaR and actuar::CTE on an aggregateDist,
cor(method = "kendall"), the Archimedean tau integral 1 + 4 int phi / phi' (Nelsen, Cor. 5.1.4),
actuar::adjCoef (checked with uniroot), actuar::ruin, and R simulations of the copula sums.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from plainmetrics import risk_theory as rt
from plainmetrics._calc import CalcResult
from plainmetrics.loss_models import aggregate_loss, fit_losses
from plainmetrics.risk_theory import copula_sum, risk_measures, ruin_probability

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


REL = 1e-6
LV = (0.9, 0.95, 0.99, 0.995)
CLAIMS80 = [
    347, 2213, 727, 5272, 2636, 247, 1103, 494, 3709, 6226, 1768, 3176, 2907, 2120, 346, 1451,
    6345, 3578, 1695, 1746, 172, 3634, 3642, 4689, 878, 2464, 5531, 3662, 1183, 4823, 3609, 2148,
    717, 1719, 1305, 585, 1000, 1800, 1456, 1353, 6302, 2593, 4310, 1412, 449, 738, 211, 793,
    1956, 2293, 1774, 68, 2792, 5135, 1146, 1348, 17, 2513, 4389, 4813, 2381, 1717, 2309, 3943,
    636, 290, 1059, 578, 2328, 1732, 602, 573, 208, 59, 1337, 2739, 632, 4153, 1622, 2349,
]  # fmt: skip
X40 = [
    3260, 291, 472, 604, 364, 373, 1412, 767, 940, 3114, 1088, 3951, 3251, 1063, 2699, 1174, 392, 659,
    836, 1638, 1495, 1373, 1972, 237, 1935, 962, 1415, 1275, 360, 676, 401, 1385, 912, 790, 600, 531,
    1647, 319, 752, 1056,
]  # fmt: skip
Y40 = [
    2913, 138, 232, 151, 187, 189, 1327, 530, 465, 2341, 424, 1839, 1785, 1283, 1764, 690, 100, 407, 442,
    420, 674, 656, 1144, 277, 987, 843, 954, 1086, 478, 516, 317, 356, 302, 235, 125, 138, 424, 158, 359,
    1921,
]  # fmt: skip
GAMMA21 = {"shape": 2, "scale": 1.0}


def txt(res, language=None):
    """The printed result with line breaks removed (the text is wrapped at 78 characters)."""
    return " ".join(res.explain(language=language).split())


def close(a, b, rel=REL):
    assert a == pytest.approx(b, rel=rel), (a, b)


# ---------------------------------------------------------------------------------------------
# risk_measures
# ---------------------------------------------------------------------------------------------
# R: q<dist>(p) for VaR; integrate(x f(x), VaR, Inf) / (1 - p) for TVaR.
CLOSED = [
    ("normal", {"mean": 100, "sd": 15},
     [119.223273483169, 124.672804404272, 134.895218110613, 138.637439553233],
     [126.324749789873, 130.940692112612, 139.978213305187, 143.379229080753]),
    ("lognormal", {"meanlog": 7, "sdlog": 0.9},
     [3475.16211597599, 4819.22431818216, 8899.16816403316, 11139.43031176701],
     [5777.61631942730, 7503.40539732824, 12641.14674846489, 15417.78962689422]),
    ("exponential", {"scale": 1000},
     [2302.58509299405, 2995.73227355399, 4605.17018598809, 5298.31736654804],
     [3302.58509299405, 3995.73227355399, 5605.17018598809, 6298.31736654804]),
    ("pareto", {"shape": 3, "scale": 2000},
     [2308.86938006377, 3428.83523318981, 7283.17766722555, 9696.07095285146],
     [4463.30407009565, 6143.25284978472, 11924.76650083833, 15544.10642927719]),
    ("gamma", {"shape": 2.5, "scale": 800},
     [3694.54275991245, 4428.19907740654, 6034.50898775559, 6699.84093745562],
     [4722.58310985497, 5422.93481042558, 6981.85660578976, 7633.65321185877]),
    ("weibull", {"shape": 0.8, "scale": 900},
     [2552.77254457999, 3547.08223462564, 6071.55054599624, 7234.60743546669],
     [4058.70050130218, 5129.85686804066, 7798.09569248409, 9013.13300690235]),
    ("loglogistic", {"shape": 3, "scale": 1000},
     [2080.08382305190, 2668.40164872194, 4626.06500918274, 5838.27246081400],
     [3187.62736742962, 4044.19363045667, 6953.08065424544, 8766.19907511974]),
]  # fmt: skip


@pytest.mark.parametrize(("dist", "p", "var", "tvar"), CLOSED, ids=[c[0] for c in CLOSED])
def test_closed_forms_match_r(dist, p, var, tvar):
    res = risk_measures(dist, p, levels=LV)
    np.testing.assert_allclose(res.values["var"], var, rtol=1e-12)
    np.testing.assert_allclose(res.values["tvar"], tvar, rtol=1e-10)
    assert res.values["source"] == "distribution"


def test_data_matches_r_quantile_type1():
    res = risk_measures(CLAIMS80, levels=(0.5, 0.9, 0.95, 0.975))
    assert res.values["var"] == [1732, 4689, 5272, 6226]  # quantile(type = 1)
    np.testing.assert_allclose(res.values["tvar"], [3419.25, 5555.875, 6101.0, 6323.5], rtol=1e-12)
    close(res.values["mean"], float(np.mean(CLAIMS80)), rel=1e-12)
    assert res.problem is None
    text = txt(res)
    assert "80 observed losses" in text and "1 time in 40" in text and "heavy tail" in text
    idn = txt(res, "id")
    assert "80 kerugian teramati" in idn and "ekor yang berat" in idn and "tingkat" in idn
    assert res.to_dict()["values"]["var"] == [1732, 4689, 5272, 6226]
    assert "| level |" in res.to_markdown() and "<table" in res._repr_html_()
    assert "pm.copula_sum" in res.next_step
    by_series = risk_measures(pd.Series(CLAIMS80), levels=0.95)
    assert by_series.values["var"] == [5272]


@needs_mpl
def test_aggregate_result_matches_actuar_var_cte():
    # actuar::VaR and actuar::CTE on aggregateDist("recursive"), Poisson(3) x gamma(2, 1), step 0.25.
    agg = aggregate_loss("poisson", {"lambda": 3}, "gamma", GAMMA21, step=0.25)
    res = risk_measures(agg, levels=LV)
    assert res.values["var"] == [11.75, 14.00, 18.50, 20.50]
    np.testing.assert_allclose(
        res.values["tvar"],
        [14.8880613922315, 16.9511715460861, 21.1828423127608, 23.0934219283654],
        rtol=1e-9,
    )
    agg10 = aggregate_loss("poisson", {"lambda": 10}, "gamma", GAMMA21, step=0.5)
    res10 = risk_measures(agg10, levels=LV)
    assert res10.values["var"] == [30.5, 34.0, 41.0, 43.5]
    np.testing.assert_allclose(
        res10.values["tvar"],
        [35.4190842241902, 38.5498395794783, 45.0132719918422, 47.3669175142245],
        rtol=1e-9,
    )
    assert "aggregate_loss" in txt(res10) and res10.values["source"] == "aggregate"
    ax = res10.plot()
    assert ax.get_xlabel() == "loss"
    # A simulated aggregate: the same as giving its sample as data.
    sim = aggregate_loss("poisson", {"lambda": 10}, "gamma", GAMMA21, method="simulation", n=20_000)
    from_sim = risk_measures(sim, levels=LV)
    assert from_sim.values["var"] == risk_measures(sim.values["sample"], levels=LV).values["var"]


@needs_mpl
def test_fit_result_and_other_closed_form_paths():
    fit = fit_losses([141, 16, 46, 40, 351, 259, 317, 1511, 107, 567], ("exponential", "lognormal"))
    assert fit.values["best"] == "exponential"
    res = risk_measures(fit, levels=(0.9, 0.99))
    close(res.values["var"][0], -335.5 * math.log(0.1), rel=1e-9)
    close(res.values["tvar"][1], -335.5 * math.log(0.01) + 335.5, rel=1e-9)
    by_name = risk_measures("lognormal", fit, levels=0.99)
    assert by_name.values["dist"] == "lognormal"
    # Heavy tails: no finite mean, so TVaR is infinite.
    heavy = risk_measures("pareto", {"shape": 0.9, "scale": 100}, levels=0.99)
    assert heavy.values["tvar"] == [math.inf] and math.isfinite(heavy.values["var"][0])
    heavy_ll = risk_measures("loglogistic", {"shape": 0.9, "scale": 100}, levels=0.99)
    assert heavy_ll.values["tvar"] == [math.inf]
    ax = heavy.plot(title="t")  # an infinite TVaR is not drawn
    assert ax.get_title() == "t"
    norm = risk_measures("gaussian", {"mean": 0, "sd": 1}, levels=0.975)
    close(norm.values["var"][0], 1.959963984540054, rel=1e-12)
    close(norm.values["tvar"][0], float(stats.norm.pdf(1.959963984540054)) / 0.025, rel=1e-10)
    assert "normal distribution" in txt(norm) and "distribusi normal" in txt(norm, "id")
    ax = risk_measures("gamma", {"shape": 2.5, "scale": 800}).plot()
    assert ax.get_title().startswith("VaR")
    assert risk_measures("normal", {"mean": 5, "sd": 2}).plot().get_xlabel() == "loss"


@needs_mpl
def test_thin_data_warns():
    res = risk_measures(list(range(1, 21)), levels=(0.9, 0.99))
    assert res.values["var"] == [18, 20] and math.isnan(res.values["tvar"][1])
    assert res.problem is True
    assert "cannot be worked out" in txt(res) and "tidak bisa dihitung" in txt(res, "id")
    ax = res.plot()
    assert ax.get_xlabel() == "loss"


def test_risk_measures_errors():
    with pytest.raises(ValueError, match="at least 10 losses"):
        risk_measures([1, 2, 3])
    with pytest.raises(ValueError, match="only for a distribution name"):
        risk_measures(CLAIMS80, {"mean": 1})
    with pytest.raises(ValueError, match="needs params"):
        risk_measures("normal", {"mean": 1})
    with pytest.raises(ValueError, match="needs params"):
        risk_measures("normal", [1, 2])
    with pytest.raises(ValueError, match="normal sd must be > 0"):
        risk_measures("normal", {"mean": 1, "sd": 0})
    with pytest.raises(ValueError, match="normal mean must be a finite"):
        risk_measures("normal", {"mean": math.nan, "sd": 1})
    with pytest.raises(TypeError, match="normal mean must be a number"):
        risk_measures("normal", {"mean": "a", "sd": 1})
    agg = aggregate_loss("poisson", {"lambda": 3}, "gamma", GAMMA21, step=0.25)
    with pytest.raises(ValueError, match="leave params out"):
        risk_measures(agg, {"mean": 1})
    with pytest.raises(TypeError, match="result of fit_losses"):
        risk_measures(risk_measures(CLAIMS80))
    with pytest.raises(ValueError, match="unknown distribution"):
        risk_measures("beta", {"a": 1})
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        risk_measures(CLAIMS80, levels=[0.5, 1.0])
    with pytest.raises(TypeError, match="list, array or column"):
        risk_measures({"a": 1})


# ---------------------------------------------------------------------------------------------
# copulas: Kendall's tau and the parameters (Nelsen)
# ---------------------------------------------------------------------------------------------
def test_frank_tau_matches_r_integral():
    got = [rt.frank_tau(t) for t in (5, -5, 0.5, 30)]
    np.testing.assert_allclose(got, [0.4567009581601169, -0.4567009581601165, 0.0554172543248441,
                                     0.8739774847415347], rtol=1e-12)  # fmt: skip
    assert rt.frank_tau(1e-6) == pytest.approx(1e-6 / 9, rel=1e-9)  # series near 0
    assert rt.frank_tau(-1e-5) == pytest.approx(-1e-5 / 9, rel=1e-9)


def test_theta_from_tau_matches_r():
    close(rt.theta_from_tau("frank", 0.5), 5.73628270701998, rel=1e-10)  # uniroot
    close(rt.theta_from_tau("frank", -0.3), -2.91743444592453, rel=1e-10)
    assert rt.theta_from_tau("frank", 0.0) == 0.0
    close(rt.frank_tau(rt.theta_from_tau("frank", 0.95)), 0.95, rel=1e-10)  # needs several doublings
    # Clayton tau = theta / (theta + 2), Gumbel tau = 1 - 1/theta (R's integral: 0.5, 0.3 and 0.6).
    assert rt.theta_from_tau("clayton", 0.5) == pytest.approx(2.0)
    assert rt.theta_from_tau("clayton", 0.3) == pytest.approx(0.8571428571428572)
    assert rt.theta_from_tau("gumbel", 0.6) == pytest.approx(2.5)
    close(rt.theta_from_tau("gaussian", 0.613607694279018), 0.821395090536933, rel=1e-12)
    assert rt.theta_from_tau("t", 0.5) == pytest.approx(math.sin(math.pi / 4))


def test_tail_dependence():
    close(rt.tail_dependence("t", 0.5, 4)[0], 0.253169995100323, rel=1e-12)  # R: 2 pt(-sqrt(5/3), 5)
    assert rt.tail_dependence("t", 1.0, 4) == (1.0, 1.0)
    assert rt.tail_dependence("clayton", 2.0, 4) == (2**-0.5, 0.0)
    assert rt.tail_dependence("gumbel", 2.5, 4) == (0.0, pytest.approx(2 - 2**0.4))
    assert rt.tail_dependence("gaussian", 0.7, 4) == (0.0, 0.0)
    assert rt.tail_dependence("frank", 5.0, 4) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("family", "tau"),
    [("gaussian", 0.5), ("gaussian", -0.4), ("t", 0.4), ("clayton", 0.5), ("gumbel", 0.6), ("frank", 0.5),
     ("frank", -0.3), ("gumbel", 0.0)],
)  # fmt: skip
def test_simulated_pairs_have_the_target_tau(family, tau):
    # Kendall's tau of 6,000 simulated pairs has a standard error of about 0.01.
    rng = np.random.default_rng(1)
    uv = rt.simulate_copula(family, rt.theta_from_tau(family, tau), 6000, rng)
    assert uv.min() >= 0 and uv.max() <= 1
    assert abs(float(stats.kendalltau(uv[:, 0], uv[:, 1]).statistic) - tau) < 0.03
    # Uniform margins.
    assert abs(float(np.mean(uv[:, 0])) - 0.5) < 0.02 and abs(float(np.mean(uv[:, 1])) - 0.5) < 0.02


def test_frank_independence_draws():
    uv = rt.simulate_copula("frank", 0.0, 5000, np.random.default_rng(2))
    assert abs(float(stats.kendalltau(uv[:, 0], uv[:, 1]).statistic)) < 0.03


# ---------------------------------------------------------------------------------------------
# copula_sum
# ---------------------------------------------------------------------------------------------
MARGINS = (("gamma", {"shape": 2, "scale": 1000}), ("lognormal", {"meanlog": 7, "sdlog": 0.9}))
# R simulation with 2,000,000 pairs (tests/reference/risk_theory.R, section 4): VaR 95, 99, TVaR 95, 99.
R_SIM = {
    "gaussian": [9039.49615813826, 14381.05159546515, 12484.96129066213, 18742.42476519208],
    "clayton": [8637.27733516583, 12740.71497140899, 11342.05358631960, 16354.27495421851],
}


@pytest.mark.parametrize("family", list(R_SIM))
def test_copula_sum_matches_r_simulation(family):
    res = copula_sum(family=family, tau=0.5, marginals=MARGINS, n=1_000_000)
    v = res.values
    got = [*res.tables["totals"].query("dependence == @family")["var"], v["tvar_copula"]]
    r = R_SIM[family]
    np.testing.assert_allclose(got[:2], r[:2], rtol=0.015)
    close(got[2], r[3], rel=0.015)
    close(float(res.tables["totals"].query("dependence == @family")["tvar"].iloc[0]), r[2], rel=0.015)
    # The mean of the total does not depend on the dependence: E[X] + E[Y].
    exact_mean = 2000 + math.exp(7 + 0.9**2 / 2)
    assert np.allclose(res.tables["totals"]["mean"], exact_mean, rtol=0.01)
    assert v["var_independent"] < v["var_copula"] < v["var_comonotonic"]


def test_independent_and_comonotonic_totals_are_exact():
    expo = (("exponential", {"scale": 1000}),) * 2
    res = copula_sum(family="frank", tau=0.3, marginals=expo, n=1_000_000, levels=(0.95, 0.99))
    t = res.tables["totals"].set_index(["dependence", "level"])
    # R: qgamma(p, 2, scale = 1000) and integrate(); comonotonic 2 VaR and 2 (VaR + 1000).
    np.testing.assert_allclose(t.loc["independent", "var"], [4743.86451839058, 6638.35206799381], rtol=0.01)
    np.testing.assert_allclose(t.loc["independent", "tvar"], [5917.96333231598, 7769.27035915117], rtol=0.01)
    np.testing.assert_allclose(t.loc["comonotonic", "var"], [5991.46454710798, 9210.34037197618], rtol=0.01)
    np.testing.assert_allclose(t.loc["comonotonic", "tvar"], [7991.46454710798, 11210.34037197618], rtol=0.01)


@needs_mpl
def test_copula_sum_from_data():
    res = copula_sum(X40, Y40, family="gumbel", n=20_000, seed=5)
    v = res.values
    close(v["tau"], 0.613607694279018, rel=1e-12)  # R: cor(method = "kendall")
    close(v["theta"], 1 / (1 - 0.613607694279018), rel=1e-12)
    close(v["upper_tail"], 2 - 2 ** (1 - 0.613607694279018), rel=1e-12)
    # The data themselves as margins: the total never exceeds max(x) + max(y).
    assert res.tables["totals"]["var"].max() <= max(X40) + max(Y40)
    text = txt(res)
    assert "estimated from 40 pairs" in text and "the data themselves" in text and "Gumbel" in text
    idn = txt(res, "id")
    assert "diperkirakan dari 40 pasangan" in idn and "data itu sendiri" in idn and "ketergantungan" in idn
    assert res.problem is True  # dependence raises the 99% VaR by more than 10%
    df = pd.DataFrame({"a": X40, "b": Y40})
    same = copula_sum(df, family="gumbel", n=20_000, seed=5)
    assert same.values["var_copula"] == v["var_copula"]
    assert copula_sum(X40, Y40, family="gumbel", n=20_000, seed=5).values["var_copula"] == v["var_copula"]
    d = res.to_dict()
    assert d["values"]["family"] == "gumbel" and len(d["tables"]["totals"]) == 6
    assert "| dependence |" in res.to_markdown() and "<table" in res._repr_html_()
    assert "pm.risk_measures" in res.next_step
    ax = res.plot()
    assert ax.get_title().startswith("gumbel copula")
    assert copula_sum(X40, Y40, family="t", df=6, n=5000).plot(title="x").get_title() == "x"


def test_copula_sum_with_fitted_margins_and_negative_tau():
    fx = fit_losses(X40, ("gamma", "lognormal"))
    fy = fit_losses(Y40, ("gamma", "lognormal"))
    res = copula_sum(X40, Y40, family="frank", marginals=(fx, ("lognormal", fy)), n=20_000)
    assert res.values["family"] == "frank" and "distributions" in txt(res)
    neg = copula_sum(family="gaussian", tau=-0.5, marginals=MARGINS, n=50_000)
    assert neg.values["var_copula"] < neg.values["var_independent"]
    assert neg.problem is False
    assert neg.values["df"] is None
    t = copula_sum(family="t", tau=0.5, df=4, marginals=MARGINS, n=20_000)
    assert t.values["df"] == 4.0 and "degrees of freedom" in txt(t) and "derajat bebas" in txt(t, "id")
    close(t.values["lower_tail"], t.values["upper_tail"], rel=1e-15)


def test_copula_sum_errors():
    with pytest.raises(ValueError, match="family must be one of"):
        copula_sum(X40, Y40, family="joe")
    with pytest.raises(ValueError, match="df must be a number between 0 and 1000"):
        copula_sum(X40, Y40, df=5000)
    with pytest.raises(ValueError, match="df must be > 0"):
        copula_sum(X40, Y40, df=0)
    with pytest.raises(ValueError, match="exactly two columns"):
        copula_sum(pd.DataFrame({"a": X40}))
    with pytest.raises(ValueError, match="give both x and y"):
        copula_sum(X40)
    with pytest.raises(ValueError, match="same length"):
        copula_sum(X40, Y40[:-1])
    with pytest.raises(ValueError, match="at least 10 pairs"):
        copula_sum(X40[:5], Y40[:5])
    with pytest.raises(ValueError, match="both vary"):
        copula_sum([1.0] * 12, list(range(12)))
    with pytest.raises(ValueError, match="or a Kendall's tau"):
        copula_sum(marginals=MARGINS)
    with pytest.raises(ValueError, match="strictly between -1 and 1"):
        copula_sum(tau=1.0, marginals=MARGINS)
    with pytest.raises(TypeError, match="tau must be a number"):
        copula_sum(tau="0.5", marginals=MARGINS)
    with pytest.raises(ValueError, match="too close to"):
        copula_sum(tau=0.99, marginals=MARGINS)
    with pytest.raises(ValueError, match="only models positive dependence"):
        copula_sum(tau=-0.2, family="clayton", marginals=MARGINS)
    with pytest.raises(ValueError, match="without data, give marginals"):
        copula_sum(tau=0.3)
    with pytest.raises(TypeError, match="marginals must be a pair"):
        copula_sum(tau=0.3, marginals=[MARGINS[0]])
    with pytest.raises(TypeError, match="each margin"):
        copula_sum(tau=0.3, marginals=(MARGINS[0], "gamma"))
    with pytest.raises(ValueError, match="between 1,000 and"):
        copula_sum(tau=0.3, marginals=MARGINS, n=10)
    with pytest.raises(TypeError, match="seed must be"):
        copula_sum(tau=0.3, marginals=MARGINS, seed=1.5)


# ---------------------------------------------------------------------------------------------
# ruin_probability
# ---------------------------------------------------------------------------------------------
def test_adjustment_coefficient_matches_actuar():
    close(rt.adjustment_coefficient("exponential", {"scale": 1.0}, 0.2), 1 / 6, rel=1e-14)
    # actuar::adjCoef is accurate to about 1e-9 here; uniroot to 1e-13.
    close(rt.adjustment_coefficient("gamma", {"shape": 2, "scale": 0.5}, 0.25), 0.27335008385784, rel=1e-11)
    close(rt.adjustment_coefficient("gamma", {"shape": 2, "scale": 0.5}, 0.25), 0.273350084025091, rel=1e-8)
    close(rt.adjustment_coefficient("weibull", {"shape": 1.5, "scale": 1}, 0.3), 0.364319204610754, rel=1e-9)
    close(rt.adjustment_coefficient("weibull", {"shape": 1.5, "scale": 1}, 0.3), 0.364319204081229, rel=1e-8)
    close(rt.adjustment_coefficient("weibull", {"shape": 1, "scale": 2.0}, 0.2), 0.2 / (1.2 * 2), rel=1e-14)
    # A large loading puts R beyond 1 / E[X]: the search widens; R solves M_X(R) = 1 + (1 + theta) E[X] R.
    p_w = {"shape": 2.0, "scale": 1.0}
    big = rt.adjustment_coefficient("weibull", p_w, 5.0)
    mean_w = math.gamma(1.5)
    assert big > 1 / mean_w
    mgf = rt._mgf("weibull", p_w)[0]
    close(mgf(big), 1 + 6 * mean_w * big, rel=1e-10)
    for heavy, p in [("lognormal", {"meanlog": 0, "sdlog": 1}), ("pareto", {"shape": 3, "scale": 2}),
                     ("loglogistic", {"shape": 3, "scale": 1}), ("weibull", {"shape": 0.7, "scale": 1})]:  # fmt: skip
        assert rt.adjustment_coefficient(heavy, p, 0.2) is None


@needs_mpl
def test_exponential_ruin_matches_actuar():
    res = ruin_probability("exponential", {"scale": 1.0}, loading=0.2, initial_surplus=[0, 1, 5, 10])
    # actuar::ruin(claims = "e", wait = "e", premium.rate = 1.2).
    np.testing.assert_allclose(
        res.values["exact"],
        [0.833333333333333, 0.705401437408845, 0.362165173755899, 0.157396335697968],
        rtol=1e-12,
    )
    np.testing.assert_allclose(res.values["lundberg_bound"], np.exp(-np.array([0, 1, 5, 10]) / 6), rtol=1e-14)
    assert np.all(res.values["exact"] <= res.values["lundberg_bound"])
    close(res.values["premium_rate"], 1.2, rel=1e-15)
    assert res.problem is True
    text = txt(res)
    assert "83.33%" in text and "adjustment coefficient R = 0.166667" in text
    idn = txt(res, "id")
    assert "peluang pernah bangkrut adalah 83.33%" in idn and "surplus_awal" in idn
    assert res.to_dict()["values"]["adjustment_coefficient"] == pytest.approx(1 / 6)
    assert "| initial\\_surplus |" in res.to_markdown() and "<table" in res._repr_html_()
    assert "pm.aggregate_loss" in res.next_step
    ax = res.plot()
    assert ax.get_ylabel() == "probability of ruin" and len(ax.get_lines()) == 2


def test_erlang_ruin_matches_actuar():
    # actuar::ruin(claims = "Erlang", ...): Erlang(2, rate 2), claim rate 2, premium 2.5.
    res = ruin_probability(
        "gamma", {"shape": 2, "scale": 0.5}, loading=0.25, rate=2, initial_surplus=[0, 2, 5]
    )
    np.testing.assert_allclose(res.values["exact"], [0.8, 0.475823881168252, 0.209585316560842], rtol=1e-10)
    # Erlang(3, rate 0.003), claim rate 5, loading 0.1.
    big = ruin_probability(
        "gamma", {"shape": 3, "scale": 1000 / 3}, loading=0.1, rate=5, initial_surplus=[0, 1000, 10000]
    )
    np.testing.assert_allclose(
        big.values["exact"], [0.909090909090909, 0.804404152888093, 0.231249179561434], rtol=1e-10
    )
    # psi(0) = 1 / (1 + theta) for any claim size (KPW).
    close(float(big.values["exact"][0]), 1 / 1.1, rel=1e-12)


@needs_mpl
def test_finite_horizon_simulation():
    res = ruin_probability("exponential", {"scale": 1.0}, initial_surplus=[0, 1, 5, 10], horizon=50, n=20_000)
    v = res.values
    sim, se, exact = v["simulated"], v["se"], v["exact"]
    # Ruin before time 50 is a little less likely than ruin ever.
    assert np.all(sim <= exact + 3 * se)
    # R's own simulation (20,000 paths): 0.8169 0.6781 0.3121 0.1095; compare within 4 combined SEs.
    r_sim = np.array([0.8169, 0.6781, 0.3121, 0.1095])
    r_se = np.sqrt(r_sim * (1 - r_sim) / 20_000)
    assert np.all(np.abs(sim - r_sim) < 4 * np.sqrt(se**2 + r_se**2))
    again = ruin_probability(
        "exponential", {"scale": 1.0}, initial_surplus=[0, 1, 5, 10], horizon=50, n=20_000
    )
    assert list(again.values["simulated"]) == list(sim)
    assert "simulated paths" in txt(res) and "jalur simulasi" in txt(res, "id")
    assert list(res.tables["ruin"].columns) == [
        "initial_surplus",
        "lundberg_bound",
        "exact",
        "simulated",
        "se",
    ]
    ax = res.plot()
    assert len(ax.get_lines()) >= 2
    # A horizon so short that some paths have no claim at all.
    short = ruin_probability("exponential", {"scale": 1.0}, horizon=0.01, n=1000)
    assert short.values["simulated"][0] < 0.05


@needs_mpl
def test_ruin_lundberg_only_and_heavy_tails():
    gam = ruin_probability("gamma", {"shape": 2.5, "scale": 400}, loading=0.3, initial_surplus=[0, 5000])
    assert np.isnan(gam.values["exact"]).all() and gam.values["adjustment_coefficient"] > 0
    assert "at most" in txt(gam) and "batas Lundberg" in txt(gam, "id")
    assert gam.problem is None
    assert len(gam.plot().get_lines()) == 1
    heavy = ruin_probability(
        "lognormal", {"meanlog": 0, "sdlog": 1}, horizon=20, n=2000, initial_surplus=[0, 3]
    )
    assert heavy.values["adjustment_coefficient"] is None and np.isnan(heavy.values["lundberg_bound"]).all()
    assert "no adjustment coefficient" in txt(heavy) and "berekor berat" in txt(heavy, "id")
    assert "n/a" in heavy.numbers_line()
    assert heavy.problem is True  # 20 periods from u = 0 is risky
    ax = heavy.plot()
    assert ax.get_legend() is not None
    fit = fit_losses([141, 16, 46, 40, 351, 259, 317, 1511, 107, 567], ("exponential",))
    from_fit = ruin_probability(fit, initial_surplus=1000)
    close(float(from_fit.values["exact"][0]), math.exp(-0.2 * 1000 / (1.2 * 335.5)) / 1.2, rel=1e-8)
    safe = ruin_probability("exponential", {"scale": 1.0}, loading=1.0, initial_surplus=20)
    assert safe.problem is False


def test_ruin_errors():
    with pytest.raises(ValueError, match="ruin is certain"):
        ruin_probability("exponential", {"scale": 1}, loading=0)
    with pytest.raises(TypeError, match="loading must be a number"):
        ruin_probability("exponential", {"scale": 1}, loading="0.2")
    with pytest.raises(ValueError, match="rate must be > 0"):
        ruin_probability("exponential", {"scale": 1}, rate=0)
    with pytest.raises(ValueError, match="at most 1,000,000"):
        ruin_probability("exponential", {"scale": 1}, rate=1e7)
    with pytest.raises(ValueError, match="each 0 or more"):
        ruin_probability("exponential", {"scale": 1}, initial_surplus=[-1])
    with pytest.raises(ValueError, match="1 to 200"):
        ruin_probability("exponential", {"scale": 1}, initial_surplus=np.arange(201.0))
    with pytest.raises(ValueError, match="no finite mean"):
        ruin_probability("pareto", {"shape": 0.8, "scale": 1})
    with pytest.raises(ValueError, match="horizon"):
        ruin_probability("exponential", {"scale": 1}, horizon=math.inf)
    with pytest.raises(ValueError, match="horizon"):
        ruin_probability("exponential", {"scale": 1}, horizon=-2)
    with pytest.raises(ValueError, match="between 100 and"):
        ruin_probability("exponential", {"scale": 1}, horizon=5, n=10)
    with pytest.raises(TypeError, match="seed must be"):
        ruin_probability("exponential", {"scale": 1}, horizon=5, seed=-3)
    with pytest.raises(ValueError, match="draws"):
        ruin_probability("exponential", {"scale": 1}, horizon=1e4, n=10_000)
    with pytest.raises(ValueError, match="give the parameters"):
        ruin_probability("gamma")


def test_results_are_calc_results():
    for res in (
        risk_measures(CLAIMS80),
        copula_sum(X40, Y40, n=2000),
        ruin_probability("exponential", {"scale": 1.0}),
    ):
        assert isinstance(res, CalcResult)
        assert res.summary()
