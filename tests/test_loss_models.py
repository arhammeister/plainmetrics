"""Loss models: fit_losses, coverage and aggregate_loss (0.5.0, part m).

Reference numbers come from tests/reference/loss_models.R (R 4.3.3, actuar 3.3-4, MASS 7.3-60):
actuar's lev* functions and coverage(), MASS::fitdistr, a direct optim() of the truncated and
censored likelihood, ks.test, the Anderson-Darling integral evaluated with integrate(), and
actuar::discretize + aggregateDist(method = "recursive") with VaR() and CTE().
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from plainmetrics import loss_models as lm
from plainmetrics._calc import CalcResult
from plainmetrics.loss_models import aggregate_loss, coverage, fit_losses

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


REL = 1e-6  # deterministic results
CLAIMS80 = np.array(
    [347, 2213, 727, 5272, 2636, 247, 1103, 494, 3709, 6226, 1768, 3176, 2907, 2120, 346, 1451,
     6345, 3578, 1695, 1746, 172, 3634, 3642, 4689, 878, 2464, 5531, 3662, 1183, 4823, 3609, 2148,
     717, 1719, 1305, 585, 1000, 1800, 1456, 1353, 6302, 2593, 4310, 1412, 449, 738, 211, 793,
     1956, 2293, 1774, 68, 2792, 5135, 1146, 1348, 17, 2513, 4389, 4813, 2381, 1717, 2309, 3943,
     636, 290, 1059, 578, 2328, 1732, 602, 573, 208, 59, 1337, 2739, 632, 4153, 1622, 2349],
    dtype=float,
)  # fmt: skip
DENTAL = [141, 16, 46, 40, 351, 259, 317, 1511, 107, 567]  # actuar::dental (KPW)


def txt(res, language=None):
    """The printed result with line breaks removed (the text is wrapped at 78 characters)."""
    return " ".join(res.explain(language=language).split())


def close(a, b, rel=REL):
    assert a == pytest.approx(b, rel=rel), (a, b)


# ---------------------------------------------------------------------------------------------
# Limited expected values: actuar levexp, levgamma, levlnorm, levweibull, levpareto, levllogis
# ---------------------------------------------------------------------------------------------
CS = np.array([0.5, 100, 2500, 1e5])
LEV_CASES = [
    ("exponential", {"scale": 1000}, 1, [0.499875020830729, 95.162581964040427, 917.915001376101259, 1000.0]),
    ("exponential", {"scale": 1000}, 2, [2.49916682289584e-01, 9.35768032088894e03, 1.42540500963271e06, 2e06]),
    ("gamma", {"shape": 2.5, "scale": 800}, 1, [0.499999999580362, 99.955677528364205, 1684.857489610352786, 2000.0]),
    ("gamma", {"shape": 2.5, "scale": 800}, 2, [2.49999999673621e-01, 9.99313031652567e03, 3.36445010174674e06, 5.6e06]),
    ("lognormal", {"meanlog": 6.5, "sdlog": 1.2}, 1, [0.499999999918045, 98.008692146751741, 967.981673481950338,
                                                       1365.977139512207941]),
    ("lognormal", {"meanlog": 6.5, "sdlog": 1.2}, 2, [2.49999999929234e-01, 9.70103438354841e03, 1.61080542726225e06,
                                                       7.73117542214503e06]),
    ("weibull", {"shape": 0.8, "scale": 900}, 1, [0.499309592338102, 90.968181994017897, 863.730825489045515,
                                                   1019.702786687411617]),
    ("weibull", {"shape": 0.8, "scale": 900}, 2, [2.49556213677808e-01, 8.84721695233318e03, 1.41047524730085e06,
                                                   2.69191428606275e06]),
    ("pareto", {"shape": 3, "scale": 2000}, 1, [0.499812562480475, 92.970521541950106, 802.469135802469054,
                                                 999.615532487504879]),
    ("pareto", {"shape": 3, "scale": 2000}, 2, [2.49875046859380e-01, 9.07029478458050e03, 1.23456790123457e06,
                                                 3.84467512495194e06]),
    ("pareto", {"shape": 1.5, "scale": 2000}, 2, [2.49937514645020e-01, 9.52239271188827e03, 2.66666666666667e06,
                                                   8.45033029911304e07]),
    # actuar returns NaN here; R's integrate() of k x^(k-1) S(x):
    ("pareto", {"shape": 1, "scale": 2000}, 1, [0.499937510414714, 97.580328338863993, 1621.860432432657490,
                                                 7863.651265448652339]),
    ("pareto", {"shape": 2, "scale": 2000}, 2, [2.49916690097918e-01, 9.36893240307507e03, 2.04299728528619e06,
                                                 2.36114678068926e07]),
    ("loglogistic", {"shape": 3, "scale": 1000}, 1, [0.499999999984375, 99.975014275721961, 1131.169287005176557,
                                                      1209.149576176150049]),
    ("loglogistic", {"shape": 3, "scale": 1000}, 2, [2.49999999987500e-01, 9.99600249818324e03, 1.63075102804756e06,
                                                      2.39839915731279e06]),
    ("loglogistic", {"shape": 1.5, "scale": 1000}, 2, [2.49998402821086e-01, 9.82320355376259e03,
                                                        2.21763546134637e06, 3.51831937003715e07]),
    ("loglogistic", {"shape": 0.8, "scale": 1000}, 1, [0.499365857762439, 92.057320341193886, 1260.801345630690093,
                                                        7109.873744620349498]),
]  # fmt: skip


@pytest.mark.parametrize(("dist", "p", "k", "expected"), LEV_CASES)
def test_lev_matches_actuar(dist, p, k, expected):
    np.testing.assert_allclose(lm.lev(dist, p, CS, k), expected, rtol=1e-10)


def test_lev_scalar_zero_and_infinite():
    assert lm.lev("gamma", {"shape": 2, "scale": 3}, 0.0) == 0.0
    assert lm.moment("gamma", {"shape": 2, "scale": 3}) == pytest.approx(6.0)
    assert lm.moment("pareto", {"shape": 3, "scale": 2000}, 2) == pytest.approx(2 * 2000**2 / 2)
    assert lm.moment("pareto", {"shape": 0.9, "scale": 2000}) == math.inf
    assert lm.moment("loglogistic", {"shape": 3, "scale": 1}) == pytest.approx(
        (math.pi / 3) / math.sin(math.pi / 3)
    )
    assert lm.moment("loglogistic", {"shape": 0.9, "scale": 1}) == math.inf
    assert lm.moment("weibull", {"shape": 2, "scale": 1}) == pytest.approx(math.gamma(1.5))
    assert lm.moment("lognormal", {"meanlog": 0, "sdlog": 1}) == pytest.approx(math.exp(0.5))


# ---------------------------------------------------------------------------------------------
# fit_losses
# ---------------------------------------------------------------------------------------------
# R: optim() on log-parameters with reltol 1e-15 then BFGS (tests/reference/loss_models.R, section 2).
FITS = {
    "plain": {
        "exponential": ([2134.68753282621], -693.286043594093),
        "gamma": ([1.31035962207636, 1629.08512446878717], -691.611968318575),
        "lognormal": ([7.23826956960500, 1.12562798738516], -702.043936934431),
        "weibull": ([1.23044927849096, 2275.76483006721674], -690.882190775716),
        "loglogistic": ([1.66765001049623, 1580.37311036704068], -698.961972153102),
    },
    "trunc500": {
        "exponential": ([1968.63244321614], -583.786415361548),
        "gamma": ([1.76975231704925, 1284.72624104041824], -582.397580877857),
        "lognormal": ([7.545247891446483, 0.727445426053654], -584.609786119833),
        "weibull": ([1.36975420632009, 2439.58303335735582], -581.954220421239),
        "loglogistic": ([2.26971811329306, 1917.62382447275718], -586.034017264548),
    },
    "cens5000": {
        "exponential": ([2242.75675841735], -644.944120152766),
        "gamma": ([1.24073922105986, 1786.03584274476611], -643.932352785685),
        "lognormal": ([7.27313032136370, 1.18364983255664], -651.148120907808),
        "weibull": ([1.17329467055666, 2320.18424823263103], -643.664491880265),
        "loglogistic": ([1.58143673591249, 1592.02338935849116], -647.955556110013),
    },
    "trunc500cens5000": {
        "exponential": ([2081.54843985594], -535.733773382936),
        "gamma": ([1.51221719482584, 1511.86910371754743], -535.162746475208),
        "lognormal": ([7.54310402661423, 0.78692410572623], -536.081401445935),
        "weibull": ([1.24284042172701, 2391.22162258513481], -535.078270362086),
        "loglogistic": ([2.08977128343708, 1890.04332722831577], -536.496591789025),
    },
    "dental": {
        "exponential": ([335.500000210253], -68.1562195641174),
        "gamma": ([0.801100113805715, 418.799113009877090], -67.9805346289811),
        "lognormal": ([5.07491004637744, 1.30055310968053], -67.5663815745269),
        "weibull": ([0.841273062929625, 303.652691003499854], -67.8698359450867),
        "pareto": ([3.03943732880297, 704.44321216423259], -67.7474350188028),
        "loglogistic": ([1.30075874193955, 165.32340545956407], -67.8684222309076),
    },
}


@pytest.fixture(scope="module")
def fits():
    xt = CLAIMS80[CLAIMS80 > 500]
    return {
        "plain": fit_losses(CLAIMS80),
        "trunc500": fit_losses(xt, truncation=500),
        "cens5000": fit_losses(np.minimum(CLAIMS80, 5000), censoring=5000),
        "trunc500cens5000": fit_losses(np.minimum(xt, 5000), truncation=500, censoring=5000),
        "dental": fit_losses(DENTAL),
    }


@pytest.mark.parametrize("case", list(FITS))
def test_fits_match_r_optim(fits, case):
    res = fits[case]
    table = res.tables["fits"].set_index("distribution")
    for dist, (par, ll) in FITS[case].items():
        got = list(res.values["params"][dist].values())
        np.testing.assert_allclose(got, par, rtol=REL, err_msg=f"{case} {dist}")
        close(float(table.loc[dist, "log_likelihood"]), ll, rel=1e-10)
        k = len(par)
        n = res.values["n"]
        close(float(table.loc[dist, "aic"]), 2 * k - 2 * ll, rel=1e-10)
        close(float(table.loc[dist, "bic"]), k * math.log(n) - 2 * ll, rel=1e-10)


def test_fits_match_mass_fitdistr(fits):
    # MASS::fitdistr (its own optimiser tolerance is about 1e-7, so compare at 1e-6).
    p = fits["plain"].values["params"]
    close(1 / p["exponential"]["scale"], 0.000468452642365686)
    close(p["gamma"]["shape"], 1.310359472996119)
    close(1000 / p["gamma"]["scale"], 0.613841708338554)
    close(p["lognormal"]["meanlog"], 7.23826962075802, rel=1e-9)  # closed form in both
    close(p["lognormal"]["sdlog"], 1.12562795000765, rel=1e-9)
    close(p["weibull"]["shape"], 1.23044944967910)
    close(p["weibull"]["scale"] / 1000, 2.27576521254486)
    ll = fits["plain"].tables["fits"].set_index("distribution")["log_likelihood"]
    close(float(ll["exponential"]), -693.286043594093, rel=1e-12)
    close(float(ll["lognormal"]), -702.04393693443, rel=1e-12)
    # fitdistr on data / 1000: the log-likelihood shifts by n log(1000).
    close(float(ll["gamma"]), -138.991546000021 - 80 * math.log(1000), rel=1e-10)


def test_pareto_drifts_to_exponential(fits):
    # Light-tailed data: the Lomax likelihood keeps rising as the shape grows (R's optim also runs to
    # shape ~ 1e13); the log-likelihood tends to the exponential one.
    for case in ("plain", "trunc500", "cens5000", "trunc500cens5000"):
        t = fits[case].tables["fits"].set_index("distribution")
        close(
            float(t.loc["pareto", "log_likelihood"]), float(t.loc["exponential", "log_likelihood"]), rel=1e-9
        )
        assert fits[case].values["params"]["pareto"]["shape"] > 1e4
    assert "really an exponential" in txt(fits["plain"])
    assert "sebenarnya sama dengan eksponensial" in txt(fits["plain"], "id")


def test_ks_ad_untruncated_match_r(fits):
    t = fits["plain"].tables["fits"].set_index("distribution")
    close(float(t.loc["lognormal", "ks"]), 0.12721934173815, rel=1e-10)  # ks.test
    close(float(t.loc["lognormal", "ad"]), 1.75888629104024, rel=1e-10)  # classical AD formula


def test_ks_ad_truncated_censored_match_integral(fits):
    # R integrated n * int (Fn - F*)^2 / (F* (1 - F*)) dF* at its own gamma MLE, which differs from
    # ours by ~1e-7, so compare at 1e-6.
    t = fits["trunc500cens5000"].tables["fits"].set_index("distribution")
    close(float(t.loc["gamma", "ad"]), 0.222968840738051)
    close(float(t.loc["gamma", "ks"]), 0.0588410107385853)


def test_gof_at_exact_r_parameters():
    # Same statistics evaluated at R's exact gamma estimates: agreement to integration accuracy.
    xt = CLAIMS80[CLAIMS80 > 500]
    x = np.minimum(xt, 5000)
    cens = xt >= 5000
    ks, ad = lm._gof(
        "gamma", {"shape": 1.51221719482584, "scale": 1511.86910371754743}, x, cens, 500.0, 5000.0
    )
    close(ad, 0.222968840738051, rel=1e-8)
    close(ks, 0.0588410107385853, rel=1e-10)


def test_fit_result_text_and_outputs(fits):
    res = fits["dental"]
    assert isinstance(res, CalcResult)
    assert res.values["best"] == "exponential"
    assert res.tables["fits"]["delta_aic"].iloc[0] == 0
    assert set(res.values["close"]) == {"lognormal", "pareto", "loglogistic", "weibull", "gamma"}
    text = txt(res)
    assert "almost as good" in text and "maximum likelihood" in text
    idn = txt(res, "id")
    assert "Mencocokkan distribusi kerugian" in idn and "hampir sama baiknya" in idn and "selisih_aic" in idn
    d = res.to_dict()
    assert d["values"]["best"] == "exponential" and d["tables"]["fits"][0]["distribution"] == "exponential"
    assert "| distribution |" in res.to_markdown()
    assert "<table" in res._repr_html_()
    assert "pm.coverage" in res.next_step
    trunc = fits["trunc500cens5000"]
    assert "truncation" in txt(trunc) and "censoring" in txt(trunc)
    assert "kurva di bawahnya" in txt(trunc, "id")
    clear = fit_losses(CLAIMS80, dists=("lognormal", "weibull"))
    assert clear.values["close"] == [] and "this choice is clear" in txt(clear)


def test_fit_accepts_dataframe_and_flags():
    xt = CLAIMS80[CLAIMS80 > 500]
    df = pd.DataFrame({"loss": np.minimum(xt, 5000), "capped": xt >= 5000})
    by_df = fit_losses(df, ("gamma",), column="loss", censoring="capped", truncation=500)
    p = by_df.values["params"]["gamma"]
    np.testing.assert_allclose(list(p.values()), FITS["trunc500cens5000"]["gamma"][0], rtol=REL)
    assert by_df.values["limit"] == 5000
    # Per-loss truncation points: the likelihood still works, KS/AD are left out.
    trunc = np.where(np.arange(xt.size) % 2 == 0, 500.0, 0.0)
    mixed = fit_losses(xt, "exponential", truncation=trunc)
    close(mixed.values["params"]["exponential"]["scale"], float(np.sum(xt - trunc) / xt.size), rel=1e-12)
    assert math.isnan(mixed.tables["fits"]["ks"].iloc[0])
    assert "differ from loss to loss" in txt(mixed)
    # Censoring flags at different values: also no KS/AD.
    flags = np.zeros(CLAIMS80.size, dtype=bool)
    flags[:2] = True
    odd = fit_losses(CLAIMS80, ("exponential", "exp"), censoring=flags)
    assert list(odd.tables["fits"]["distribution"]) == ["exponential"]
    assert math.isnan(odd.tables["fits"]["ad"].iloc[0])


def test_fit_errors():
    with pytest.raises(ValueError, match="column="):
        fit_losses(pd.DataFrame({"a": [1.0] * 10}))
    with pytest.raises(ValueError, match="no column 'zz'"):
        fit_losses(pd.DataFrame({"a": CLAIMS80}), column="a", censoring="zz")
    with pytest.raises(ValueError, match="at least 5"):
        fit_losses([1, 2, 3])
    with pytest.raises(ValueError, match="greater than 0"):
        fit_losses([0, 1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="at least one distribution"):
        fit_losses(CLAIMS80, dists=())
    with pytest.raises(ValueError, match="unknown distribution"):
        fit_losses(CLAIMS80, dists=("beta",))
    with pytest.raises(TypeError, match="must be a name"):
        fit_losses(CLAIMS80, dists=(3,))
    with pytest.raises(ValueError, match="one truncation point"):
        fit_losses(CLAIMS80, truncation=[1, 2])
    with pytest.raises(ValueError, match="below their deductible"):
        fit_losses(CLAIMS80, truncation=500)
    with pytest.raises(ValueError, match="above the limit"):
        fit_losses(CLAIMS80, censoring=5000)
    with pytest.raises(ValueError, match="True/False"):
        fit_losses(CLAIMS80, censoring=[True, False])
    with pytest.raises(ValueError, match="True/False"):
        fit_losses(CLAIMS80, censoring=np.full(80, 2))
    with pytest.raises(ValueError, match="at least 2 losses that are not censored"):
        fit_losses([5, 5, 5, 5, 1], censoring=5)
    with pytest.raises(ValueError, match="all uncensored losses are the same"):
        fit_losses([3, 3, 3, 5, 5], censoring=5)
    with pytest.raises(TypeError, match="not True/False"):
        fit_losses(CLAIMS80, truncation=True)
    with pytest.raises(TypeError, match="must be a number"):
        fit_losses(CLAIMS80, truncation="a")
    with pytest.raises(ValueError, match="finite number"):
        fit_losses(CLAIMS80, truncation=math.nan)
    with pytest.raises(ValueError, match=">= 0"):
        fit_losses(CLAIMS80, truncation=-1)
    with pytest.raises(ValueError, match="> 0"):
        fit_losses(CLAIMS80, censoring=0)
    # Input checks shared by all functions.
    with pytest.raises(TypeError, match="list, array or column"):
        fit_losses("12345")
    with pytest.raises(TypeError, match="numbers only"):
        fit_losses(["a", "b", "c", "d", "e"])
    with pytest.raises(ValueError, match="one column"):
        fit_losses(np.ones((5, 2)))
    with pytest.raises(ValueError, match="missing or infinite"):
        fit_losses([1, 2, 3, 4, math.nan])
    with pytest.raises(ValueError, match="at most 1,000,000"):
        lm.as_numbers(np.ones(lm.MAX_LOSSES + 1), "f")


def test_fit_failures_are_reported(monkeypatch):
    real = lm._mle

    def flaky(dist, *args):
        if dist == "gamma":
            raise RuntimeError("no")
        return real(dist, *args)

    monkeypatch.setattr(lm, "_mle", flaky)
    res = fit_losses(DENTAL, ("gamma", "exponential"))
    assert res.values["params"]["gamma"] is None
    assert "Could not fit: gamma" in txt(res)
    monkeypatch.setattr(lm, "_mle", lambda *a: (_ for _ in ()).throw(RuntimeError("no")))
    with pytest.raises(ValueError, match="none of the distributions"):
        fit_losses(DENTAL, ("gamma",))


def test_mle_reports_non_convergence(monkeypatch):
    monkeypatch.setattr(lm, "_loglik", lambda *a: -math.inf)
    with pytest.raises(RuntimeError, match="did not converge"):
        lm._mle("gamma", CLAIMS80, np.zeros(80, dtype=bool), np.zeros(80))


@needs_mpl
def test_fit_plot(fits):
    ax = fits["trunc500cens5000"].plot()
    assert ax.get_xlabel() == "loss size"
    assert len(ax.get_lines()) >= 4
    ax2 = fits["plain"].plot(top=1, title="t")
    assert ax2.get_title() == "t"


# ---------------------------------------------------------------------------------------------
# fit_losses on grouped losses (actuar::gdental)
# ---------------------------------------------------------------------------------------------
GD_C = [0, 25, 50, 100, 150, 250, 500, 1000, 1500, 2500, 4000]
GD_N = [30, 31, 57, 42, 65, 84, 45, 10, 11, 3]
# R: optim() of sum n_j log[F(c_j) - F(c_j-1)] (tests/reference/loss_models.R, section 6);
# (parameters, log-likelihood, chi-square, p-value).
GROUPED = {
    "gdental": {
        "exponential": ([330.534927732602], -796.591127569878, 66.3989374589832, 2.55090886155084e-11),
        "gamma": ([0.824184150618004, 403.262446483318911], -792.390221086213, 32.3122296669076, 3.55442418746343e-05),
        "lognormal": ([5.14176806104648, 1.23075796036919], -786.7310958016, 10.854492175791014, 0.145093141435636),
        "weibull": ([0.861447953452446, 306.813964344672740], -789.315330751136, 20.25364067226723819,
                    0.00504710724235663),
        "pareto": ([3.8274944015886, 948.5235775935483], -783.495646607722, 5.42948204466657, 0.60770273447892),
        "loglogistic": ([1.40343127556233, 177.45936910612372], -788.407344607603, 11.285287165644828,
                        0.126649974508101),
    },
    "open_trunc50": {
        "exponential": ([340.142802855393], -586.354976674377, 56.9185279367783, 1.89763475724796e-10),
        "gamma": ([0.378592155328498, 613.513853465299690], -575.752983482604, 10.2431282634189138, 0.0686322249928339),
        "lognormal": ([5.32916666897274, 1.07572689358440], -572.24755572313, 3.312516262980191, 0.651926000419591),
        "weibull": ([0.693598026826182, 220.623853893769962], -574.061753937468, 6.727986131385796, 0.241668957027303),
        "pareto": ([3.1204135799477, 698.7476774523966], -572.279224284204, 3.422277155352525, 0.635179318609344),
        "loglogistic": ([1.5998828859265, 206.1504101885972], -573.601677094107, 5.693318817787215, 0.337212930454979),
    },
}  # fmt: skip


@pytest.fixture(scope="module")
def grouped():
    return {
        "gdental": fit_losses(GD_C, counts=GD_N),
        "open_trunc50": fit_losses(GD_C[2:-1] + [math.inf], counts=GD_N[2:], truncation=50),
    }


@pytest.mark.parametrize("case", list(GROUPED))
def test_grouped_fits_match_r(grouped, case):
    res = grouped[case]
    table = res.tables["fits"].set_index("distribution")
    for dist, (par, ll, chi, pv) in GROUPED[case].items():
        got = list(res.values["params"][dist].values())
        np.testing.assert_allclose(got, par, rtol=REL, err_msg=f"{case} {dist}")  # R's optim: ~1e-7
        close(float(table.loc[dist, "log_likelihood"]), ll, rel=1e-10)
        close(float(table.loc[dist, "chi_square"]), chi, rel=2e-6)
        close(float(table.loc[dist, "p_value"]), pv, rel=2e-6)
    assert res.values["n"] == sum(GD_N if case == "gdental" else GD_N[2:])


@needs_mpl
def test_grouped_text_outputs_and_use(grouped):
    res = grouped["gdental"]
    assert res.values["best"] == "pareto" and res.values["grouped"] is True
    assert list(res.tables["fits"].columns)[-2:] == ["chi_square", "p_value"]
    text = txt(res)
    assert "10 groups" in text and "chi-square test" in text and "0.608" in text
    idn = txt(res, "id")
    assert "10 kelompok" in idn and "khi_kuadrat" in idn and "nilai_p" in idn
    assert "| chi\\_square |" in res.to_markdown() and "<table" in res._repr_html_()
    assert res.to_dict()["values"]["counts"] == GD_N
    assert "truncation" in txt(grouped["open_trunc50"]) and "tidak pernah dilaporkan" in txt(
        grouped["open_trunc50"], "id"
    )
    ax = res.plot()
    assert ax.get_xlabel() == "loss size" and len(ax.get_lines()) == 4
    ax = grouped["open_trunc50"].plot(top=2)
    assert len(ax.get_lines()) == 3
    # The fitted Pareto can be priced straight away.
    cov = coverage(res, deductible=50)
    assert cov.values["dist"] == "pareto"
    # Two-group data has no degrees of freedom left for the chi-square p-value.
    tiny = fit_losses([0, 100, math.inf], counts=[6, 4], dists="exponential")
    close(tiny.values["params"]["exponential"]["scale"], 100 / math.log(10 / 4), rel=1e-7)  # S(100) = 4/10
    assert math.isnan(tiny.tables["fits"]["p_value"].iloc[0])


def test_grouped_failures_are_reported(monkeypatch):
    real = lm._mle_grouped

    def flaky(dist, *args):
        if dist == "gamma":
            raise RuntimeError("no")
        return real(dist, *args)

    monkeypatch.setattr(lm, "_mle_grouped", flaky)
    res = fit_losses(GD_C, counts=GD_N, dists=("gamma", "lognormal"))
    assert res.values["params"]["gamma"] is None and "Could not fit: gamma" in txt(res)
    # A likelihood that is not finite at the "fitted" values also counts as a failure.
    monkeypatch.setattr(lm, "_grouped_loglik", lambda *a: -math.inf)
    monkeypatch.setattr(lm, "_mle_grouped", lambda *a: {"scale": 1.0})
    with pytest.raises(ValueError, match="none of the distributions"):
        fit_losses(GD_C, counts=GD_N, dists="exponential")
    monkeypatch.setattr(lm, "_loglik", lambda *a: -math.inf)
    monkeypatch.setattr(lm, "_mle", lambda *a: {"scale": 1.0})
    with pytest.raises(ValueError, match="none of the distributions"):
        fit_losses(DENTAL, dists="exponential")


def test_grouped_errors():
    with pytest.raises(ValueError, match="leave censoring out"):
        fit_losses(GD_C, counts=GD_N, censoring=4000)
    with pytest.raises(TypeError, match="lists of numbers"):
        fit_losses("0, 25", counts=GD_N)
    with pytest.raises(TypeError, match="must be numbers"):
        fit_losses(["a", "b", "c"], counts=[1, 2])
    with pytest.raises(ValueError, match="2 to 1,000 groups"):
        fit_losses([0, 1], counts=[5])
    with pytest.raises(ValueError, match="one more boundary than counts"):
        fit_losses([0, 1, 2], counts=[5, 5, 5])
    with pytest.raises(ValueError, match="only the last one may be math.inf"):
        fit_losses([0, math.inf, 5], counts=[5, 5])
    with pytest.raises(ValueError, match="go up"):
        fit_losses([0, 5, 5], counts=[5, 5])
    with pytest.raises(ValueError, match="go up"):
        fit_losses([-1, 5, 6], counts=[5, 5])
    with pytest.raises(ValueError, match="whole numbers"):
        fit_losses([0, 5, 6], counts=[5, 2.5])
    with pytest.raises(ValueError, match="at least 5 losses in at least 2 groups"):
        fit_losses([0, 5, 6], counts=[5, 0])
    with pytest.raises(ValueError, match="at or below the first boundary"):
        fit_losses([10, 20, 30], counts=[5, 5], truncation=15)


# ---------------------------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------------------------
# (case, dist, params, d, u, alpha, r, franchise, per_loss, per_payment, var_loss, var_payment, LER)
COVERAGE = [
    ("pareto", "pareto", {"shape": 3, "scale": 2000}, 500, 3000, 0.8, 0.1, False,
     426.737607649289, 788.831360946746, 401283.136067422, 456147.450850811, 0.336076817558299),
    ("pareto franchise", "pareto", {"shape": 3, "scale": 2000}, 500, 3000, 0.8, 0.1, True,
     643.127385630287, 1188.83136094675, 597721.285013843, 456147.450850811, 0.336076817558299),
    ("gamma", "gamma", {"shape": 3, "scale": 1.0}, 1, 7, 1, 0, False,
     1.98549382487242, 2.15885271386734, 2.49948259235263, 2.34346293655704, 0.325554357852356),
    ("lnorm", "lognormal", {"meanlog": 7, "sdlog": 1.5}, 1000, 25000, 0.9, 0.05, False,
     2056.01605283383, 3825.46884471651, 18295047.4340473, 27271182.5047428, 0.206999336233141),
    ("weibull franchise", "weibull", {"shape": 0.9, "scale": 1500}, 200, 5000, 1, 0.03, True,
     1500.12082927975, 1758.32315114397, 2087426.49216852, 1992713.34145591, 0.113278644171695),
]  # fmt: skip


@pytest.mark.parametrize("case", COVERAGE, ids=[c[0] for c in COVERAGE])
def test_coverage_matches_actuar(case):
    _, dist, p, d, u, a, r, fr, pl, pp, vl, vp, ler = case
    res = coverage(dist, p, deductible=d, limit=u, coinsurance=a, inflation=r, franchise=fr)
    v = res.values
    close(v["per_loss"], pl, rel=1e-9)
    close(v["per_payment"], pp, rel=1e-9)
    close(v["var_per_loss"], vl, rel=1e-7)  # R integrated the cdf of actuar::coverage numerically
    close(v["var_per_payment"], vp, rel=1e-7)
    close(v["ler"], ler, rel=1e-10)


def test_coverage_text_tables_and_inflation():
    res = coverage(
        "pareto", {"shape": 3, "scale": 2000}, deductible=500, limit=3000, coinsurance=0.8, inflation=0.1
    )
    close(res.values["per_loss_no_inflation"], 384.0, rel=1e-12)  # R: 0.8 (levpareto(3000) - levpareto(500))
    close(res.values["inflation_effect"], 426.737607649289 / 384 - 1, rel=1e-9)
    assert "leverage" in txt(res)
    assert "efek leverage" in txt(res, "id")
    assert list(res.tables) == ["payments", "limited_expected_values", "inflation"]
    assert "per_kerugian" in txt(res, "id")
    assert res.to_dict()["values"]["per_loss"] == pytest.approx(426.737607649289)
    assert "| measure |" in res.to_markdown() and "<table" in res._repr_html_()
    assert "pm.aggregate_loss" in res.next_step
    # A limit and no deductible: inflation raises payments by less than the losses.
    capped = coverage("lognormal", {"meanlog": 7, "sdlog": 1.5}, limit=5000, inflation=0.1)
    assert capped.values["inflation_effect"] < 0.1 and "caps the growth" in txt(capped)
    assert capped.values["ler"] == 0.0 and capped.values["prob_payment"] == 1.0
    # Neither: payments grow exactly with the losses.
    same = coverage("gamma", {"shape": 2, "scale": 10}, inflation=0.05)
    close(same.values["inflation_effect"], 0.05, rel=1e-9)
    assert "the same as the losses" in txt(same)
    # Franchise deductible with inflation.
    fr = coverage("gamma", {"shape": 2, "scale": 10}, deductible=5, franchise=True, inflation=0.05)
    assert "franchise" in txt(fr)
    from scipy import stats

    s5 = float(stats.gamma(2, scale=10).sf(5))
    close(
        fr.values["per_loss_no_inflation"],
        20 - lm.lev("gamma", {"shape": 2, "scale": 10}, 5.0) + 5 * s5,
        rel=1e-12,
    )


@needs_mpl
def test_coverage_heavy_tails_and_fit_input(fits):
    heavy = coverage("pareto", {"shape": 1.5, "scale": 1000}, deductible=100)
    assert heavy.values["var_per_loss"] == math.inf and heavy.values["var_per_payment"] == math.inf
    assert "infinite" in txt(heavy)
    no_mean = coverage("pareto", {"shape": 0.8, "scale": 1000}, deductible=100, limit=1e4)
    assert math.isnan(no_mean.values["ler"])
    best = coverage(fits["dental"], deductible=50)
    close(best.values["per_loss"], 335.5 * math.exp(-50 / 335.5), rel=1e-12)  # exponential: memoryless
    close(best.values["per_payment"], 335.5, rel=1e-12)
    lognormal = coverage("lognormal", fits["dental"], deductible=50)
    assert lognormal.values["dist"] == "lognormal"
    ax = best.plot()
    assert ax.get_title().startswith("What the policy pays")
    ax = coverage("gamma", {"shape": 2, "scale": 10}, deductible=5, limit=40, franchise=True).plot(title="x")
    assert ax.get_title() == "x"


def test_coverage_errors(fits):
    p = {"shape": 2, "scale": 10}
    with pytest.raises(TypeError, match="not text"):
        coverage("gamma", p, deductible="500")
    with pytest.raises(TypeError, match="deductible must be a number"):
        coverage("gamma", p, deductible=None)
    with pytest.raises(ValueError, match="larger than the deductible"):
        coverage("gamma", p, deductible=10, limit=5)
    with pytest.raises(ValueError, match="at most 1"):
        coverage("gamma", p, coinsurance=1.5)
    with pytest.raises(ValueError, match="> 0"):
        coverage("gamma", p, coinsurance=0)
    with pytest.raises(TypeError, match="True or False"):
        coverage("gamma", p, franchise="yes")
    with pytest.raises(ValueError, match=">= -0.99"):
        coverage("gamma", p, inflation=-1)
    with pytest.raises(ValueError, match="give the parameters"):
        coverage("gamma")
    with pytest.raises(TypeError, match="as a dictionary"):
        coverage("gamma", [1, 2])
    with pytest.raises(ValueError, match="needs the parameter 'scale'"):
        coverage("gamma", {"shape": 2})
    with pytest.raises(TypeError, match="must be a number"):
        coverage("gamma", {"shape": "a", "scale": 1})
    with pytest.raises(ValueError, match="finite number"):
        coverage("gamma", {"shape": math.inf, "scale": 1})
    with pytest.raises(ValueError, match="greater than 0"):
        coverage("gamma", {"shape": -1, "scale": 1})
    with pytest.raises(ValueError, match="no parameter 'rate'"):
        coverage("gamma", {"shape": 1, "scale": 1, "rate": 2})
    with pytest.raises(ValueError, match="leave params out"):
        coverage(fits["dental"], p)
    other = coverage("gamma", p)
    with pytest.raises(TypeError, match="result of fit_losses"):
        coverage(other)
    with pytest.raises(TypeError, match="dictionary or a fit_losses result"):
        coverage("gamma", other)
    failed = fit_losses(DENTAL, ("exponential",))
    with pytest.raises(ValueError, match="no gamma fit"):
        coverage("gamma", failed)


# ---------------------------------------------------------------------------------------------
# aggregate_loss
# ---------------------------------------------------------------------------------------------
GAMMA21 = {"shape": 2, "scale": 1.0}
AGG = [
    ("pois-gamma unbiased", "poisson", {"lambda": 10}, GAMMA21, 0.5, "unbiased", 64,
     [6.29312929766562e-05, 8.93435880431339e-05, 1.76703897071897e-04, 2.95393090980058e-04,
      4.60363438629073e-04, 6.81101259025893e-04],
     19.9999999915099, [30.5, 34.0, 41.0, 43.5],
     [35.4190842241902, 38.5498395794783, 45.0132719918420, 47.3669175142242], [3.091303757977047, 0.505427928159906]),
    ("pois-gamma rounding", "poisson", {"lambda": 10}, GAMMA21, 0.5, "rounding", 63,
     [5.91750955186854e-05, 8.69042562335375e-05, 1.71515614759854e-04, 2.88088329159037e-04,
      4.50627012538175e-04, 6.68630881112098e-04],
     19.9985007261769, [30.5, 34.0, 41.0, 43.5],
     [35.4089009094612, 38.5402778545769, 45.0048068229492, 47.3587912102805], [3.085307279568435, 0.502595845881174]),
    ("negbin-gamma unbiased", "negbin", {"size": 4, "prob": 0.3}, GAMMA21, 0.25, "unbiased", 126,
     [0.00831222421328870, 0.00109846631199741, 0.00183885448010602, 0.00235139788009394, 0.00274159899257715,
      0.00306683968351199],
     18.6666666475833, [34.75, 41.25, 55.25, 61.00],
     [43.9159280071350, 50.0125007190849, 63.4295132013834, 69.0102815737288], [4.12914804046122, 1.51523394652502]),
    ("binom-gamma rounding", "binomial", {"size": 20, "prob": 0.4}, GAMMA21, 0.25, "rounding", 125,
     [4.02314402499280e-05, 2.55111656815377e-05, 4.78425311010588e-05, 7.27310795488422e-05,
      1.03471418721610e-04, 1.42085208791797e-04],
     15.9999242885052, [23.75, 26.50, 31.75, 33.75],
     [27.3946959945096, 29.8351728297809, 34.6575964945342, 36.5336910419733], [0.9772643478981611, 0.0512554746384525]),
    ("pois-lnorm unbiased", "poisson", {"lambda": 12}, None, 0.05, "unbiased", 5561,
     [6.14528478697558e-06, 5.42567119758216e-08, 3.08063947795120e-07, 7.41902131407037e-07,
      1.22456373351066e-06, 1.67917445959350e-06],
     16.5255331456835, [25.20, 28.40, 35.30, 38.15],
     [29.6941575235289, 32.7012829577691, 39.4596203557164, 42.3445315678590], [1.346182415545428, 0.147373280397855]),
]  # fmt: skip


@pytest.mark.parametrize("case", AGG, ids=[c[0] for c in AGG])
def test_aggregate_matches_actuar(case):
    _, freq, fp, sev, h, disc, nsev, pmf, mean, var, cte, sl = case
    sevname, sevp = ("gamma", sev) if sev is not None else ("lognormal", {"meanlog": 0, "sdlog": 0.8})
    res = aggregate_loss(freq, fp, sevname, sevp, step=h, discretization=disc, retention=[20, 30])
    v = res.values
    assert v["severity_probs"].size == nsev
    np.testing.assert_allclose(v["probs"][:6], pmf, rtol=1e-9)
    close(v["mean_computed"], mean, rel=1e-9)
    np.testing.assert_allclose(v["var"], var, rtol=1e-12)
    np.testing.assert_allclose(v["tvar"], cte, rtol=1e-8)
    np.testing.assert_allclose(v["stop_loss"], sl, rtol=1e-8)


def test_aggregate_exact_moments_and_text():
    res = aggregate_loss("poisson", {"lambda": 10}, "gamma", GAMMA21, step=0.5)
    assert res.values["mean"] == pytest.approx(20) and res.values["variance"] == pytest.approx(60)
    assert res.values["retention"] == [20.0]
    text = txt(res)
    assert "Panjer recursion" in text and "VaR (value at risk)" in text and "1 year out of 200" in text
    idn = txt(res, "id")
    assert "rekursi Panjer" in idn and "premi_stop_loss" in idn
    d = res.to_dict()
    assert d["values"]["var"] == [30.5, 34.0, 41.0, 43.5]
    assert "| level |" in res.to_markdown() and "<table" in res._repr_html_()
    assert "pm.risk_measures" in res.next_step
    nb = aggregate_loss("negbin", {"size": 4, "mean": 2}, "gamma", GAMMA21, step=0.5, retention=5)
    assert nb.values["frequency_params"]["prob"] == pytest.approx(4 / 6)
    assert nb.values["mean"] == pytest.approx(4.0)
    po = aggregate_loss("pois", {"mean": 3}, "exp", {"scale": 2}, step=0.1)
    assert po.values["frequency_params"] == {"lambda": 3.0}
    # Default step: a "nice" number.
    auto = aggregate_loss("poisson", {"lambda": 10}, "gamma", GAMMA21)
    assert auto.values["step"] in (0.05, 0.02, 0.025, 0.01)
    close(auto.values["mean_computed"], 20, rel=1e-6)


def test_aggregate_with_fit_and_heavy_tail(fits):
    res = aggregate_loss("poisson", {"lambda": 2}, fits["dental"], step=5)
    close(res.values["mean"], 2 * 335.5, rel=1e-12)
    close(res.values["mean_computed"], 2 * 335.5, rel=1e-6)
    heavy = aggregate_loss("poisson", {"lambda": 1}, "pareto", {"shape": 1.5, "scale": 1})
    assert heavy.values["variance"] == math.inf
    assert "beyond the grid" in txt(heavy) and "melewati grid" in txt(heavy, "id")
    # The rare totals beyond the grid are counted at its end, so the probabilities still add up to 1;
    # capping claims at 10,000 loses E[(X - 10000)+] = 2 / sqrt(10001) = 0.02 of the mean of 2.
    assert heavy.values["probs"].sum() == pytest.approx(1.0, abs=1e-12)
    close(heavy.values["mean_computed"], 2 - 2 / math.sqrt(10001), rel=1e-3)


@needs_mpl
def test_aggregate_simulation():
    res = aggregate_loss("poisson", {"lambda": 10}, "gamma", GAMMA21, method="simulation", n=200_000, seed=3)
    v = res.values
    se = v["mean_se"]
    assert abs(v["mean_computed"] - 20) < 4 * se
    assert v["variance_computed"] == pytest.approx(60, rel=0.02)
    # VaR / CTE close to the exact recursive values (actuar) and to R's own simulation.
    np.testing.assert_allclose(v["var"], [30.5, 34.0, 41.0, 43.5], rtol=0.02)
    np.testing.assert_allclose(v["tvar"], [35.419, 38.550, 45.013, 47.367], rtol=0.02)
    again = aggregate_loss(
        "poisson", {"lambda": 10}, "gamma", GAMMA21, method="simulation", n=200_000, seed=3
    )
    assert again.values["var"] == v["var"]  # same seed, same numbers
    assert "simulated years" in txt(res) and "tahun simulasi" in txt(res, "id")
    nb = aggregate_loss("negbin", {"size": 4, "prob": 0.3}, "gamma", GAMMA21, method="simulation", n=50_000)
    assert abs(nb.values["mean_computed"] - 18.6667) < 4 * nb.values["mean_se"]
    bi = aggregate_loss(
        "binomial", {"size": 20, "prob": 0.4}, "gamma", GAMMA21, method="simulation", n=50_000
    )
    assert abs(bi.values["mean_computed"] - 16) < 4 * bi.values["mean_se"]
    assert bi.values["stop_loss"][0] > 0
    ax = bi.plot()
    assert ax.get_ylabel() == "density"
    ax = aggregate_loss("poisson", {"lambda": 3}, "gamma", GAMMA21, step=0.25).plot(title="t")
    assert ax.get_title() == "t"


def test_aggregate_errors():
    with pytest.raises(ValueError, match="give frequency_params"):
        aggregate_loss("poisson")
    with pytest.raises(TypeError, match="'poisson', 'negbin' or 'binomial'"):
        aggregate_loss(3, {"lambda": 1})
    with pytest.raises(ValueError, match="got 'geometric'"):
        aggregate_loss("geometric", {"lambda": 1})
    with pytest.raises(TypeError, match="as a dictionary"):
        aggregate_loss("poisson", [1])
    with pytest.raises(ValueError, match="'size' is missing"):
        aggregate_loss("binomial", {"prob": 0.3}, "gamma", GAMMA21)
    with pytest.raises(ValueError, match="no parameter 'mu'"):
        aggregate_loss("poisson", {"lambda": 1, "mu": 2}, "gamma", GAMMA21)
    with pytest.raises(ValueError, match="below 1"):
        aggregate_loss("negbin", {"size": 1, "prob": 1}, "gamma", GAMMA21)
    with pytest.raises(ValueError, match="whole number"):
        aggregate_loss("binomial", {"size": 2.5, "prob": 0.3}, "gamma", GAMMA21)
    with pytest.raises(ValueError, match="too large"):
        aggregate_loss("poisson", {"lambda": 2e7}, "gamma", GAMMA21)
    with pytest.raises(ValueError, match="method must be"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, method="fft")
    with pytest.raises(ValueError, match="discretization must be"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, discretization="upper")
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, levels=[1.5])
    with pytest.raises(TypeError, match="levels must be numbers"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, levels=["x"])
    with pytest.raises(TypeError, match="seed must be"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, seed=-1)
    with pytest.raises(ValueError, match="> 0"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, step=0)
    with pytest.raises(ValueError, match="too small for the Panjer recursion"):
        aggregate_loss("poisson", {"lambda": 2000}, "gamma", GAMMA21, step=0.5)
    with pytest.raises(ValueError, match="between 1,000 and"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, method="simulation", n=10)
    with pytest.raises(TypeError, match="whole number"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, method="simulation", n=1000.5)
    with pytest.raises(ValueError, match="claim draws"):
        aggregate_loss("poisson", {"lambda": 1000}, "gamma", GAMMA21, method="simulation", n=100_000)
    with pytest.raises(ValueError, match="1 to 50 retentions"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, step=0.5, retention=[])
    with pytest.raises(ValueError, match=">= 0"):
        aggregate_loss("poisson", {"lambda": 1}, "gamma", GAMMA21, step=0.5, retention=[-1])


def test_aggregate_grid_cap(monkeypatch):
    monkeypatch.setattr(lm, "MAX_GRID", 2000)
    with pytest.raises(ValueError, match="covers only"):
        aggregate_loss("poisson", {"lambda": 50}, "gamma", GAMMA21, step=0.05)


def test_small_helpers():
    assert lm._nice_step(0.037) == 0.025 and lm._nice_step(7.0) == 5.0 and lm._nice_step(1.9) == 1.0
    assert lm._nice_step(0.21) == 0.2
    assert lm.empirical_var(np.arange(1.0, 101.0), 0.95) == 95.0  # R quantile(type = 1)
    assert math.isnan(lm.empirical_tvar(np.arange(1.0, 11.0), 0.99))
    assert lm.check_levels(0.9, "f") == [0.9]
    assert math.isnan(lm.discrete_tvar(np.array([0.0, 1.0]), np.array([0.5, 0.5]), 0.9))
    assert lm.dist_name("Lomax", "f") == "pareto" and lm.dist_name("log_normal", "f") == "lognormal"
