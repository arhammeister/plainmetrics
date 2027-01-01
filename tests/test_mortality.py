"""Tests for plainmetrics.mortality (0.5.0).

Reference numbers come from tests/reference/mortality.R (R 4.3.3, lifecontingencies 1.7.0, stats
glm and poisson.test); each block says which R function produced them.
"""

import json

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest
import statsmodels.api as sm  # noqa: E402

from plainmetrics._calc import CalcResult  # noqa: E402
from plainmetrics.mortality import (  # noqa: E402
    _table_arrays,
    actual_vs_expected,
    cbd_model,
    graduate,
    lee_carter,
    life_table,
    multiple_decrement,
    survival_probability,
)

try:  # the "oldest" CI job runs without matplotlib; chart tests are skipped there
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAS_MPL = True
except ImportError:  # pragma: no cover - only without matplotlib
    HAS_MPL = False
needs_mpl = pytest.mark.skipif(not HAS_MPL, reason="needs matplotlib")


REL = 1e-6

# ---------------------------------------------------------------------------------------------
# Data sets (the same formulas are in tests/reference/mortality.R)
# ---------------------------------------------------------------------------------------------

Q10 = [0.02, 0.005, 0.004, 0.006, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]


def ilt_frame():
    """Illustrative Life Table: Makeham A = 0.0007, B = 0.00005, c = 10^0.04, ages 13 to 140."""
    a, b, c = 0.0007, 0.00005, 10**0.04
    x = np.arange(13, 141)
    sp = np.exp(-a * x - b / np.log(c) * (c**x - 1))
    return pd.DataFrame({"age": x, "lx": 100000 * sp / sp[0]})


@pytest.fixture(scope="module")
def ilt():
    return life_table(ilt_frame())


def grad_data():
    age = np.arange(40, 90)
    e = np.round(10000 * np.exp(-0.03 * (age - 40)))
    d = np.round(e * (0.0007 + 0.00005 * 1.1 ** (age + 0.5)) * (1 + 0.15 * np.sin(age)))
    return pd.DataFrame({"age": age, "deaths": d, "exposure": e})


def lc_surface(noise=0.02):
    ages, years = np.arange(60, 70), np.arange(2000, 2015)
    a0 = -5 + 0.09 * (ages - 60)
    bb = 1 + 0.1 * (ages - 60)
    b0 = bb / bb.sum()
    k0 = -2 * (years - 2007) + 1.5 * np.sin(years)
    k0 = k0 - k0.mean()
    i, j = np.arange(1, 11)[:, None], np.arange(1, 16)[None, :]
    logm = a0[:, None] + b0[:, None] * k0[None, :] + noise * np.sin(1.3 * i + 0.7 * j)
    return pd.DataFrame(np.exp(logm), index=ages, columns=years), a0, b0, k0


def cbd_surface(noise=0.01):
    ages, years = np.arange(60, 90), np.arange(2000, 2015)
    xbar = ages.mean()
    k1 = -3.2 - 0.02 * (years - 2000) + 0.01 * np.cos(years)
    k2 = 0.1 + 0.0005 * (years - 2000) + 0.0003 * np.sin(2 * years)
    i, j = np.arange(1, 31)[:, None], np.arange(1, 16)[None, :]
    lq = k1[None, :] + (ages - xbar)[:, None] * k2[None, :] + noise * np.sin(0.9 * i + 1.1 * j)
    q = 1 / (1 + np.exp(-lq))
    return pd.DataFrame(q, index=ages, columns=years), k1, k2


def flat(text):
    """The text with every run of spaces and line breaks made one space (explain() wraps lines)."""
    return " ".join(text.split())


def check_outputs(res, plot=True):
    """Every way of showing a result works, in both languages."""
    assert isinstance(res, CalcResult)
    en, idn = res.explain(), res.explain(language="id")
    assert en != idn and len(en) > 100 and len(idn) > 100
    assert "{" not in en and "{" not in idn
    md = res.to_markdown(language="id")
    assert md.startswith("**")
    assert "<div" in res._repr_html_()
    json.dumps(res.to_dict(), default=str)
    assert res.summary()
    if plot and HAS_MPL:
        ax = res.plot()
        assert ax is not None
        plt.close("all")
    return en, idn


# ---------------------------------------------------------------------------------------------
# life_table
# ---------------------------------------------------------------------------------------------


def test_life_table_from_qx_matches_lifecontingencies():
    res = life_table({"age": list(range(10)), "qx": Q10})
    tab = res.tables["life_table"]
    # lifecontingencies::probs2lifetable(q, radix = 100000, type = "qx")@lx (closes with q = 1 at age 10)
    r_lx = [1e5, 98000, 97510, 97119.96, 96537.24024, 95571.8678376, 93660.430480848, 88977.4089568056,
            80079.668061125, 60059.7510458438, 30029.8755229219]  # fmt: skip
    assert tab["lx"].to_numpy() == pytest.approx(r_lx, rel=1e-12)
    assert res.values["closed"] is True and res.values["last_age"] == 10
    t = tab.set_index("age")
    # exn(lt, x) curtate and type = "complete"
    assert t.loc[0, "ex_curtate"] == pytest.approx(8.37546202145144, rel=REL)
    assert t.loc[3, "ex_curtate"] == pytest.approx(5.61075439225, rel=REL)
    assert t.loc[9, "ex_curtate"] == pytest.approx(0.5, rel=REL)
    assert t.loc[10, "ex_curtate"] == 0
    assert t.loc[0, "ex"] == pytest.approx(8.87546202145144, rel=REL)
    assert t.loc[3, "ex"] == pytest.approx(6.11075439225, rel=REL)
    assert t.loc[10, "ex"] == pytest.approx(0.5, rel=REL)
    # Tx(lt, 0), Tx(lt, 5), Lxt(lt, 4, 1), mxt(lt, 4, 1)
    assert t.loc[0, "Tx"] == pytest.approx(887546.202145144, rel=REL)
    assert t.loc[5, "Tx"] == pytest.approx(400593.067986344, rel=REL)
    assert t.loc[4, "Lx"] == pytest.approx(96054.5540388, rel=REL)
    assert t.loc[4, "mx"] == pytest.approx(0.0100502512562814, rel=REL)
    # identities
    assert np.allclose(t["ex"] - t["ex_curtate"], 0.5)
    assert np.allclose(t["lx"] * t["qx"], t["dx"])
    assert t["dx"].sum() == pytest.approx(1e5)
    assert res.values["life_expectancy"] == pytest.approx(8.87546202145144, rel=REL)
    assert res.values["half_alive_age"] == pytest.approx(9 + (60059.7510458438 - 50000) / 30029.8755229219)
    en, idn = check_outputs(res)
    assert "closed" in en and "ditutup" in idn


@needs_mpl
def test_life_table_ilt_matches_lifecontingencies_and_soa08(ilt):
    t = ilt.tables["life_table"].set_index("age")
    # exn(ilt, 50) and exn(ilt, 50, type = "complete"); soa08Act gives the same to 1e-10
    assert t.loc[50, "ex_curtate"] == pytest.approx(26.5928262768244, rel=REL)
    assert t.loc[50, "ex"] == pytest.approx(27.0928262768244, rel=REL)
    assert t.loc[50, "ex_curtate"] == pytest.approx(26.592826278022, rel=1e-9)
    assert ilt.values["closed"] is False  # lx kept as given; the last age closes by itself
    assert ilt.values["source"] == "lx"
    for what in ("dx", "qx", "ex"):
        ilt.plot(what=what)
    if HAS_MPL:
        plt.close("all")
    with pytest.raises(ValueError, match="what must be"):
        ilt.plot(what="zz")


def test_life_table_from_mx_and_deaths_round_trip():
    base = life_table({"age": list(range(10)), "qx": Q10}).tables["life_table"]
    m = (base["qx"] / (1 - 0.5 * base["qx"])).to_numpy()[:-1]  # UDD central rates (mxt)
    e = np.linspace(1000, 500, 10)
    by_m = life_table({"age": range(10), "mx": m})
    by_d = life_table({"umur": range(10), "deaths": m * e, "exposure": e})
    assert by_m.tables["life_table"]["qx"].to_numpy()[:-1] == pytest.approx(Q10, rel=1e-12)
    assert by_d.tables["life_table"]["lx"].to_numpy() == pytest.approx(base["lx"].to_numpy(), rel=1e-12)
    assert by_d.values["source"] == "deaths"
    en, idn = check_outputs(by_d, plot=False)
    # explain() wraps long lines, so compare the text with line breaks turned back into spaces.
    assert "m / (1 + m/2)" in flat(en) and "tersebar merata" in flat(idn)
    cf = life_table({"age": range(10), "mx": m}, assumption="constant_force")
    assert cf.tables["life_table"]["qx"].to_numpy()[:-1] == pytest.approx(1 - np.exp(-m))
    assert "exp(-m)" in flat(cf.explain())


def test_life_table_inputs_and_closing():
    rows = [{"age": 2, "qx": 1.0}, {"age": 0, "qx": 0.1}, {"age": 1, "qx": 0.2}]
    res = life_table(rows)  # sorted by age; already closed
    assert res.values["closed"] is False
    assert res.tables["life_table"]["lx"].tolist() == pytest.approx([1e5, 9e4, 7.2e4])
    lx = life_table(pd.DataFrame({"age": [0, 1, 2, 3], "lx": [1000, 900, 500, 0]}))
    assert lx.tables["life_table"]["age"].tolist() == [0, 1, 2]  # trailing zero dropped
    named = life_table(pd.DataFrame({"x": [0, 1], "prob": [0.5, 1.0]}), age="x", qx="prob", radix=10)
    assert named.values["radix"] == 10
    custom = life_table(
        pd.DataFrame({"x": [0, 1], "D": [5, 10], "E": [100, 10]}), age="x", deaths="D", exposure="E"
    )
    assert custom.tables["life_table"]["qx"][0] == pytest.approx(0.05 / 1.025)


@pytest.mark.parametrize(
    ("data", "kwargs", "error", "match"),
    [
        (5, {}, TypeError, "give a table"),
        ([], {}, TypeError, "give a table"),
        ({"age": [0, 1], "qx": [0.1]}, {}, ValueError, "same length"),
        (pd.DataFrame({"age": [], "qx": []}), {}, ValueError, "empty"),
        ({"age": [0, 1], "qx": [0.1, 1]}, {"assumption": "x"}, ValueError, "assumption"),
        ({"age": [0, 1], "qx": [0.1, 1]}, {"radix": -1}, ValueError, "radix"),
        ({"age": [0, 1], "qx": [0.1, 1]}, {"radix": "a"}, TypeError, "radix"),
        ({"age": [0, 1], "qx": [0.1, 1]}, {"age": 3}, TypeError, "column name"),
        ({"age": [0, 1], "qx": [0.1, 1]}, {"qx": "nope"}, ValueError, "no column called"),
        ({"years": [0, 1], "qx": [0.1, 1]}, {}, ValueError, "could not find the age"),
        ({"age": [0, 1], "other": [0.1, 1]}, {}, ValueError, "needs a qx, lx or mx"),
        ({"age": [0, 1], "qx": ["a", "b"]}, {}, ValueError, "numbers only"),
        ({"age": [0, 1], "qx": [0.1, np.nan]}, {}, ValueError, "missing"),
        ({"age": [0, 1], "qx": [0.1, -1]}, {}, ValueError, "negative"),
        ({"age": [0, 1], "qx": [0.1, 1.5]}, {}, ValueError, "cannot be above 1"),
        ({"age": [0.5, 1.5], "qx": [0.1, 1]}, {}, ValueError, "whole numbers"),
        ({"age": [0, 2], "qx": [0.1, 1]}, {}, ValueError, "one year at a time"),
        ({"age": [0, 300], "qx": [0.1, 1]}, {}, ValueError, "between 0 and 200"),
        ({"age": [199, 200], "qx": [0.1, 0.5]}, {}, ValueError, "last qx must be 1"),
        ({"age": [0, 1, 2], "qx": [0.1, 1, 0.5]}, {}, ValueError, "remove the ages after 1"),
        ({"age": [0, 1], "qx": [0.1, 1], "lx": [1, 1]}, {"qx": "qx", "lx": "lx"}, ValueError, "only one"),
        ({"age": [0, 1, 2], "lx": [0, 5, 1]}, {}, ValueError, "first age must be above 0"),
        ({"age": [0, 1, 2], "lx": [5, 0, 1]}, {}, ValueError, "then above 0 again"),
        ({"age": [0, 1, 2], "lx": [5, 6, 1]}, {}, ValueError, "goes up"),
        ({"age": [0, 1], "deaths": [1, 1], "exposure": [0, 5]}, {}, ValueError, "exposure is 0"),
        ({"age": [0, 1], "mx": [2.5, 1]}, {}, ValueError, "2 or more"),
    ],
)
def test_life_table_errors(data, kwargs, error, match):
    with pytest.raises(error, match=match):
        life_table(data, **kwargs)


def test_life_table_size_limit():
    big = pd.DataFrame({"age": np.zeros(100_001), "qx": 0.1})
    with pytest.raises(ValueError, match="limit"):
        life_table(big)


# ---------------------------------------------------------------------------------------------
# survival_probability
# ---------------------------------------------------------------------------------------------


def test_survival_probability_matches_pxt_qxt(ilt):
    # pxt(ilt, 50, 10), qxt(ilt, 50.3, 2.6, fractional = "linear"), pxt(ilt, 50.5, 0.25)
    assert survival_probability(ilt, 50, 10).values["tpx"] == pytest.approx(0.914776512834282, rel=REL)
    assert survival_probability(ilt, 50, 10).values["tqx"] == pytest.approx(0.0852234871657183, rel=REL)
    assert survival_probability(ilt, 50.3, 2.6).values["tqx"] == pytest.approx(0.0167557360793851, rel=REL)
    assert survival_probability(ilt, 50.5, 0.25).values["tpx"] == pytest.approx(0.998515630979275, rel=REL)
    # pxt(ilt, 50, 5) - pxt(ilt, 50, 15) and pxt(ilt, 60.25, 2.5) - pxt(ilt, 60.25, 4)
    res = survival_probability(ilt, 50, t=10, deferral=5)
    assert res.values["deferred_tqx"] == pytest.approx(0.123663181258458, rel=REL)
    assert survival_probability(ilt, 60.25, 1.5, 2.5).values["deferred_tqx"] == pytest.approx(
        0.0257330015603288, rel=REL
    )
    # soa08Act gives the same 5|10 q50 (published Illustrative Life Table)
    assert res.values["deferred_tqx"] == pytest.approx(0.123663181328062, rel=1e-8)
    en, idn = check_outputs(res)
    assert "5|10q50" in en and "antara umur 55 dan 65" in idn
    frac = survival_probability(ilt, 50.5, 0.25)
    assert "straight line" in frac.explain()
    beyond = survival_probability(ilt, 139, 5)
    assert beyond.values["tpx"] == 0


def test_survival_probability_dataframe_inputs():
    by_q = survival_probability(pd.DataFrame({"age": [0, 1], "qx": [0.1, 0.5]}), 0, 2)
    assert by_q.values["tpx"] == pytest.approx(0.45)  # closed at age 2
    by_l = survival_probability(pd.DataFrame({"age": [0, 1, 2], "lx": [100, 80, 40]}), 0.5, 1)
    assert by_l.values["tpx"] == pytest.approx(60 / 90)


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((10, 1), ValueError, "between 13 and 140"),
        ((150, 1), ValueError, "between 13 and 140"),
        (("50", 1), TypeError, "age must be a number"),
        ((50, float("inf")), ValueError, "finite"),
        ((50, -1), ValueError, "0 or more"),
        ((50, 1000), ValueError, "at most"),
    ],
)
def test_survival_probability_errors(ilt, args, error, match):
    with pytest.raises(error, match=match):
        survival_probability(ilt, *args)


def test_table_inputs_errors():
    bad = graduate(grad_data(), method="gompertz")
    with pytest.raises(ValueError, match="result of pm.life_table"):
        _table_arrays(bad, "f")
    with pytest.raises(ValueError, match="needs a qx"):
        _table_arrays(pd.DataFrame({"age": [1, 2], "x2": [1, 2]}), "f")
    with pytest.raises(ValueError, match="cannot be above 1"):
        _table_arrays(pd.DataFrame({"age": [1, 2], "qx": [0.5, 2]}), "f")


# ---------------------------------------------------------------------------------------------
# graduate
# ---------------------------------------------------------------------------------------------


def test_gompertz_matches_glm_in_r_and_statsmodels():
    data = grad_data()
    res = graduate(data, method="gompertz")
    # glm(D ~ y, family = poisson, offset = log(E)), y = age + 0.5
    assert res.values["B"] == pytest.approx(6.19673104703348e-05, rel=REL)
    assert res.values["c"] == pytest.approx(1.09720769558012, rel=REL)
    assert res.values["se_log_B"] == pytest.approx(0.0698119545973599, rel=1e-5)
    assert res.values["se_log_c"] == pytest.approx(0.000904183940137639, rel=1e-5)
    assert res.values["chi2"] == pytest.approx(106.389051916147, rel=REL)
    assert res.values["df"] == 48
    # the same model in statsmodels
    y = data["age"].to_numpy() + 0.5
    glm = sm.GLM(
        data["deaths"], sm.add_constant(y), family=sm.families.Poisson(), offset=np.log(data["exposure"])
    )
    fit = glm.fit(tol=1e-12)
    assert np.log(res.values["B"]) == pytest.approx(fit.params.iloc[0], rel=1e-8)
    assert np.log(res.values["c"]) == pytest.approx(fit.params.iloc[1], rel=1e-8)
    assert res.values["se_log_B"] == pytest.approx(fit.bse.iloc[0], rel=1e-6)
    assert res.values["graduated_rate"] == pytest.approx(fit.fittedvalues / data["exposure"], rel=1e-8)
    assert res.values["actual"] == 9040
    en, idn = check_outputs(res)
    assert "Gompertz" in en and "hukum Gompertz" in idn
    assert res.problem is True  # p < 0.05 on these wavy data


def test_makeham_matches_r_optim():
    data = grad_data()
    res = graduate(data, method="makeham")
    # optim(BFGS) on the Poisson log-likelihood in tests/reference/mortality.R
    assert res.values["A"] == pytest.approx(0.00072342998843056, rel=1e-5)
    assert res.values["B"] == pytest.approx(4.89600827943792e-05, rel=1e-5)
    assert res.values["c"] == pytest.approx(1.10028557236489, rel=1e-6)
    assert res.values["chi2"] == pytest.approx(102.037600850231, rel=1e-6)
    y = data["age"].to_numpy() + 0.5
    d, e = data["deaths"].to_numpy(), data["exposure"].to_numpy()
    mu = res.values["A"] + res.values["B"] * res.values["c"] ** y
    nll = -np.sum(d * np.log(e * mu) - e * mu)
    assert nll <= -40930.4042538563 + 1e-7  # at least as good as R's optimum
    assert list(res.tables["parameters"]["parameter"]) == ["A", "B", "c"]
    en, idn = check_outputs(res)
    assert "Makeham" in en and "bagian penuaan" in idn


def test_laws_recover_known_parameters_without_noise():
    age = np.arange(30, 100)
    e = np.full(len(age), 5000.0)
    mu = 0.0005 + 0.00004 * 1.105 ** (age + 0.5)
    data = pd.DataFrame({"age": age, "deaths": e * mu, "exposure": e})
    mk = graduate(data, method="makeham")
    assert (mk.values["A"], mk.values["B"], mk.values["c"]) == pytest.approx(
        (0.0005, 0.00004, 1.105), rel=1e-7
    )
    assert mk.values["chi2"] == pytest.approx(0, abs=1e-12)
    assert mk.problem is False
    gp = pd.DataFrame({"age": age, "deaths": e * 0.00004 * 1.105 ** (age + 0.5), "exposure": e})
    gz = graduate(gp, method="gompertz")
    assert (gz.values["B"], gz.values["c"]) == pytest.approx((0.00004, 1.105), rel=1e-9)
    # graduated qx = 1 - exp(-integral of mu over the year)
    x = age[0]
    integral = 0.00004 * 1.105**x * (1.105 - 1) / np.log(1.105)
    assert gz.values["graduated_qx"][0] == pytest.approx(1 - np.exp(-integral), rel=1e-9)


def test_whittaker_matches_r_solve():
    data = grad_data()
    # solve(diag(w) + h t(K) K, w u), u = log(D/E), w = D/mean(D), K = diff(diag(n), differences = z)
    ref = {
        (2, 10): (
            -5.79486333059638,
            -3.71309312689851,
            -1.30200421423219,
            10.5659622737799,
            67.9104324667979,
        ),
        (2, 1000): (
            -5.8365230753971,
            -3.71934992075679,
            -1.35708057208505,
            3.93152427169695,
            101.171087414078,
        ),
        (3, 10): (
            -5.77023540945538,
            -3.71210548021721,
            -1.26358328198822,
            12.5396961061852,
            59.8634373613089,
        ),
        (3, 1000): (
            -5.79205363070743,
            -3.72332138290448,
            -1.33220348337852,
            6.52268127013618,
            98.0559846231488,
        ),
    }
    for (z, h), (v1, v25, v50, edf, chi2) in ref.items():
        res = graduate(data, h=h, order=z)
        v = np.log(res.values["graduated_rate"])
        assert (v[0], v[24], v[49]) == pytest.approx((v1, v25, v50), rel=1e-9)
        assert res.values["edf"] == pytest.approx(edf, rel=1e-9)
        assert res.values["chi2"] == pytest.approx(chi2, rel=1e-9)
        assert res.values["df"] == pytest.approx(50 - edf)


def test_whittaker_properties():
    data = grad_data()
    u = np.log(data["deaths"] / data["exposure"]).to_numpy()
    w = (data["deaths"] / data["deaths"].mean()).to_numpy()
    x = data["age"].to_numpy(dtype=float)
    for z in (2, 3):
        v = np.log(graduate(data, h=50, order=z).values["graduated_rate"])
        # the first z moments are kept: sum w x^j (u - v) = 0 for j < z (London, Graduation, 1985)
        for j in range(z):
            assert np.sum(w * x**j * (u - v)) == pytest.approx(0, abs=1e-8 * np.sum(w * np.abs(x**j * u)))
    assert np.log(graduate(data, h=0).values["graduated_rate"]) == pytest.approx(u, rel=1e-10)
    line = pd.DataFrame({"age": np.arange(50, 60), "rate": 0.01 + 0.002 * np.arange(10)})
    flat = graduate(line, rate="rate", h=1e6, log_scale=False)
    assert flat.values["graduated_rate"] == pytest.approx(line["rate"].to_numpy(), rel=1e-8)
    en, idn = check_outputs(flat)
    assert "cannot be tested" in en and "tidak dapat diuji" in idn
    assert flat.problem is None


def test_whittaker_options():
    data = grad_data()
    plain = graduate(data, log_scale=False, h=5)
    assert plain.values["log_scale"] is False
    w = np.linspace(1, 2, 50)
    data["w"] = w
    by_col = graduate(data, weights="w")
    by_arr = graduate(data, weights=w)
    assert by_col.values["graduated_rate"] == pytest.approx(by_arr.values["graduated_rate"])
    rates = graduate(data, rate="deaths", weights=np.ones(50))  # any column can be the rate
    assert len(rates.values["graduated_rate"]) == 50
    zeros = data.copy()
    zeros.loc[3, "deaths"] = 0
    assert np.isfinite(graduate(zeros).values["graduated_rate"]).all()  # weight 0 at that age


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"method": "spline"}, ValueError, "method must be"),
        ({"log_scale": 1}, TypeError, "log_scale"),
        ({"h": "big"}, TypeError, "h must be a number"),
        ({"h": -1}, ValueError, "between 0 and 1e12"),
        ({"order": 4}, ValueError, "order must be 2 or 3"),
        ({"weights": object()}, TypeError, "weights must be"),
        ({"weights": [1, 2]}, ValueError, "50 numbers"),
        ({"weights": np.r_[1, 1, np.zeros(48)]}, ValueError, "need a weight above 0"),
    ],
)
def test_graduate_errors(kwargs, error, match):
    with pytest.raises(error, match=match):
        graduate(grad_data(), **kwargs)


def test_graduate_data_errors():
    small = grad_data().head(4)
    with pytest.raises(ValueError, match="at least 5 ages"):
        graduate(small)
    nodeaths = grad_data().assign(deaths=0.0)
    with pytest.raises(ValueError, match="no deaths"):
        graduate(nodeaths)
    noexp = grad_data()
    noexp.loc[2, "exposure"] = 0
    with pytest.raises(ValueError, match="exposure is 0"):
        graduate(noexp)
    rates_only = pd.DataFrame({"age": range(5), "rate": [0.1, 0, 0.2, 0.3, 0.4]})
    with pytest.raises(ValueError, match="no logarithm"):
        graduate(rates_only)
    with pytest.raises(ValueError, match="could not find the deaths"):
        graduate(rates_only, method="gompertz")
    wild = pd.DataFrame({"age": range(6), "rate": [0.001, 0.5, 0.0001, 0.6, 0.0001, 0.001]})
    with pytest.raises(ValueError, match="0 or below"):
        graduate(wild, h=1e6, order=3, log_scale=False)
    # Almost no deaths at the youngest ages: the Makeham constant A comes out negative, which has no meaning.
    few_young = pd.DataFrame(
        {"age": range(40, 50), "exposure": 1000.0, "deaths": [0, 0, 0, 1, 5, 20, 60, 150, 300, 600]}
    )
    with pytest.raises(ValueError, match="negative base death rate A"):
        graduate(few_young, method="makeham")


def test_graduate_falling_rates_are_described_as_falling():
    falling = pd.DataFrame(
        {"age": range(40, 50), "exposure": 1000.0, "deaths": [50, 40, 30, 20, 12, 8, 6, 5, 5, 6]}
    )
    gom = graduate(falling, method="gompertz")
    assert gom.values["c"] < 1
    assert "falls by" in flat(gom.explain()) and "turun" in flat(gom.explain(language="id"))
    mak = graduate(falling, method="makeham")
    assert mak.values["A"] > 0 and mak.values["c"] < 1
    assert "falls by" in flat(mak.explain())


# ---------------------------------------------------------------------------------------------
# Lee-Carter and CBD
# ---------------------------------------------------------------------------------------------


def test_lee_carter_matches_r_svd():
    wide, *_ = lc_surface()
    res = lee_carter(wide)
    # svd() of the centred log rates in tests/reference/mortality.R
    assert res.values["a"][:3] == pytest.approx(
        [-5.00193193367509, -4.9131419503871, -4.8197490024212], rel=REL
    )
    assert res.values["b"][[0, 9]] == pytest.approx([0.0693554283850279, 0.131455322528729], rel=REL)
    assert res.values["k"][[0, 14]] == pytest.approx([15.3104210006391, -14.4568563896022], rel=REL)
    assert res.values["drift"] == pytest.approx(-2.12623409930295, rel=REL)
    assert res.values["sigma"] == pytest.approx(1.07035331359403, rel=REL)
    assert res.values["explained"] == pytest.approx(0.99975958084936, rel=REL)
    fc = res.tables["forecast"]
    assert fc["k"].iloc[0] == pytest.approx(-16.5830904889052, rel=REL)
    assert fc["k"].iloc[9] == pytest.approx(-35.7191973826318, rel=REL)
    assert fc["lower"].iloc[9] == pytest.approx(-44.4051379200443, rel=REL)
    assert fc["upper"].iloc[9] == pytest.approx(-27.0332568452192, rel=REL)
    f = res.values["forecast_rates"]
    m65 = f[(f.age == 65) & (f.year == 2024)].rate.iloc[0]
    assert np.log(m65) == pytest.approx(-8.25910895123102, rel=REL)
    assert np.sum(res.values["b"]) == pytest.approx(1) and np.sum(res.values["k"]) == pytest.approx(
        0, abs=1e-9
    )
    en, idn = check_outputs(res)
    assert "fall" in en and "turun" in idn
    assert "2,0" not in en  # years shown plainly


def test_lee_carter_exact_recovery_and_long_input():
    wide, a0, b0, k0 = lc_surface(noise=0.0)
    res = lee_carter(wide, horizon=3, conf=0.8)
    assert res.values["a"] == pytest.approx(a0, rel=1e-10)
    assert res.values["b"] == pytest.approx(b0, rel=1e-10)
    assert res.values["k"] == pytest.approx(k0, rel=1e-9, abs=1e-9)
    assert res.values["explained"] == pytest.approx(1)
    long = wide.stack().rename("m").reset_index()
    long.columns = ["age", "year", "m"]
    long["exposure"] = 1000.0
    long["deaths"] = long["m"] * 1000
    by_d = lee_carter(long[["age", "year", "deaths", "exposure"]], horizon=3)
    assert by_d.values["k"] == pytest.approx(k0, rel=1e-9, abs=1e-9)
    by_r = lee_carter(long.rename(columns={"m": "rate"}), horizon=3)
    assert by_r.values["b"] == pytest.approx(b0, rel=1e-10)
    rising = lee_carter(
        pd.DataFrame(np.exp(-np.log(wide.to_numpy())) / 1e4, index=wide.index, columns=wide.columns)
    )
    assert rising.values["drift"] > 0 and "rise" in rising.explain()


def test_cbd_matches_r_lm():
    wide, *_ = cbd_surface()
    res = cbd_model(wide)
    # lm(logit q ~ I(age - mean age)) per year, then colMeans / cov of the yearly changes
    assert res.values["k1"][[0, 14]] == pytest.approx([-3.20329792237838, -3.49022218051796], rel=REL)
    assert res.values["k2"][[0, 14]] == pytest.approx([0.0998604426439399, 0.107090989714148], rel=REL)
    assert res.values["drift"] == pytest.approx([-0.0204945898671126, 0.000516467647871983], rel=REL)
    assert res.values["cov"][0, 0] == pytest.approx(5.27175594825372e-05, rel=REL)
    assert res.values["cov"][0, 1] == pytest.approx(-1.36385214496962e-07, rel=REL)
    assert res.values["cov"][1, 1] == pytest.approx(1.400774206101e-07, rel=REL)
    fc = res.tables["forecast"].iloc[9]
    assert fc["k1"] == pytest.approx(-3.69516807918909, rel=REL)
    assert fc["k1_lower"] == pytest.approx(-3.75408870384095, rel=REL)
    assert fc["k2"] == pytest.approx(0.112255666192868, rel=REL)
    f = res.values["forecast_rates"]
    assert f[(f.age == 75) & (f.year == 2024)].rate.iloc[0] == pytest.approx(0.0256047224289002, rel=REL)
    check_outputs(res)


def test_cbd_exact_recovery_and_long_input():
    wide, k1, k2 = cbd_surface(noise=0.0)
    res = cbd_model(wide, horizon=2)
    assert res.values["k1"] == pytest.approx(k1, rel=1e-10)
    assert res.values["k2"] == pytest.approx(k2, rel=1e-10)
    long = wide.stack().reset_index()
    long.columns = ["umur", "tahun", "qx"]
    assert cbd_model(long).values["k1"] == pytest.approx(k1, rel=1e-10)
    m = -np.log(1 - long["qx"])
    dd = pd.DataFrame({"age": long["umur"], "year": long["tahun"], "deaths": m * 100, "exposure": 100.0})
    assert cbd_model(dd).values["k2"] == pytest.approx(k2, rel=1e-9)
    as_dict = cbd_model(dd.to_dict(orient="list"))
    assert as_dict.values["k2"] == pytest.approx(k2, rel=1e-9)


@pytest.mark.parametrize("func", [lee_carter, cbd_model])
def test_surface_errors(func):
    wide, *_ = cbd_surface()
    with pytest.raises(TypeError, match="give a DataFrame"):
        func(np.ones((3, 3)))
    with pytest.raises(ValueError, match="empty"):
        func(pd.DataFrame())
    with pytest.raises(ValueError, match="at least 3 ages"):
        func(wide.iloc[:2])
    with pytest.raises(ValueError, match="one apart"):
        func(wide.iloc[:, [0, 2, 3, 4]])
    with pytest.raises(ValueError, match="above 0"):
        func(wide * 0)
    holes = wide.copy()
    holes.iloc[1, 1] = np.nan
    with pytest.raises(ValueError, match="no rate"):
        func(holes)
    text = pd.DataFrame([["a", "b", "c"]] * 3, index=["x", "y", "z"], columns=[1, 2, 3])
    with pytest.raises(ValueError, match="wide table"):
        func(text)
    long = pd.DataFrame({"age": [60, 60], "year": [2000, 2000], "rate": [0.1, 0.1]})
    with pytest.raises(ValueError, match="twice"):
        func(long)
    with pytest.raises(ValueError, match="needs a rate column"):
        func(pd.DataFrame({"age": [60], "year": [2000], "zz": [1]}))
    with pytest.raises(ValueError, match="exposure above 0"):
        func(pd.DataFrame({"age": [60], "year": [2000], "deaths": [1], "exposure": [0]}))
    with pytest.raises(ValueError, match="horizon"):
        func(wide, horizon=0)
    with pytest.raises(ValueError, match="conf"):
        func(wide, conf=1.5)
    with pytest.raises(TypeError, match="conf"):
        func(wide, conf="high")
    with pytest.raises(ValueError, match="limit"):
        func(pd.DataFrame({"age": np.arange(100_001), "year": 1, "rate": 0.1}))


def test_surface_specific_errors():
    wide, *_ = cbd_surface()
    with pytest.raises(ValueError, match="below 1"):
        cbd_model(wide * 0 + 1)
    flat = pd.DataFrame(np.full((4, 4), 0.01), index=range(60, 64), columns=range(2000, 2004))
    with pytest.raises(ValueError, match="do not change"):
        lee_carter(flat)
    with pytest.raises(ValueError, match="at most"):
        lee_carter(pd.DataFrame(np.full((3, 301), 0.01), index=[1, 2, 3], columns=range(301)))


# ---------------------------------------------------------------------------------------------
# multiple_decrement
# ---------------------------------------------------------------------------------------------


def mdt_counts():
    tab = pd.DataFrame(
        {
            "age": range(30, 35),
            "death": [20, 21, 23, 26, 30],
            "disability": [30, 34, 37, 41, 44],
            "withdrawal": [250, 240, 235, 233, 230],
        }
    )
    tab["lx"] = np.r_[10000, 10000 - np.cumsum(tab[["death", "disability", "withdrawal"]].sum(axis=1))[:4]]
    return tab


# qxt.prime.fromMdt(md, x, decrement = cause) for ages 30..34
R_QPRIME = {
    "death": [0.00202855353084075, 0.00219613708287902, 0.00248159805075898, 0.00289784995162101,
              0.00345936208954412],
    "disability": [0.00304128663810621, 0.00355323286327458, 0.00398911988144757, 0.00456586501514877,
                   0.00506963310562503],
    "withdrawal": [0.0250632412455518, 0.0248132716249205, 0.025067432114261, 0.025671627494095,
                   0.0262179382745176],
}  # fmt: skip
R_QTAU = [0.03, 0.0304123711340206, 0.0313662945241893, 0.0329308452250274, 0.0345062429057889]


def test_multiple_decrement_counts_match_lifecontingencies():
    causes = ["death", "disability", "withdrawal"]
    res = multiple_decrement(mdt_counts(), causes, counts=True, lx="lx")
    tab = res.tables["decrement_table"]
    for c in causes:
        assert tab[f"q_single_{c}"].to_numpy() == pytest.approx(R_QPRIME[c], rel=1e-9)
    assert tab["q_total"].to_numpy() == pytest.approx(R_QTAU, rel=1e-12)
    assert res.values["remaining"] == pytest.approx(10000 - 1494)
    assert res.values["exits"]["withdrawal"] == pytest.approx(1188)
    en, idn = check_outputs(res)
    assert "withdrawal" in en and "q_tunggal_death" in idn
    # the same table from the counts without an lx column, and from the dependent rates
    by_radix = multiple_decrement(mdt_counts().drop(columns="lx"), causes, counts=True, radix=10000)
    assert by_radix.tables["decrement_table"]["lx"].to_numpy() == pytest.approx(tab["lx"].to_numpy())
    rates = tab[["age"] + [f"q_{c}" for c in causes]].rename(columns={f"q_{c}": c for c in causes})
    by_rates = multiple_decrement(rates, causes, radix=10000)
    for c in causes:
        assert by_rates.tables["decrement_table"][f"q_single_{c}"].to_numpy() == pytest.approx(R_QPRIME[c])
    rates["lx"] = 500.0
    assert multiple_decrement(rates, causes, lx="lx").values["remaining"] == pytest.approx(500 * 0.8506)


def test_multiple_decrement_hand_example():
    # Two causes, q(1) = 0.01, q(2) = 0.10 (all causes together): q_tau = 0.11, p_tau = 0.89,
    # q'(1) = 1 - 0.89^(1/11), q'(2) = 1 - 0.89^(10/11) (UDD in the multiple-decrement table).
    res = multiple_decrement(
        {"age": [30, 31], "death": [0.01, 0.0], "lapse": [0.10, 0.0]}, ["death", "lapse"]
    )
    tab = res.tables["decrement_table"]
    assert tab["q_single_death"][0] == pytest.approx(1 - 0.89 ** (1 / 11), rel=1e-12)
    assert tab["q_single_lapse"][0] == pytest.approx(1 - 0.89 ** (10 / 11), rel=1e-12)
    assert tab["q_single_death"][1] == 0  # no exits at all
    # q' is above q, and with one cause the two are equal
    one = multiple_decrement({"age": [1], "death": [0.2]}, ["death"])
    assert one.tables["decrement_table"]["q_single_death"][0] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("data", "causes", "kwargs", "error", "match"),
    [
        ({"age": [1], "a": [0.1]}, "a", {}, TypeError, "list of column names"),
        ({"age": [1], "a": [0.1]}, [], {}, TypeError, "list of column names"),
        ({"age": [1], "a": [0.1]}, ["a", "a"], {}, ValueError, "different column names"),
        ({"age": [1], "a": [0.1]}, ["a"], {"counts": "yes"}, TypeError, "counts must be"),
        ({"age": [1], "a": [0.1]}, ["b"], {}, ValueError, "no column called 'b'"),
        ({"age": [1], "a": [1.5]}, ["a"], {}, ValueError, "cannot be above 1"),
        ({"age": [1], "a": [0.6], "b": [0.6]}, ["a", "b"], {}, ValueError, "more than 1"),
        ({"age": [1], "a": [0.1], "lx": [0]}, ["a"], {"lx": "lx"}, ValueError, "above 0"),
        (
            {"age": [1, 2], "a": [10, 5], "lx": [100, 50]},
            ["a"],
            {"counts": True, "lx": "lx"},
            ValueError,
            "minus",
        ),
        (
            {"age": [1, 2], "a": [10, 5], "lx": [0, -10]},
            ["a"],
            {"counts": True, "lx": "lx"},
            ValueError,
            "negative",
        ),
        ({"age": [1, 2], "a": [10, 5], "lx": [0, -10.0]}, ["a"], {"counts": True}, ValueError, "lx"),
        (
            {"age": [1, 2], "a": [80, 50]},
            ["a"],
            {"counts": True, "radix": 100},
            ValueError,
            "more people leave",
        ),
        ({"age": [1], "a": [0], "lx": [0.0]}, ["a"], {"counts": True, "lx": "lx"}, ValueError, "above 0"),
    ],
)
def test_multiple_decrement_errors(data, causes, kwargs, error, match):
    with pytest.raises(error, match=match):
        multiple_decrement(data, causes, **kwargs)


# ---------------------------------------------------------------------------------------------
# actual_vs_expected
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "expected", "conf", "ref"),
    [
        # poisson.test(x, T = expected, conf.level = conf): estimate, conf.int, p.value
        (37, 29.4, 0.95, (1.25850340136054, 0.886102536296124, 1.73468116129016, 0.165348732029052)),
        (0, 5, 0.95, (0.0, 0.0, 0.737775890822787, 0.0121910389120948)),
        (120, 100, 0.90, (1.2, 1.02567690128555, 1.3964382213246, 0.0508795706071213)),
        (8, 12.5, 0.95, (0.64, 0.27630657413988, 1.26105513761547, 0.255608198350397)),
        (60, 60, 0.95, (1.0, 0.763105349166788, 1.28719822344406, 1.0)),
    ],
)
def test_actual_vs_expected_matches_poisson_test(x, expected, conf, ref):
    res = actual_vs_expected(x, expected, conf=conf)
    got = (res.values["ae_ratio"], res.values["lower"], res.values["upper"], res.values["p_value"])
    assert got == pytest.approx(ref, rel=1e-8, abs=1e-15)


def test_actual_vs_expected_groups_and_tables():
    res = actual_vs_expected([10, 27, 5], [8, 20, 4.5], by=["m", "f", "m"])
    tab = res.tables["actual_vs_expected"]
    assert list(tab["group"]) == ["m", "f", "total"]
    assert tab["actual"].tolist() == [15, 27, 42]
    # poisson.test(42, T = 32.5)
    ref = actual_vs_expected(42, 32.5)
    assert tab["ae_ratio"].iloc[-1] == pytest.approx(ref.values["ae_ratio"])
    assert res.problem is False
    en, idn = check_outputs(res)
    assert "Every group" in en and "Interval setiap kelompok" in idn
    df = pd.DataFrame({"deaths": [30, 70, 5], "expected": [20.0, 40.0, 6.0], "sex": ["f", "m", "f"]})
    by_df = actual_vs_expected(df, "expected", by="sex")
    assert by_df.problem is True and by_df.values["lower"] > 1
    en = by_df.explain()
    assert "understates" in en and "m" in en
    low = actual_vs_expected(df, "expected", actual_column="deaths", conf=0.9)
    assert low.values["conf"] == 0.9
    few = actual_vs_expected(10, 40)
    assert few.values["upper"] < 1 and "overstates" in few.explain()
    assert "terlalu tinggi" in few.explain(language="id")
    big = actual_vs_expected(500, 300)
    assert big.values["p_value"] < 1e-10


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        ((5,), {}, ValueError, "give the expected"),
        (([1, 2], [1]), {}, ValueError, "same length"),
        (("a", "b"), {}, TypeError, "numbers"),
        (([1, np.nan], [1, 1]), {}, ValueError, "missing"),
        (([-1], [1]), {}, ValueError, "negative"),
        (([1.5], [1]), {}, ValueError, "whole numbers"),
        (([1], [0]), {}, ValueError, "add up to 0"),
        (([1, 2], [1, 0]), {"by": ["a", "b"]}, ValueError, "group 'b'"),
        (([1, 2], [1, 1]), {"by": ["a"]}, ValueError, "one label"),
        (([2_000_000], [1]), {}, ValueError, "beyond the exact test"),
        ((1, 1), {"conf": 0.2}, ValueError, "conf"),
    ],
)
def test_actual_vs_expected_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        actual_vs_expected(*args, **kwargs)


def test_actual_vs_expected_table_errors():
    df = pd.DataFrame({"deaths": [1], "expected": [1.0], "g": ["a"]})
    with pytest.raises(TypeError, match="column name"):
        actual_vs_expected(df, [1.0])
    with pytest.raises(TypeError, match="by as a column"):
        actual_vs_expected(df, "expected", by=["a"])
    with pytest.raises(ValueError, match="at most"):
        actual_vs_expected(np.ones(100_001), np.ones(100_001))
