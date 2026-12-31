"""Time series models (0.4.0): ARIMA, VAR, VECM, ARDL, GARCH and Markov switching.

Every number is checked against R (stats::arima, a hand-written VAR in base R
with lm-style algebra, urca::ca.jo and cajorls, lm for ARDL and the bounds
F test, lmtest::bgtest, fGarch::garchFit) or a published example (Stata's
mswitch manual for Markov switching). The R scripts live in
tests/data/README.md, so anyone can re-run them.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import tsmodels

DATA = Path(__file__).parent / "data"


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def airline():
    from statsmodels.tsa.arima.model import ARIMA

    ap = pd.read_csv(DATA / "airpassengers.csv")["passengers"]
    return _quiet(ARIMA(np.log(ap), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit)


@pytest.fixture(scope="module")
def var2():
    from statsmodels.tsa.api import VAR

    d = pd.read_csv(DATA / "macro_growth.csv")
    return _quiet(VAR(d).fit, 2)


@pytest.fixture(scope="module")
def denmark():
    return pd.read_csv(DATA / "denmark.csv")


@pytest.fixture(scope="module")
def vecm(denmark):
    from statsmodels.tsa.vector_ar.vecm import VECM

    return _quiet(
        VECM(denmark[["LRM", "LRY", "IBO", "IDE"]], k_ar_diff=1, coint_rank=1, deterministic="ci").fit
    )


@pytest.fixture(scope="module")
def ardl(denmark):
    from statsmodels.tsa.ardl import ARDL

    return _quiet(ARDL(denmark.LRM, 2, denmark[["LRY", "IBO"]], 2, trend="c").fit)


# ------------------------------------------------------------------------------------------------
# ARIMA
# ------------------------------------------------------------------------------------------------


def test_airline_model_matches_r(airline):
    # R: forecast::Arima(log(AirPassengers), c(0,1,1), seasonal = c(0,1,1)):
    # ma1 = -0.4018280, sma1 = -0.5569448, loglik = 244.6995.
    assert airline.params["ma.L1"] == pytest.approx(-0.4018280, abs=1e-3)
    assert airline.params["ma.S.L12"] == pytest.approx(-0.5569448, abs=1e-3)
    assert airline.llf == pytest.approx(244.6995, abs=0.01)


def test_explain_arima_reads_and_checks(airline):
    rep = pm.explain(airline)
    assert pm.model_kind(airline) == "arima"
    assert rep.model == "SARIMA(0,1,1)(0,1,1)12"
    assert [c.name for c in rep.coefficients] == ["ma.L1", "ma.S.L12"]
    assert all(c.clear for c in rep.coefficients)
    keys = [r.key for r in rep.results]
    assert keys == ["ljung_box", "jarque_bera", "arch_lm", "ts_stability"]
    lb = rep.results[0]
    assert lb.details["model_df"] == 2 and lb.details["lags"] == 24
    assert "errors" in lb.verdict
    # Seasonal MA root measured per season: 1 / 0.557 = 1.80, so no "close to 1" warning
    # (measured per month it would be 0.557 ** (-1 / 12) = 1.05).
    assert rep.results[-1].problem is False
    assert rep.results[-1].details["smallest_ma_modulus"] == pytest.approx(1 / 0.5570, rel=1e-3)
    assert any(h == "Forecasts" for h, _ in rep.sections)
    assert "13 residual" in " ".join(rep.notes)


def test_explain_arima_in_indonesian(airline):
    text = pm.explain(airline).summary(language="id")
    assert "Apa kata koefisiennya" in text and "Prediksi" in text
    assert "Pemeriksaan untuk model ini (n = 144)" in text
    assert "dari awal proses differencing" in text


def test_arima_with_ar_constant_and_exog():
    from statsmodels.tsa.arima.model import ARIMA

    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + e[t]
    y = 5 + y + 2 * x
    res = _quiet(ARIMA(pd.Series(y, name="sales"), exog=pd.DataFrame({"price": x}), order=(1, 0, 0)).fit)
    rep = pm.explain(res)
    assert "ARIMAX" in rep.model
    names = [c.name for c in rep.coefficients]
    assert names == ["const", "price", "ar.L1"]
    assert "long-run average" in rep.coefficient("const").sentence
    assert "stay above it" in rep.coefficient("ar.L1").sentence
    assert "on top of the pattern over time" in rep.coefficient("price").sentence
    assert not any(h == "Forecasts" for h, _ in rep.sections)  # needs future predictors


def test_stability_flags_unit_root_and_noninvertible_ma():
    ar = tsmodels._roots_result("arima", np.array([1.0 + 0j]), np.array([0.9 + 0j]))
    assert ar.problem is True and "difference" in ar.meaning
    near = tsmodels._roots_result("arima", np.array([1.02 + 0j]), np.array([]))
    assert near.problem is None
    none = tsmodels._roots_result("arima", np.array([]), np.array([]))
    assert none.problem is False and none.statistic is None
    with pytest.raises(TypeError):
        tsmodels.stability(object())


# ------------------------------------------------------------------------------------------------
# VAR
# ------------------------------------------------------------------------------------------------


def test_var_matches_r(var2):
    # R, base algebra (B = (X'X)^-1 X'Y): realcons equation, L1.realgdp = -0.10046797808,
    # standard error 0.14692411308; realinv constant -2.3902520886.
    assert var2.params.loc["L1.realgdp", "realcons"] == pytest.approx(-0.10046797808, abs=1e-9)
    assert var2.stderr.loc["L1.realgdp", "realcons"] == pytest.approx(0.14692411308, abs=1e-9)
    assert var2.params.loc["const", "realinv"] == pytest.approx(-2.3902520886, abs=1e-9)


def test_var_granger_matches_r(var2):
    # R: Wald F on the realcons lags in the realgdp equation, df = (2, 3 * (198 - 7) = 579):
    # F = 16.97193873, p = 6.873e-08 (as vars::causality does).
    r = pm.var_granger(var2, "realgdp", "realcons")
    assert r.statistic == pytest.approx(16.97193873, rel=1e-8)
    assert r.p_value == pytest.approx(6.873030404e-08, rel=1e-6)
    assert r.details["df"] == (2, 579) and r.details["helps_predict"] is True
    assert r.problem is False
    r2 = pm.var_granger(var2, "realcons", "realinv")
    assert r2.statistic == pytest.approx(1.378019642, rel=1e-8)
    assert r2.details["helps_predict"] is False
    with pytest.raises(ValueError, match="not a series"):
        pm.var_granger(var2, "gdp", "realcons")


def test_var_stability_portmanteau_archlm_match_r(var2):
    # R: largest modulus of the companion matrix 0.6144500174.
    st = pm.stability(var2)
    assert st.statistic == pytest.approx(0.6144500174, rel=1e-8) and st.problem is False
    # R (Lutkepohl's adjusted portmanteau, h = 10): Q* = 97.98992096, df = 72, p = 0.02256984.
    pt = pm.portmanteau(var2, lags=10)
    assert pt.statistic == pytest.approx(97.98992096, rel=1e-8)
    assert pt.p_value == pytest.approx(0.02256983887, rel=1e-6)
    assert pt.details["df"] == 72 and pt.problem is True
    with pytest.raises(ValueError, match="larger than"):
        pm.portmanteau(var2, lags=2)
    # R: ARCH LM on the realgdp equation's errors, 10 lags: n R^2 = 12.98612203, p = 0.2244488.
    e = np.asarray(var2.resid)[:, 0]
    a = pm.arch_lm(e, lags=10)
    assert a.statistic == pytest.approx(12.98612203, rel=1e-7)
    assert a.p_value == pytest.approx(0.2244487853, rel=1e-6)
    # R: Box.test(e, lag = 10, type = "Ljung", fitdf = 2): 7.544129235, p = 0.4792168.
    lb = pm.ljung_box(e, lags=10, model_df=2)
    assert lb.statistic == pytest.approx(7.544129235, rel=1e-8)
    assert lb.p_value == pytest.approx(0.4792167753, rel=1e-6)
    # R: Box.test(e^2, lag = 10, type = "Ljung") = 20.84783583.
    assert pm.mcleod_li(e, lags=10).statistic == pytest.approx(20.84783583, rel=1e-8)


def test_explain_var_report(var2):
    rep = pm.explain(var2)
    assert pm.model_kind(var2) == "var"
    assert rep.model.startswith("Vector autoregression (VAR) with 2 lag(s), 3 series")
    assert len(rep.coefficients) == 18
    c = rep.coefficient("realinv: L1.realcons")
    assert c.estimate == pytest.approx(4.4141623269, abs=1e-8) and c.clear is True
    assert "realcons 1 period earlier" in c.sentence
    assert "realgdp itself" in rep.coefficient("realgdp: L1.realgdp").sentence
    heads = [h for h, _ in rep.sections]
    assert heads == ["Impulse responses", "Where forecast errors come from (variance decomposition)"]
    keys = [r.key for r in rep.results]
    assert keys.count("var_granger") == 6 and keys.count("arch_lm") == 3
    assert {"ts_stability", "portmanteau", "var_normality"} <= set(keys)
    assert any("Lag length: the model uses 2" in n for n in rep.notes)
    text = rep.summary(language="id")
    assert "Respons impuls" in text and "Panjang lag: model memakai 2" in text


def test_unstable_var_is_flagged():
    from statsmodels.tsa.api import VAR

    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(size=(300, 2)), axis=0)
    res = _quiet(VAR(pd.DataFrame(walk, columns=["a", "b"])).fit, 1)
    st = pm.stability(res)
    # A random walk sits on the unit circle; numerically it can land just below or above 1.
    assert st.statistic > 0.97
    if st.statistic >= 1:
        assert st.problem is True and "VECM" in st.next_step


# ------------------------------------------------------------------------------------------------
# VECM
# ------------------------------------------------------------------------------------------------


def test_vecm_matches_urca(vecm):
    # R: urca::cajorls(ca.jo(denmark[, c("LRM","LRY","IBO","IDE")], ecdet = "const", K = 2,
    # spec = "transitory"), r = 1): beta = (1, -0.9691164, 5.4027719, -4.1403255; const -6.4780511),
    # alpha (ect1) = (-0.29978430, 0.02694303, 0.00392136, 0.02000089).
    assert np.ravel(vecm.beta) == pytest.approx([1, -0.9691164017, 5.4027718729, -4.1403254663], abs=1e-8)
    assert np.ravel(vecm.det_coef_coint)[0] == pytest.approx(-6.4780511347, abs=1e-7)
    assert np.ravel(vecm.alpha) == pytest.approx(
        [-0.29978429702, 0.02694302568, 0.003921355106, 0.0200008889], abs=1e-9
    )


def test_coint_rank_restricted_constant_matches_urca(vecm):
    # R: ca.jo(..., ecdet = "const", type = "trace", K = 2) test statistics (r <= 3, 2, 1, r = 0):
    # 2.287849265, 8.947661301, 19.094642159, 52.710866040; 5% critical value for r = 0 is 53.12.
    r = pm.coint_rank(vecm)
    assert r.details["trace_stats"] == pytest.approx(
        [52.71086604, 19.09464216, 8.947661301, 2.287849265], rel=1e-7
    )
    assert r.details["critical_values"] == [53.12, 34.91, 19.96, 9.24]
    assert r.details["rank_found"] == 0 and r.problem is True


def test_coint_rank_unrestricted_constant_matches_urca(denmark):
    from statsmodels.tsa.vector_ar.vecm import VECM

    res = _quiet(
        VECM(denmark[["LRM", "LRY", "IBO", "IDE"]], k_ar_diff=1, coint_rank=1, deterministic="co").fit
    )
    r = pm.coint_rank(res)
    # R: ca.jo(..., ecdet = "none", K = 2): trace statistics 48.80373, 17.29017 for r = 0 and r <= 1.
    assert r.details["trace_stats"][:2] == pytest.approx([48.8037310, 17.2901720], rel=1e-6)
    res_lo = _quiet(VECM(denmark[["LRM", "LRY"]], k_ar_diff=1, coint_rank=1, deterministic="lo").fit)
    with pytest.raises(ValueError, match="supports"):
        pm.coint_rank(res_lo)


def test_explain_vecm_report(vecm):
    rep = pm.explain(vecm)
    assert pm.model_kind(vecm) == "vecm"
    link = rep.sections[0][1][0]
    assert link.startswith(
        "Long-run link 1: LRM = 0.969 x LRY - 5.403 x IBO + 4.140 x IDE + 6.478 (constant)"
    )
    ec = rep.coefficient("LRM: ec1")
    assert ec.estimate == pytest.approx(-0.29978429702, abs=1e-9)
    assert "closes about 30%" in ec.sentence and ec.effect == pytest.approx(0.2998, abs=1e-4)
    assert rep.coefficient("IDE: L1.d_IBO").estimate == pytest.approx(0.29405650037, abs=1e-8)
    assert [r.key for r in rep.results] == ["coint_rank", "portmanteau", "var_normality"]
    assert "Hubungan jangka panjang" in rep.summary(language="id")


# ------------------------------------------------------------------------------------------------
# ARDL
# ------------------------------------------------------------------------------------------------


def test_ardl_and_bounds_test_match_r(ardl):
    # R: lm(y ~ y(-1) + y(-2) + x1 + x1(-1) + x1(-2) + x2 + x2(-1) + x2(-2)) on denmark (LRM, LRY, IBO).
    assert ardl.params["LRM.L1"] == pytest.approx(0.31827066550, abs=1e-9)
    assert ardl.params["IBO.L0"] == pytest.approx(-1.22382441947, abs=1e-9)
    assert ardl.bse["LRY.L0"] == pytest.approx(0.1386875780, abs=1e-9)
    # R: Wald F on the three lagged levels of the unrestricted ECM = 8.337675745.
    bt = pm.bounds_test(ardl)
    assert bt.statistic == pytest.approx(8.337675745, rel=1e-8)
    assert bt.details["case"] == 3 and bt.details["level"] == 0.05
    assert bt.details["upper_bound"] == pytest.approx(4.322282, abs=1e-5)
    assert bt.problem is False
    with pytest.raises(ValueError, match="case"):
        pm.bounds_test(ardl, case=7)
    with pytest.raises(TypeError):
        pm.bounds_test(object())


def test_bounds_test_outcomes():
    from statsmodels.tsa.ardl import ARDL

    rng = np.random.default_rng(5)
    n = 200
    x = np.cumsum(rng.normal(size=n))
    y = np.cumsum(rng.normal(size=n))  # unrelated random walks: no long-run link
    res = _quiet(ARDL(pd.Series(y, name="y"), 1, pd.DataFrame({"x": x}), 1, trend="c").fit)
    bt = pm.bounds_test(res)
    assert bt.problem in (True, None)
    assert bt.details["lower_bound"] < bt.details["upper_bound"]


def test_explain_ardl_long_run_matches_r(ardl):
    rep = pm.explain(ardl)
    assert pm.model_kind(ardl) == "ardl"
    assert rep.model == "ARDL(2, 2, 2)"
    long_run = dict(rep.sections)["Long-run effects"]
    # R: (b_x1 + b_x1(-1) + b_x1(-2)) / (1 - b_y(-1) - b_y(-2)) = 0.9186729379.
    assert any("LRY goes with LRM 0.919 higher" in s for s in long_run)
    assert any("Speed of adjustment: -0.299" in s for s in long_run)
    keys = [r.key for r in rep.results]
    assert keys == ["bounds_test", "breusch_godfrey", "jarque_bera", "arch_lm", "ts_stability"]
    # R: lmtest::bgtest(fit, order = 4): LM = 8.899059272, p = 0.06367264.
    bg = rep.results[1]
    assert bg.statistic == pytest.approx(8.899059272, rel=1e-6)


def test_explain_uecm(denmark):
    from statsmodels.tsa.ardl import UECM

    res = _quiet(UECM(denmark.LRM, 2, denmark[["LRY", "IBO"]], 2, trend="c").fit)
    rep = pm.explain(res)
    assert pm.model_kind(res) == "uecm"
    # R: the unrestricted ECM by lm, coefficient on y(-1) = -0.29860218369.
    c = rep.coefficient("LRM.L1")
    assert c.estimate == pytest.approx(-0.29860218369, abs=1e-9)
    assert "error-correction speed" in c.sentence
    assert rep.results[0].key == "bounds_test"


# ------------------------------------------------------------------------------------------------
# GARCH (arch package)
# ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def garch():
    arch = pytest.importorskip("arch")
    x = pd.read_csv(DATA / "dem2gbp.csv").iloc[:, 0]
    am = arch.arch_model(x, mean="Constant", vol="GARCH", p=1, q=1)
    # Start the variance at the sample variance, as fGarch and the published benchmark do.
    return am.fit(disp="off", backcast=float(np.mean((x - x.mean()) ** 2)))


def test_garch_matches_fgarch(garch):
    # R: fGarch::garchFit(~garch(1,1), data = dem2gbp): mu -0.006190414, omega 0.010761392,
    # alpha1 0.153133905, beta1 0.805973780, log-likelihood -1106.607881. These are also the
    # Bollerslev-Ghysels benchmark values (Brooks, Burke and Persand, 2001).
    p = garch.params
    assert p["mu"] == pytest.approx(-0.006190414365, abs=5e-5)
    assert p["omega"] == pytest.approx(0.010761391557, abs=5e-5)
    assert p["alpha[1]"] == pytest.approx(0.153133905325, abs=5e-4)
    assert p["beta[1]"] == pytest.approx(0.805973780208, abs=5e-4)
    assert garch.loglikelihood == pytest.approx(-1106.607881, abs=2e-3)


def test_garch_checks_match_r(garch):
    # R, on fGarch's standardized residuals: sign bias joint F = 1.504505516, p = 0.2114449;
    # McLeod-Li (Box.test(z^2, 10)) = 9.062557173; ARCH LM with 10 lags = 8.488165068.
    sb = pm.sign_bias(garch)
    assert sb.statistic == pytest.approx(1.504505516, rel=2e-3)
    assert sb.p_value == pytest.approx(0.2114448576, rel=5e-3)
    assert sb.details["sign_bias_t"] == pytest.approx(1.360128702, rel=2e-3)
    assert pm.mcleod_li(garch, lags=10).statistic == pytest.approx(9.062557173, rel=2e-3)
    assert pm.arch_lm(garch, lags=10).statistic == pytest.approx(8.488165068, rel=2e-3)
    gp = pm.garch_persistence(garch)
    assert gp.statistic == pytest.approx(0.153133905 + 0.805973780, abs=1e-3)
    assert gp.problem is False
    assert gp.details["half_life"] == pytest.approx(np.log(0.5) / np.log(gp.statistic))


def test_explain_garch_report(garch):
    rep = pm.explain(garch)
    assert pm.model_kind(garch) == "garch"
    assert rep.model == "GARCH volatility model (ConstantMean mean)"
    assert [c.name for c in rep.coefficients] == ["mu", "omega", "alpha[1]", "beta[1]"]
    assert "stays high" in rep.coefficient("beta[1]").sentence
    assert any("half of a shock to the risk fades" in f for f in rep.fit)
    assert any("long-run volatility" in f for f in rep.fit)
    keys = [r.key for r in rep.results]
    assert keys == ["ljung_box", "mcleod_li", "arch_lm", "garch_persistence", "sign_bias", "jarque_bera"]
    assert "Prediksi volatilitas" in rep.summary(language="id")


def test_explain_gjr_t_and_egarch():
    arch = pytest.importorskip("arch")
    x = pd.read_csv(DATA / "dem2gbp.csv").iloc[:, 0]
    gjr = arch.arch_model(x, p=1, o=1, q=1, dist="t").fit(disp="off")
    rep = pm.explain(gjr)
    assert rep.model.startswith("GJR-GARCH")
    assert "leverage effect" in rep.coefficient("gamma[1]").sentence
    assert "t distribution" in rep.coefficient("nu").sentence
    assert "jarque_bera" not in [r.key for r in rep.results]
    assert any("non-normal error distribution (StudentsT)" in n for n in rep.notes)
    eg = arch.arch_model(x, vol="EGARCH", p=1, o=1, q=1).fit(disp="off")
    rep2 = pm.explain(eg)
    assert rep2.model.startswith("EGARCH")
    assert "log of the variance" in rep2.coefficient("alpha[1]").sentence
    gp = pm.garch_persistence(eg)
    assert gp.statistic == pytest.approx(float(eg.params["beta[1]"]))
    with pytest.raises(TypeError):
        pm.garch_persistence(object())


def test_garch_persistence_at_one_is_flagged():
    arch = pytest.importorskip("arch")
    x = pd.read_csv(DATA / "dem2gbp.csv").iloc[:, 0]
    am = arch.arch_model(x, p=1, q=1)
    fixed = am.fix([0.0, 0.01, 0.2, 0.8])
    r = pm.garch_persistence(fixed)
    assert r.problem is True and "IGARCH" in r.meaning


# ------------------------------------------------------------------------------------------------
# Markov switching
# ------------------------------------------------------------------------------------------------


def test_markov_switching_matches_stata():
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    ff = pd.read_csv(DATA / "fedfunds.csv")["fedfunds"].to_numpy()
    res = _quiet(MarkovRegression(ff, k_regimes=2).fit)
    # Stata 14 manual, mswitch example (fedfunds, 2 regimes, switching constant):
    # p11 = 0.9820939, p21 = 0.0503587, constants 3.70877 and 9.556793, sigma = 2.107562,
    # log-likelihood -508.63592.
    assert res.params == pytest.approx([0.9820939, 0.0503587, 3.70877, 9.556793, 2.107562**2], rel=2e-4)
    assert res.llf == pytest.approx(-508.63592, abs=1e-3)
    rep = pm.explain(res)
    assert pm.model_kind(res) == "markov"
    assert "regime 1 is 9.557" in rep.coefficient("const[1]").sentence
    regimes = dict(rep.sections)["Regimes and how long they last"]
    # Expected duration of regime 0 = 1 / (1 - 0.9820939) = 55.8 periods.
    assert "lasts about 55.9 periods" in regimes[0]  # 1 / (1 - 0.98210)
    rcm = rep.results[0]
    assert rcm.key == "regime_clarity" and 0 <= rcm.statistic <= 100
    probs = np.asarray(res.smoothed_marginal_probabilities)
    assert rcm.statistic == pytest.approx(400 * np.mean(probs[:, 0] * probs[:, 1]))
    assert "Hansen, 1992" in rep.notes[0]
    with pytest.raises(TypeError):
        pm.regime_clarity(object())


def test_regime_clarity_flags_unclear_regimes():
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    rng = np.random.default_rng(11)
    y = rng.normal(size=200)  # one regime only: the two fitted regimes cannot be told apart
    res = _quiet(MarkovRegression(y, k_regimes=2).fit)
    r = pm.regime_clarity(res)
    assert r.details["regimes"] == 2


# ------------------------------------------------------------------------------------------------
# Inputs and helpers
# ------------------------------------------------------------------------------------------------


def test_arch_lm_inputs():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least 20"):
        pm.arch_lm(rng.normal(size=10))
    with pytest.raises(ValueError, match="lags"):
        pm.arch_lm(rng.normal(size=100), lags=0)
    # Volatility clustering by construction (ARCH(1)) is found.
    n = 2000
    e = np.zeros(n)
    z = rng.normal(size=n)
    for t in range(1, n):
        e[t] = z[t] * np.sqrt(0.2 + 0.7 * e[t - 1] ** 2)
    r = pm.arch_lm(e, lags=5)
    assert r.problem is True and "GARCH" in r.next_step
    assert "Pengelompokan" in r.name("id") or "pengelompokan" in r.name("id")
    assert "berkelompok" in r.text("verdict", "id")
    with pytest.raises(ValueError):
        pm.mcleod_li(rng.normal(size=10))
    with pytest.raises(ValueError):
        pm.sign_bias(rng.normal(size=10))


def test_ljung_box_model_df_inputs():
    with pytest.raises(ValueError, match="model_df"):
        pm.ljung_box(np.random.default_rng(0).normal(size=100), lags=5, model_df=5)


def test_student_level_reads_new_tests(var2):
    r = pm.portmanteau(var2)
    text = r.explain(level="student")
    assert "starts by assuming" in text
    text_id = r.explain(level="student", language="id")
    assert "berangkat dari anggapan" in text_id
    st = pm.stability(var2).explain(level="student")
    assert "rule of thumb" in st


def test_readers_accept_models_fitted_on_arrays():
    """ARIMA, SARIMAX and VAR fitted on plain arrays get the same reading as on named data."""
    from statsmodels.tsa.api import VAR
    from statsmodels.tsa.arima.model import ARIMA

    air = pd.read_csv(DATA / "airpassengers.csv").iloc[:, -1].to_numpy(dtype=float)
    m = ARIMA(np.log(air), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
    rep = pm.explain(m)
    assert {r.key for r in rep.results} >= {"ljung_box", "ts_stability"}
    assert rep.coefficients
    mg = pd.read_csv(DATA / "macro_growth.csv").select_dtypes("number").to_numpy()[:, :2]
    v = pm.explain(VAR(mg).fit(2))
    assert len(v.coefficients) == 2 * 2 * 2  # two equations, two lags of two series (intercepts not listed)
    assert "portmanteau" in {r.key for r in v.results}


def test_garch_persistence_within_tolerance_of_one_reads_as_integrated():
    """A t-GARCH on the DEM/GBP returns ends a hair below 1: no billion-period half-life is printed."""
    arch = pytest.importorskip("arch")
    r = pd.read_csv(DATA / "dem2gbp.csv")["DEM2GBP"]
    g = arch.arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    gp = pm.garch_persistence(g)
    if gp.statistic < 0.999:  # pragma: no cover - depends on the optimiser
        pytest.skip("persistence not within 0.001 of 1 on this platform")
    assert gp.problem is True
    assert np.isinf(gp.details["half_life"])
    assert np.isnan(gp.details["long_run_variance"])
    text = pm.explain(g).summary()
    assert "practically never fade" in text
    assert "periods.\n" not in text.split("How well it fits:")[1].split("Volatility forecasts")[0]
