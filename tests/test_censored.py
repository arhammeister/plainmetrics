"""Tobit, truncated regression and Heckman selection, with their checks.

Reference numbers come from R: AER::tobit, truncreg::truncreg,
sampleSelection::heckit and selection, and micsr::cmtest (see
tests/r/reference.R).
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from _r_reference import data, reference, values

import plainmetrics as pm

R = reference()


@pytest.fixture(scope="module")
def tob():
    return pm.tobit("y ~ x1 + x2", data("tobit"))


@pytest.fixture(scope="module")
def heck_ml():
    return pm.heckman("s ~ z + x1 + x2", "wage ~ x1 + x2", data("heckman"))


@pytest.fixture(scope="module")
def heck_2s():
    return pm.heckman("s ~ z + x1 + x2", "wage ~ x1 + x2", data("heckman"), method="two-step")


# ------------------------------------------------------------------ Tobit


def test_tobit_matches_aer(tob):
    ref = R["tobit"]
    np.testing.assert_allclose(np.asarray(tob.params)[:3], values(ref["coef"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(tob.bse)[:3], values(ref["se"]), rtol=1e-5)
    assert np.exp(tob.params["log(sigma)"]) == pytest.approx(ref["scale"], rel=1e-6)
    assert tob.bse["log(sigma)"] == pytest.approx(ref["se_logscale"], rel=1e-5)
    assert tob.llf == pytest.approx(ref["logLik"], rel=1e-10)


def test_tobit_two_limits_matches_aer():
    m = pm.tobit("y ~ x1 + x2", data("tobit"), left=0, right=3)
    ref = R["tobit_two_limit"]
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(ref["coef"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse)[:3], values(ref["se"]), rtol=1e-5)
    assert m.llf == pytest.approx(ref["logLik"], rel=1e-10)


def test_tobit_upper_limit_only_mirrors_lower():
    df = data("tobit").assign(neg=lambda d: -d.y)
    lo = pm.tobit("y ~ x1 + x2", df)
    hi = pm.tobit("neg ~ x1 + x2", df, left=None, right=0)
    np.testing.assert_allclose(np.asarray(hi.params)[:3], -np.asarray(lo.params)[:3], rtol=1e-6)
    assert hi.llf == pytest.approx(lo.llf, rel=1e-10)
    for f in (pm.tobit_normality, pm.tobit_heteroskedasticity, pm.tobit_reset):
        assert f(hi).statistic == pytest.approx(f(lo).statistic, rel=1e-6)


def test_tobit_score_is_the_gradient(tob):
    from statsmodels.tools.numdiff import approx_fprime

    p = np.asarray(tob.params)
    num = approx_fprime(p, tob.model.loglike, centered=True)
    np.testing.assert_allclose(tob.model.score(p), num, atol=1e-4)


def test_tobit_errors():
    df = data("tobit")
    with pytest.raises(ValueError, match="at least one limit"):
        pm.tobit("y ~ x1", df, left=None, right=None)
    with pytest.raises(ValueError, match="left must be below right"):
        pm.tobit("y ~ x1", df, left=2, right=1)
    with pytest.raises(ValueError, match="Too few rows"):
        pm.tobit("y ~ x1", df, left=100)


@pytest.mark.parametrize(
    "fn,key",
    [(pm.tobit_normality, "normality"), (pm.tobit_heteroskedasticity, "heterosc"), (pm.tobit_reset, "reset")],
)
def test_tobit_conditional_moment_tests_match_micsr(tob, fn, key):
    r = fn(tob)
    assert r.statistic == pytest.approx(R["cmtest"][key]["stat"], rel=1e-8)
    assert r.p_value == pytest.approx(R["cmtest"][key]["p"], rel=1e-8)
    assert r.problem is False


def test_tobit_normality_flags_skewed_latent_outcome(rng):
    n = 1500
    x = rng.normal(size=n)
    ystar = 0.5 + x + rng.exponential(2.0, size=n) - 2.0
    m = pm.tobit("y ~ x", pd.DataFrame({"y": np.maximum(ystar, 0), "x": x}))
    r = pm.tobit_normality(m)
    assert r.problem is True
    assert "bell" in r.verdict
    assert "lonceng" in r.text("verdict", "id")


def test_tobit_heteroskedasticity_flags_growing_spread(rng):
    n = 1500
    x = rng.uniform(0, 3, size=n)
    ystar = x + rng.normal(scale=0.3 + x, size=n)
    m = pm.tobit("y ~ x", pd.DataFrame({"y": np.maximum(ystar, 0), "x": x}))
    assert pm.tobit_heteroskedasticity(m).problem is True


def test_cm_tests_need_one_limit_and_a_tobit():
    m = pm.tobit("y ~ x1 + x2", data("tobit"), right=3)
    with pytest.raises(ValueError, match="single limit"):
        pm.tobit_normality(m)
    with pytest.raises(TypeError, match="Tobit"):
        pm.tobit_normality(smf.ols("y ~ x1", data("tobit")).fit())
    rep = pm.explain(m)
    assert not rep.results
    assert any("one limit" in n for n in rep.notes)
    assert "satu batas" in rep.summary(language="id")


def test_explain_tobit(tob):
    rep = pm.explain(tob)
    assert rep.kind == "tobit"
    x1 = rep.coefficient("x1")
    assert x1.estimate == pytest.approx(R["tobit"]["coef"]["x1"], rel=1e-6)
    # McDonald and Moffitt: the effect on the observed mean is beta times the share inside the limit.
    X = np.asarray(tob.model.exog)
    p = np.asarray(tob.params)
    share = 1 - pd.Series(np.asarray(__import__("scipy").stats.norm.cdf(-(X @ p[:-1]) / np.exp(p[-1]))))
    assert x1.effect == pytest.approx(p[1] * share.mean(), rel=1e-8)
    assert "41%" in rep.fit[0]
    assert len(rep.results) == 3
    assert "Model Tobit" in rep.summary(language="id")


def test_tobit_observed_mean_effect_matches_numerical_derivative(tob):
    from scipy import stats

    X = np.asarray(tob.model.exog, dtype=float)
    p = np.asarray(tob.params)
    s = np.exp(p[-1])

    def mean(Xm):
        xb = Xm @ p[:-1]
        z = xb / s
        return stats.norm.cdf(z) * xb + s * stats.norm.pdf(z)

    h = 1e-6
    Xh = X.copy()
    Xh[:, 1] += h
    num = np.mean((mean(Xh) - mean(X)) / h)
    assert pm.explain(tob).coefficient("x1").effect == pytest.approx(num, rel=1e-5)


# ------------------------------------------------------------------ truncated regression


def test_truncated_matches_truncreg():
    m = pm.truncated("y ~ x1 + x2", data("truncreg"))
    ref = R["truncreg"]
    # truncreg stops a little earlier than this fit (its log-likelihood is slightly lower);
    # the estimates agree to about three digits and this optimum is at least as good.
    assert m.llf >= ref["logLik"] - 1e-9
    assert m.llf == pytest.approx(ref["logLik"], abs=1e-4)
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(ref["coef"])[:3], atol=3e-3)
    assert np.exp(m.params["log(sigma)"]) == pytest.approx(ref["coef"]["sigma"], rel=1e-3)
    np.testing.assert_allclose(np.asarray(m.bse)[:3], values(ref["se"])[:3], rtol=5e-3)
    r_params = np.append(values(ref["coef"])[:3], np.log(ref["coef"]["sigma"]))
    assert m.model.loglike(r_params) <= m.llf


def test_truncated_errors_and_two_sided():
    df = data("truncreg")
    with pytest.raises(ValueError, match="censored"):
        pm.truncated("y ~ x1", df, left=1.0)
    with pytest.raises(ValueError, match="truncation point"):
        pm.truncated("y ~ x1", df, left=None, right=None)
    with pytest.raises(ValueError, match="left must be below right"):
        pm.truncated("y ~ x1", df, left=5, right=1)
    m = pm.truncated("y ~ x1 + x2", df, left=0, right=float(df.y.max()) + 1)
    assert np.isfinite(m.llf)
    up = pm.truncated("y ~ x1 + x2", df.assign(y=-df.y), left=None, right=0)
    assert up.llf == pytest.approx(pm.truncated("y ~ x1 + x2", df).llf, rel=1e-8)


def test_explain_truncated():
    rep = pm.explain(pm.truncated("y ~ x1 + x2", data("truncreg")))
    assert rep.kind == "truncated"
    c = rep.coefficient("x1")
    assert 0 < c.effect < c.estimate
    assert any("no formal test" in n for n in rep.notes)
    assert "Regresi terpotong" in rep.summary(language="id")


# ------------------------------------------------------------------ Heckman


def test_heckman_two_step_matches_heckit(heck_2s):
    ref = R["heckit"]
    coefs = values(ref["coef"])[:8]
    ses = values(ref["se"])[:8]
    np.testing.assert_allclose(np.asarray(heck_2s.params), coefs, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(heck_2s.bse), ses, rtol=1e-5)
    assert heck_2s.sigma == pytest.approx(ref["coef"]["sigma"], rel=1e-6)
    assert heck_2s.rho == pytest.approx(ref["coef"]["rho"], rel=1e-6)
    assert "two-step" in heck_2s.summary()
    assert heck_2s.conf_int().shape == (8, 2)


def test_heckman_ml_matches_selection(heck_ml):
    from plainmetrics.censored import heckman_sigma_rho

    ref = R["heckman_ml"]
    np.testing.assert_allclose(np.asarray(heck_ml.params)[:7], values(ref["coef"])[:7], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(heck_ml.bse)[:7], values(ref["se"])[:7], rtol=1e-4)
    sr = heckman_sigma_rho(heck_ml)
    assert sr["sigma"] == pytest.approx(ref["coef"]["sigma"], rel=1e-6)
    assert sr["rho"] == pytest.approx(ref["coef"]["rho"], rel=1e-6)
    assert sr["sigma_se"] == pytest.approx(ref["se"]["sigma"], rel=1e-4)
    assert sr["rho_se"] == pytest.approx(ref["se"]["rho"], rel=1e-4)
    assert heck_ml.llf == pytest.approx(ref["loglik"], rel=1e-10)


def test_heckman_score_is_the_gradient(heck_ml):
    from statsmodels.tools.numdiff import approx_fprime

    p = np.asarray(heck_ml.params) + 0.01
    num = approx_fprime(p, heck_ml.model.loglike, centered=True)
    np.testing.assert_allclose(heck_ml.model.score(p), num, rtol=1e-5, atol=1e-5)


def test_heckman_errors():
    df = data("heckman")
    with pytest.raises(ValueError, match="'ml' or 'two-step'"):
        pm.heckman("s ~ z", "wage ~ x1", df, method="other")
    with pytest.raises(ValueError, match="coded 0 and 1"):
        pm.heckman("x1 ~ z", "wage ~ x1", df)
    with pytest.raises(ValueError, match="same value"):
        pm.heckman("s ~ z", "wage ~ x1", df.assign(s=1, wage=df.wage.fillna(0)))
    bad = df.copy()
    bad.loc[bad.index[bad.s == 1][0], "wage"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        pm.heckman("s ~ z", "wage ~ x1", bad)


def test_selection_test_ml_and_two_step(heck_ml, heck_2s):
    r = pm.selection_test(heck_ml)
    assert r.problem is True
    assert r.statistic_name == "LR chi-squared"
    assert r.details["rho"] == pytest.approx(R["heckman_ml"]["coef"]["rho"], rel=1e-6)
    r2 = pm.selection_test(heck_2s)
    assert r2.statistic == pytest.approx(
        R["heckit"]["coef"]["invMillsRatio"] / R["heckit"]["se"]["invMillsRatio"], rel=1e-5
    )
    assert r2.problem is True
    assert "positive" in r.meaning


def test_selection_test_without_selection_bias(rng):
    n = 1500
    z, x = rng.normal(size=n), rng.normal(size=n)
    s = (0.2 + z + rng.normal(size=n) > 0).astype(int)
    wage = 1 + 0.5 * x + rng.normal(size=n)
    df = pd.DataFrame({"s": s, "z": z, "x": x, "wage": np.where(s == 1, wage, np.nan)})
    m = pm.heckman("s ~ z + x", "wage ~ x", df)
    r = pm.selection_test(m)
    assert r.problem is False
    assert "robustness" in r.next_step


def test_identification_flags_missing_exclusion():
    m = pm.heckman("s ~ x1 + x2", "wage ~ x1 + x2", data("heckman"))
    r = pm.heckman_identification(m)
    assert r.problem is True
    assert r.details["excluded"] == []
    assert r.details["mills_vif"] > 10
    assert "restriksi eksklusi" in r.text("verdict", "id")


def test_explain_heckman(heck_ml, heck_2s):
    rep = pm.explain(heck_ml)
    assert rep.kind == "heckman"
    names = [c.name for c in rep.coefficients]
    assert "select: z" in names and "outcome: x1" in names
    assert "Intercept" not in " ".join(names)
    assert {r.key for r in rep.results} == {"selection_bias", "heckman_identification"}
    rep2 = pm.explain(heck_2s)
    assert "two-step" in rep2.model
    assert any("lambda" in f for f in rep2.fit)
    assert "Heckit dua tahap" in rep2.summary(language="id")


def test_heckman_checks_reject_other_models():
    with pytest.raises(TypeError, match="Heckman"):
        pm.selection_test(smf.ols("y ~ x1", data("tobit")).fit())
