"""GEE, random effects logit and probit, and fixed effects logit for repeated outcomes.

Reference numbers come from R: geepack::geeglm and QIC, lme4::glmer with
nAGQ = 25, and survival::clogit (see tests/r/reference.R).
"""

import numpy as np
import pytest
import statsmodels.formula.api as smf
from _r_reference import data, reference, values

import plainmetrics as pm

R = reference()


@pytest.fixture(scope="module")
def panel():
    return data("panel_binary")


@pytest.mark.parametrize("cs", ["independence", "exchangeable"])
def test_gee_matches_geepack(panel, cs):
    m = pm.gee("y ~ x + female + time", panel, group="id", cov_struct=cs)
    ref = R["gee_logit"][cs]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(m.bse), ref["se"], rtol=1e-4)
    if ref["alpha"] is not None:
        assert float(np.squeeze(m.model.cov_struct.dep_params)) == pytest.approx(ref["alpha"], rel=1e-5)
    q = pm.qic(m)
    assert q["QICu"] == pytest.approx(ref["qic"]["QICu"], rel=1e-6)
    assert q["quasi_likelihood"] == pytest.approx(ref["qic"]["Quasi Lik"], rel=1e-6)
    assert q["QIC"] == pytest.approx(ref["qic"]["QIC"], rel=1e-4)


def test_gee_ar1_close_to_geepack(panel):
    # statsmodels and geepack estimate the AR(1) correlation with slightly different moment
    # formulas, so estimates agree to about three digits.
    m = pm.gee("y ~ x + female + time", panel, group="id", cov_struct="ar1", time="time")
    ref = R["gee_logit"]["ar1"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), atol=2e-3)
    np.testing.assert_allclose(np.asarray(m.bse), ref["se"], rtol=2e-3)
    assert float(np.squeeze(m.model.cov_struct.dep_params)) == pytest.approx(ref["alpha"], abs=3e-3)


def test_gee_poisson_matches_geepack(panel):
    m = pm.gee("count ~ x + female", panel, group="id", family="poisson")
    ref = R["gee_poisson"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse), ref["se"], rtol=1e-4)
    rep = pm.explain(m)
    assert rep.coefficient("x").effect_name == "rate ratio"


def test_gee_gaussian_reads_on_outcome_scale(panel):
    rep = pm.explain(pm.gee("x ~ female + time", panel, group="id", family="gaussian"))
    assert "average x" in rep.coefficient("time").sentence
    assert rep.coefficient("time").effect is None


def test_gee_errors(panel):
    with pytest.raises(ValueError, match="needs time="):
        pm.gee("y ~ x", panel, group="id", cov_struct="ar1")
    with pytest.raises(ValueError, match="cov_struct must be"):
        pm.gee("y ~ x", panel, group="id", cov_struct="unstructured")
    with pytest.raises(ValueError, match="family must be"):
        pm.gee("y ~ x", panel, group="id", family="gamma")
    with pytest.raises(ValueError, match="coded 0 and 1"):
        pm.gee("count ~ x", panel, group="id")
    with pytest.raises(ValueError, match="not in the data"):
        pm.gee("y ~ x", panel, group="person")
    with pytest.raises(TypeError, match="GEE"):
        pm.qic(smf.ols("y ~ x", panel).fit())


def test_explain_gee_and_its_checks(panel):
    m = pm.gee("y ~ x + female + time", panel, group="id")
    rep = pm.explain(m)
    assert rep.kind == "gee"
    x = rep.coefficient("x")
    assert x.effect == pytest.approx(np.exp(R["gee_logit"]["exchangeable"]["coef"]["x"]), rel=1e-5)
    assert "going from 0 to 1" in rep.coefficient("female").sentence
    assert "perubahan dari 0 ke 1" in rep.summary(language="id")
    keys = {r.key for r in rep.results}
    assert keys == {"working_correlation", "gee_clusters"}
    wc = next(r for r in rep.results if r.key == "working_correlation")
    assert set(wc.details["qic"]) == {"independence", "exchangeable"}
    assert wc.details["qic"]["exchangeable"] == pytest.approx(
        R["gee_logit"]["exchangeable"]["qic"]["QIC"], rel=1e-4
    )


def test_working_correlation_includes_ar1_with_time(panel):
    m = pm.gee("y ~ x + female + time", panel, group="id", cov_struct="independence", time="time")
    r = pm.working_correlation(m)
    assert set(r.details["qic"]) == {"independence", "exchangeable", "ar1"}
    assert r.details["current"] == "independence"
    assert r.problem is (r.details["qic"]["independence"] - min(r.details["qic"].values()) > 2)


def test_working_correlation_flags_clearly_better_structure(panel, monkeypatch):
    import plainmetrics.longitudinal as lon

    m = pm.gee("y ~ x + female + time", panel, group="id", cov_struct="independence")
    fake = {"Independence": 800.0, "Exchangeable": 790.0}
    monkeypatch.setattr(lon, "qic", lambda fit: {"QIC": fake[type(fit.model.cov_struct).__name__]})
    r = pm.working_correlation(m)
    assert r.problem is True
    assert r.details["best"] == "exchangeable"
    assert r.statistic == pytest.approx(10.0)
    assert "cov_struct='exchangeable'" in r.next_step
    assert "Struktur exchangeable" in r.text("verdict", "id")


def test_gee_clusters_rule(panel):
    few = panel[panel.id <= 20]
    m = pm.gee("y ~ x", few, group="id")
    r = pm.gee_clusters(m)
    assert r.problem is True and r.statistic == 20
    assert "bias_reduced" in r.next_step
    assert pm.gee_clusters(pm.gee("y ~ x", panel, group="id")).problem is False


@pytest.mark.parametrize("fn,key", [(pm.re_logit, "re_logit"), (pm.re_probit, "re_probit")])
def test_random_effects_binary_matches_glmer(panel, fn, key):
    m = fn("y ~ x + female + time", panel, group="id")
    ref = R[key]
    np.testing.assert_allclose(np.asarray(m.params)[:4], values(ref["coef"]), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse)[:4], values(ref["se"]), rtol=1e-4)
    assert np.exp(np.asarray(m.params)[-1]) == pytest.approx(ref["sigma_u"], rel=1e-4)
    assert m.llf == pytest.approx(ref["loglik"], rel=1e-7)


def test_random_effects_score_is_the_gradient(panel):
    from statsmodels.tools.numdiff import approx_fprime

    m = pm.re_probit("y ~ x + female + time", panel, group="id")
    p = np.asarray(m.params) + 0.05
    np.testing.assert_allclose(
        m.model.score(p), approx_fprime(p, m.model.loglike, centered=True), rtol=1e-5, atol=1e-5
    )


def test_random_effect_test_and_reading(panel):
    m = pm.re_logit("y ~ x + female + time", panel, group="id")
    r = pm.random_effect_test(m)
    lr = 2 * (R["re_logit"]["loglik"] - R["pooled_logit_loglik"])
    assert r.statistic == pytest.approx(lr, rel=1e-5)
    assert r.problem is True
    s = R["re_logit"]["sigma_u"]
    assert r.details["icc"] == pytest.approx(s**2 / (s**2 + np.pi**2 / 3), rel=1e-4)
    rep = pm.explain(m)
    assert rep.kind == "re_binary"
    assert rep.coefficient("x").effect == pytest.approx(np.exp(R["re_logit"]["coef"]["x"]), rel=1e-4)
    assert "Logit random effects" in rep.summary(language="id")
    probit = pm.explain(pm.re_probit("y ~ x + female + time", panel, group="id"))
    assert "probit coefficient" in probit.coefficient("x").sentence


def test_random_effects_errors(panel):
    with pytest.raises(ValueError, match="points"):
        pm.re_logit("y ~ x", panel, group="id", points=2)
    with pytest.raises(ValueError, match="coded 0 and 1"):
        pm.re_logit("count ~ x", panel, group="id")
    from plainmetrics.longitudinal import RandomEffectsBinary

    with pytest.raises(ValueError, match="'logit' or 'probit'"):
        RandomEffectsBinary(panel.y, panel[["x"]], panel.id, link="cloglog")
    with pytest.raises(TypeError, match="random effects"):
        pm.random_effect_test(smf.logit("y ~ x", panel).fit(disp=0))


def test_fe_logit_matches_clogit(panel):
    m = pm.fe_logit("y ~ x + time", panel, group="id")
    ref = R["fe_logit"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(m.bse), values(ref["se"]), rtol=1e-5)
    assert m.llf == pytest.approx(ref["loglik"], rel=1e-8)
    rep = pm.explain(m)
    assert rep.extra["groups_used"] < rep.extra["groups"]
