"""Beta and fractional regression, zero-inflated and hurdle counts, and the Vuong test.

Reference numbers come from R: betareg, glm(quasibinomial) with
sandwich::vcovHC(type = "HC0"), lmtest::waldtest and lrtest, and pscl's
zeroinfl, hurdle and vuong (see tests/r/reference.R).
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from _r_reference import data, reference, values

import plainmetrics as pm

R = reference()


# ------------------------------------------------------------------ beta regression


@pytest.fixture(scope="module")
def beta():
    return pm.beta_regression("y ~ x1 + x2", data("beta"))


def test_beta_matches_betareg(beta):
    ref = R["betareg"]
    np.testing.assert_allclose(np.asarray(beta.params)[:3], values(ref["coef"])[:3], rtol=1e-5)
    assert np.exp(np.asarray(beta.params)[3]) == pytest.approx(ref["coef"]["(phi)"], rel=1e-5)
    np.testing.assert_allclose(np.asarray(beta.bse)[:3], values(ref["se"])[:3], rtol=1e-4)
    assert beta.llf == pytest.approx(ref["loglik"], rel=1e-8)
    rep = pm.explain(beta)
    assert rep.extra["pseudo_r2"] == pytest.approx(ref["pseudo_r2"], rel=1e-5)


def test_beta_with_precision_model_matches_betareg():
    m = pm.beta_regression("y ~ x1 + x2", data("beta"), precision="~ x2")
    ref = R["betareg_var"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(m.bse), values(ref["se"]), rtol=1e-4)
    rep = pm.explain(m)
    assert rep.coefficient("precision: x2").effect == pytest.approx(np.exp(ref["coef"]["(phi)_x2"]), rel=1e-5)
    assert not rep.results


def test_precision_test_matches_lrtest(beta):
    r = pm.precision_test(beta, precision="~ x2")
    assert r.statistic == pytest.approx(R["betareg_lr"]["stat"], rel=1e-6)
    assert r.p_value == pytest.approx(R["betareg_lr"]["p"], rel=1e-4)
    assert r.problem is True
    assert "precision='~ x2'" in r.next_step
    default = pm.precision_test(beta)
    assert default.details["precision_predictors"] == ["x1", "x2"]
    with pytest.raises(ValueError, match="already has a precision model"):
        pm.precision_test(pm.beta_regression("y ~ x1", data("beta"), precision="~ x2"))


def test_beta_errors():
    df = data("beta")
    with pytest.raises(ValueError, match="exactly 0 or 1"):
        pm.beta_regression("y ~ x1", df.assign(y=df.y.round()))
    with pytest.raises(ValueError, match="divide it by 100"):
        pm.beta_regression("y ~ x1", df.assign(y=df.y * 100))
    with pytest.raises(ValueError, match="formula such as"):
        pm.beta_regression("y ~ x1", df, precision="x2")
    with pytest.raises(ValueError, match="logit' or 'probit"):
        pm.beta_regression("y ~ x1", df, link="log")
    with pytest.raises(TypeError, match="beta regression"):
        pm.precision_test(smf.ols("y ~ x1", df).fit())


def test_explain_beta_average_effect_is_mean_derivative(beta):
    rep = pm.explain(beta)
    X = np.asarray(beta.model.exog)
    p = np.asarray(beta.params)[:3]
    mu = 1 / (1 + np.exp(-(X @ p)))
    assert rep.coefficient("x1").effect == pytest.approx(np.mean(mu * (1 - mu)) * p[1], rel=1e-10)
    assert "Regresi beta" in rep.summary(language="id")
    probit = pm.explain(pm.beta_regression("y ~ x1 + x2", data("beta"), link="probit"))
    assert "probit coefficient" in probit.coefficient("x1").sentence


# ------------------------------------------------------------------ fractional logit


@pytest.fixture(scope="module")
def frac():
    return pm.fractional("y ~ x1 + x2", data("fractional"))


def test_fractional_matches_glm_with_sandwich(frac):
    ref = R["fractional"]
    np.testing.assert_allclose(np.asarray(frac.params), values(ref["coef"]), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(frac.bse), values(ref["se"]), rtol=1e-6)


def test_fractional_probit_matches_sandwich():
    m = pm.fractional("y ~ x1 + x2", data("fractional"), link="probit")
    ref = R["fractional_probit"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse), values(ref["se"]), rtol=1e-6)
    assert "probit coefficient" in pm.explain(m).coefficient("x1").sentence


def test_fractional_reset_matches_waldtest(frac):
    r = pm.fractional_reset(frac)
    assert r.statistic == pytest.approx(R["fractional_reset"]["stat"], rel=1e-5)
    assert r.p_value == pytest.approx(R["fractional_reset"]["p"], rel=1e-5)
    assert r.problem is False


def test_explain_fractional(frac):
    rep = pm.explain(frac)
    assert rep.kind == "fractional"
    assert rep.coefficient("x1").effect == pytest.approx(R["fractional_ame"]["x1"], rel=1e-8)
    assert rep.coefficient("x2").effect == pytest.approx(R["fractional_ame"]["x2"], rel=1e-8)
    assert "16 rows are exactly 0" in " ".join(rep.fit)
    assert not rep.notes


def test_fractional_glm_fitted_by_hand_is_recognised():
    df = data("fractional")
    m = smf.glm("y ~ x1 + x2", df, family=sm.families.Binomial()).fit()
    rep = pm.explain(m)
    assert rep.kind == "fractional"
    assert any("robust" in n for n in rep.notes)
    binary = smf.glm("y ~ x1", df.assign(y=(df.y > 0.5).astype(int)), family=sm.families.Binomial()).fit()
    assert pm.model_kind(binary) == "glm"
    grouped = smf.glm("y ~ x1", df, family=sm.families.Binomial(), var_weights=np.full(len(df), 10.0)).fit()
    assert pm.model_kind(grouped) == "glm"


# ------------------------------------------------------------------ zero-inflated and hurdle


@pytest.fixture(scope="module")
def zip_model():
    return pm.zero_inflated("y ~ x1 + x2", data("zeroinfl"), inflate="~ z")


@pytest.fixture(scope="module")
def zinb_model():
    return pm.zero_inflated("y ~ x1 + x2", data("zeroinfl"), inflate="~ z", dist="negbin")


def _zi_ref(ref):
    return values(ref["zero"]) + values(ref["count"])[:3], values(ref["zero_se"]) + values(ref["count_se"])[
        :3
    ]


def test_zip_matches_pscl(zip_model):
    coef, se = _zi_ref(R["zip"])
    np.testing.assert_allclose(np.asarray(zip_model.params), coef, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(zip_model.bse), se, rtol=1e-5)
    assert zip_model.llf == pytest.approx(R["zip"]["loglik"], rel=1e-10)


def test_zinb_matches_pscl(zinb_model):
    coef, se = _zi_ref(R["zinb"])
    np.testing.assert_allclose(np.asarray(zinb_model.params)[:5], coef, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(zinb_model.bse)[:5], se, rtol=1e-4)
    assert 1 / np.asarray(zinb_model.params)[-1] == pytest.approx(R["zinb"]["theta"], rel=1e-5)
    assert zinb_model.llf == pytest.approx(R["zinb"]["loglik"], rel=1e-10)


@pytest.mark.parametrize("dist,key", [("poisson", "hurdle_pois"), ("negbin", "hurdle_nb")])
def test_hurdle_matches_pscl(dist, key):
    m = pm.hurdle("y ~ x1 + x2", data("zeroinfl"), zero="~ z", dist=dist)
    ref = R[key]
    # pscl stops its optimiser a little earlier (relative tolerance 1e-8), so the negative
    # binomial count part agrees to about 4 significant digits, at a log-likelihood at least as high.
    assert m.llf >= ref["loglik"] - 1e-9
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(ref["count"])[:3], rtol=1e-4)
    np.testing.assert_allclose(np.asarray(m.params)[-2:], values(ref["zero"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse)[:3], values(ref["count_se"])[:3], rtol=1e-4)
    np.testing.assert_allclose(np.asarray(m.bse)[-2:], values(ref["zero_se"]), rtol=1e-5)
    assert m.llf == pytest.approx(ref["loglik"], rel=1e-9)
    if dist == "negbin":
        assert 1 / m.params["count: alpha"] == pytest.approx(ref["theta"], rel=1e-4)
    assert m.model.loglikeobs(np.asarray(m.params)).sum() == pytest.approx(m.llf, rel=1e-9)
    assert "Hurdle model" in m.summary()
    assert m.conf_int().shape[1] == 2


def test_hurdle_probit_zero_part_and_default_zero_formula():
    m = pm.hurdle("y ~ x1 + x2", data("zeroinfl"), zero_link="probit")
    assert m.model.zero_names == ["Intercept", "x1", "x2"]
    rep = pm.explain(m)
    assert "probit coefficient" in rep.coefficient("zero: x1").sentence


def test_vuong_matches_pscl(zip_model, zinb_model):
    from plainmetrics.zeros import _plain_counterpart

    r = pm.vuong(zip_model, _plain_counterpart(zip_model))
    for mine, theirs in (("raw", "raw"), ("aic_corrected", "aic"), ("bic_corrected", "bic")):
        assert r.details[mine] == pytest.approx(R["vuong_zip_pois"][theirs], rel=1e-5)
    assert r.outcome == "a_better" and r.problem is False
    r2 = pm.vuong(zinb_model, _plain_counterpart(zinb_model), correction="bic")
    assert r2.statistic == pytest.approx(R["vuong_zinb_nb"]["bic"], rel=1e-4)
    swapped = pm.vuong(_plain_counterpart(zip_model), zip_model)
    assert swapped.outcome == "b_better" and swapped.problem is True
    assert "binomial negatif" in r2.explain(language="id")


def test_vuong_tie_and_errors(zip_model):
    df = data("zeroinfl").assign(noise=np.linspace(-1, 1, 800))
    a = smf.poisson("y ~ x1 + x2", df).fit(disp=0)
    b = smf.poisson("y ~ x1 + x2 + noise", df).fit(disp=0)
    tie = pm.vuong(b, a)
    assert tie.outcome == "tie" and tie.problem is None
    assert "Neither model" in tie.verdict
    with pytest.raises(ValueError, match="same likelihood"):
        pm.vuong(a, a)
    with pytest.raises(ValueError, match="correction"):
        pm.vuong(zip_model, zip_model, correction="hqic")
    other = pm.zero_inflated("y ~ x1", data("zeroinfl").iloc[:500], inflate="~ z")
    with pytest.raises(ValueError, match="same rows"):
        pm.vuong(zip_model, other)
    with pytest.raises(TypeError, match="count models"):
        pm.vuong(zip_model, object.__new__(type("Fake", (), {"model": object(), "params": [1.0]})))


def test_zero_overdispersion(zip_model, zinb_model):
    r = pm.zero_overdispersion(zip_model)
    lr = 2 * (R["zinb"]["loglik"] - R["zip"]["loglik"])
    assert r.statistic == pytest.approx(lr, rel=1e-6)
    assert r.problem is True
    h = pm.hurdle("y ~ x1 + x2", data("zeroinfl"), zero="~ z")
    rh = pm.zero_overdispersion(h)
    assert rh.statistic == pytest.approx(
        2 * (R["hurdle_nb"]["loglik"] - R["hurdle_pois"]["loglik"]), rel=1e-6
    )
    with pytest.raises(ValueError, match="already allows extra spread"):
        pm.zero_overdispersion(zinb_model)
    with pytest.raises(TypeError, match="zero-inflated or hurdle"):
        pm.zero_overdispersion(smf.poisson("y ~ x1", data("zeroinfl")).fit(disp=0))


def test_zero_model_errors():
    df = data("zeroinfl")
    with pytest.raises(ValueError, match="whole numbers"):
        pm.zero_inflated("x1 ~ x2", df)
    with pytest.raises(ValueError, match="no zeros"):
        pm.hurdle("y ~ x1", df.assign(y=df.y + 1))
    with pytest.raises(ValueError, match="'poisson' or 'negbin'"):
        pm.zero_inflated("y ~ x1", df, dist="zip")
    with pytest.raises(ValueError, match="'poisson' or 'negbin'"):
        pm.hurdle("y ~ x1", df, dist="zip")
    with pytest.raises(ValueError, match="zero_link"):
        pm.hurdle("y ~ x1", df, zero_link="cloglog")
    with pytest.raises(ValueError, match="zero part"):
        pm.hurdle("y ~ x1", df, zero="~ ")


def test_explain_zero_inflated(zip_model):
    rep = pm.explain(zip_model)
    assert rep.kind == "zero_inflated"
    assert rep.coefficient("count: x1").effect == pytest.approx(np.exp(R["zip"]["count"]["x1"]), rel=1e-5)
    assert rep.coefficient("zero: z").effect == pytest.approx(np.exp(R["zip"]["zero"]["z"]), rel=1e-5)
    assert {r.key for r in rep.results} == {"vuong", "zero_overdispersion"}
    assert rep.extra["observed_zero_share"] == pytest.approx((data("zeroinfl").y == 0).mean())
    assert abs(rep.extra["predicted_zero_share"] - rep.extra["observed_zero_share"]) < 0.02


def test_explain_reads_statsmodels_zip_with_corrected_errors():
    import patsy
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    df = data("zeroinfl")
    y, X = patsy.dmatrices("y ~ x1 + x2", df, return_type="dataframe")
    Z = patsy.dmatrix("~ z", df, return_type="dataframe")
    m = ZeroInflatedPoisson(y, X, exog_infl=Z).fit(disp=0, maxiter=500, method="bfgs")
    rep = pm.explain(m)
    c = rep.coefficient("count: x1")
    se = (c.high - c.low) / (2 * 1.959963984540054)
    assert se == pytest.approx(R["zip"]["count_se"]["x1"], rel=1e-3)


def test_overall_effect_matches_numerical_mean_derivative(zip_model):
    from scipy import special

    rep = pm.explain(zip_model)
    p = np.asarray(zip_model.params)
    X = np.asarray(zip_model.model.exog)
    Z = np.asarray(zip_model.model.exog_infl)

    def mean(Zm):
        return (1 - special.expit(Zm @ p[:2])) * np.exp(X @ p[2:])

    h = 1e-6
    Zh = Z.copy()
    Zh[:, 1] += h
    assert rep.coefficient("z (overall)").effect == pytest.approx(np.mean((mean(Zh) - mean(Z)) / h), rel=1e-5)


def test_statsmodels_hurdle_count_model_is_left_to_the_generic_reading():
    from statsmodels.discrete.truncated_model import HurdleCountModel

    df = data("zeroinfl")
    m = HurdleCountModel(df.y, sm.add_constant(df[["x1", "x2"]])).fit(disp=0)
    assert pm.model_kind(m) == "other"
    with pytest.raises(ValueError, match="pm.hurdle"):
        from plainmetrics.zeros import _split

        _split(m)


def test_count_data_with_dataframe_inputs_keep_names():
    m = pm.hurdle("y ~ x1 + x2", data("zeroinfl"), zero="~ z")
    assert list(m.params.index)[:3] == ["count: Intercept", "count: x1", "count: x2"]
    assert isinstance(m.cov_params(), pd.DataFrame)
