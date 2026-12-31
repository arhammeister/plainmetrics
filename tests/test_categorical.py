"""Ordered, multinomial and conditional logit, the Brant test and the IIA test.

Every number is checked against R: MASS::polr (ordered logit and probit),
brant::brant, nnet::multinom, mlogit::hmftest and survival::clogit. See
tests/r/reference.R.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from _r_reference import data, reference, values

import plainmetrics as pm

R = reference()


@pytest.fixture(scope="module")
def ologit():
    return pm.ordered("y ~ x1 + x2 + d", data("ordinal"))


@pytest.fixture(scope="module")
def mnl():
    return pm.multinomial("choice ~ x1 + x2", data("multinom"))


# ------------------------------------------------------------------ ordered models


@pytest.mark.parametrize("link,key", [("logit", "polr_logistic"), ("probit", "polr_probit")])
def test_ordered_matches_mass_polr(link, key):
    m = pm.ordered("y ~ x1 + x2 + d", data("ordinal"), link=link)
    ref = R[key]
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(ref["coef"]), rtol=1e-5)
    cuts = np.asarray(m.model.transform_threshold_params(np.asarray(m.params)))[1:-1]
    np.testing.assert_allclose(cuts, values(ref["zeta"]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(m.bse)[:3], values(ref["se"])[:3], rtol=1e-4)
    assert m.llf == pytest.approx(ref["loglik"], rel=1e-8)


def test_ordered_accepts_text_categories_in_order():
    df = data("ordinal")
    df["level"] = pd.Categorical(
        df.y.map({1: "low", 2: "mid", 3: "high", 4: "top"}),
        categories=["low", "mid", "high", "top"],
        ordered=True,
    )
    m = pm.ordered("level ~ x1 + x2 + d", df)
    assert list(m.model.labels) == ["low", "mid", "high", "top"]
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(R["polr_logistic"]["coef"]), rtol=1e-5)


def test_ordered_warns_when_text_order_is_a_guess():
    df = data("ordinal")
    df["level"] = df.y.map({1: "a_low", 2: "b_mid", 3: "c_high", 4: "d_top"})
    with pytest.warns(UserWarning, match="alphabetical order: a_low, b_mid, c_high, d_top"):
        m = pm.ordered("level ~ x1 + x2 + d", df)
    np.testing.assert_allclose(np.asarray(m.params)[:3], values(R["polr_logistic"]["coef"]), rtol=1e-5)


def test_ordered_errors_are_helpful():
    df = data("ordinal")
    with pytest.raises(ValueError, match="at least 3"):
        pm.ordered("d ~ x1", df)
    with pytest.raises(ValueError, match="logit' or 'probit"):
        pm.ordered("y ~ x1", df, link="cauchit")
    with pytest.raises(ValueError, match="plain column name"):
        pm.ordered("np.log(y) ~ x1", df)
    with pytest.raises(ValueError, match="not in the data"):
        pm.ordered("nothere ~ x1", df)
    with pytest.raises(TypeError, match="DataFrame"):
        pm.ordered("y ~ x1", df.to_dict())
    with pytest.raises(ValueError, match="like 'y ~ x1"):
        pm.ordered("y x1", df)


def test_brant_matches_r(ologit):
    r = pm.brant(ologit)
    ref = R["brant"]
    # brant() fills the lower blocks of its covariance without transposing them (see
    # tests/r/reference.R); the symmetric omnibus statistic is the one in Brant (1990).
    assert r.statistic == pytest.approx(R["brant_omnibus_symmetric"]["ordinal"], rel=1e-6)
    assert r.statistic == pytest.approx(ref["X2"][0], rel=1e-3)
    per = [v["chi2"] for v in r.details["variables"]]
    np.testing.assert_allclose(per, ref["X2"][1:], rtol=1e-3, atol=1e-6)
    assert r.details["df"] == ref["df"][0]
    assert r.problem is False
    assert r.key == "brant" and r.outcome == "ok"


def test_brant_flags_non_parallel_effect():
    m = pm.ordered("y ~ x1 + x2", data("ordinal_nonparallel"))
    r = pm.brant(m)
    assert r.statistic == pytest.approx(R["brant_omnibus_symmetric"]["nonparallel"], rel=1e-6)
    per = [v["chi2"] for v in r.details["variables"]]
    np.testing.assert_allclose(per, R["brant_nonparallel"]["X2"][1:], rtol=1e-3)
    assert r.problem is True
    assert r.details["flagged"] == ["x1"]
    assert "x1" in r.verdict
    assert "garis sejajar" in r.explain(language="id")


def test_brant_on_probit_says_it_used_logits():
    m = pm.ordered("y ~ x1 + x2 + d", data("ordinal"), link="probit")
    r = pm.brant(m)
    assert r.details["probit_model"] is True
    assert "probit" in r.meaning
    assert "probit" in r.text("meaning", "id")


def test_brant_rejects_other_models():
    with pytest.raises(TypeError, match="ordered model"):
        pm.brant(smf.ols("y ~ x1", data("ordinal")).fit())


def test_explain_ordered_logit(ologit):
    rep = pm.explain(ologit)
    assert rep.kind == "ordered"
    assert rep.model.startswith("Ordered logit")
    assert [c.name for c in rep.coefficients] == ["x1", "x2", "d"]
    x1 = rep.coefficient("x1")
    assert x1.effect == pytest.approx(np.exp(R["polr_logistic"]["coef"]["x1"]), rel=1e-5)
    assert x1.effect_name == "cumulative odds ratio"
    assert "going from 0 to 1" in rep.coefficient("d").sentence
    ame = x1.details["average_marginal_effects"]
    assert sum(ame.values()) == pytest.approx(0, abs=1e-8)
    assert rep.extra["cut_points"]["1|2"] == pytest.approx(R["polr_logistic"]["zeta"]["1|2"], rel=1e-5)
    assert any("Brant" in r.test for r in rep.results)
    text = rep.summary()
    assert "What the coefficients say" in text and "cut points" in text


def test_ordered_marginal_effects_match_finite_differences(ologit):
    rep = pm.explain(ologit)
    X = np.asarray(ologit.model.exog)
    p = np.asarray(ologit.params)
    h = 1e-6
    Xh = X.copy()
    Xh[:, 0] += h
    d = (ologit.model.predict(p, exog=Xh) - ologit.model.predict(p, exog=X)) / h
    got = list(rep.coefficient("x1").details["average_marginal_effects"].values())
    np.testing.assert_allclose(got, d.mean(axis=0), atol=1e-5)


def test_explain_ordered_probit_reads_hidden_score():
    rep = pm.explain(pm.ordered("y ~ x1 + x2 + d", data("ordinal"), link="probit"))
    assert rep.model == "Ordered probit"
    assert "standard deviations" in rep.coefficient("x1").sentence
    assert "simpangan baku" in rep.summary(language="id")


def test_ordered_small_category_note():
    df = data("ordinal").copy()
    df.loc[df.index[:-3], "y"] = df.loc[df.index[:-3], "y"].replace(4, 3)
    rep = pm.explain(pm.ordered("y ~ x1 + x2", df))
    assert any("few cases" in n for n in rep.notes)


# ------------------------------------------------------------------ multinomial logit


def test_multinomial_matches_nnet(mnl):
    ref = R["multinom"]
    assert mnl.model.pm_labels == ["bus", "car", "train"]
    for j, alt in enumerate(["car", "train"]):
        np.testing.assert_allclose(np.asarray(mnl.params)[:, j], values(ref["coef"][alt]), rtol=1e-5)
        np.testing.assert_allclose(np.asarray(mnl.bse)[:, j], values(ref["se"][alt]), rtol=1e-4)
    assert mnl.llf == pytest.approx(ref["loglik"], rel=1e-9)


def test_multinomial_base_option():
    m = pm.multinomial("choice ~ x1 + x2", data("multinom"), base="car")
    assert m.model.pm_labels[0] == "car"
    with pytest.raises(ValueError, match="not one of the options"):
        pm.multinomial("choice ~ x1", data("multinom"), base="plane")
    df = data("multinom")
    df = df[df.choice != "train"]
    with pytest.raises(ValueError, match="at least 3"):
        pm.multinomial("choice ~ x1", df)


def test_iia_matches_mlogit_hmftest(mnl):
    r = pm.iia(mnl)
    tests = {t["dropped"]: t for t in r.details["tests"]}
    for drop in ("car", "train"):
        assert tests[drop]["chi2"] == pytest.approx(R["hmftest"][drop]["stat"], rel=1e-3)
        assert tests[drop]["df"] == R["hmftest"][drop]["df"]
    # Dropping the base option: compared with hmftest on the model re-based to "car".
    assert tests["bus"]["chi2"] == pytest.approx(R["hmftest_base"]["stat"], rel=1e-3)
    assert r.problem is True
    assert r.details["dropped"] == "bus"


def test_iia_single_drop_and_errors(mnl):
    r = pm.iia(mnl, drop="train")
    assert r.problem is False
    assert r.statistic == pytest.approx(R["hmftest"]["train"]["stat"], rel=1e-3)
    with pytest.raises(ValueError, match="not one of the options"):
        pm.iia(mnl, drop="plane")
    with pytest.raises(TypeError, match="multinomial logit"):
        pm.iia(smf.ols("x1 ~ x2", data("multinom")).fit())


def test_iia_negative_statistic_is_unclear(monkeypatch, mnl):
    import plainmetrics.categorical as cat

    real = cat._relative_to

    def shifted(params, cov, K, J, base):
        others, b, v = real(params, cov, K, J, base)
        return others, b, v + np.eye(v.shape[0]) * 10.0

    monkeypatch.setattr(cat, "_relative_to", shifted)
    r = pm.iia(mnl)
    assert r.problem is None
    assert r.outcome == "unclear"
    assert all(t["p_value"] is None for t in r.details["tests"])


def test_explain_multinomial(mnl):
    rep = pm.explain(mnl)
    assert rep.kind == "multinomial"
    c = rep.coefficient("x1 (car vs bus)")
    assert c.effect == pytest.approx(np.exp(R["multinom"]["coef"]["car"]["x1"]), rel=1e-5)
    overall = rep.coefficient("x1 (all options)")
    assert sum(overall.details["average_marginal_effects"].values()) == pytest.approx(0, abs=1e-10)
    assert "relative risk ratio" in rep.reading
    assert "Logit multinomial" in rep.summary(language="id")


def test_multinomial_from_statsmodels_directly():
    df = data("multinom")
    df["c"] = pd.Categorical(df.choice).codes
    m = smf.mnlogit("c ~ x1 + x2", df).fit(disp=0)
    rep = pm.explain(m)
    assert rep.kind == "multinomial"
    assert rep.coefficients


# ------------------------------------------------------------------ conditional logit


def test_conditional_logit_matches_clogit():
    m = pm.conditional_logit("case ~ x1 + x2", data("clogit"), group="set")
    ref = R["clogit"]
    np.testing.assert_allclose(np.asarray(m.params), values(ref["coef"]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(m.bse), values(ref["se"]), rtol=1e-5)
    assert m.llf == pytest.approx(ref["loglik"], rel=1e-8)
    rep = pm.explain(m)
    assert rep.kind == "conditional_logit"
    assert rep.coefficient("x1").effect == pytest.approx(np.exp(ref["coef"]["x1"]), rel=1e-6)
    assert "150 of 150 groups" in " ".join(rep.fit)
    lr = 2 * (ref["loglik"] - ref["loglik0"])
    assert f"{lr:.3f}" in " ".join(rep.fit)


def test_conditional_logit_errors():
    df = data("clogit")
    with pytest.raises(ValueError, match="not in the data"):
        pm.conditional_logit("case ~ x1", df, group="nope")
    df2 = df.assign(case=df.case * 2)
    with pytest.raises(ValueError, match="coded 0 and 1"):
        pm.conditional_logit("case ~ x1", df2, group="set")
    m = pm.conditional_logit("case ~ 0 + x1", df, group="set")
    assert list(m.model.exog_names) == ["x1"]
