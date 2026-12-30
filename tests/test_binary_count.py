"""Checks for yes/no models, count models, influence and panel poolability.

Each statistic is checked against an independent calculation or the
reference implementation it is built on.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

import plainmetrics as pm


@pytest.fixture
def logit_data(rng):
    n = 800
    df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    eta = -0.3 + 1.0 * df.x - 0.6 * df.z
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return df


@pytest.fixture
def logit_model(logit_data):
    return smf.logit("y ~ x + z", data=logit_data).fit(disp=0)


# ---------------------------------------------------------------- Hosmer-Lemeshow


def _hl_reference(y, p, g=10):
    """R's ResourceSelection::hoslem.test algorithm, written with pandas."""
    qq = np.unique(np.quantile(p, np.linspace(0, 1, g + 1)))
    cut = pd.cut(p, bins=qq, include_lowest=True)
    df = pd.DataFrame({"cut": cut, "y": y, "p": p})
    grp = df.groupby("cut", observed=True)
    obs1, exp1 = grp.y.sum(), grp.p.sum()
    obs0, exp0 = grp.y.count() - obs1, grp.y.count() - exp1
    chi = (((obs1 - exp1) ** 2) / exp1).sum() + (((obs0 - exp0) ** 2) / exp0).sum()
    return chi, len(obs1) - 2


def test_hosmer_lemeshow_matches_reference(logit_model):
    r = pm.hosmer_lemeshow(logit_model)
    y = logit_model.model.endog
    p = logit_model.predict()
    chi, dof = _hl_reference(y, p)
    assert r.statistic == pytest.approx(chi, rel=1e-10)
    assert r.details["df"] == dof == 8
    assert r.p_value == pytest.approx(stats.chi2.sf(chi, dof))
    assert r.problem is False
    assert sum(row["n"] for row in r.details["table"]) == len(y)


def test_hosmer_lemeshow_flags_wrong_shape(rng):
    n = 3000
    x = rng.uniform(0, 3, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * x**2 - 6)))).astype(int)
    m = smf.logit("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit(disp=0)
    assert pm.hosmer_lemeshow(m).problem is True


def test_hosmer_lemeshow_rejects_wrong_model(clean_model):
    with pytest.raises(TypeError, match="yes/no"):
        pm.hosmer_lemeshow(clean_model)


def test_hosmer_lemeshow_groups_validation(logit_model):
    with pytest.raises(ValueError, match="at least 3"):
        pm.hosmer_lemeshow(logit_model, groups=2)


# ---------------------------------------------------------------- link test


def test_link_test_matches_refit(logit_model):
    r = pm.link_test(logit_model)
    xb = logit_model.model.exog @ logit_model.params.to_numpy()
    d = pd.DataFrame({"y": logit_model.model.endog, "hat": xb})
    ref = smf.logit("y ~ hat + I(hat**2)", data=d).fit(disp=0)
    assert r.statistic == pytest.approx(ref.tvalues["I(hat ** 2)"], rel=1e-6)
    assert r.p_value == pytest.approx(ref.pvalues["I(hat ** 2)"], rel=1e-6)
    assert r.problem is False


def test_link_test_flags_missing_curve(rng):
    n = 3000
    x = rng.uniform(0, 3, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * x**2 - 6)))).astype(int)
    m = smf.probit("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit(disp=0)
    assert pm.link_test(m).problem is True


def test_link_test_on_glm_binomial(logit_data):
    m = smf.glm("y ~ x + z", data=logit_data, family=sm.families.Binomial()).fit()
    r = pm.link_test(m)
    ref = pm.link_test(smf.logit("y ~ x + z", data=logit_data).fit(disp=0))
    assert r.statistic == pytest.approx(ref.statistic, rel=1e-4)


# ---------------------------------------------------------------- classification


def test_auc_matches_pairwise_definition(logit_model):
    r = pm.classification(logit_model)
    y = logit_model.model.endog
    p = logit_model.predict()
    pos, neg = p[y == 1], p[y == 0]
    diff = pos[:, None] - neg[None, :]
    ref = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size
    assert r.statistic == pytest.approx(ref, rel=1e-12)
    pred = (p > 0.5).astype(int)
    assert r.details["accuracy"] == pytest.approx(np.mean(pred == y))
    assert r.details["sensitivity"] == pytest.approx(np.mean(pred[y == 1] == 1))
    assert r.details["specificity"] == pytest.approx(np.mean(pred[y == 0] == 0))
    assert r.details["base_rate_accuracy"] == pytest.approx(max(y.mean(), 1 - y.mean()))


def test_auc_grades(logit_data, rng):
    good = pm.classification(smf.logit("y ~ x + z", data=logit_data).fit(disp=0))
    assert good.problem is False and good.details["grade"] in ("acceptable", "excellent")
    noise = logit_data.assign(w=rng.normal(size=len(logit_data)))
    weak = pm.classification(smf.logit("y ~ w", data=noise).fit(disp=0))
    assert weak.problem is True
    assert "chance" in weak.details["grade"] or weak.details["grade"] == "poor"


def test_classification_threshold_validation(logit_model):
    with pytest.raises(ValueError, match="threshold"):
        pm.classification(logit_model, threshold=1.5)


# ---------------------------------------------------------------- separation


def test_separation_detected(rng):
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n), "flag": rng.integers(0, 2, size=n)})
    d["y"] = (rng.random(n) < 0.4).astype(int)
    d.loc[d.flag == 1, "y"] = 1  # flag = 1 always means yes
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.logit("y ~ x + flag", data=d).fit(disp=0, maxiter=200)
    r = pm.separation(m)
    assert r.problem is True
    assert any(s.startswith("flag = 1") for s in r.details["predictors"])


def test_no_separation(logit_model):
    r = pm.separation(logit_model)
    assert r.problem is False
    assert r.details["predictors"] == []


# ---------------------------------------------------------------- count models


@pytest.fixture
def count_data(rng):
    n = 1000
    x = rng.normal(size=n)
    mu = np.exp(0.5 + 0.4 * x)
    return pd.DataFrame(
        {"x": x, "mu": mu, "pois": rng.poisson(mu), "nb": rng.negative_binomial(1.5, 1.5 / (1.5 + mu))}
    )


def test_overdispersion_matches_statsmodels_and_hand(count_data):
    from statsmodels.discrete.diagnostic import test_poisson_dispersion

    m = smf.poisson("nb ~ x", data=count_data).fit(disp=0)
    r = pm.overdispersion(m)
    ref = test_poisson_dispersion(m)
    i = list(ref.method).index("CT nb2")
    assert r.statistic == pytest.approx(ref.statistic[i])
    assert r.p_value == pytest.approx(ref.pvalue[i])
    # Cameron-Trivedi auxiliary regression by hand.
    y, mu = m.model.endog, m.predict()
    aux = sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit()
    assert r.statistic == pytest.approx(aux.tvalues[0], rel=1e-8)
    assert r.problem is True and r.details["direction"] == "over"
    assert r.details["dispersion_ratio"] > 1.3


def test_no_overdispersion_on_poisson_data(count_data):
    m = smf.glm("pois ~ x", data=count_data, family=sm.families.Poisson()).fit()
    r = pm.overdispersion(m)
    assert r.problem is False
    assert r.details["dispersion_ratio"] == pytest.approx(1, abs=0.15)


def test_excess_zeros(count_data, rng):
    from statsmodels.discrete.diagnostic import test_poisson_zeros

    zip_y = np.where(rng.random(len(count_data)) < 0.3, 0, count_data.pois)
    d = count_data.assign(zip=zip_y)
    m = smf.poisson("zip ~ x", data=d).fit(disp=0)
    r = pm.excess_zeros(m)
    ref = test_poisson_zeros(m)
    assert r.statistic == pytest.approx(float(ref.statistic))
    assert r.p_value == pytest.approx(float(ref.pvalue))
    assert r.problem is True
    assert r.details["observed_zeros"] == int((zip_y == 0).sum())
    assert r.details["expected_zeros"] == pytest.approx(np.exp(-m.predict()).sum())
    clean = pm.excess_zeros(smf.poisson("pois ~ x", data=count_data).fit(disp=0))
    assert clean.problem is False


def test_count_checks_need_poisson(logit_model):
    with pytest.raises(TypeError, match="Poisson"):
        pm.overdispersion(logit_model)


# ---------------------------------------------------------------- influence


def test_influence_matches_statsmodels_and_flags_outlier(rng):
    n = 60
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["y"] = 1 + d.x + rng.normal(scale=0.5, size=n)
    m = smf.ols("y ~ x", data=d).fit()
    r = pm.influence(m)
    ref = m.get_influence().cooks_distance[0]
    assert r.statistic == pytest.approx(ref.max())
    assert r.problem is False
    d.loc[n] = {"x": 6.0, "y": -10.0}
    bad = pm.influence(smf.ols("y ~ x", data=d).fit())
    assert bad.problem is True
    assert bad.details["top"][0]["row"] == n


# ---------------------------------------------------------------- panel poolability


def test_poolability_matches_lsdv_f():
    pytest.importorskip("linearmodels")
    from linearmodels import PanelOLS
    from linearmodels.datasets import wage_panel

    d = wage_panel.load()
    p = d.set_index(["nr", "year"])
    fe = PanelOLS.from_formula("lwage ~ expersq + union + married + EntityEffects", p).fit()
    r = pm.poolability(fe)
    pooled = smf.ols("lwage ~ expersq + union + married", data=d).fit()
    lsdv = smf.ols("lwage ~ expersq + union + married + C(nr)", data=d).fit()
    n_ent = d.nr.nunique()
    f = ((pooled.ssr - lsdv.ssr) / (n_ent - 1)) / (lsdv.ssr / lsdv.df_resid)
    assert r.statistic == pytest.approx(f, rel=1e-6)
    assert r.details["df_num"] == n_ent - 1
    assert r.problem is True


def test_poolability_needs_panelols(clean_model):
    with pytest.raises(TypeError, match="PanelOLS"):
        pm.poolability(clean_model)
