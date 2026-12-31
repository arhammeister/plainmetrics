"""Survival models, research designs, spatial models and PPML (added in 0.4.0).

Every number below was checked against R 4.3.3 on the same data files in
tests/data. The R calls are named next to each check:

- survival 3.5-8: survfit, survdiff, coxph, cox.zph, concordance, survreg
- sandwich 3.1 + lm/glm: clustered standard errors with fixest's small-sample
  correction (HC0 * G/(G-1) * (n-1)/(n-K), nested fixed effects left out of K)
- MatchIt 4.5: matchit(method = "nearest"), summary(), lm + vcovCL
- spdep 1.3 / spatialreg 1.3: moran.test, lm.morantest, lm.LMtests,
  lagsarlm, errorsarlm, impacts
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics import survival as sv

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def trial():
    return pd.read_csv(DATA / "survival_trial.csv")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(DATA / "did_panel.csv")


@pytest.fixture(scope="module")
def lalonde():
    return pd.read_csv(DATA / "lalonde.csv")


@pytest.fixture(scope="module")
def columbus():
    d = pd.read_csv(DATA / "columbus.csv")
    w = np.loadtxt(DATA / "columbus_neighbours.csv", delimiter=",")
    return d, w


@pytest.fixture(scope="module")
def gravity():
    return pd.read_csv(DATA / "gravity.csv")


# ------------------------------------------------------------------ Kaplan-Meier and log-rank


def test_kaplan_meier_matches_survfit(trial):
    r = pm.kaplan_meier(trial, "time", "status", group="arm", at=[5, 10])
    med = r.tables["medians"].set_index("group")
    # survfit(Surv(time, status) ~ arm): median and 95% CI (conf.type = "log")
    assert med.loc["A", ["median", "low", "high"]].tolist() == [5, 4, 6]
    assert med.loc["B", ["median", "low", "high"]].tolist() == [9, 7, 11]
    assert med.loc["C", ["median", "low", "high"]].tolist() == [6, 5, 7]
    at = r.tables["at"]
    # summary(fit, times = c(5, 10))
    assert at.survival.tolist() == pytest.approx(
        [0.4519231, 0.2015682, 0.6231579, 0.3887518, 0.5276721, 0.1900800], abs=1e-7
    )
    assert at.low.tolist() == pytest.approx(
        [0.3657175, 0.1346059, 0.5315895, 0.2944017, 0.4366016, 0.1200052], abs=1e-7
    )
    assert at.high.tolist() == pytest.approx(
        [0.5584487, 0.3018421, 0.7304993, 0.5133393, 0.6377389, 0.3010737], abs=1e-7
    )


def test_kaplan_meier_life_table_and_loglog(trial):
    life = pm.kaplan_meier(trial, "time", "status").tables["survival"]
    # summary(survfit(Surv(time, status) ~ 1)): first rows
    assert life.n_risk.tolist()[:4] == [300, 274, 247, 210]
    assert life.survival.iloc[:4].tolist() == pytest.approx([0.9133333333, 0.8233333333, 0.72, 0.6274285714])
    assert life.std_err.iloc[:4].tolist() == pytest.approx(
        [0.01624351723, 0.02201935176, 0.02592296279, 0.02805154772]
    )
    assert life.low.iloc[0] == pytest.approx(0.8820451105)
    assert life.high.iloc[3] == pytest.approx(0.6848894071)
    ll = pm.kaplan_meier(trial, "time", "status", group="arm", conf_type="log-log").tables["medians"]
    # conf.type = "log-log"
    assert ll.set_index("group").loc["B", ["low", "high"]].tolist() == [6, 10]
    plain = pm.kaplan_meier(trial, "time", "status", conf_type="plain").tables["survival"]
    assert (plain.low <= plain.survival).all()


def test_logrank_matches_survdiff(trial):
    r = pm.logrank(trial, "time", "status", "arm")
    assert r.statistic == pytest.approx(9.17110876908, rel=1e-10)  # survdiff(...)$chisq
    assert r.details["df"] == 2
    assert r.problem is True
    assert r.outcome == "differ"
    r1 = pm.logrank(trial, "time", "status", "arm", rho=1)
    assert r1.statistic == pytest.approx(9.69566334083, rel=1e-10)  # survdiff(..., rho = 1)
    assert "Peto" in r1.test
    same = pm.logrank(trial.assign(g=np.arange(len(trial)) % 2), "time", "status", "g")
    assert same.problem is False


def test_kaplan_meier_text_and_missing(trial):
    d = trial.copy()
    d.loc[0, "time"] = np.nan
    r = pm.kaplan_meier(d, "time", "status", group="arm")
    assert "1 rows" in r.notes[0]
    text = str(r)
    assert "Kaplan-Meier" in text and "Log-rank" in text
    assert "Kurva survival" in r.summary(language="id")
    assert r.results[0].name("id").startswith("Uji log-rank")


def test_kaplan_meier_median_not_reached():
    d = pd.DataFrame({"t": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "e": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]})
    r = pm.kaplan_meier(d, "t", "e")
    assert np.isnan(r.tables["medians"]["median"].iloc[0])
    assert "not reached" in r.fit[0]
    assert r.results[-1].outcome == "few"


def test_survival_input_errors(trial):
    with pytest.raises(ValueError, match="must be 1 when the event"):
        pm.kaplan_meier(trial.assign(status=2), "time", "status")
    with pytest.raises(ValueError, match="negative times"):
        pm.kaplan_meier(trial.assign(time=-trial.time), "time", "status")
    with pytest.raises(KeyError, match="not found"):
        pm.kaplan_meier(trial, "tme", "status")
    with pytest.raises(TypeError, match="DataFrame"):
        pm.kaplan_meier(trial.values, "time", "status")
    with pytest.raises(ValueError, match="conf_type"):
        pm.kaplan_meier(trial, "time", "status", conf_type="arcsin")
    with pytest.raises(ValueError, match="has text such as"):
        pm.kaplan_meier(trial.assign(status=trial.status.map({1: "yes", 0: "no"})), "time", "status")
    with pytest.raises(ValueError, match="no rows are left"):
        pm.kaplan_meier(trial.assign(time=np.nan), "time", "status")
    with pytest.raises(ValueError, match="no events"):
        pm.cox("age", trial.assign(status=0), "time", "status")
    assert pm.kaplan_meier(trial.assign(status=trial.status.astype(bool)), "time", "status").results
    with pytest.raises(ValueError, match="only one group"):
        pm.logrank(trial.assign(g=1), "time", "status", "g")


# ------------------------------------------------------------------ Cox


@pytest.mark.parametrize(
    ("ties", "coefs", "ses", "loglik", "zph_km", "zph_rank", "conc"),
    [
        (
            "efron",
            {
                "age": 0.0196215835991,
                "sex[T.m]": 0.4250815914853,
                "arm[T.B]": -0.4634858799054,
                "arm[T.C]": -0.0859106350830,
            },
            {
                "age": 0.00641816191273,
                "sex[T.m]": 0.13574497787003,
                "arm[T.B]": 0.16159410631872,
                "arm[T.C]": 0.15473782630556,
            },
            (-1157.38423875, -1144.47653976),
            {"age": 0.01349774444, "sex": 16.99545207910, "arm": 3.75184532523, "GLOBAL": 20.56958948929},
            {"age": 0.02481053982, "sex": 17.13099341618, "arm": 3.83902638040, "GLOBAL": 20.72558215813},
            0.5739962652,
        ),
        (
            "breslow",
            {
                "age": 0.0185702970374,
                "sex[T.m]": 0.3921719724700,
                "arm[T.B]": -0.4368145652338,
                "arm[T.C]": -0.0796796045330,
            },
            {
                "age": 0.00639415431367,
                "sex[T.m]": 0.13538702122777,
                "arm[T.B]": 0.16162206999431,
                "arm[T.C]": 0.15468999896977,
            },
            (-1171.68411657, -1160.29273305),
            {"age": 0.002680805882, "sex": 15.182091733407, "arm": 3.412476989256, "GLOBAL": 18.479872395399},
            {"age": 0.009186396876, "sex": 15.286741073908, "arm": 3.487876511443, "GLOBAL": 18.583774951900},
            0.5748750481,
        ),
    ],
)
def test_cox_matches_coxph_and_cox_zph(trial, ties, coefs, ses, loglik, zph_km, zph_rank, conc):
    r = pm.cox("age + sex + arm", trial, "time", "status", ties=ties)
    hr = r.tables["hazard_ratios"].set_index("term")
    for name, b in coefs.items():
        assert hr.loc[name, "coef"] == pytest.approx(b, rel=1e-7)  # coef(coxph(...))
        assert hr.loc[name, "se"] == pytest.approx(ses[name], rel=1e-6)
        assert hr.loc[name, "hazard_ratio"] == pytest.approx(np.exp(b), rel=1e-7)
    assert r.fitted.llf == pytest.approx(loglik[1], rel=1e-10)
    assert r.estimates["lr_stat"] == pytest.approx(2 * (loglik[1] - loglik[0]), rel=1e-8)
    assert r.estimates["concordance"] == pytest.approx(conc, abs=1e-9)  # concordance(fit)
    zph = {x.details["term"]: x.statistic for x in r.results if x.key == "proportional_hazards"}
    for term, chisq in zph_km.items():
        assert zph[term] == pytest.approx(chisq, rel=1e-7)  # cox.zph(fit)$table
    rank = {
        x.details["term"]: x.statistic for x in pm.proportional_hazards(r.fitted, transform="rank").results
    }
    for term, chisq in zph_rank.items():
        assert rank[term] == pytest.approx(chisq, rel=1e-7)  # cox.zph(fit, transform = "rank")


def test_cox_strata_and_zph(trial):
    r = pm.cox("age + sex + arm", trial, "time", "status", strata="site")
    hr = r.tables["hazard_ratios"].set_index("term")
    # coxph(Surv(time, status) ~ age + sex + arm + strata(site))
    assert hr.loc["age", "coef"] == pytest.approx(0.0186373742547, rel=1e-7)
    assert hr.loc["sex[T.m]", "coef"] == pytest.approx(0.4137602639176, rel=1e-7)
    zph = {x.details["term"]: x.statistic for x in r.results if x.key == "proportional_hazards"}
    assert zph["sex"] == pytest.approx(15.66378696529, rel=1e-7)
    assert zph["GLOBAL"] == pytest.approx(19.40534348835, rel=1e-7)


def test_cox_reading_and_explain_route(trial):
    m = smf.phreg("time ~ age + sex + arm", trial, status=trial.status.to_numpy(), ties="efron").fit()
    assert pm.model_kind(m) == "cox"
    rep = pm.explain(m)
    assert rep.model.startswith("Cox")
    assert rep.coefficient("sex[T.m]").effect_name == "hazard ratio"
    assert "53% higher" in rep.coefficient("sex[T.m]").sentence
    drift = [x for x in rep.results if x.key == "proportional_hazards" and x.problem]
    assert {x.details["term"] for x in drift} == {"sex", "GLOBAL"}
    assert rep.results[-1].key == "events_per_variable" and rep.results[-1].problem is False
    assert "Risiko kejadian" in rep.summary(language="id")
    assert pm.explain(m, checks=False).results == []
    for t in ("identity", "log"):
        assert len(pm.proportional_hazards(m, transform=t).results) == 4
    with pytest.raises(ValueError, match="transform"):
        pm.proportional_hazards(m, transform="sqrt")
    with pytest.raises(TypeError, match="Cox model"):
        pm.proportional_hazards(smf.ols("time ~ age", trial).fit())
    with pytest.raises(ValueError, match="ties"):
        pm.cox("age", trial, "time", "status", ties="exact")
    with pytest.raises(ValueError, match="could not read the formula"):
        pm.cox("age +", trial, "time", "status")


def test_events_per_variable_flags_small_samples(trial):
    small = trial.iloc[:40]
    r = pm.cox("age + sex + arm", small, "time", "status")
    epv = next(x for x in r.results if x.key == "events_per_variable")
    assert epv.problem is True and epv.statistic < 10


def test_advise_on_cox_recommends_stratifying(trial):
    rep = pm.advise(pm.cox("age + sex + arm", trial, "time", "status"))
    d = rep.decision("survival")
    assert d.recommended == "A"
    assert "strata='sex'" in d.option("A").code
    assert "Stratifikasi" in d.option("A").text("label", "id")
    assert d.references


# ------------------------------------------------------------------ parametric survival


@pytest.mark.parametrize(
    ("dist", "coefs", "ses", "loglik", "scale"),
    [
        (
            "weibull",
            [3.17260644108, -0.01593253241, -0.37187773178, 0.35101997217, 0.05243866500],
            [0.30854829371, 0.00466313055, 0.09755820498, 0.11984950243, 0.11418279461],
            -721.968118517,
            0.73972685,
        ),
        (
            "exponential",
            [3.15012392525, -0.01650778526, -0.37144230723, 0.42521300494, 0.09695460622],
            [0.410610148002, 0.006221843075, 0.131620011752, 0.161042365464, 0.154133431607],
            -737.294786321,
            1.0,
        ),
        (
            "lognormal",
            [2.46202562227, -0.01362225695, -0.11396266433, 0.41966587727, 0.14955849327],
            [0.335511092631, 0.005155412801, 0.108286210558, 0.132210653719, 0.129081655914],
            -718.189583119,
            0.8951988063,
        ),
        (
            "loglogistic",
            [2.54400675481, -0.01463265325, -0.13749878374, 0.44773469081, 0.15329282960],
            [0.33249183035, 0.00507114504, 0.10779139755, 0.13260453771, 0.12757907891],
            -719.446721545,
            0.5153599704,
        ),
    ],
)
def test_survival_regression_matches_survreg(trial, dist, coefs, ses, loglik, scale):
    f = sv.fit_survival_regression("age + sex + arm", trial, "time", "status", dist)
    order = ["Intercept", "age", "sex[T.m]", "arm[T.B]", "arm[T.C]"]
    assert f.params[order].tolist() == pytest.approx(coefs, rel=1e-6)  # coef(survreg(...))
    assert f.bse[order].tolist() == pytest.approx(ses, rel=1e-5)  # sqrt(diag(vcov(...)))
    assert f.llf == pytest.approx(loglik, rel=1e-9)
    assert f.scale == pytest.approx(scale, rel=1e-6)
    assert f.aic == pytest.approx(-2 * loglik + 2 * f.params.size)


def test_survival_regression_reading_and_checks(trial):
    r = pm.survival_regression("age + sex + arm", trial, "time", "status")
    assert "time ratio" in r.coefficient("sex[T.m]").sentence
    assert r.coefficient("sex[T.m]").details["hazard_ratio"] == pytest.approx(
        np.exp(0.37187773178 / 0.73972685), rel=1e-5
    )
    keys = [x.key for x in r.results]
    assert keys == ["survival_distribution", "weibull_shape"]
    dist = r.results[0]
    assert dist.problem is True and dist.details["best"] == "lognormal"  # AIC from survreg: lognormal lowest
    assert r.results[1].outcome == "changes"
    assert pm.explain(r.fitted).model == r.model
    assert "Bentuk (shape) Weibull" in r.summary(language="id")
    rep = pm.advise(r)
    assert rep.decision("survival_shape").recommended == "A"
    assert "dist='lognormal'" in rep.decision("survival_shape").option("A").code
    e = pm.survival_regression("time ~ age", trial, "time", "status", dist="exponential")
    assert [x.key for x in e.results] == ["survival_distribution"]


def test_survival_regression_errors(trial):
    with pytest.raises(ValueError, match="dist must be"):
        pm.survival_regression("age", trial, "time", "status", dist="gamma")
    with pytest.raises(ValueError, match="times of 0"):
        pm.survival_regression("age", trial.assign(time=0), "time", "status")
    with pytest.raises(ValueError, match="no events"):
        pm.survival_regression("age", trial.assign(status=0), "time", "status")
    with pytest.raises(ValueError, match="could not read"):
        pm.survival_regression("nonexistent", trial, "time", "status")


# ------------------------------------------------------------------ difference-in-differences


def test_did_matches_twfe_with_clustered_errors(panel):
    r = pm.did(panel, "y", "treated", "post", unit="unit", time="year", covariates=["x"])
    # lm(y ~ D + x + factor(unit) + factor(year)) with clustered SEs by unit
    assert r.estimates["att"] == pytest.approx(1.78977315271, rel=1e-10)
    assert r.estimates["se"] == pytest.approx(0.183685107998, rel=1e-9)
    assert r.estimates["p_value"] == pytest.approx(6.73892916052e-14, rel=1e-5)
    keys = {x.key: x for x in r.results}
    assert keys["staggered"].problem is True and keys["staggered"].details["starts"] == [2016.0, 2018.0]
    assert keys["clusters"].problem is False
    r3 = pm.did(panel, "y", "treated", "post", unit="unit", time="year", covariates=["x"], cluster="region")
    assert r3.estimates["se"] == pytest.approx(0.228899171889, rel=1e-9)  # clustered by region (12 clusters)
    assert next(x for x in r3.results if x.key == "clusters").problem is True


def test_did_two_by_two_and_pretrend(panel):
    r = pm.did(panel, "y", "treated", "after", cluster="unit")
    # lm(y ~ treated * after) clustered by unit
    assert r.estimates["att"] == pytest.approx(1.545968487446, rel=1e-10)
    assert r.estimates["se"] == pytest.approx(0.211867219579, rel=1e-9)
    assert r.estimates["simple_did"] == pytest.approx(r.estimates["att"], rel=1e-10)
    one = panel[~((panel.treated == 1) & (panel.start == 2018))]
    r4 = pm.did(one, "y", "treated", "after", unit="unit", time="year")
    assert r4.estimates["att"] == pytest.approx(1.808332104650, rel=1e-10)
    assert r4.estimates["se"] == pytest.approx(0.214146358598, rel=1e-9)
    pre = next(x for x in r4.results if x.key == "parallel_trends")
    assert pre.problem is False
    assert next(x for x in r4.results if x.key == "staggered").problem is False
    full = pm.did(panel, "y", "treated", "post", unit="unit", time="year", covariates=["x"])
    pre_full = next(x for x in full.results if x.key == "parallel_trends")
    # pre-period regression y ~ treated:trend + unit + year FE, clustered: Wald = 5.45960615169e-06
    assert pre_full.statistic == pytest.approx(5.45960615169e-06, rel=1e-6)
    assert "Difference-in-differences" in str(r4)
    assert "selisih dari selisih" in r4.summary(language="id")


def test_did_without_clusters_and_errors(panel):
    r = pm.did(panel, "y", "treated", "after")
    assert next(x for x in r.results if x.key == "clusters").problem is None
    with pytest.raises(ValueError, match="0/1"):
        pm.did(panel, "y", "unit", "after")
    with pytest.raises(ValueError, match="both groups"):
        pm.did(panel.assign(t1=1), "y", "t1", "after")
    with pytest.raises(ValueError, match="must be numbers"):
        pm.did(panel.assign(yy="a"), "yy", "treated", "after")
    with pytest.raises(KeyError):
        pm.did(panel, "y", "treated", "after", covariates=["nope"])


def test_event_study_matches_r(panel):
    r = pm.event_study(panel, "y", "unit", "year", "start")
    tab = r.tables["event_study"].set_index("period")
    est = [
        0.1725620092,
        0.8276835182,
        -0.08938433403,
        1.7680637454,
        2.1192556714,
        2.1132222449,
        1.9942814168,
        2.1804783063,
    ]
    se = [
        0.2819904655,
        0.3756358648,
        0.37547771836,
        0.3736755612,
        0.3697841421,
        0.3372877523,
        0.3261984755,
        0.3989121825,
    ]
    periods = [-4, -3, -2, 0, 1, 2, 3, 4]
    assert tab.loc[periods, "estimate"].tolist() == pytest.approx(est, rel=1e-8)
    assert tab.loc[periods, "se"].tolist() == pytest.approx(se, rel=1e-8)
    assert tab.loc[-1, "estimate"] == 0
    pre = next(x for x in r.results if x.key == "parallel_trends")
    assert pre.statistic == pytest.approx(2.21499307981, rel=1e-8)  # F(3, 59) on the leads
    assert pre.p_value == pytest.approx(0.09580276759, rel=1e-7)
    assert r.estimates["average_post"] == pytest.approx(np.mean(est[3:]))
    assert len(r.coefficients) == 8
    assert "Event study" in r.summary(language="id")


def test_event_study_errors_and_options(panel):
    with pytest.raises(ValueError, match="window"):
        pm.event_study(panel, "y", "unit", "year", "start", window=(1, 3))
    with pytest.raises(ValueError, match="nobody is treated"):
        pm.event_study(panel.assign(s2=np.nan), "y", "unit", "year", "s2")
    with pytest.raises(ValueError, match="must be numbers"):
        pm.event_study(panel.assign(yr="x"), "y", "unit", "yr", "start")
    narrow = pm.event_study(panel, "y", "unit", "year", "start", window=(-1, 2), bin_ends=False)
    assert "could not be tested" in narrow.notes[0]
    treated_only = panel[panel.treated == 1]
    r = pm.event_study(treated_only, "y", "unit", "year", "start")
    assert any("Every unit is treated" in n for n in r.notes)


def test_advise_on_staggered_did(panel):
    rep = pm.advise(pm.did(panel, "y", "treated", "post", unit="unit", time="year"))
    d = rep.decision("did")
    assert d.recommended == "A"
    assert "Callaway" in d.why
    rep2 = pm.advise(pm.did(panel, "y", "treated", "after", cluster="region"))
    assert rep2.decision("did").recommended == "C"


# ------------------------------------------------------------------ matching and weighting


def test_matching_balance_matches_matchit(lalonde):
    cov = ["age", "educ", "race", "married", "nodegree", "re74", "re75"]
    r = pm.match(lalonde, "treat", cov, outcome="re78")
    bal = r.tables["balance"].set_index("covariate")
    # summary(matchit(treat ~ ..., method = "nearest")): sum.all and sum.matched
    before = {
        "propensity score": 1.79408604968,
        "age": -0.30944526200,
        "educ": 0.05496466139,
        "raceblack": 1.76154188982,
        "racehispan": -0.34984254160,
        "racewhite": -1.88186760098,
        "married": -0.82630927234,
        "nodegree": 0.24497023227,
        "re74": -0.72108380907,
        "re75": -0.29026291119,
    }
    after = {
        "propensity score": 0.97393770090,
        "age": 0.07176968975,
        "educ": -0.12904256155,
        "raceblack": 1.02585928270,
        "racehispan": -0.66286796528,
        "racewhite": -0.72956754022,
        "married": -0.05520524475,
        "nodegree": 0.15456488125,
        "re74": -0.05045079361,
        "re75": -0.02568604149,
    }
    for c in before:
        assert bal.loc[c, "smd_before"] == pytest.approx(before[c], rel=1e-8)
        assert bal.loc[c, "smd_after"] == pytest.approx(after[c], rel=1e-7)
    assert bal.loc["age", "var_ratio_before"] == pytest.approx(0.4399954634, rel=1e-8)
    assert bal.loc["re75", "var_ratio_after"] == pytest.approx(1.4956200348, rel=1e-8)
    # lm(re78 ~ treat, weights = weights) on match.data: effect is exact.
    assert r.estimates["effect"] == pytest.approx(894.3674803, rel=1e-9)
    # Clustered SE on pairs: 705.2298 in R. Controls with exactly equal scores can be paired differently,
    # which moves the SE slightly (the matched set and effect are the same).
    assert r.estimates["se"] == pytest.approx(705.2297641, rel=0.02)
    assert next(x for x in r.results if x.key == "balance").problem is True


def test_matching_with_caliper(lalonde):
    cov = ["age", "educ", "race", "married", "nodegree", "re74", "re75"]
    r = pm.match(lalonde, "treat", cov, outcome="re78", caliper=0.1)
    # matchit(..., caliper = 0.1): 111 treated matched, 74 left out
    assert r.estimates["n_treated_used"] == 111
    assert r.estimates["effect"] == pytest.approx(1835.407682, rel=1e-8)
    assert r.estimates["se"] == pytest.approx(1026.556412, rel=0.02)
    bal = r.tables["balance"].set_index("covariate")
    assert bal.loc["re74", "smd_after"] == pytest.approx(0.052911158817, abs=0.02)
    assert any(x.key == "unmatched" for x in r.results)


@pytest.mark.parametrize(
    ("estimand", "effect", "se", "ess"),
    [
        ("ATT", 1214.0712208915, 825.3971028284, 99.8153863),
        ("ATE", 224.6763082714, 910.9625307363, 329.0077594),
    ],
)
def test_weighting_matches_r(lalonde, estimand, effect, se, ess):
    cov = ["age", "educ", "race", "married", "nodegree", "re74", "re75"]
    r = pm.match(lalonde, "treat", cov, outcome="re78", method="weighting", estimand=estimand)
    # glm propensity score, lm(re78 ~ treat, weights = w), vcovHC(type = "HC1")
    assert r.estimates["effect"] == pytest.approx(effect, rel=1e-8)
    assert r.estimates["se"] == pytest.approx(se, rel=1e-8)
    assert r.estimates["ess_control"] == pytest.approx(ess, rel=1e-7)


def test_matching_errors_and_text(lalonde):
    cov = ["age", "educ"]
    with pytest.raises(ValueError, match="ATT"):
        pm.match(lalonde, "treat", cov, estimand="ATE")
    with pytest.raises(ValueError, match="method"):
        pm.match(lalonde, "treat", cov, method="cem")
    with pytest.raises(ValueError, match="estimand"):
        pm.match(lalonde, "treat", cov, method="weighting", estimand="ATC")
    with pytest.raises(ValueError, match="ratio"):
        pm.match(lalonde, "treat", cov, ratio=0)
    with pytest.raises(ValueError, match="caliper"):
        pm.match(lalonde, "treat", cov, caliper=-1)
    with pytest.raises(ValueError, match="at least one covariate"):
        pm.match(lalonde, "treat", [])
    with pytest.raises(ValueError, match="both treated"):
        pm.match(lalonde.assign(tt=1), "tt", cov)
    sep = lalonde.assign(z=lalonde.treat * 10.0)
    with pytest.raises(ValueError, match="no overlap|could not be fitted"):
        pm.match(sep, "treat", ["z"])
    r = pm.match(lalonde, "treat", cov, ratio=2, replace=True, outcome="re78")
    assert r.estimates["n_treated_used"] == 185
    assert "Pencocokan skor propensitas" in r.summary(language="id")
    rep = pm.advise(
        pm.match(lalonde, "treat", ["age", "educ", "race", "married", "nodegree", "re74", "re75"])
    )
    assert rep.decision("matching").recommended in ("A", "B")


# ------------------------------------------------------------------ spatial


def test_morans_i_matches_spdep(columbus):
    d, w = columbus
    r = pm.morans_i(d.CRIME, w)
    # moran.test(columbus$CRIME, nb2listw(col.gal.nb))
    assert r.details["I"] == pytest.approx(0.485770913662, rel=1e-10)
    assert r.details["expected"] == pytest.approx(-0.020833333333)
    assert r.details["variance"] == pytest.approx(0.008991121322, rel=1e-9)
    assert r.statistic == pytest.approx(5.3427136, rel=1e-7)
    assert r.p_value == pytest.approx(4.578268e-08, rel=1e-6)
    n = pm.morans_i(d.CRIME, w, randomisation=False)
    assert n.details["variance"] == pytest.approx(0.008860962269, rel=1e-9)
    assert pm.morans_i(d.CRIME, w, style="B").details["I"] == pytest.approx(0.482272306983, rel=1e-10)
    assert pm.morans_i(d.CRIME, w, alternative="less").problem is False
    assert pm.morans_i(d.CRIME, w, alternative="two-sided").p_value == pytest.approx(
        2 * 4.578268e-08, rel=1e-6
    )
    assert "autokorelasi spasial" in r.name("id")


def test_spatial_diagnostics_match_lm_tests(columbus):
    d, w = columbus
    m = smf.ols("CRIME ~ INC + HOVAL", d).fit()
    rep = pm.spatial_diagnostics(m, w)
    res = {x.key: x for x in rep.results}
    # lm.morantest
    assert res["morans_i_resid"].details["I"] == pytest.approx(0.212374152523, rel=1e-9)
    assert res["morans_i_resid"].details["expected"] == pytest.approx(-0.033268284347, rel=1e-9)
    assert res["morans_i_resid"].statistic == pytest.approx(2.6810003, rel=1e-7)
    # lm.LMtests(test = "all")
    expected = {
        "lm_lmerr": 4.61112584434,
        "lm_lmlag": 7.85567540711,
        "lm_rlmerr": 0.03351410706,
        "lm_rlmlag": 3.27806366983,
        "lm_sarma": 7.88918951417,
    }
    for k, v in expected.items():
        assert res[k].statistic == pytest.approx(v, rel=1e-9)
    adv = pm.advise(rep)
    assert adv.decision("spatial").recommended == "A"  # lag has the stronger plain test


def test_spatial_lag_and_error_match_spatialreg(columbus):
    d, w = columbus
    lag = pm.spatial_regression("CRIME ~ INC + HOVAL", d, w, model="lag")
    f = lag.fitted
    # lagsarlm(CRIME ~ INC + HOVAL, columbus, lw)
    assert f.params.tolist() == pytest.approx([46.85143100998, -1.07353346542, -0.26999712364], rel=1e-6)
    assert f.bse.tolist() == pytest.approx([7.31475362812, 0.31087219354, 0.09012802141], rel=1e-6)
    assert f.rho == pytest.approx(0.4038897, rel=1e-6)
    assert f.rho_se == pytest.approx(0.1207131, rel=1e-5)
    assert f.llf == pytest.approx(-183.1683, abs=1e-4)
    assert f.sigma2 == pytest.approx(99.16398, rel=1e-6)
    assert lag.estimates["lr"] == pytest.approx(8.417918, rel=1e-5)
    assert f.lm_resid[0] == pytest.approx(0.1918384, rel=1e-5)
    imp = lag.tables["impacts"].set_index("term")
    # impacts(lag, listw = lw)
    assert imp.loc["INC"].tolist() == pytest.approx([-1.1225156, -0.6783818, -1.8008973], rel=1e-6)
    assert imp.loc["HOVAL"].tolist() == pytest.approx([-0.2823163, -0.1706152, -0.4529315], rel=1e-6)
    err = pm.spatial_regression("CRIME ~ INC + HOVAL", d, w, model="error").fitted
    # errorsarlm(CRIME ~ INC + HOVAL, columbus, lw)
    assert err.params.tolist() == pytest.approx([61.05361796217, -0.99547272211, -0.30797937354], rel=1e-6)
    assert err.bse.tolist() == pytest.approx([5.31487479829, 0.33702505657, 0.09258352513], rel=1e-6)
    assert err.rho == pytest.approx(0.5208877, rel=1e-6)
    assert err.rho_se == pytest.approx(0.1412862, rel=1e-5)
    assert err.llf == pytest.approx(-184.1552, abs=1e-4)
    assert "spillover" in lag.coefficient("INC").sentence
    assert pm.explain(err).model.startswith("Spatial error")
    assert "Model spatial lag" in lag.summary(language="id")


def test_spatial_errors(columbus):
    d, w = columbus
    with pytest.raises(ValueError, match="square"):
        pm.morans_i(d.CRIME, w[:, :10])
    with pytest.raises(ValueError, match="must match"):
        pm.morans_i(d.CRIME[:10], w)
    w2 = w.copy()
    w2[0, :] = 0
    with pytest.raises(ValueError, match="no neighbours"):
        pm.morans_i(d.CRIME, w2)
    w3 = w.copy()
    w3[0, 0] = 1
    with pytest.raises(ValueError, match="own neighbour"):
        pm.morans_i(d.CRIME, w3)
    with pytest.raises(ValueError, match="style"):
        pm.morans_i(d.CRIME, w, style="C")
    with pytest.raises(ValueError, match="alternative"):
        pm.morans_i(d.CRIME, w, alternative="bigger")
    with pytest.raises(ValueError, match="missing"):
        pm.morans_i(d.CRIME.where(d.index > 0), w)
    with pytest.raises(ValueError, match="model must be"):
        pm.spatial_regression("CRIME ~ INC", d, w, model="durbin")
    with pytest.raises(ValueError, match="missing values"):
        pm.spatial_regression("CRIME ~ INC", d.assign(INC=d.INC.where(d.index > 0)), w)
    with pytest.raises(TypeError, match="OLS"):
        pm.spatial_diagnostics(
            smf.logit("high ~ INC", d.assign(high=(d.CRIME > 30).astype(int))).fit(disp=0), w
        )


# ------------------------------------------------------------------ PPML


def test_ppml_matches_glm_with_clustered_errors(gravity):
    r = pm.ppml(
        "trade ~ np.log(distance) + rta + contig",
        gravity,
        fixed_effects=["exp_year", "imp_year"],
        cluster="pair",
    )
    tab = r.tables["coefficients"].set_index("term")
    # glm(quasipoisson) on the same rows, vcovCL(cluster = ~pair) with fixest's correction
    assert tab.loc[["np.log(distance)", "rta", "contig"], "coef"].tolist() == pytest.approx(
        [-0.9971420047, -0.04892126794, 0.1306152270], rel=1e-7
    )
    assert tab.loc[["np.log(distance)", "rta", "contig"], "se"].tolist() == pytest.approx(
        [0.2094953940, 0.15353361706, 0.3851391882], rel=1e-6
    )
    assert r.estimates["dropped_zero_groups"] == 19
    assert r.results[0].statistic == pytest.approx(38.54096065, rel=1e-5)  # RESET on eta^2
    assert r.results[0].problem is True
    assert "elasticity" in r.coefficient("np.log(distance)").sentence
    assert "higher" in r.coefficient("contig").sentence
    robust = pm.ppml(
        "trade ~ np.log(distance) + rta + contig", gravity, fixed_effects=["exp_year", "imp_year"]
    )
    assert robust.tables["coefficients"].set_index("term").loc[
        ["np.log(distance)", "rta", "contig"], "se"
    ].tolist() == pytest.approx(
        [0.2004593971, 0.1544067623, 0.3699018440],
        rel=1e-6,  # vcovHC(type = "HC0") * n/(n-k)
    )
    assert pm.advise(r).decision("gravity").recommended == "B"
    assert "PPML" in r.summary(language="id")


def test_ppml_errors(gravity):
    with pytest.raises(ValueError, match="negative"):
        pm.ppml("y ~ rta", gravity.assign(y=-1.0))
    with pytest.raises(ValueError, match="outcome"):
        pm.ppml("rta", gravity)
    with pytest.raises(ValueError, match="could not read"):
        pm.ppml("trade ~ nope", gravity)
    with pytest.raises(ValueError, match="fixed effects already explain"):
        pm.ppml("trade ~ np.log(distance) + contig", gravity, fixed_effects=["pair"])


# ------------------------------------------------------------------ shared pieces


def test_estimate_report_extras(trial, panel, lalonde):
    r = pm.kaplan_meier(trial, "time", "status", group="arm")
    d = r.to_dict()
    assert "tables" in d and "estimates" in d
    with pytest.raises(KeyError, match="No table"):
        r.table("nope")
    assert r.table("medians").shape[0] == 3
    md = r.to_markdown()
    assert "Kaplan-Meier" in md


def test_plots_draw(trial, panel, lalonde):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    figs = [
        pm.kaplan_meier(trial, "time", "status", group="arm").plot(),
        pm.cox("age + sex", trial, "time", "status").plot(),
        pm.event_study(panel, "y", "unit", "year", "start").plot(),
        pm.match(lalonde, "treat", ["age", "educ"]).plot(),
    ]
    assert all(f is not None for f in figs)
    with pytest.raises(ValueError, match="no plot"):
        pm.ppml("trade ~ rta", pd.read_csv(DATA / "gravity.csv")).plot()


# ------------------------------------------------------------------ advisor branches


def _res(key, problem, outcome="", **details):
    from plainmetrics._estimate import bi_result

    pair = ("x", "x")
    return bi_result(
        test=(key, key),
        key=key,
        checks=pair,
        statistic=1.0,
        p_value=0.01 if problem else 0.5,
        alpha=0.05,
        problem=problem,
        verdict=pair,
        meaning=pair,
        next_step=pair,
        outcome=outcome,
        details=details,
    )


def test_advisor_design_branches():
    # Cox: only the global test fails -> split follow-up; only few events -> no pick
    d = pm.advise(
        [_res("proportional_hazards", True, term="GLOBAL"), _res("proportional_hazards", False, term="age")]
    ).decision("survival")
    assert d.recommended == "B"
    d = pm.advise([_res("events_per_variable", True)]).decision("survival")
    assert d.recommended is None
    assert pm.advise([_res("events_per_variable", False)]).decisions == []
    # survival shape fine -> nothing
    assert pm.advise([_res("survival_distribution", False)]).decisions == []
    # DiD: pre-trends apart, single start -> improve comparison group
    d = pm.advise(
        [_res("parallel_trends", True), _res("staggered", False), _res("clusters", False)]
    ).decision("did")
    assert d.recommended == "B"
    assert pm.advise([_res("parallel_trends", False), _res("staggered", False)]).decisions == []
    # matching: extreme weights -> trim; outside support -> caliper; all fine -> nothing
    d = pm.advise([_res("balance", False, unbalanced=[]), _res("overlap", True, outcome="extreme")]).decision(
        "matching"
    )
    assert d.recommended == "D"
    d = pm.advise(
        [_res("balance", True, unbalanced=["age"]), _res("overlap", True, outcome="outside")]
    ).decision("matching")
    assert d.recommended == "A" and "age" in d.situation
    assert pm.advise([_res("balance", False), _res("overlap", False)]).decisions == []
    # spatial: robust error only -> error model; both -> SARAR; none -> nothing
    sp = [_res("lm_rlmerr", True), _res("lm_rlmlag", False), _res("lm_lmerr", True), _res("lm_lmlag", True)]
    assert pm.advise(sp).decision("spatial").recommended == "B"
    sp = [_res("lm_rlmerr", True), _res("lm_rlmlag", True)]
    assert pm.advise(sp).decision("spatial").recommended == "C"
    assert pm.advise([_res("morans_i_resid", True)]).decision("spatial").recommended is None
    assert pm.advise([_res("lm_lmerr", False)]).decisions == []
    assert pm.advise([_res("ppml_reset", False)]).decisions == []
    # every new family prints in both languages
    rep = pm.advise(
        [_res("parallel_trends", True), _res("balance", True, unbalanced=["x"]), _res("lm_rlmlag", True)]
    )
    assert "Desain difference-in-differences" in rep.explain(language="id")
    assert "Spatial dependence" in rep.explain()


def test_concordance_counts_last_bit_differences_as_ties():
    # Two people with the same covariate must tie, even if the risk scores differ
    # by rounding on another machine (the R rule: equal scores count half).
    rng = np.random.default_rng(7)
    x = np.repeat([0.0, 1.0, 2.0, 3.0], 5)
    time = rng.exponential(1 / np.exp(0.4 * x))
    exact = sm_phreg(time, x)
    nudged = sm_phreg(time, x + rng.choice([0.0, 1e-14], size=x.size))
    assert sv.concordance(nudged) == pytest.approx(sv.concordance(exact), abs=1e-12)


def sm_phreg(time, x):
    import statsmodels.api as sm

    return sm.PHReg(time, x[:, None], status=np.ones_like(time)).fit()
