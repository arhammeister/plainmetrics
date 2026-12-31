"""Tests for plainmetrics.conjoint (rating-based conjoint, choice-based conjoint and designs).

Reference values come from:

* R 4.3.3 with the functions of the CRAN package conjoint 1.42 (Bak & Bartlomowicz), sourced from its R files
  (ENGINE.R, caUtilities.R, caImportance.R, caPartUtilities.R, caTotalUtilities.R, caMaxUtility.R,
  caBTL.R, caLogit.R) on its tea data (tprof, tprefm, tlevn, tsimp), e.g.
  ``caImportance(tprefm, tprof)``; the package's other dependencies were not needed.
* R 4.3.3 ``lm()`` with ``contr.sum`` / ``contr.treatment`` on the shipped tea_conjoint.csv.
* R 4.3.3, survival 3.x ``clogit()`` and msm ``deltamethod()`` on the shipped train_choice.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _conjoint_core as core
from plainmetrics.conjoint import (
    ChoiceConjointResult,
    ConjointDesign,
    ConjointResult,
    SimulationResult,
    choice_conjoint,
    conjoint,
    conjoint_design,
)

LV = {
    "price": ["low", "medium", "high"],
    "variety": ["black", "green", "red"],
    "kind": ["bags", "granulated", "leafy"],
    "aroma": ["yes", "no"],
}
ATTRS = list(LV)
# R conjoint's tsimp simulation profiles, with level codes replaced by names
TSIMP = pd.DataFrame(
    {
        "price": ["high", "low", "medium", "high"],
        "variety": ["green", "red", "red", "black"],
        "kind": ["granulated", "bags", "leafy", "granulated"],
        "aroma": ["no", "yes", "no", "yes"],
    }
)


@pytest.fixture(scope="module")
def tea() -> pd.DataFrame:
    return pm.datasets.load("tea_conjoint")


@pytest.fixture(scope="module")
def fit(tea: pd.DataFrame) -> ConjointResult:
    return conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV)


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return pm.datasets.load("train_choice")


@pytest.fixture(scope="module")
def cbc(train: pd.DataFrame) -> ChoiceConjointResult:
    return choice_conjoint(
        train,
        "chosen",
        ["time", "change", "comfort"],
        choice_set="choice_set",
        respondent="respondent",
        price="price",
        linear=["time", "change"],
        levels={"comfort": ["low", "medium", "high"]},
    )


# ---------------------------------------------------------------------------------------------------
# Rating-based conjoint against R
# ---------------------------------------------------------------------------------------------------


def test_aggregate_utilities_match_r_conjoint(fit: ConjointResult) -> None:
    # R 4.3.3, conjoint 1.42 sources: caUtilities(tprefm, tprof, tlevn)
    ref = [
        3.5533620689655,
        0.2402298850575,
        -0.1431149425287,
        -0.0971149425287,
        0.6148850574713,
        0.0348850574713,
        -0.6497701149425,
        0.1368850574713,
        -0.8897701149425,
        0.7528850574713,
        0.4107758620690,
        -0.4107758620690,
    ]
    ours = [fit.constant, *fit.partworths.part_worth.tolist()]
    np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_average_importance_matches_r_conjoint(fit: ConjointResult) -> None:
    # R conjoint 1.42: caImportance(tprefm, tprof) -> 24.76 32.22 27.15 15.88 (rounded to 2 decimals by R)
    np.testing.assert_allclose(fit.importance["average"], [24.76, 32.22, 27.15, 15.88], atol=0.005)
    assert fit.importance["average"].sum() == pytest.approx(100)
    assert fit.importance["aggregate"].sum() == pytest.approx(100)


def test_individual_partworths_match_r_conjoint(fit: ConjointResult) -> None:
    # R conjoint 1.42: caPartUtilities(tprefm, tprof, tlevn)[1:3, ] (rounded to 3 decimals by R)
    ref = np.array(
        [
            [3.394, -1.517, -1.141, 2.659, -0.475, -0.675, 1.149, 0.659, -1.517, 0.859, 0.629, -0.629],
            [5.049, 3.391, -0.695, -2.695, -1.029, 0.971, 0.057, 1.105, -0.609, -0.495, -0.681, 0.681],
            [4.029, 2.563, -1.182, -1.382, -0.248, 2.352, -2.103, -0.382, -2.437, 2.818, 0.776, -0.776],
        ]
    )
    assert fit.individual_partworths is not None
    np.testing.assert_allclose(fit.individual_partworths.iloc[:3].to_numpy(), ref, atol=5e-4)


def test_total_utilities_match_r_conjoint(fit: ConjointResult, tea: pd.DataFrame) -> None:
    # R conjoint 1.42: caTotalUtilities(tprefm, tprof)[1:2, ] (rounded to 3 decimals)
    ref = np.array(
        [
            [6.866, 2.490, 0.690, 3.266, 8.690, 1.807, 5.407, 3.431, 3.431, 0.879, 1.631, 1.807, 5.607],
            [1.748, 9.834, 4.034, 2.148, 1.234, 5.110, 5.110, 6.197, 1.397, 8.569, 7.597, 5.510, 3.510],
        ]
    )
    profiles = tea[tea.respondent == 1].sort_values("profile")
    u = fit.utility(profiles, individual=True)
    np.testing.assert_allclose(u.iloc[:2].to_numpy(), ref, atol=5e-4)


def test_simulator_matches_r_conjoint(fit: ConjointResult) -> None:
    # R conjoint 1.42: caMaxUtility, caBTL, caLogit and totalsimutility on tsimp
    sim = fit.simulate(TSIMP)
    np.testing.assert_allclose(sim.shares["first_choice"], [11, 28, 26, 35], atol=1e-10)
    np.testing.assert_allclose(
        sim.shares["btl"], [18.8488411111, 28.9597988600, 30.1361818763, 22.0551781526], atol=1e-8
    )
    np.testing.assert_allclose(
        sim.shares["utility"], [2.19058620690, 3.69148275862, 3.10258620690, 3.59213793103], atol=1e-9
    )
    # caLogit leaves out respondents with a negative utility, as exclude_negative_logit=True does
    lg = fit.simulate(TSIMP, rules="logit", exclude_negative_logit=True)
    np.testing.assert_allclose(
        lg.shares["logit"], [13.0433789752, 34.8378441401, 35.7907088294, 16.3280680553], atol=1e-8
    )
    assert sim.n_used["btl"] == lg.n_used["logit"] < 100
    # all respondents by default: shares still add to 100
    assert sim.shares["logit"].sum() == pytest.approx(100)


def test_pooled_model_matches_r_lm(fit: ConjointResult) -> None:
    # R: options(contrasts=c("contr.sum","contr.poly")); summary(lm(rating ~ price + variety + kind + aroma, d))
    fs = fit.fit_stats
    assert fs["r2"] == pytest.approx(0.0900256674362, abs=1e-10)
    assert fs["adj_r2"] == pytest.approx(0.0850954659439, abs=1e-10)
    assert fs["f"] == pytest.approx(18.2600381705, abs=1e-8)
    assert fs["df_resid"] == 1292
    se = [0.09068414, 0.13245266, 0.11485433, 0.11485433, 0.11485433, 0.11485433, 0.13245266, 0.08492041]
    np.testing.assert_allclose(fit.coefficients["se"], se, atol=5e-8)


def test_profile_level_correlations_match_r(fit: ConjointResult) -> None:
    # R: pm <- aggregate(rating ~ price+variety+kind+aroma, d, mean); pm$pred <- predict(m, pm)
    #    cor(pm$rating, pm$pred); cor(..., method="kendall"); cor.test(...)$p.value (Pearson and exact Kendall)
    fs = fit.fit_stats
    assert fs["pearson"] == pytest.approx(0.834237315659, abs=1e-10)
    assert fs["kendall"] == pytest.approx(0.74358974359, abs=1e-10)
    assert fs["pearson_p"] == pytest.approx(0.000391386195975, rel=1e-6)
    assert fs["kendall_p"] == pytest.approx(0.0001452649717, rel=1e-6)


def test_respondent_fit_matches_r(fit: ConjointResult) -> None:
    # R: per respondent summary(lm(...))$r.squared / $adj.r.squared; cor(x$rating, round(fitted(m), 9))
    rf = fit.respondent_fit
    assert rf is not None
    assert fit.fit_stats["mean_individual_r2"] == pytest.approx(0.785325784546, abs=1e-10)
    assert rf.r2.iloc[0] == pytest.approx(0.818436416712, abs=1e-10)
    assert rf.adj_r2.iloc[0] == pytest.approx(0.564247400109, abs=1e-10)
    assert rf.pearson.iloc[0] == pytest.approx(0.90467475742, abs=1e-10)
    # profiles 8 and 9 have exactly equal predictions for respondent 1 (a true tie)
    assert rf.kendall.iloc[0] == pytest.approx(0.6636194, abs=1e-7)
    assert rf.kendall.mean() == pytest.approx(0.7192681, abs=1e-7)
    assert int(rf.poor.sum()) == 10  # R: sum(adj.r.squared <= 0)
    assert len(fit.poor_fit) == 10


def test_heterogeneity_f_matches_r_anova(fit: ConjointResult) -> None:
    # R: anova(lm(rating ~ id + price + variety + kind + aroma, d), lm(rating ~ id*(price + variety + kind + aroma), d))
    h = fit.heterogeneity
    assert h is not None
    assert h["f"] == pytest.approx(2.23373, abs=1e-5)
    assert (h["df1"], h["df2"]) == (693, 500)
    assert h["rss_common"] == pytest.approx(8658.774666, abs=1e-5)
    assert h["rss_individual"] == pytest.approx(2113.982759, abs=1e-5)


def test_cluster_robust_se_match_r_sandwich(tea: pd.DataFrame, fit: ConjointResult) -> None:
    # R 4.3.3, sandwich: V <- vcovCL(lm(rating ~ price + variety + kind + aroma, d), cluster = ~respondent)
    #    sqrt(diag(V)); lmtest::coeftest(m, vcov = V)[, 4]; derived levels: sqrt(t(l) %*% V %*% l)
    ref = [
        0.1430100829894,
        0.1302751694239,
        0.0811120541993,
        0.1511152828346,
        0.1374721835446,
        0.0879851659532,
        0.0944222227653,
        0.0851355337634,
    ]
    np.testing.assert_allclose(fit.coefficients["se_robust"], ref, atol=1e-10)
    r = conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV, robust=True)
    p_ref = [
        1.02627182948e-111,
        6.54092188097e-02,
        7.78991903116e-02,
        5.00806997029e-05,
        7.99720700012e-01,
        1.20006684050e-01,
        1.94390081706e-20,
        1.56688726620e-06,
    ]
    np.testing.assert_allclose(r.coefficients["p"], p_ref, rtol=1e-6)
    pw = r.partworths.set_index("level").se
    assert pw["leafy"] == pytest.approx(0.148866729596, abs=1e-10)
    assert pw["high"] == pytest.approx(0.119225872534, abs=1e-10)
    assert "cluster-robust" in r.explain() and "se_robust" in fit.explain()
    assert r.without_poor_fit().robust
    with pytest.raises(ValueError, match="respondent"):
        conjoint(tea, "rating", ATTRS, robust=True)


def test_dummy_coding_matches_r_lm(tea: pd.DataFrame) -> None:
    # R: options(contrasts=c("contr.treatment","contr.poly")); lm(rating ~ price + variety + kind + aroma, d)
    f = conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV, coding="dummy")
    ref = [
        4.956137931035,
        -0.383344827586,
        -0.337344827586,
        -0.58,
        -1.264655172414,
        -1.026655172414,
        0.616,
        -0.821551724138,
    ]
    se = [
        0.257281470228,
        0.219724671675,
        0.219724671675,
        0.187676223867,
        0.219724671675,
        0.219724671675,
        0.187676223867,
        0.169840814808,
    ]
    np.testing.assert_allclose(f.coefficients["coef"], ref, atol=1e-10)
    np.testing.assert_allclose(f.coefficients["se"], se, atol=1e-10)
    base = f.partworths[f.partworths.level == "low"].iloc[0]
    assert base.part_worth == 0 and np.isnan(base.se)
    # importance does not depend on the coding
    eff = conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV)
    np.testing.assert_allclose(f.importance, eff.importance, atol=1e-10)
    assert "first level" in f.explain()


def test_holdout_matches_r(tea: pd.DataFrame) -> None:
    # R: e <- d[!(d$profile %in% 11:13),]; h <- d[d$profile %in% 11:13,]; mh <- lm(rating ~ ..., e)
    #    hm <- aggregate(rating ~ ...+profile, h, mean); cor(hm$rating, predict(mh, hm)) and method="kendall";
    #    per respondent: lm on e, predict on h (rounded to 8 decimals), cor / kendall where defined (93 people),
    #    hit = share of predicted-top holdouts that are rated top
    t2 = tea.assign(h=tea.profile.isin([11, 12, 13]))
    f = conjoint(t2, "rating", ATTRS, respondent="respondent", levels=LV, holdout="h")
    ref = [
        3.258399122807,
        0.348201754386,
        -0.355350877193,
        0.911666666667,
        -0.723991228070,
        0.646140350877,
        -0.427675438596,
        0.912171052632,
    ]
    np.testing.assert_allclose(f.coefficients["coef"], ref, atol=1e-10)
    h = f.holdout_stats
    assert h is not None
    assert h["pearson"] == pytest.approx(-0.0970224549158, abs=1e-10)
    assert h["kendall"] == pytest.approx(-1 / 3, abs=1e-10)
    assert h["mean_pearson"] == pytest.approx(0.4098319, abs=1e-7)
    assert h["mean_kendall"] == pytest.approx(0.3295315, abs=1e-7)
    assert h["hit_rate"] == pytest.approx(0.6316667, abs=1e-7)
    assert f.n_obs == 1000
    keys = [r.key for r in f.checks]
    assert "conjoint_holdout" in keys
    text = f.explain()
    assert "Holdout validation" in text and "Validasi holdout" in f.explain(language="id")
    assert f.report().table("respondent_fit") is not None


def test_rank_response_uses_r_rank_to_score(tea: pd.DataFrame, fit: ConjointResult) -> None:
    # R conjoint caRankToScore: score = n + 1 - rank. With rank = 14 - rating the scores equal the ratings.
    ranked = tea.assign(rank=14 - tea.rating)
    f = conjoint(ranked, "rank", ATTRS, respondent="respondent", levels=LV, response_type="rank")
    np.testing.assert_allclose(f.partworths.part_worth, fit.partworths.part_worth, atol=1e-10)
    assert "ranks" in f.explain()
    # without respondent: n = number of rows
    g = conjoint(ranked[ranked.respondent == 1], "rank", ATTRS, levels=LV, response_type="rank")
    assert g.n_respondents == 1


# ---------------------------------------------------------------------------------------------------
# Rating-based conjoint: features, checks and text
# ---------------------------------------------------------------------------------------------------


def test_tea_design_efficiency_matches_r(fit: ConjointResult) -> None:
    # R: the same D-efficiency formula with contr.poly(k) * sqrt(k) coding on conjoint's tprof (13 profiles)
    bal = next(r for r in fit.checks if r.key == "conjoint_balance")
    assert bal.details["d_efficiency"] == pytest.approx(95.6352084900, abs=1e-8)
    assert "95.6% D-efficient" in bal.verdict


def test_reading_and_checks(fit: ConjointResult) -> None:
    text = str(fit)
    for phrase in (
        "Part-worths",
        "Attribute importance",
        "Best and worst profile",
        "How well the model fits",
    ):
        assert phrase in text
    idt = fit.explain(language="id")
    for phrase in ("Kepentingan atribut", "Profil terbaik dan terburuk", "Seberapa cocok modelnya"):
        assert phrase in idt
    keys = {r.key: r for r in fit.checks}
    assert keys["conjoint_df"].problem is False
    assert keys["conjoint_fit"].problem is False
    assert keys["conjoint_heterogeneity"].problem is True
    assert keys["conjoint_levels"].problem is None
    assert keys["conjoint_dominance"].problem is False
    assert keys["conjoint_balance"].problem is False
    assert fit.ideal_profile == {"price": "low", "variety": "black", "kind": "leafy", "aroma": "yes"}
    assert fit.ideal_utility == pytest.approx(fit.utility(fit.ideal_profile).iloc[0])
    assert fit.worst_utility == pytest.approx(fit.utility(fit.worst_profile).iloc[0])
    assert "Checks" in fit.summary()
    assert "###" in fit.to_markdown()
    assert "<div>" in fit._repr_html_()
    assert "ConjointResult" in repr(fit)
    assert fit.n_parameters == 8
    assert list(fit.partworths_of("aroma").level) == ["yes", "no"]
    with pytest.raises(KeyError, match="No attribute"):
        fit.partworths_of("colour")


def test_explain_and_advise_hooks(fit: ConjointResult) -> None:
    rep = pm.explain(fit)
    assert rep.fitted is fit
    adv = pm.advise(fit)
    d = adv.decisions[0]
    assert d.issue == "conjoint"
    assert d.recommended == "B"
    assert "kmeans" in d.option("B").code
    assert "Chow, 1960" in adv.explain()
    assert "Analisis konjoin" in adv.explain(language="id")


def test_write_up(fit: ConjointResult) -> None:
    en = fit.write_up()
    assert "rating-based conjoint" in en and "variety (32.2%)" in en
    idt = fit.write_up("id")
    assert "Analisis konjoin berbasis rating" in idt


def test_reversals_aggregate_and_individual(tea: pd.DataFrame) -> None:
    f = conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV, ordered={"price": "decreasing"})
    r = next(x for x in f.checks if x.key == "conjoint_reversals")
    assert r.problem is True and r.outcome == "aggregate"
    assert r.details["aggregate_reversed"] == ["price"]
    # aroma "yes" > "no" for the sample; mark it as 'decreasing' from no to yes in that order
    g = conjoint(tea, "rating", ATTRS, respondent="respondent", levels=LV, ordered={"aroma": "decreasing"})
    r2 = next(x for x in g.checks if x.key == "conjoint_reversals")
    assert r2.outcome == "individual" and r2.problem is True
    assert 0 < r2.details["share_respondents_reversed"] < 100
    # the opposite order fits the sample; few people reverse it
    h = conjoint(
        tea,
        "rating",
        ATTRS,
        respondent="respondent",
        levels={**LV, "aroma": ["no", "yes"]},
        ordered={"aroma": "increasing"},
    )
    r3 = next(x for x in h.checks if x.key == "conjoint_reversals")
    assert r3.outcome in ("fine", "individual")
    with pytest.raises(ValueError, match="increasing"):
        conjoint(tea, "rating", ATTRS, levels=LV, ordered={"price": "down"})
    with pytest.raises(KeyError, match="ordered"):
        conjoint(tea, "rating", ATTRS, levels=LV, ordered={"size": "increasing"})


def _sim_ratings(
    n_resp: int, noise: float, seed: int, flat: int = 0, n_profiles: int | None = None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    design = conjoint_design(
        {"a": ["x", "y", "z"], "b": ["p", "q", "r"], "c": ["u", "v"]}, n_profiles
    ).profiles
    rows = []
    for r in range(n_resp):
        for _, p in design.iterrows():
            u = (
                {"x": 1.0, "y": 0.0, "z": -1.0}[p.a]
                + {"p": 0.5, "q": 0.0, "r": -0.5}[p.b]
                + (0.3 if p.c == "u" else -0.3)
            )
            y = 5 + u + noise * rng.normal()
            if r < flat:
                y = 5.0
            rows.append({"id": r, "a": p.a, "b": p.b, "c": p.c, "y": y})
    return pd.DataFrame(rows)


def test_poor_fit_and_straight_liners() -> None:
    d = _sim_ratings(10, noise=5.0, seed=1, flat=2)
    f = conjoint(d, "y", ["a", "b", "c"], respondent="id")
    r = next(x for x in f.checks if x.key == "conjoint_fit")
    assert r.problem is True and r.outcome == "poor"
    assert set(r.details["straight_liners"]) == {0, 1}
    g = f.without_poor_fit()
    assert g.n_respondents == 10 - len(f.poor_fit)
    assert "straight-lining" in r.verdict
    adv = pm.advise(f)
    assert adv.decisions[0].details["main"] in ("conjoint_fit", "conjoint_heterogeneity")
    # good data: nobody flagged, without_poor_fit returns the same object
    good = conjoint(_sim_ratings(5, noise=0.1, seed=2), "y", ["a", "b", "c"], respondent="id")
    assert good.without_poor_fit() is good
    het = next(x for x in good.checks if x.key == "conjoint_heterogeneity")
    assert het.problem is False
    levels = next(x for x in good.checks if x.key == "conjoint_levels")
    assert levels.problem is None


def test_degrees_of_freedom_checks() -> None:
    # 9 profiles of a 3x3 design + saturated: 5 parameters, 1.8x -> fine; drop rows to make it tight / too few
    tight = _sim_ratings(4, noise=0.5, seed=3, n_profiles=7)  # 7 profiles for 6 values
    f = conjoint(tight, "y", ["a", "b", "c"], respondent="id")
    r = next(x for x in f.checks if x.key == "conjoint_df")
    assert r.outcome == "tight" and r.problem is True
    exact = _sim_ratings(4, noise=0.5, seed=3, n_profiles=6)
    g = conjoint(exact, "y", ["a", "b", "c"], respondent="id")
    rf = next(x for x in g.checks if x.key == "conjoint_fit")
    assert rf.problem is None and rf.outcome == "no_df"
    # 6 profiles for everyone, but one person rated only 5: no individual models
    few = exact.drop(exact.index[(exact.id == 0)][:1])
    h = conjoint(few, "y", ["a", "b", "c"], respondent="id")
    r3 = next(x for x in h.checks if x.key == "conjoint_df")
    assert r3.outcome == "too_few" and h.individual_partworths is None
    assert pm.advise(h).decisions[0].recommended == "A"
    with pytest.raises(ValueError, match="respondent"):
        h.utility({"a": "x", "b": "p", "c": "u"}, individual=True)
    with pytest.raises(ValueError, match="respondent"):
        h.plot("fit")
    # whole-sample simulation when no individual model
    s = h.simulate([{"a": "x", "b": "p", "c": "u"}, {"a": "z", "b": "r", "c": "v"}])
    assert not s.individual and s.shares.first_choice.tolist() == [100.0, 0.0]
    assert "whole-sample" in s.explain()


def test_no_respondent(tea: pd.DataFrame) -> None:
    f = conjoint(tea, "rating", ATTRS, levels=LV)
    assert f.individual_partworths is None and f.respondent_fit is None and f.heterogeneity is None
    assert "average" not in f.importance
    assert f.n_respondents == 1
    assert "no respondent column" in f.explain()
    assert "conjoint_fit" not in [r.key for r in f.checks]
    assert "1300 ratings of 13 product profiles" in f.write_up()
    assert "1300 penilaian atas 13 profil" in f.write_up("id")
    assert "13 distinct profiles" in f.explain()
    df_check = next(r for r in f.checks if r.key == "conjoint_df")
    assert "The data hold 13 distinct profiles" in df_check.verdict


def test_dominance_and_unbalanced_design() -> None:
    rng = np.random.default_rng(5)
    rows = []
    for r in range(6):
        for a in ["x", "y", "z"]:
            for b in ["p", "q"]:
                for rep in range(3 if a == "x" else 1):
                    y = {"x": 9, "y": 5, "z": 1}[a] + (0.2 if b == "p" else 0) + 0.3 * rng.normal()
                    rows.append({"id": r, "a": a, "b": b, "y": y, "c": "u" if rep % 2 == 0 else "v"})
    d = pd.DataFrame(rows)
    f = conjoint(d, "y", ["a", "b"], respondent="id")
    dom = next(x for x in f.checks if x.key == "conjoint_dominance")
    assert dom.problem is True and dom.details["attribute"] == "a"
    lev = next(x for x in f.checks if x.key == "conjoint_levels")
    assert lev.problem is None
    adv = pm.advise(f)
    assert adv.decisions


def test_unbalanced_and_correlated_profiles() -> None:
    rows = []
    prof = [("x", "p"), ("x", "p"), ("x", "p"), ("x", "q"), ("y", "q"), ("y", "q"), ("z", "q"), ("z", "p")]
    rng = np.random.default_rng(7)
    for r in range(3):
        for i, (a, b) in enumerate(prof):
            rows.append({"id": r, "pid": i, "a": a, "b": b, "y": rng.normal()})
    d = pd.DataFrame(rows)
    f = conjoint(d, "y", ["a", "b"], respondent="id")
    bal = next(x for x in f.checks if x.key == "conjoint_balance")
    assert bal.problem is False or bal.outcome == "unbalanced"


def test_errors(tea: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="The columns are"):
        conjoint(tea, "score", ATTRS)
    with pytest.raises(TypeError, match="DataFrame"):
        conjoint(tea.to_numpy(), "rating", ATTRS)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coding"):
        conjoint(tea, "rating", ATTRS, coding="orthogonal")
    with pytest.raises(ValueError, match="response_type"):
        conjoint(tea, "rating", ATTRS, response_type="score")
    with pytest.raises(ValueError, match="both the response"):
        conjoint(tea, "rating", ["rating", "price"])
    with pytest.raises(ValueError, match="at least one attribute"):
        conjoint(tea, "rating", [])
    bad = tea.copy()
    bad.loc[0, "rating"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        conjoint(bad, "rating", ATTRS)
    with pytest.raises(ValueError, match="must be numbers"):
        conjoint(tea.assign(r=tea.rating.astype(str)), "r", ATTRS)
    with pytest.raises(ValueError, match="only one level"):
        conjoint(tea.assign(x="same"), "rating", ["x", "price"])
    miss = tea.copy()
    miss.loc[0, "price"] = None
    with pytest.raises(ValueError, match="missing value"):
        conjoint(miss, "rating", ATTRS)
    with pytest.raises(ValueError, match="not in levels"):
        conjoint(tea, "rating", ATTRS, levels={"price": ["low", "high"]})
    with pytest.raises(KeyError, match="levels="):
        conjoint(tea, "rating", ATTRS, levels={"size": [1]})
    with pytest.raises(ValueError, match="True/False"):
        conjoint(tea.assign(h="yes"), "rating", ATTRS, holdout="h")
    with pytest.raises(ValueError, match="Every row"):
        conjoint(tea.assign(h=True), "rating", ATTRS, holdout="h")
    rid = tea.copy().astype({"respondent": float})
    rid.loc[0, "respondent"] = np.nan
    with pytest.raises(ValueError, match="respondent column"):
        conjoint(rid, "rating", ATTRS, respondent="respondent")
    with pytest.raises(ValueError, match="cannot be estimated"):
        conjoint(tea.assign(p2=tea.price), "rating", ["price", "p2"])
    # a single attribute name is accepted as a string
    one = conjoint(tea, "rating", "variety")  # type: ignore[arg-type]
    assert one.attributes == ["variety"]


def test_utility_and_simulate_inputs(fit: ConjointResult) -> None:
    one = fit.utility({"price": "low", "variety": "black", "kind": "leafy", "aroma": "yes"})
    assert one.iloc[0] == pytest.approx(fit.ideal_utility)
    two = fit.utility({"a": {"price": "low", "variety": "black", "kind": "leafy", "aroma": "yes"}})
    assert list(two.index) == ["a"]
    with pytest.raises(ValueError, match="did not see"):
        fit.utility({"price": "free", "variety": "black", "kind": "leafy", "aroma": "yes"})
    with pytest.raises(KeyError, match="missing attribute"):
        fit.simulate(pd.DataFrame({"price": ["low"]}))
    with pytest.raises(TypeError, match="products"):
        fit.simulate("tea")
    with pytest.raises(ValueError, match="empty"):
        fit.simulate(TSIMP.iloc[:0])
    with pytest.raises(ValueError, match="rules"):
        fit.simulate(TSIMP, rules="random")
    with pytest.raises(ValueError, match="scale"):
        fit.simulate(TSIMP, scale=0)
    sim = fit.simulate(TSIMP, scale=2.0)
    assert isinstance(sim, SimulationResult)
    assert "Market simulation" in str(sim) and "Simulasi pasar" in sim.explain(language="id")
    assert "SimulationResult" in repr(sim)
    # BTL with no usable respondent gives no shares and says so
    neg = SimulationResult(
        products=TSIMP,
        shares=pd.DataFrame({"utility": [-1.0, -2.0], "btl": [np.nan, np.nan]}, index=["a", "b"]),
        rules=["btl"],
        n_respondents=1,
        n_used={"btl": 0},
        scale=1.0,
        individual=False,
        kind="rating",
    )
    assert "negative" in neg.explain()


def test_share_rules_directly() -> None:
    from plainmetrics import _conjoint_report as R

    U = np.array([[1.0, 1.0, 0.0], [2.0, 0.0, -1.0]])
    np.testing.assert_allclose(R.first_choice_shares(U), [75, 25, 0])
    s, n = R.btl_shares(U)
    assert n == 1 and s.tolist() == [50, 50, 0]
    s2, n2 = R.btl_shares(-np.abs(U) - 1)
    assert n2 == 0 and np.isnan(s2).all()
    s3, n3 = R.logit_shares(-np.abs(U) - 1, exclude_negative=True)
    assert n3 == 0 and np.isnan(s3).all()


# ---------------------------------------------------------------------------------------------------
# Choice-based conjoint against survival::clogit
# ---------------------------------------------------------------------------------------------------


def test_cbc_coefficients_match_clogit(cbc: ChoiceConjointResult) -> None:
    # R 4.3.3, survival: d$comfort <- factor(d$comfort, levels=c("low","medium","high")); contrasts(d$comfort) <- contr.sum(3)
    #   clogit(chosen ~ time + change + comfort + price + strata(choice_set), data=d, method="exact")
    ref = [-0.0300091057973, -0.3458840735686, -1.2888271375581, 0.3117273932714, -0.3381505350363]
    se = [0.00271611881544, 0.06029472211848, 0.08240809111342, 0.04104756782564, 0.01683313484239]
    np.testing.assert_allclose(cbc.coefficients["coef"], ref, atol=1e-8)
    np.testing.assert_allclose(cbc.coefficients["se"], se, atol=1e-8)
    assert cbc.fit_stats["loglik"] == pytest.approx(-1693.91773450, abs=1e-6)
    assert cbc.fit_stats["loglik0"] == pytest.approx(-2030.22809186, abs=1e-6)
    assert cbc.fit_stats["converged"] == 1.0


def test_cbc_robust_se_match_clogit_cluster(cbc: ChoiceConjointResult) -> None:
    # R: clogit(chosen ~ time + change + comfort + price + strata(choice_set) + cluster(respondent), d, method="breslow")
    ref = [0.00307783131974, 0.07506005616022, 0.12238327501674, 0.06319639604054, 0.03078913210770]
    np.testing.assert_allclose(cbc.coefficients["se_robust"], ref, atol=1e-8)
    assert cbc.robust


def test_cbc_wtp_matches_msm_deltamethod(cbc: ChoiceConjointResult) -> None:
    # R: b <- coef(mr); V <- vcov(mr); -b[1]/b[5] ...; msm::deltamethod(~ -x1/x5, b, V), (~ -(x4-x3)/x5),
    #    (~ -(-2*x3-x4)/x5) with the cluster-robust vcov
    assert cbc.wtp is not None
    np.testing.assert_allclose(
        cbc.wtp["wtp"], [-0.0887448124074, -1.0228701058583, 4.7332603825623, 6.7009412881798], atol=1e-8
    )
    np.testing.assert_allclose(
        cbc.wtp["se"], [0.00983757970574, 0.22346642812681, 0.56601576263031, 0.67667741275779], atol=1e-8
    )


def test_cbc_dummy_matches_clogit(train: pd.DataFrame) -> None:
    # R: contrasts(d2$comfort) <- contr.treatment(3); clogit(chosen ~ time + change + comfort + price + strata(choice_set), d2)
    f = choice_conjoint(
        train,
        "chosen",
        ["time", "change", "comfort"],
        choice_set="choice_set",
        price="price",
        linear=["time", "change"],
        levels={"comfort": ["low", "medium", "high"]},
        coding="dummy",
    )
    ref = [-0.0300091057973, -0.3458840735686, 1.6005545308295, 2.2659268818447, -0.3381505350363]
    se = [0.00271611881544, 0.06029472211848, 0.11191748539359, 0.14404937447035, 0.01683313484239]
    np.testing.assert_allclose(f.coefficients["coef"], ref, atol=1e-8)
    np.testing.assert_allclose(f.coefficients["se"], se, atol=1e-8)
    assert not f.robust and "se_robust" not in f.coefficients
    assert "treat every choice as independent" in f.explain()


def test_cbc_matches_statsmodels_conditional_logit(train: pd.DataFrame, cbc: ChoiceConjointResult) -> None:
    # second opinion: statsmodels ConditionalLogit on the same coding
    from statsmodels.discrete.conditional_models import ConditionalLogit

    X = cbc.coder.encode(train)
    res = ConditionalLogit(train.chosen.to_numpy(), X, groups=train.choice_set.to_numpy()).fit(
        method="newton", disp=0
    )
    np.testing.assert_allclose(res.params, cbc.coefficients["coef"], atol=1e-9)
    assert res.llf == pytest.approx(cbc.fit_stats["loglik"], abs=1e-8)


def _with_none(train: pd.DataFrame) -> pd.DataFrame:
    """Train data plus a 'none' row in every set; in every 7th set the 'none' row is marked as chosen.

    The choices of those sets are made up, only to check the numbers of the 'none' option against R.
    """
    nn = train.drop_duplicates("choice_set")[["respondent", "choice_set"]].assign(
        alternative="N", chosen=0, none=1
    )
    d = pd.concat([train.assign(none=0), nn], ignore_index=True)
    d = d.sort_values(["choice_set", "alternative"]).reset_index(drop=True)
    sel = d.choice_set % 7 == 0
    d.loc[sel, "chosen"] = (d.loc[sel, "none"] == 1).astype(int)
    return d


def test_cbc_none_option_matches_clogit(train: pd.DataFrame) -> None:
    # R: none rows get 0 in every attribute column (comfort effects-coded by hand: c_low, c_med) and none = 1;
    #    clogit(chosen ~ time + change + c_low + c_med + price + none + strata(choice_set), data=d)
    d = _with_none(train)
    f = choice_conjoint(
        d,
        "chosen",
        ["time", "change", "comfort"],
        choice_set="choice_set",
        price="price",
        linear=["time", "change"],
        levels={"comfort": ["low", "medium", "high"]},
        none="none",
    )
    ref = [
        0.000083207402443,
        0.088444555087761,
        -0.456980324629618,
        0.188662180707837,
        -0.076449924197844,
        -2.141417408098172,
    ]
    se = [
        0.00148893322759,
        0.04590727756489,
        0.06144670156325,
        0.03711028206012,
        0.00719193243021,
        0.23186713980587,
    ]
    np.testing.assert_allclose(f.coefficients["coef"], ref, atol=1e-8)
    np.testing.assert_allclose(f.coefficients["se"], se, atol=1e-8)
    assert f.fit_stats["loglik0"] == pytest.approx(-3217.83539351, abs=1e-6)
    assert f.fit_stats["loglik"] == pytest.approx(-2852.37310467, abs=1e-6)
    assert f.fit_stats["chance_rate"] == pytest.approx(1 / 3)
    sim = f.simulate({"a": {"time": 120, "change": 0, "comfort": "high", "price": 15.0}}, include_none=True)
    u = f.utility({"time": 120, "change": 0, "comfort": "high", "price": 15.0}).iloc[0]
    b_none = f.coefficients.loc["none", "coef"]
    assert sim.shares.loc["none", "logit"] == pytest.approx(100 / (1 + np.exp(u - b_none)))
    text = " ".join(f.explain().split())
    assert "none of these" in text and "choosing nothing is clearly less attractive" in text
    assert "tidak memilih apa pun" in " ".join(f.explain(language="id").split())
    samp = next(r for r in f.checks if r.key == "conjoint_cbc_sample")
    assert samp.details["alternatives"] == pytest.approx(2.0)
    g = choice_conjoint(d, "chosen", ["comfort"], choice_set="choice_set", none="none", coding="dummy")
    assert "every first level" in " ".join(g.explain().split())
    with pytest.raises(ValueError, match="include_none"):
        choice_conjoint(train, "chosen", ["comfort"], choice_set="choice_set").simulate(
            {"a": {"comfort": "high"}}, include_none=True
        )
    with pytest.raises(ValueError, match="True/False"):
        choice_conjoint(d.assign(none="x"), "chosen", ["comfort"], choice_set="choice_set", none="none")
    with pytest.raises(ValueError, match="at most one"):
        choice_conjoint(d.assign(none=1), "chosen", ["comfort"], choice_set="choice_set", none="none")
    with pytest.raises(ValueError, match="marks no rows"):
        choice_conjoint(d.assign(none=0), "chosen", ["comfort"], choice_set="choice_set", none="none")
    only = d[(d.none == 1) | (d.choice_set != 1)].copy()
    only.loc[only.choice_set == 1, "chosen"] = 1
    with pytest.raises(ValueError, match="at least two|real product"):
        choice_conjoint(only, "chosen", ["comfort"], choice_set="choice_set", none="none")


def test_cbc_reading_and_checks(cbc: ChoiceConjointResult) -> None:
    fs = cbc.fit_stats
    assert fs["rho2"] == pytest.approx(1 - fs["loglik"] / fs["loglik0"])
    assert fs["lr"] == pytest.approx(2 * (fs["loglik"] - fs["loglik0"]))
    assert 0.5 < fs["hit_rate"] < 1 and fs["chance_rate"] == 0.5
    assert cbc.importance.sum() == pytest.approx(100)
    text = str(cbc)
    for phrase in ("Coefficients", "Willingness to pay", "McFadden pseudo R2", "Hit rate"):
        assert phrase in text
    idt = cbc.explain(language="id")
    assert "Kesediaan membayar" in idt and "Koefisien" in idt
    keys = {r.key: r for r in cbc.checks}
    assert keys["conjoint_cbc_sample"].problem is False
    assert keys["conjoint_cbc_fit"].problem is False
    assert keys["conjoint_cbc_price"].problem is False
    assert keys["conjoint_cbc_dominance"].problem is True  # price carries about two thirds
    assert "ChoiceConjointResult" in repr(cbc)
    assert cbc.cov.shape == (5, 5)
    assert cbc.params.index[-1] == "price"
    assert list(cbc.partworths_of("comfort").level) == ["low", "medium", "high"]
    with pytest.raises(KeyError):
        cbc.partworths_of("speed")
    en = cbc.write_up()
    assert "conditional logit" in en and "Willingness to pay" in en
    assert "Kesediaan membayar" in cbc.write_up("id")
    adv = pm.advise(cbc)
    assert adv.decisions and adv.decisions[0].issue == "conjoint"


def test_cbc_simulation(cbc: ChoiceConjointResult) -> None:
    prods = {
        "fast": {"time": 120, "change": 0, "comfort": "medium", "price": 20.0},
        "cheap": {"time": 150, "change": 1, "comfort": "low", "price": 12.0},
    }
    sim = cbc.simulate(prods)
    u = cbc.utility(prods)
    e = np.exp(u - u.max())
    np.testing.assert_allclose(sim.shares["logit"], 100 * e / e.sum(), atol=1e-10)
    assert sim.shares["first_choice"].tolist() == [100.0, 0.0] or sim.shares["first_choice"].tolist() == [
        0.0,
        100.0,
    ]
    # delta-method SE of the share against a numerical derivative
    b = cbc.params.to_numpy()
    Z = cbc.coder.encode(R_products(prods))
    eps = 1e-6
    grad = np.zeros_like(b)
    for j in range(len(b)):
        bb = b.copy()
        bb[j] += eps
        v = Z @ bb
        grad[j] = (np.exp(v[0]) / np.exp(v).sum() - np.exp(Z @ b)[0] / np.exp(Z @ b).sum()) / eps
    se = float(np.sqrt(grad @ cbc.cov.to_numpy() @ grad))
    assert sim.shares["logit_se"].iloc[0] == pytest.approx(100 * se, rel=1e-4)
    assert "delta method" in sim.explain()
    with pytest.raises(ValueError, match="rules"):
        cbc.simulate(prods, rules="btl")
    with pytest.raises(ValueError, match="scale"):
        cbc.simulate(prods, scale=-1)
    single = cbc.utility({"time": 120, "change": 0, "comfort": "high", "price": 10.0})
    assert len(single) == 1


def R_products(prods: dict) -> pd.DataFrame:
    return pd.DataFrame.from_dict(prods, orient="index")


def _sim_cbc(
    seed: int, n_resp: int = 60, tasks: int = 8, beta_price: float = -0.5, holdout: bool = False
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for r in range(n_resp):
        for t in range(tasks):
            sid += 1
            alts = []
            for a in range(3):
                brand = rng.choice(["A", "B", "C"])
                size = rng.choice(["S", "M", "L"])
                price = float(rng.choice([2, 4, 6]))
                v = (
                    {"A": 0.5, "B": 0.0, "C": -0.5}[brand]
                    + {"S": -0.4, "M": 0.0, "L": 0.4}[size]
                    + beta_price * price
                )
                alts.append((a, brand, size, price, v))
            v = np.array([x[4] for x in alts]) + rng.gumbel(size=3)
            ch = int(np.argmax(v))
            for a, brand, size, price, _ in alts:
                rows.append(
                    {
                        "id": r,
                        "task": t,
                        "alt": a,
                        "brand": brand,
                        "size": size,
                        "price": price,
                        "chosen": int(a == ch),
                        "h": holdout and t == tasks - 1,
                    }
                )
    return pd.DataFrame(rows)


def test_cbc_simulated_design_against_truth_and_holdout() -> None:
    d = _sim_cbc(11, holdout=True)
    f = choice_conjoint(
        d,
        "chosen",
        ["brand", "size"],
        choice_set="task",
        respondent="id",
        price="price",
        holdout="h",
        levels={"size": ["S", "M", "L"]},
        ordered={"size": "increasing"},
    )
    assert f.n_sets == 60 * 7 and f.holdout_stats is not None and f.holdout_stats["n_sets"] == 60
    assert f.coefficients.loc["price", "coef"] < 0
    keys = {r.key: r for r in f.checks}
    assert "conjoint_cbc_holdout" in keys and "conjoint_cbc_reversals" in keys
    assert keys["conjoint_cbc_reversals"].problem is False
    assert "Holdout validation" in f.explain()
    # task numbers repeat across people: sets are told apart within respondent
    assert f.fit_stats["chance_rate"] == pytest.approx(1 / 3)


def test_cbc_price_problems_and_no_price() -> None:
    d = _sim_cbc(12, beta_price=0.4)
    f = choice_conjoint(d, "chosen", ["brand", "size"], choice_set="task", respondent="id", price="price")
    pr = next(x for x in f.checks if x.key == "conjoint_cbc_price")
    assert pr.problem is True and pr.outcome == "positive"
    adv = pm.advise(f)
    assert adv.decisions[0].details["main"] == "conjoint_cbc_price"
    g = choice_conjoint(d, "chosen", ["brand", "size"], choice_set="task", respondent="id")
    assert g.wtp is None
    pr2 = next(x for x in g.checks if x.key == "conjoint_cbc_price")
    assert pr2.problem is None and pr2.outcome == "no_price"
    with pytest.raises(ValueError, match="price="):
        g.plot("wtp")
    d0 = _sim_cbc(13, beta_price=0.0, n_resp=15, tasks=4)
    h = choice_conjoint(
        d0, "chosen", ["brand"], choice_set="task", respondent="id", price="price", robust=False
    )
    pr3 = next(x for x in h.checks if x.key == "conjoint_cbc_price")
    assert pr3.outcome in ("unclear", "positive", "fine")
    small = next(x for x in h.checks if x.key == "conjoint_cbc_sample")
    assert small.details["value"] == pytest.approx(15 * 4 * 3 / 3)


def test_cbc_without_respondent_and_poor_fit() -> None:
    rng = np.random.default_rng(3)
    d = _sim_cbc(14, n_resp=5, tasks=4)
    d["chosen"] = 0
    for (_r, _t), g in d.groupby(["id", "task"]):
        d.loc[rng.choice(g.index), "chosen"] = 1
    d["set"] = d.groupby(["id", "task"]).ngroup()
    f = choice_conjoint(d, "chosen", ["brand", "size"], choice_set="set")
    assert f.n_respondents == 1 and not f.robust
    fitc = next(x for x in f.checks if x.key == "conjoint_cbc_fit")
    samp = next(x for x in f.checks if x.key == "conjoint_cbc_sample")
    assert samp.problem is True
    if fitc.problem:
        assert "did not fit better" in f.write_up()
        assert "tidak lebih baik" in f.write_up("id")


def test_cbc_errors(train: pd.DataFrame) -> None:
    args = {"choice_set": "choice_set"}
    with pytest.raises(KeyError, match="The columns are"):
        choice_conjoint(train, "picked", ["comfort"], **args)
    with pytest.raises(TypeError, match="numeric"):
        choice_conjoint(train, "chosen", ["comfort"], price="comfort", **args)
    with pytest.raises(ValueError, match="respondent"):
        choice_conjoint(train, "chosen", ["comfort"], robust=True, **args)
    with pytest.raises(ValueError, match="1/0"):
        choice_conjoint(train.assign(chosen=2), "chosen", ["comfort"], **args)
    two = train.copy()
    two.loc[two.index[:2], "chosen"] = 1
    with pytest.raises(ValueError, match="exactly one chosen"):
        choice_conjoint(two, "chosen", ["comfort"], **args)
    lone = train[~((train.choice_set == 1) & (train.alternative == "B"))].copy()
    lone.loc[lone.choice_set == 1, "chosen"] = 1
    with pytest.raises(ValueError, match="at least two"):
        choice_conjoint(lone, "chosen", ["comfort"], **args)
    with pytest.raises(ValueError, match="True/False"):
        choice_conjoint(train.assign(h="x"), "chosen", ["comfort"], holdout="h", **args)
    mixed = train.assign(h=train.alternative == "A")
    with pytest.raises(ValueError, match="same value"):
        choice_conjoint(mixed, "chosen", ["comfort"], holdout="h", **args)
    with pytest.raises(ValueError, match="Every choice set"):
        choice_conjoint(train.assign(h=True), "chosen", ["comfort"], holdout="h", **args)
    with pytest.raises(ValueError, match="perfectly related"):
        choice_conjoint(
            train.assign(t2=train.time * 2), "chosen", ["time", "t2"], linear=["time", "t2"], **args
        )
    with pytest.raises(TypeError, match="not numbers"):
        choice_conjoint(train, "chosen", ["comfort"], linear=["comfort"], **args)
    with pytest.raises(KeyError, match="linear="):
        choice_conjoint(train, "chosen", ["comfort"], linear=["speed"], **args)
    with pytest.raises(ValueError, match="at least one attribute"):
        choice_conjoint(train, "chosen", [], **args)
    with pytest.raises(ValueError, match="coding"):
        choice_conjoint(train, "chosen", ["comfort"], coding="x", **args)
    one = choice_conjoint(train, "chosen", "comfort", **args)  # type: ignore[arg-type]
    assert one.attributes == ["comfort"]
    with pytest.raises(ValueError, match="kind"):
        one.plot("pie")
    with pytest.raises(TypeError, match="must be numbers"):
        cbc_lin = choice_conjoint(train, "chosen", ["time"], linear=["time"], **args)
        cbc_lin.utility({"time": "slow"})


def test_cbc_not_converged_check() -> None:
    from plainmetrics._conjoint_cbc import _check_fit

    d = _sim_cbc(15, n_resp=20, tasks=4)
    f = choice_conjoint(d, "chosen", ["brand"], choice_set="task", respondent="id")
    f.fit_stats["converged"] = 0.0
    r = _check_fit(f, 0.05)
    assert r.outcome == "not_converged" and r.problem is True


def test_clogit_step_halving_and_singular() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    sets = np.repeat(np.arange(20), 2)
    chosen = np.tile([1.0, 0.0], 20)
    out = core.clogit(X, chosen, sets, max_iter=2)
    assert out.iterations <= 2
    with pytest.raises(ValueError, match="perfectly related"):
        core.clogit(np.column_stack([X[:, 0], X[:, 0]]), chosen, sets)


# ---------------------------------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------------------------------


def test_design_l9_and_full_factorial() -> None:
    # Taguchi's L9 orthogonal array (3^4 in 9 runs), as tabulated e.g. by Kuhfeld (2010): D-efficiency 100%
    l9 = (
        np.array(
            [
                [1, 1, 1, 1],
                [1, 2, 2, 2],
                [1, 3, 3, 3],
                [2, 1, 2, 3],
                [2, 2, 3, 1],
                [2, 3, 1, 2],
                [3, 1, 3, 2],
                [3, 2, 1, 3],
                [3, 3, 2, 1],
            ]
        )
        - 1
    )
    assert core.d_efficiency(l9, [3, 3, 3, 3]) == pytest.approx(100.0, abs=1e-9)
    d = conjoint_design({"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3], "d": [1, 2, 3]}, n_profiles=9)
    assert isinstance(d, ConjointDesign)
    assert d.d_efficiency == pytest.approx(100.0, abs=1e-9)
    assert d.max_correlation == pytest.approx(0.0, abs=1e-12)
    assert (d.balance["count"] == 3).all()
    assert d.n_full == 81 and d.n_parameters == 9 and d.kind.startswith("fractional")
    chk = d.checks[0]
    assert chk.problem is True and "too few profiles" in chk.meaning
    full = conjoint_design({"price": ["low", "high"], "brand": ["A", "B", "C"]})
    assert len(full.profiles) == 6 and full.d_efficiency == pytest.approx(100.0)
    assert full.kind == "full factorial"
    assert "Conjoint design" in str(full) and "Desain konjoin" in full.explain(language="id")
    assert "ConjointDesign" in repr(full)
    # half fraction of 2^3 in 4 runs is orthogonal: 100%
    half = conjoint_design({"a": [0, 1], "b": [0, 1], "c": [0, 1]}, n_profiles=4)
    assert half.d_efficiency == pytest.approx(100.0)


def test_design_mixed_levels_and_good_check() -> None:
    d = conjoint_design(
        {"price": [1, 2, 3, 4], "brand": ["A", "B", "C"], "size": ["S", "L"]}, n_profiles=12, seed=1
    )
    assert 90 < d.d_efficiency <= 100
    assert d.checks[0].problem is False
    weak = core.d_efficiency(np.array([[0, 0], [0, 0], [1, 1], [1, 1], [0, 1]]), [2, 2])
    assert weak < 100


def test_design_errors() -> None:
    with pytest.raises(TypeError, match="dict"):
        conjoint_design([1, 2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2 levels"):
        conjoint_design({"a": [1]})
    with pytest.raises(ValueError, match="same level twice"):
        conjoint_design({"a": [1, 1]})
    with pytest.raises(ValueError, match="at least 4"):
        conjoint_design({"a": [1, 2], "b": [1, 2, 3]}, n_profiles=3)
    with pytest.raises(ValueError, match="more than the full factorial"):
        conjoint_design({"a": [1, 2], "b": [1, 2, 3]}, n_profiles=7)
    with pytest.raises(ValueError, match="n_starts"):
        conjoint_design({"a": [1, 2], "b": [1, 2, 3]}, n_profiles=5, n_starts=0)
    with pytest.raises(ValueError, match="too many"):
        conjoint_design({f"a{i}": list(range(10)) for i in range(6)})
    assert core.d_efficiency(np.array([[0, 0]]), [2, 2]) == 0.0


def test_design_feeds_conjoint() -> None:
    d = conjoint_design({"a": ["x", "y", "z"], "b": ["p", "q", "r"], "c": ["u", "v"]}, n_profiles=9)
    prof = d.profiles
    rng = np.random.default_rng(0)
    data = pd.concat([prof.assign(id=i, y=rng.normal(size=len(prof))) for i in range(3)])
    f = conjoint(data, "y", ["a", "b", "c"], respondent="id")
    bal = next(x for x in f.checks if x.key == "conjoint_balance")
    assert bal.problem is False


# ---------------------------------------------------------------------------------------------------
# Plots, datasets, advice details
# ---------------------------------------------------------------------------------------------------


def test_plots(fit: ConjointResult, cbc: ChoiceConjointResult) -> None:
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    assert fit.plot("partworths") is not None
    assert fit.plot("importance") is not None
    assert fit.plot("fit") is not None
    with pytest.raises(ValueError, match="kind"):
        fit.plot("pie")
    assert cbc.plot("partworths") is not None
    assert cbc.plot("importance") is not None
    assert cbc.plot("wtp") is not None
    sim = fit.simulate(TSIMP)
    assert sim.plot() is not None
    assert sim.plot(rule="btl") is not None
    with pytest.raises(ValueError, match="not simulated"):
        fit.simulate(TSIMP, rules="btl").plot(rule="logit")
    csim = cbc.simulate(
        {
            "a": {"time": 120, "change": 0, "comfort": "high", "price": 20.0},
            "b": {"time": 140, "change": 1, "comfort": "low", "price": 10.0},
        }
    )
    assert csim.plot() is not None
    lin = choice_conjoint(
        pm.datasets.load("train_choice"), "chosen", ["time"], choice_set="choice_set", linear=["time"]
    )
    assert lin.plot("partworths") is not None
    plt.close("all")


def test_datasets_described() -> None:
    assert "tea" in pm.datasets.describe("tea_conjoint").lower()
    assert "mlogit" in pm.datasets.describe("train_choice")
    tea = pm.datasets.load("tea_conjoint")
    assert tea.shape == (1300, 7)
    tr = pm.datasets.load("train_choice")
    assert tr.shape == (5858, 8) and tr.groupby("choice_set").chosen.sum().eq(1).all()


def test_advice_plans_cover_every_key() -> None:
    from plainmetrics._conjoint_advice import KEYS, PRIORITY, _plan, advise_conjoint
    from plainmetrics._methods_core import bi_result

    assert set(KEYS) == set(PRIORITY)
    for key in KEYS:
        r = bi_result(
            key=key,
            outcome="x",
            test=("T", "T"),
            checks=("c", "c"),
            verdict=("v", "v"),
            meaning=("m", "m"),
            next_step=("n", "n"),
            problem=True,
        )
        opts, rec, why, nxt, src = _plan(key, r)
        assert len(opts) >= 2 and all(o.when and o.gains and o.costs for o in opts)
        assert rec is None or rec in [o.letter for o in opts]
        assert why[0] and why[1] and nxt[0] and nxt[1] and src
        d = advise_conjoint([r], None)
        assert d is not None and d.text("title", "id").startswith("Analisis konjoin")
        assert d.explain() and d.explain(language="id")
    ok = bi_result(
        key="conjoint_df",
        outcome="x",
        test=("T", "T"),
        checks=("c", "c"),
        verdict=("v", "v"),
        meaning=("m", "m"),
        next_step=("n", "n"),
        problem=False,
    )
    assert advise_conjoint([ok], None) is None
    unclear = bi_result(
        key="conjoint_levels",
        outcome="x",
        test=("T", "T"),
        checks=("c", "c"),
        verdict=("v", "v"),
        meaning=("m", "m"),
        next_step=("n", "n"),
        problem=None,
    )
    d = advise_conjoint([ok, unclear], None)
    assert d is not None and d.status == "watch"
    no_price = bi_result(
        key="conjoint_cbc_price",
        outcome="no_price",
        test=("T", "T"),
        checks=("c", "c"),
        verdict=("v", "v"),
        meaning=("m", "m"),
        next_step=("n", "n"),
        problem=None,
    )
    assert advise_conjoint([no_price], None).recommended is None


def test_all_clear_advice_line(tea: pd.DataFrame) -> None:
    # when every conjoint check is fine, the advisor lists conjoint among "no decision needed"
    from plainmetrics._methods_core import bi_result

    ok = bi_result(
        key="conjoint_df",
        outcome="x",
        test=("T", "T"),
        checks=("c", "c"),
        verdict=("v", "v"),
        meaning=("m", "m"),
        next_step=("n", "n"),
        problem=False,
    )
    rep = pm.advise([ok])
    assert "Conjoint analysis" in rep.summary()
    assert "Analisis konjoin" in rep.summary(language="id")


def test_core_helpers() -> None:
    with pytest.raises(TypeError, match="numbers"):
        coder = core.Coder.build(pd.DataFrame({"t": [1.0, 2.0]}), ["t"], "effects", linear=["t"])
        coder.encode(pd.DataFrame({"t": ["a", "b"]}))
    cat = core.Coder.build(
        pd.DataFrame({"g": pd.Categorical(["b", "a"], categories=["a", "b", "c"])}), ["g"], "effects"
    )
    assert cat.levels["g"] == ["a", "b"]
    rg = core.importance(cat, np.zeros(2))
    assert np.isnan(rg).all()
    assert core.orthonormal_contrasts(3).shape == (3, 2)
    f = core.ols(np.ones((2, 2)), np.array([1.0, 2.0]))
    assert np.isnan(f.adj_r2) and np.isnan(f.sigma2)
    g = core.ols(np.ones((3, 1)), np.array([1.0, 1.0, 1.0]))
    assert np.isnan(g.r2)


def _fk_grade(text: str) -> float:
    """Flesch-Kincaid grade with the simple syllable count used in tests/test_readability.py."""
    import re

    def syl(word: str) -> int:
        w = re.sub(r"e$", "", re.sub(r"[^a-z]", "", word.lower()))
        return max(1, len(re.findall(r"[aeiouy]+", w))) if w else 0

    text = re.sub(r"\([^)]*\)", "", text)
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    return (
        0.39 * len(words) / max(1, len(sentences)) + 11.8 * sum(map(syl, words)) / max(1, len(words)) - 15.59
    )


def test_check_texts_read_at_about_grade_8(fit: ConjointResult, cbc: ChoiceConjointResult) -> None:
    design = conjoint_design({"a": [1, 2, 3], "b": [1, 2, 3]}, 6)
    texts = [t for r in fit.checks + cbc.checks + design.checks for t in (r.checks, r.verdict, r.meaning)]
    assert np.mean([_fk_grade(t) for t in texts]) <= 8.5
