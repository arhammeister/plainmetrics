"""t-tests, ANOVA family, MANOVA and their assumption checks (0.4.0).

Every reference number below was produced in R 4.3 with the packages named
next to it (stats, effectsize 0.8, car 3.1, afex 1.3, emmeans 1.10), or comes
from a named textbook. Data sets in tests/data are R's built-in data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

DATA = Path(__file__).parent / "data"
X = [5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.8, 4.7, 5.9]
Y = [4.2, 5.0, 4.8, 5.5, 4.1, 4.9, 5.2, 4.4, 3.9, 4.6, 5.1, 4.0]


@pytest.fixture
def warp():
    return pd.read_csv(DATA / "warpbreaks.csv")


# --- t-tests --------------------------------------------------------------------------------


def test_one_sample_ttest_matches_r():
    # R: t.test(x, mu = 5); effectsize::cohens_d(x, mu = 5)
    r = pm.one_sample_ttest(X, 5)
    assert r.p_value == pytest.approx(0.01394882, rel=1e-6)
    assert r.effect.value == pytest.approx(0.9622978, rel=1e-6)
    assert r.effect.ci == pytest.approx((0.19, 1.70), abs=0.005)


def test_welch_and_student_ttests_match_r():
    # R: t.test(x, y) (Welch) and t.test(x, y, var.equal = TRUE)
    r = pm.ttest(X, Y)
    assert r.p_value == pytest.approx(0.001216179, rel=1e-6)
    # effectsize::cohens_d(x, y, pooled_sd = FALSE): 1.67 [0.64, 2.66]
    assert r.effect.value == pytest.approx(1.6694, abs=1e-3)
    assert r.effect.ci == pytest.approx((0.64, 2.66), abs=0.005)
    s = pm.independent_ttest(X, Y, equal_var=True)
    assert s.p_value == pytest.approx(0.0008088858, rel=1e-6)
    # effectsize::cohens_d(x, y): 1.69 [0.68, 2.66]; hedges_g: 1.62 [0.66, 2.56]
    assert s.effect.value == pytest.approx(1.6871, abs=1e-3)
    assert s.effect.ci == pytest.approx((0.68, 2.66), abs=0.005)
    assert s.effects[0].value == pytest.approx(1.62, abs=0.005)
    assert s.effects[0].ci == pytest.approx((0.66, 2.56), abs=0.005)


def test_one_sided_ttest_matches_r():
    # R: t.test(x, y, var.equal = TRUE, alternative = "greater"); cohens_d CI [0.84, Inf]
    r = pm.independent_ttest(X, Y, equal_var=True, alternative="greater")
    assert r.p_value == pytest.approx(0.0008088858 / 2, rel=1e-6)
    assert r.effect.ci[0] == pytest.approx(0.84, abs=0.005)
    assert r.effect.ci[1] == np.inf


def test_paired_ttest_matches_r():
    x = np.array(X)
    y = np.array([4.8, 5.0, 5.7, 5.9, 5.1, 5.0, 5.6, 6.1, 4.2, 5.2])
    # R: t.test(x, y, paired = TRUE); cohens_d(x, y, paired = TRUE): 0.90 [0.14, 1.62]
    r = pm.ttest(x, y, paired=True)
    assert r.p_value == pytest.approx(0.01933663, rel=1e-6)
    assert r.effect.value == pytest.approx(0.8988, abs=1e-3)
    assert r.effect.ci == pytest.approx((0.14, 1.62), abs=0.005)


def test_ttest_dataframe_input_and_errors(warp):
    r = pm.ttest(data=warp, y="breaks", group="wool")
    assert r.details["groups"] == ["A", "B"]
    with pytest.raises(ValueError, match="exactly 2 groups"):
        pm.independent_ttest(data=warp, y="breaks", group="tension")
    with pytest.raises(ValueError, match="alternative"):
        pm.ttest(X, Y, alternative="bigger")
    with pytest.raises(ValueError, match="same number"):
        pm.paired_ttest(X, Y)
    with pytest.raises(ValueError, match="Give the values"):
        pm.ttest()
    with pytest.raises(ValueError, match="SD is zero"):
        pm.one_sample_ttest([3, 3, 3])


def test_ttest_text_in_both_languages():
    r = pm.ttest(X, Y)
    assert r.mark == "[sig]"
    assert "differ" in r.explain()
    text = r.explain(level="student", language="id")
    assert "Cara membacanya" in text and "berbeda" in text
    assert "SK 95%" in r.numbers_line("id")
    assert r.to_dict()["effect"]["name"] == "Cohen's d"
    assert "Uji t" in r._repr_html_() or "t-test" in r._repr_html_()
    ns = pm.ttest(X, [x + 0.01 for x in X])
    assert ns.mark == "[ns]" and "No clear" in ns.verdict


# --- one-way ANOVA ---------------------------------------------------------------------------


def test_oneway_anova_classic_welch_bf_match_r(warp):
    # R: oneway.test(breaks ~ tension, warpbreaks, var.equal = TRUE / FALSE)
    c = pm.anova_oneway(data=warp, y="breaks", group="tension")
    assert c.statistic == pytest.approx(7.2061, abs=1e-4)
    assert c.p_value == pytest.approx(0.001753, rel=1e-3)
    w = pm.anova_oneway(data=warp, y="breaks", group="tension", method="welch")
    assert w.statistic == pytest.approx(5.8018, abs=1e-4)
    assert w.details["df2"] == pytest.approx(32.32, abs=0.01)
    assert w.p_value == pytest.approx(0.007032, rel=1e-3)
    # Brown-Forsythe F* with k - 1 df: statsmodels anova_oneway(use_var="bf").pvalue2
    b = pm.anova_oneway(data=warp, y="breaks", group="tension", method="brown-forsythe")
    assert b.details["df2"] == pytest.approx(35.88158, rel=1e-5)
    assert b.p_value == pytest.approx(0.002339427, rel=1e-5)
    # effectsize::eta_squared(alternative = "two.sided"): 0.22 [0.04, 0.39];
    # omega_squared: 0.1868967
    assert c.effect.value == pytest.approx(0.2203, abs=1e-4)
    assert c.effect.ci == pytest.approx((0.04, 0.39), abs=0.005)
    assert c.effects[0].value == pytest.approx(0.1868967, rel=1e-6)
    assert "post-hoc" in c.next_step and len(c.table) == 3


def test_oneway_anova_errors(warp):
    with pytest.raises(ValueError, match="method"):
        pm.anova_oneway(data=warp, y="breaks", group="tension", method="robust")
    with pytest.raises(ValueError, match="same within each group"):
        pm.anova_oneway([1, 1, 1], [2, 2, 2])
    ns = pm.anova_oneway(data=warp, y="breaks", group="wool")
    assert ns.problem is False and "hunt" in ns.next_step


# --- factorial ANOVA and ANCOVA --------------------------------------------------------------


def test_factorial_anova_type3_matches_car(warp):
    # R: car::Anova(lm(breaks ~ wool * tension, contrasts = contr.sum), type = 3)
    rep = pm.anova(warp, "breaks", ["wool", "tension"])
    t = rep.table.set_index("term")
    assert t.loc["wool", "SS"] == pytest.approx(450.6667, abs=1e-3)
    assert t.loc["tension", "F"] == pytest.approx(8.4980, abs=1e-4)
    assert t.loc["wool:tension", "p"] == pytest.approx(0.0210442, rel=1e-5)
    # effectsize::eta_squared(partial, two-sided): 0.07 [0.00, 0.24], 0.26 [0.06, 0.44], 0.15 [0.00, 0.32]
    cis = [r.effect.ci for r in rep.results]
    assert cis[1] == pytest.approx((0.06, 0.44), abs=0.005)
    assert cis[2] == pytest.approx((0.00, 0.32), abs=0.005)
    # effectsize::omega_squared(partial = TRUE): 0.04871442, 0.21734699, 0.10563655
    om = [r.effects[0].value for r in rep.results]
    assert om == pytest.approx([0.04871442, 0.21734699, 0.10563655], rel=1e-6)
    assert "depends" in rep.results[2].verdict


def test_factorial_anova_types_on_unbalanced_data(warp):
    w2 = warp.drop(index=[0, 1, 29])
    # R: car::Anova(type = 2), car::Anova(type = 3), anova() (type 1)
    t2 = pm.anova(w2, "breaks", ["wool", "tension"], typ=2).table.set_index("term")
    t3 = pm.anova(w2, "breaks", ["wool", "tension"], typ=3).table.set_index("term")
    t1 = pm.anova(w2, "breaks", ["wool", "tension"], typ=1).table.set_index("term")
    assert t2.loc["wool", "SS"] == pytest.approx(547.6, abs=0.1)
    assert t3.loc["wool", "SS"] == pytest.approx(689.45, abs=0.01)
    assert t1.loc["wool", "SS"] == pytest.approx(484.345, abs=1e-3)
    assert t3.loc["tension", "p"] == pytest.approx(0.0001235, rel=1e-3)
    with pytest.raises(ValueError, match="typ"):
        pm.anova(w2, "breaks", ["wool"], typ=4)


def test_ancova_matches_car_and_emmeans():
    m = pd.read_csv(DATA / "mtcars.csv")
    m["cyl"] = m["cyl"].astype(str)
    rep = pm.ancova(m, "mpg", "cyl", "wt")
    t = rep.table.set_index("term")
    # car::Anova(lm(mpg ~ cyl + wt, contrasts = contr.sum), type = 3)
    assert t.loc["cyl", "F"] == pytest.approx(7.2856, abs=1e-4)
    assert t.loc["wt", "p"] == pytest.approx(0.000213, rel=1e-3)
    # emmeans(fit, "cyl"): 23.7 (1.043), 19.4 (0.969), 17.6 (0.903)
    am = rep.adjusted_means.set_index("group")
    assert am.loc["4", "adjusted_mean"] == pytest.approx(23.68, abs=0.01)
    assert am["se"].to_numpy() == pytest.approx([1.043, 0.969, 0.903], abs=5e-4)
    # anova(lm(mpg ~ cyl + wt), lm(mpg ~ cyl * wt)): F = 2.2658, p = 0.1239
    slopes = rep.results[-1]
    assert slopes.statistic == pytest.approx(2.2658, abs=1e-4)
    assert slopes.p_value == pytest.approx(0.1239, abs=1e-4)
    assert slopes.mark == "[ok]"
    with pytest.raises(ValueError, match="covariate"):
        pm.ancova(m, "mpg", "cyl", [])


# --- repeated measures and mixed ANOVA -------------------------------------------------------


def test_mixed_anova_matches_afex():
    o = pd.read_csv(DATA / "obk_long.csv")
    rep = pm.rm_anova(o, "value", ["phase", "hour"], "id", between=["treatment", "gender"], correction="none")
    t = rep.table.set_index("effect")
    # afex::aov_ez(..., type = 3, anova_table = list(correction = "none", es = "ges"))
    assert t.loc["treatment", "F"] == pytest.approx(3.9405, abs=1e-4)
    assert t.loc["phase", "F"] == pytest.approx(16.1329, abs=1e-4)
    assert t.loc["treatment:phase", "p"] == pytest.approx(0.006723, rel=1e-3)
    assert t.loc["hour", "ges"] == pytest.approx(0.182545, rel=1e-5)
    assert t.loc["treatment:gender:phase:hour", "F"] == pytest.approx(0.7359, abs=1e-4)
    # summary(afex): GG and HF epsilons and corrected p-values
    assert t.loc["hour", "GG_eps"] == pytest.approx(0.4602815, rel=1e-6)
    assert t.loc["hour", "HF_eps"] == pytest.approx(0.5592802, rel=1e-6)
    assert t.loc["treatment:phase", "p_GG"] == pytest.approx(1.269090e-02, rel=1e-5)
    assert t.loc["phase:hour", "p_HF"] == pytest.approx(3.296590e-01, rel=1e-5)
    m = {r.details["effect"]: r for r in rep.results if r.key == "mauchly"}
    # Mauchly's tests (car / afex): phase 0.74927 (p 0.27282), hour 0.06607 (0.00760), phase:hour 0.00478 (0.44939)
    assert m["phase"].statistic == pytest.approx(0.74927, abs=1e-5)
    assert m["hour"].p_value == pytest.approx(0.00760, abs=1e-5)
    assert m["phase:hour"].p_value == pytest.approx(0.44939, abs=1e-5)


def test_one_way_rm_anova_matches_afex_with_auto_correction():
    o = pd.read_csv(DATA / "obk_long.csv")
    d1 = o.groupby(["id", "phase"], as_index=False)["value"].mean()
    rep = pm.rm_anova(d1, "value", "phase", "id")
    # afex: F = 14.852, pes 0.49752, ges 0.17819, p = 3.286e-05; Mauchly 0.7047, p = 0.086304
    eff = [r for r in rep.results if r.key == "anova_term"][0]
    assert eff.statistic == pytest.approx(14.852, abs=1e-3)
    assert eff.p_value == pytest.approx(3.286e-05, rel=1e-3)
    assert eff.effect.value == pytest.approx(0.49752, abs=1e-5)
    assert eff.effects[0].value == pytest.approx(0.17819, abs=1e-5)
    assert rep.results[0].p_value == pytest.approx(0.086304, rel=1e-4)
    assert eff.details["correction"] == "none"
    gg = pm.rm_anova(d1, "value", "phase", "id", correction="gg")
    e2 = [r for r in gg.results if r.key == "anova_term"][0]
    assert e2.p_value == pytest.approx(0.0001890641, rel=1e-5)  # afex Pr(>F[GG])
    assert "Greenhouse-Geisser" in e2.verdict
    hf = pm.rm_anova(d1, "value", "phase", "id", correction="hf")
    assert [r for r in hf.results if r.key == "anova_term"][0].p_value == pytest.approx(0.000108913, rel=1e-5)


def test_rm_anova_errors_and_missing():
    o = pd.read_csv(DATA / "obk_long.csv")
    d1 = o.groupby(["id", "phase"], as_index=False)["value"].mean()
    with pytest.raises(ValueError, match="more than one value"):
        pm.rm_anova(o, "value", "phase", "id")
    with pytest.raises(ValueError, match="correction"):
        pm.rm_anova(d1, "value", "phase", "id", correction="x")
    short = d1.drop(index=d1.index[0])
    rep = pm.rm_anova(short, "value", "phase", "id")
    assert "left out" in rep.notes[0]


# --- MANOVA ----------------------------------------------------------------------------------


def test_manova_matches_r():
    iris = pd.read_csv(DATA / "iris.csv")
    cols = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
    rep = pm.manova(iris, cols, "Species", typ=1)
    # biotools::boxM(iris[, 1:4], iris$Species): chi-square 140.94, df 20
    assert rep.results[0].statistic == pytest.approx(140.94, abs=0.01)
    assert rep.results[0].details["df"] == 20
    tab = rep.results[1].table.set_index("statistic")
    # summary(manova(...), test = ...)
    assert tab.loc["Pillai", "value"] == pytest.approx(1.191899, rel=1e-6)
    assert tab.loc["Pillai", "F"] == pytest.approx(53.46649, rel=1e-6)
    assert tab.loc["Wilks", "F"] == pytest.approx(199.1453, rel=1e-6)
    assert tab.loc["Hotelling-Lawley", "df2"] == pytest.approx(286)
    assert tab.loc["Roy", "F"] == pytest.approx(1166.957, rel=1e-6)


def test_manova_type3_matches_car():
    w = pd.read_csv(DATA / "warp2.csv")
    rep = pm.manova(w, ["breaks", "y2"], ["wool", "tension"])
    tab = rep.results[-1].table.set_index("statistic")
    # car::Manova(type = 3), wool:tension
    assert tab.loc["Pillai", "p"] == pytest.approx(0.066097, rel=1e-4)
    assert tab.loc["Wilks", "F"] == pytest.approx(2.312900, rel=1e-6)
    assert tab.loc["Hotelling-Lawley", "F"] == pytest.approx(2.341209, rel=1e-6)
    assert tab.loc["Roy", "p"] == pytest.approx(0.016041, rel=1e-4)
    with pytest.raises(ValueError, match="at least 2 outcomes"):
        pm.manova(w, ["breaks"], "wool")
    with pytest.raises(ValueError, match="statistic"):
        pm.manova(w, ["breaks", "y2"], "wool", statistic="Lawley")


# --- assumption checks -----------------------------------------------------------------------


def test_levene_and_bartlett_match_r(warp):
    # car::leveneTest (center = median and mean); bartlett.test
    assert pm.levene(data=warp, y="breaks", group="tension").p_value == pytest.approx(0.06905, abs=1e-5)
    assert pm.levene(data=warp, y="breaks", group="tension", center="mean").p_value == pytest.approx(
        0.001574442, rel=1e-6
    )
    assert pm.bartlett(data=warp, y="breaks", group="tension").p_value == pytest.approx(0.007998038, rel=1e-6)
    with pytest.raises(ValueError, match="center"):
        pm.levene(X, Y, center="mode")


def test_group_assumptions_report(warp):
    rep = pm.group_assumptions(data=warp, y="breaks", group="tension")
    assert len(rep) == 4
    assert rep.results[-1].kind == "assumption"
    one = pm.group_assumptions(np.array(X) - 5)
    assert len(one) == 1
