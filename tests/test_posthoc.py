"""Post-hoc tests (0.4.0).

References: R 4.3 (TukeyHSD, pairwise.t.test, pairwise.wilcox.test,
pairwise.prop.test, p.adjust), rstatix 0.7 (games_howell_test, dunn_test,
pairwise_mcnemar_test), mutoss 0.1 (snk, regwq), multcomp 1.4 (Dunnett),
mvtnorm 1.2 (studentized maximum modulus), and scikit-posthocs 0.20, a port
of R's PMCMRplus (Scheffe, Tamhane, Duncan, Conover, Nemenyi, DSCF, van der
Waerden and the Friedman/Quade post-hoc tests). Duncan's critical ranges are
checked against Harter's (1960) corrected table.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import plainmetrics as pm
from plainmetrics.posthoc import smm_cdf, smm_quantile

DATA = Path(__file__).parent / "data"


@pytest.fixture
def d():
    return pd.read_csv(DATA / "ph.csv")


def _p(d, method, **kw):
    return pm.posthoc(data=d, y="y", group="g", method=method, **kw).table


def test_tukey_matches_r(d):
    t = _p(d, "tukey")
    # TukeyHSD(aov(y ~ g)): p adj and intervals (R reports the second minus the first)
    assert t["p_adj"].to_numpy() == pytest.approx(
        [5.484903e-05, 0.2803293, 7.701507e-03, 6.698022e-03, 1.393458e-08, 8.450467e-05], rel=1e-4
    )
    assert -t.loc[0, "ci_high"] == pytest.approx(2.9914343, rel=1e-6)
    assert -t.loc[0, "ci_low"] == pytest.approx(9.0085657, rel=1e-6)


@pytest.mark.parametrize(
    "method,expected",
    [
        ("lsd", [9.7383514e-06, 0.077966668, 0.0015047387, 0.0013018608, 2.3862683e-09, 1.506612e-05]),
        ("bonferroni", [5.8430109e-05, 0.46780001, 0.009028432, 0.0078111648, 1.431761e-08, 9.0396723e-05]),
        ("holm", [4.8691757e-05, 0.077966668, 0.0039055824, 0.0039055824, 1.431761e-08, 6.0264482e-05]),
        ("hochberg", [4.8691757e-05, 0.077966668, 0.0030094773, 0.0030094773, 1.431761e-08, 6.0264482e-05]),
        ("hommel", [3.8953406e-05, 0.077966668, 0.0030094773, 0.0026037216, 1.431761e-08, 6.0264482e-05]),
        ("BH", [2.9215054e-05, 0.077966668, 0.0018056864, 0.0018056864, 1.431761e-08, 3.0132241e-05]),
        ("BY", [7.1576883e-05, 0.19101834, 0.0044239317, 0.0044239317, 3.5078144e-08, 7.382399e-05]),
    ],
)
def test_pairwise_t_adjustments_match_r(d, method, expected):
    # pairwise.t.test(y, g, p.adjust.method = ...): pairs A-B, A-C, A-D, B-C, B-D, C-D
    assert _p(d, method)["p_adj"].to_numpy() == pytest.approx(expected, rel=1e-6)


def test_p_adjust_matches_r_and_checks_input():
    p = [0.01, 0.04, 0.03, 0.005, 0.2]
    # p.adjust(p, method) in R
    assert pm.p_adjust(p, "hommel") == pytest.approx([0.04, 0.08, 0.06, 0.025, 0.2])
    assert pm.p_adjust(p, "hochberg") == pytest.approx([0.04, 0.08, 0.08, 0.025, 0.2])
    assert pm.p_adjust(p, "BY") == pytest.approx(
        [0.05708333, 0.1141667, 0.1141667, 0.05708333, 0.4566667], rel=1e-6
    )
    assert pm.p_adjust(p, "holm") == pytest.approx([0.04, 0.09, 0.09, 0.025, 0.2])
    assert pm.p_adjust(p, "fdr") == pytest.approx([0.025, 0.05, 0.05, 0.025, 0.2])
    assert pm.p_adjust(p, "none") == pytest.approx(p)
    assert pm.p_adjust(p, "sidak")[3] == pytest.approx(1 - 0.995**5)
    assert np.isnan(pm.p_adjust([0.1, np.nan])[1])
    with pytest.raises(ValueError, match="method"):
        pm.p_adjust(p, "magic")
    with pytest.raises(ValueError, match="between 0 and 1"):
        pm.p_adjust([1.5])


def test_games_howell_matches_rstatix(d):
    t = _p(d, "games-howell")
    # rstatix::games_howell_test: conf.low/high and p.adj (rounded by rstatix to 3 significant digits)
    assert -t.loc[0, "ci_high"] == pytest.approx(2.570895, rel=1e-6)
    assert t.loc[3, "ci_low"] == pytest.approx(1.0224580, rel=1e-6)
    assert t["p_adj"].to_numpy() == pytest.approx(
        [1.00e-03, 0.326, 0.028, 0.0100, 5.73e-06, 2.09e-04], rel=0.15
    )


def test_dunn_and_pairwise_wilcoxon_match_r(d):
    t = _p(d, "dunn")
    # rstatix::dunn_test(p.adjust.method = "holm")
    assert t["statistic"].abs().to_numpy() == pytest.approx(
        [2.705893, 1.060813, 1.907311, 1.639847, 4.531169, 2.928468], rel=1e-6
    )
    assert t["p_adj"].to_numpy() == pytest.approx(
        [2.724839e-02, 0.2887751, 0.1694411, 0.2020740, 3.519493e-05, 1.703185e-02], rel=1e-6
    )
    # pairwise.wilcox.test(exact = FALSE, p.adjust.method = "holm")
    assert _p(d, "mann-whitney")["p_adj"].to_numpy() == pytest.approx(
        [0.01181327, 0.14510568, 0.023876176, 0.023876176, 0.0087806627, 0.0072222503], rel=1e-6
    )


def test_stepwise_range_tests_match_mutoss(d):
    snk = _p(d, "snk")
    # mutoss::snk: statistics 12.5531 (B-D), 5.0965 (B-C); adjusted p 0.078 (C-A), 0.0015 (A-D), 0.0013 (B-C)
    assert snk.loc[4, "statistic"] == pytest.approx(12.5531, abs=1e-4)
    assert snk.loc[[1, 2, 3], "p_adj"].to_numpy() == pytest.approx([0.078, 0.0015, 0.0013], abs=5e-5)
    regwq = _p(d, "regwq")
    # mutoss::regwq rejects every pair except C-A
    assert list(regwq["p_adj"] < 0.05) == [True, False, True, True, True, True]
    # REGWQ level for a span of 2 out of 4 means: 1 - (1 - 0.078) ** (4 / 2)
    assert regwq.loc[1, "p_adj"] == pytest.approx(1 - (1 - 0.07796667) ** 2, rel=1e-5)


def test_duncan_matches_table_and_pmcmrplus(d):
    # Harter (1960) corrected Duncan ranges, alpha = 0.05: df 10 and infinity
    q = [stats.studentized_range.ppf(0.95 ** (p - 1), p, 10) for p in (2, 3, 4, 5)]
    assert q == pytest.approx([3.151, 3.293, 3.376, 3.430], abs=5e-4)
    qi = [stats.studentized_range.ppf(0.95 ** (p - 1), p, 1e6) for p in (2, 3, 4, 5)]
    assert qi == pytest.approx([2.772, 2.918, 3.017, 3.089], abs=5e-4)
    # scikit-posthocs posthoc_duncan (PMCMRplus::duncanTest, harmonic mean n)
    assert _p(d, "duncan")["p_adj"].to_numpy()[:3] == pytest.approx(
        [8.717611e-06, 0.08056150, 0.002809746], rel=1e-6
    )


@pytest.mark.parametrize(
    "method,expected",
    [
        ("scheffe", [0.0001492319, 0.3581063, 0.01510736]),  # scikit-posthocs posthoc_scheffe
        ("tamhane", [0.001346893, 0.4655058, 0.03697667]),  # scikit-posthocs posthoc_tamhane
        ("conover", [7.293054e-05, 0.05045271, 0.003147501]),  # posthoc_conover(p_adjust = "holm")
        ("nemenyi", [0.03504902, 0.7149830, 0.2268533]),  # posthoc_nemenyi(dist = "tukey")
        ("dscf", [0.01276983, 0.4282118, 0.05086575]),  # posthoc_dscf
        ("van-der-waerden", [9.665956e-05, 0.09907960, 0.004136038]),  # posthoc_vanwaerden(p_adjust = "holm")
    ],
)
def test_pmcmrplus_ports_match(d, method, expected):
    assert _p(d, method)["p_adj"].to_numpy()[:3] == pytest.approx(expected, rel=1e-6)


def test_studentized_maximum_modulus_matches_mvtnorm():
    # mvtnorm::qmvt(0.95, tail = "both.tails", corr = diag(6), df = 26) = 2.8330891 (Genz, error about 1e-3)
    assert smm_quantile(0.95, 6, 26) == pytest.approx(2.8330891, abs=1e-3)
    # mvtnorm::pmvt(lower = rep(-2.5, 6), upper = rep(2.5, 6), corr = diag(6), df = 26) = 0.89530365
    assert smm_cdf(2.5, 6, 26) == pytest.approx(0.89530365, abs=2e-4)
    assert smm_cdf(2.0, 3, np.inf) == pytest.approx((2 * stats.norm.cdf(2.0) - 1) ** 3)
    assert smm_cdf(-1, 3, 10) == 0.0


def test_gt2_gabriel_t3(d):
    gt2, gab, t3 = _p(d, "gt2"), _p(d, "gabriel"), _p(d, "dunnett-t3")
    assert ((gt2["p_adj"] >= 0) & (gt2["p_adj"] <= 1)).all()
    # Dunnett's T3: scikit-posthocs (PMCMRplus, randomized mvtnorm) 0.001286, 0.4250, 0.03546
    assert t3["p_adj"].to_numpy()[:3] == pytest.approx([0.001286, 0.4250, 0.03546], abs=2e-3)
    # With equal group sizes Gabriel equals GT2
    eq = pd.DataFrame({"g": list("AAAABBBBCCCC"), "y": [1, 2, 3, 4, 3, 4, 5, 6, 6, 7, 8, 9.5]})
    a = pm.posthoc(data=eq, y="y", group="g", method="gt2").table["p_adj"]
    b = pm.posthoc(data=eq, y="y", group="g", method="gabriel").table["p_adj"]
    assert a.to_numpy() == pytest.approx(b.to_numpy())
    assert gab["ci_low"].notna().all()


def test_dunnett_matches_multcomp(d):
    t = _p(d, "dunnett", control="A")
    # multcomp::glht(mcp(g = "Dunnett")): t = 5.4710, 1.8350, -3.5471; p (randomized, error about 1e-3)
    assert t["statistic"].to_numpy() == pytest.approx([5.4710187, 1.8350354, -3.5470734], rel=1e-6)
    assert t["p_adj"].to_numpy() == pytest.approx([2.18e-05, 0.18793, 0.00414], abs=1.5e-3)
    assert t.loc[0, "ci_low"] == pytest.approx(3.2595978, abs=5e-3)
    with pytest.raises(ValueError, match="control"):
        _p(d, "dunnett")
    with pytest.raises(ValueError, match="not one of the groups"):
        _p(d, "dunnett", control="Z")
    g = _p(d, "dunnett", control="A", alternative="greater")
    assert (g["p_adj"] <= 1).all()


def test_dunn_against_control(d):
    t = _p(d, "dunn-control", control="A", p_adjust_method="bonferroni")
    # rstatix::dunn_test raw p for A-B, A-C, A-D, times 3
    assert t["p_adj"].to_numpy() == pytest.approx(
        np.minimum(1, 3 * np.array([6.812099e-03, 0.2887751, 5.648036e-02])), rel=1e-6
    )


def test_welch_t_pairs(d):
    t = _p(d, "welch-t", p_adjust_method="holm")
    assert "p_raw" in t and (t["p_adj"] >= t["p_raw"]).all()


def test_blocked_posthoc_matches_references():
    rt = pd.read_csv(DATA / "rt.csv")
    ref = {
        "nemenyi": [0.637427, 0.00441, 0.061371],  # posthoc_nemenyi_friedman
        "conover": [0.301209, 0.002074, 0.024566],  # posthoc_conover_friedman(p_adjust = "holm")
        "siegel": [0.365712, 0.004639, 0.047477],  # posthoc_siegel_friedman(p_adjust = "holm")
        "miller": [0.664254, 0.006662, 0.077551],  # posthoc_miller_friedman
        "quade": [0.165685, 0.00177, 0.052184],  # posthoc_quade(p_adjust = "holm")
        "wilcoxon": [
            0.366521,
            0.029263685,
            0.0057853929,
        ],  # pairwise.wilcox.test(paired = TRUE, exact = FALSE)
        "paired-t": [0.73248133, 0.028415331, 0.0020263207],  # pairwise.t.test(paired = TRUE)
    }
    for method, expected in ref.items():
        got = pm.posthoc_blocks(rt, method=method).table["p_adj"].to_numpy()
        assert got == pytest.approx(expected, abs=1e-6), method
    with pytest.raises(ValueError, match="method"):
        pm.posthoc_blocks(rt, method="tukey")


def test_cochran_and_proportion_posthoc_match_r():
    y = [
        1,
        1,
        0,
        1,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        1,
        1,
        1,
        1,
        1,
    ]
    cq = pd.DataFrame({"A": y[:12], "B": y[12:24], "C": y[24:]})
    t = pm.posthoc_cochran(cq, p_adjust_method="bonferroni").table
    # rstatix::pairwise_mcnemar_test (Bonferroni): p 0.0736, 0.48, 0.0233; p.adj 0.221, 1, 0.0699
    assert t["p_raw"].to_numpy() == pytest.approx([0.0736, 0.48, 0.0233], abs=5e-4)
    assert t["p_adj"].to_numpy() == pytest.approx([0.221, 1.0, 0.0699], abs=5e-4)
    # pairwise.prop.test(c(15, 25, 30), rep(50, 3)): 0.13238516, 0.01467393, 0.4213795
    z = pm.posthoc_proportions([15, 25, 30], [50, 50, 50], method="z-test").table
    assert z["p_adj"].to_numpy() == pytest.approx([0.13238516, 0.01467393, 0.4213795], rel=1e-6)
    m = pm.posthoc_proportions([15, 25, 30], [50, 50, 50], names=["a", "b", "c"])
    assert m.table.loc[1, "critical_range"] == pytest.approx(
        np.sqrt(stats.chi2.ppf(0.95, 2)) * np.sqrt(0.3 * 0.7 / 50 + 0.6 * 0.4 / 50)
    )
    with pytest.raises(ValueError):
        pm.posthoc_proportions([5, 60], [50, 50])


def test_posthoc_output_and_errors(d):
    r = pm.posthoc(data=d, y="y", group="g")
    assert r.mark == "[sig]" and "pairs differ" in r.verdict
    assert "Tabel" in r.explain(language="id")
    assert "| group1 |" in r.to_markdown()
    assert r.to_dict()["table"][0]["group1"] == "A"
    with pytest.raises(ValueError, match="Unknown method"):
        _p(d, "magic")
    with pytest.raises(ValueError, match="One-sided"):
        _p(d, "tukey", alternative="greater")
