"""Lab statistics, acceptance sampling, tolerance intervals and design of experiments (0.5.0 part h).

References: Bland & Altman (1986) PEFR data; Miller & Miller (2018) Example 5.6.1 calibration;
Grubbs (1969) critical values; Montgomery, *Introduction to Statistical Quality Control* (2019)
ch. 15 and *Design and Analysis of Experiments* (2019) Example 6.2, with R 4.3.3 ``lm``
(tests/reference/engineering_ops.R); tolerance factors from Krishnamoorthy & Mathew (2009) tables.
"""

from __future__ import annotations

import importlib.util
import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from plainmetrics import acceptance, doe, lab


def _draw(report, **kwargs):
    """Draw the chart when matplotlib is installed (the oldest-versions CI job has none)."""
    if importlib.util.find_spec("matplotlib") is None:
        return
    import matplotlib

    matplotlib.use("Agg")
    report.plot(**kwargs)


def _texts(rep) -> None:
    en, idn = rep.explain(language="en"), rep.explain(language="id")
    assert en and idn and en != idn
    assert rep.to_markdown(language="id")


# ---------------------------------------------------------------------------------------------
# Lab
# ---------------------------------------------------------------------------------------------

WRIGHT = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267, 478, 178, 423, 427]
MINI = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477, 259, 350, 451]


def test_bland_altman_matches_the_1986_paper():
    rep = lab.bland_altman(WRIGHT, MINI)
    assert rep.values["bias"] == pytest.approx(-2.1, abs=0.05)  # Bland & Altman (1986): -2.1
    assert rep.values["sd"] == pytest.approx(38.8, abs=0.05)  # 38.8
    assert rep.values["lower"] == pytest.approx(rep.values["bias"] - 1.959964 * rep.values["sd"])
    ok = lab.bland_altman(WRIGHT, MINI, limit=100)
    assert ok.results[0].problem is False
    bad = lab.bland_altman(WRIGHT, MINI, limit=20)
    assert bad.results[0].problem is True
    _texts(bad)
    _draw(rep)


def test_calibration_matches_miller_and_miller():
    rep = lab.calibration_curve(
        [0, 2, 4, 6, 8, 10, 12], [2.1, 5.0, 9.0, 12.6, 17.3, 21.0, 24.7], unknown=[2.9, 13.5, 23.0]
    )
    assert rep.values["slope"] == pytest.approx(1.93, abs=0.005)
    assert rep.values["intercept"] == pytest.approx(1.52, abs=0.005)
    u = rep.tables["unknowns"]
    assert u["concentration"].round(2).tolist() == [0.72, 6.21, 11.13]  # Example 5.6.1
    assert u["se"].round(2).tolist() == [0.26, 0.24, 0.26]
    assert rep.results[0].problem is False
    _texts(rep)
    _draw(rep)
    out = lab.calibration_curve([1, 2, 3, 4], [2, 4, 6.1, 8], unknown=20)
    assert "outside" in out.explain()
    curved = lab.calibration_curve([1, 2, 3, 4, 5, 6], [1, 4, 9, 16, 25, 36])
    assert curved.results[0].problem is True
    with pytest.raises(ValueError, match="2 different"):
        lab.calibration_curve([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError, match="slope 0"):
        lab.calibration_curve([1, 2, 3], [2, 2, 2])


def test_lod_loq():
    blanks = [0.1, 0.12, 0.09, 0.11, 0.1, 0.13]
    rep = lab.lod_loq(blanks=blanks)
    assert rep.values["lod"] == pytest.approx(np.mean(blanks) + 3 * np.std(blanks, ddof=1))
    cal = lab.lod_loq(concentration=[0, 2, 4, 6, 8, 10, 12], response=[2.1, 5.0, 9.0, 12.6, 17.3, 21.0, 24.7])
    assert cal.values["loq"] == pytest.approx(10 / 3.3 * cal.values["lod"])
    _texts(rep)
    with pytest.raises(ValueError, match="blanks"):
        lab.lod_loq()


def test_deming_and_passing_bablok():
    x = np.arange(1, 11.0)
    pb = lab.passing_bablok(x, 2 * x + 1)
    assert pb.values["slope"] == pytest.approx(2) and pb.values["intercept"] == pytest.approx(1)
    rng = np.random.default_rng(1)
    xx = np.linspace(1, 100, 40)
    yy = xx + rng.normal(0, 2, 40)
    dm = lab.deming_regression(xx, yy)
    # Orthogonal regression slope = direction of the first principal component.
    w, v = np.linalg.eigh(np.cov(xx, yy))
    assert dm.values["slope"] == pytest.approx(v[1, 1] / v[0, 1])
    lam = 4.0
    sxx, syy = np.var(xx) * 40, np.var(yy) * 40
    sxy = np.cov(xx, yy, bias=True)[0, 1] * 40
    b = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    assert lab.deming_regression(xx, yy, error_ratio=lam).values["slope"] == pytest.approx(b)
    assert dm.results[0].problem is False
    pb2 = lab.passing_bablok(xx, yy)
    assert pb2.values["slope_ci"][0] <= 1 <= pb2.values["slope_ci"][1]
    biased = lab.passing_bablok(xx, 1.2 * xx + rng.normal(0, 1, 40))
    assert biased.results[0].problem is True
    flat = lab.passing_bablok(xx[:8], rng.normal(0, 1, 8))
    assert "not clearly correlated" in " ".join(flat.explain().split())
    for r in (dm, pb2):
        _texts(r)
    with pytest.raises(ValueError, match="same number"):
        lab.deming_regression([1, 2, 3, 4], [1, 2, 3])
    with pytest.raises(ValueError, match="not related"):
        lab.deming_regression([1, 2, 3], [5, 5, 5])


def test_grubbs_recovery_uncertainty():
    g = lab.grubbs([2.1, 2.2, 2.0, 2.3, 2.15, 3.5])
    assert g.values["critical_G"] == pytest.approx(1.887, abs=1e-3)  # Grubbs table, n = 6, 5% two-sided
    assert g.values["suspect"] == 3.5 and g.results[0].problem is True
    n, G = 6, g.values["G"]
    t = np.sqrt(n * (n - 2) * G**2 / ((n - 1) ** 2 - n * G**2))
    assert g.values["p_value"] == pytest.approx(min(1, 2 * n * stats.t.sf(t, n - 2)))
    assert lab.grubbs([1.0, 1.1, 0.9, 1.05, 0.95]).results[0].problem is False
    _texts(g)
    with pytest.raises(ValueError, match="same"):
        lab.grubbs([1, 1, 1])
    rec = lab.recovery([9.8, 10.1, 9.6], 10)
    assert rec.values["mean_recovery"] == pytest.approx(98.3333, abs=1e-3)
    assert lab.recovery([5.0, 5.5], 10).results[0].problem is True
    _texts(rec)
    u = lab.uncertainty_budget(
        lambda m, v: m / v, {"m": 10, "v": 2}, {"m": 0.1, "v": 0.02}, monte_carlo=20_000
    )
    assert u.values["combined_uncertainty"] == pytest.approx(5 * np.sqrt(0.01**2 + 0.01**2), rel=1e-6)
    assert u.values["monte_carlo_uncertainty"] == pytest.approx(u.values["combined_uncertainty"], rel=0.03)
    # One technique: the same first-order GUM rule as pm.propagate(method="taylor").
    import plainmetrics as pm

    taylor = pm.propagate(
        lambda m, v: m / v, {"m": ("normal", 10, 0.1), "v": ("normal", 2, 0.02)}, method="taylor"
    )
    assert taylor.values["sd"] == pytest.approx(u.values["combined_uncertainty"], rel=1e-5)
    assert pm.uncertainty_budget is lab.uncertainty_budget
    curved = lab.uncertainty_budget(lambda x: x**2, {"x": 0.1}, {"x": 1.0}, monte_carlo=5000)
    assert "clearly different" in " ".join(curved.explain().split())
    _texts(u)
    with pytest.raises(ValueError, match="no value"):
        lab.uncertainty_budget(lambda a: a, {"a": 1}, {"b": 1})
    with pytest.raises(TypeError):
        lab.uncertainty_budget(1, {}, {})


# ---------------------------------------------------------------------------------------------
# Acceptance sampling and tolerance intervals
# ---------------------------------------------------------------------------------------------


def test_single_and_double_plans_match_montgomery():
    rep = acceptance.sampling_plan(89, 2, aql=0.01, ltpd=0.05)
    assert rep.values["p_accept_aql"] == pytest.approx(0.9397, abs=1e-4)  # Montgomery sec. 15.2.2
    assert rep.values["consumer_risk"] == pytest.approx(stats.binom.cdf(2, 89, 0.05))
    lot = acceptance.sampling_plan(89, 2, lot_size=10_000)
    oc = lot.tables["oc"]
    assert oc["aoq"].max() == pytest.approx(lot.values["aoql"])
    p = oc["defective_share"].to_numpy()
    assert oc["ati"].to_numpy() == pytest.approx(89 + (1 - oc["p_accept"].to_numpy()) * (10_000 - 89))
    assert lot.tables["oc"]["p_accept"].iloc[2] == pytest.approx(
        stats.hypergeom.cdf(2, 10_000, round(p[2] * 10_000), 89)
    )
    dbl = acceptance.sampling_plan(50, 1, n2=100, c2=3, ltpd=0.05)
    assert dbl.values["p_accept_ltpd"] == pytest.approx(0.290, abs=5e-4)  # Montgomery double-plan example
    for r in (rep, lot, dbl):
        _texts(r)
        _draw(r)
    with pytest.raises(ValueError, match="smaller than n"):
        acceptance.sampling_plan(5, 5)
    with pytest.raises(ValueError, match="whole number"):
        acceptance.sampling_plan(0, 0)


def test_find_sampling_plan():
    rep = acceptance.find_sampling_plan(0.01, 0.05)
    n, c = rep.values["n"], rep.values["c"]
    assert stats.binom.cdf(c, n, 0.01) >= 0.95 and stats.binom.cdf(c, n, 0.05) <= 0.10
    smaller = [
        (nn, cc)
        for cc in range(c + 1)
        for nn in range(cc + 1, n)
        if stats.binom.cdf(cc, nn, 0.01) >= 0.95 and stats.binom.cdf(cc, nn, 0.05) <= 0.10
    ]
    assert not smaller
    _texts(rep)
    with pytest.raises(ValueError, match="smaller than ltpd"):
        acceptance.find_sampling_plan(0.05, 0.01)
    with pytest.raises(ValueError, match="No plan"):
        acceptance.find_sampling_plan(0.01, 0.011, max_n=50)


def test_tolerance_intervals():
    x = np.random.default_rng(1).normal(10, 1, 10)
    one = acceptance.tolerance_interval(x, sides=1)
    assert one.values["k"] == pytest.approx(2.911, abs=1e-3)  # exact one-sided factor, n = 10, 95/95
    two = acceptance.tolerance_interval(x)
    assert two.values["k"] == pytest.approx(3.382, abs=2e-3)  # Howe (1969); exact table value 3.379
    assert two.values["lower"] == pytest.approx(x.mean() - two.values["k"] * x.std(ddof=1))
    np_rep = acceptance.tolerance_interval(np.arange(100.0), method="nonparametric")
    assert np_rep.values["achieved_confidence"] == pytest.approx(1 - 100 * 0.95**99 + 99 * 0.95**100)
    short = acceptance.tolerance_interval(np.arange(20.0), method="nonparametric")
    assert "93 values" in short.explain()
    acceptance.tolerance_interval(np.arange(20.0), method="nonparametric", sides=1)
    for r in (one, two, short):
        _texts(r)
    with pytest.raises(ValueError, match="sides"):
        acceptance.tolerance_interval(x, sides=3)


# ---------------------------------------------------------------------------------------------
# Design of experiments
# ---------------------------------------------------------------------------------------------

FILTRATION = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96]  # Montgomery Example 6.2


def test_factorial_designs():
    full = doe.factorial_design(3, randomize=False)
    d = full.tables["design"]
    assert len(d) == 8 and d[["A_coded", "B_coded", "C_coded"]].abs().eq(1).all().all()
    assert d["A_coded"].tolist() == [-1, 1, -1, 1, -1, 1, -1, 1]  # standard (Yates) order
    half = doe.factorial_design(4, generators={"D": "ABC"})
    assert half.values["resolution"] == 4 and half.values["defining_relation"] == ["ABCD"]
    assert half.values["aliases"]["A"] == ["BCD"] and half.values["aliases"]["AB"] == ["CD"]
    hd = half.tables["design"]
    assert (hd["D_coded"] == hd["A_coded"] * hd["B_coded"] * hd["C_coded"]).all()
    q = doe.factorial_design(5, generators={"D": "AB", "E": "AC"})
    assert q.values["resolution"] == 3 and q.values["defining_relation"] == ["ABD", "ACE", "BCDE"]
    real = doe.factorial_design({"temp": (150, 170), "time": (30, 50)}, replicates=2, center_points=3, seed=1)
    rd = real.tables["design"]
    assert len(rd) == 11 and set(rd["temp"]) == {150, 160, 170}
    assert sorted(rd["run_order"]) == list(range(1, 12))
    v = doe.factorial_design(6, generators={"E": "ABC", "F": "BCD"})
    assert v.values["resolution"] == 4
    named = doe.factorial_design(["x", "y", "z", "w"], generators={"D": "ABC"})
    assert "Letters" in named.explain()
    for r in (full, half, q, real):
        _texts(r)
    with pytest.raises(ValueError, match="not valid"):
        doe.factorial_design(3, generators={"D": "AB"})
    with pytest.raises(ValueError, match="base factors"):
        doe.factorial_design(4, generators={"C": "AB", "D": "AC"})
    with pytest.raises(ValueError, match="two different"):
        doe.factorial_design({"a": (1, 1), "b": (0, 1)})
    with pytest.raises(ValueError, match="replicates"):
        doe.factorial_design(2, replicates=0)
    with pytest.raises(ValueError, match="center_points"):
        doe.factorial_design(2, center_points=-1)
    with pytest.raises(ValueError, match="at least 2"):
        doe.factorial_design(["a"])


def test_plackett_burman_ccd_bbd():
    pb = doe.plackett_burman(11)
    cod = pb.tables["design"][[f"{c}_coded" for c in pb.values["factors"]]].to_numpy()
    assert cod.shape == (12, 11)
    assert cod.T @ cod == pytest.approx(12 * np.eye(11))  # orthogonal columns
    assert doe.plackett_burman(6).values["runs"] == 8
    assert doe.plackett_burman(15).values["runs"] == 16
    _texts(pb)
    with pytest.raises(ValueError, match="cannot hold"):
        doe.plackett_burman(9, runs=8)
    with pytest.raises(ValueError, match="4, 8, 12"):
        doe.plackett_burman(3, runs=20)
    ccd = doe.central_composite({"temp": (150, 170), "time": (30, 50)})
    assert ccd.values["alpha"] == pytest.approx(np.sqrt(2))
    assert ccd.tables["design"]["point_type"].value_counts().to_dict() == {
        "centre": 5,
        "factorial": 4,
        "axial": 4,
    }
    assert doe.central_composite(3, alpha="face").values["alpha"] == 1
    assert doe.central_composite(2, alpha=1.5).values["alpha"] == 1.5
    bbd = doe.box_behnken(3)
    assert bbd.values["runs"] == 15
    for r in (ccd, bbd):
        _texts(r)
    with pytest.raises(ValueError, match="3 to 7"):
        doe.box_behnken(2)
    with pytest.raises(ValueError, match="positive"):
        doe.central_composite(2, alpha=-1)


def test_analyze_factorial_matches_montgomery_and_r():
    design = doe.factorial_design(4, randomize=False).tables["design"][["A", "B", "C", "D"]]
    data = design.assign(y=FILTRATION)
    full = doe.analyze_factorial(data, "y", ["A", "B", "C", "D"], max_order=4)
    e = full.values["effects"]
    # Montgomery (2019) Example 6.2
    assert (
        e["A"] == pytest.approx(21.625) and e["C"] == pytest.approx(9.875) and e["D"] == pytest.approx(14.625)
    )
    assert e["A:C"] == pytest.approx(-18.125) and e["A:D"] == pytest.approx(16.625)
    assert full.values["method"] == "lenth"
    eff = np.array(list(e.values()))
    s0 = 1.5 * np.median(np.abs(eff))
    pse = 1.5 * np.median(np.abs(eff)[np.abs(eff) < 2.5 * s0])
    assert full.values["pse"] == pytest.approx(pse)
    assert set(full.values["significant"]) >= {"A", "A:C", "A:D", "D", "C"}
    _texts(full)
    _draw(full)
    two = doe.analyze_factorial(data, "y", ["A", "B", "C", "D"])
    tab = two.tables["effects"].set_index("term")
    # R: summary(lm(y ~ (A + B + C + D)^2))
    assert tab.loc["A", "coefficient"] == pytest.approx(10.8125)
    assert tab.loc["A", "t"] == pytest.approx(8.554299452, rel=1e-8)
    assert tab.loc["B", "p_value"] == pytest.approx(0.2712968510288, rel=1e-8)
    assert tab.loc["A:B", "effect"] == pytest.approx(0.125)
    real = data.assign(A=data["A"] * 10 + 100)
    assert doe.analyze_factorial(real, "y", ["A", "B", "C", "D"]).values["effects"]["A"] == pytest.approx(
        21.625
    )
    cp = pd.concat(
        [data, pd.DataFrame({"A": [0.0] * 3, "B": 0.0, "C": 0.0, "D": 0.0, "y": [40.0, 41, 39]})],
        ignore_index=True,
    )
    curv = doe.analyze_factorial(cp, "y", ["A", "B", "C", "D"])
    assert curv.values["curvature"] == pytest.approx(np.mean(FILTRATION) - 40)
    assert "curvature" in curv.explain()
    half = doe.factorial_design(4, generators={"D": "ABC"}, randomize=False).tables["design"][
        ["A", "B", "C", "D"]
    ]
    aliased = doe.analyze_factorial(half.assign(y=np.arange(8.0)), "y", ["A", "B", "C", "D"])
    assert len(aliased.tables["effects"]) == 7  # aliased two-factor interactions dropped
    with pytest.raises(KeyError):
        doe.analyze_factorial(data, "z", ["A"])
    with pytest.raises(ValueError, match="max_order"):
        doe.analyze_factorial(data, "y", ["A"], max_order=3)
    with pytest.raises(ValueError, match="one level"):
        doe.analyze_factorial(data.assign(B=1), "y", ["A", "B"])
    with pytest.raises(ValueError, match="numeric levels"):
        doe.analyze_factorial(data.assign(B="hi"), "y", ["A", "B"])
    with pytest.raises(ValueError, match="non-numeric"):
        doe.analyze_factorial(data.assign(y="x"), "y", ["A"])
    with pytest.raises(TypeError):
        doe.analyze_factorial([1], "y", ["A"])
    with pytest.raises(ValueError, match="at least one factor"):
        doe.analyze_factorial(data, "y", [])


def test_response_surface():
    ccd = doe.central_composite({"temp": (150, 170), "time": (30, 50)}).tables["design"]
    t, m = ccd["temp_coded"].to_numpy(), ccd["time_coded"].to_numpy()
    y = 80 - 2 * t**2 - 3 * m**2 + 0.5 * t * m + 1.0 * t - 1.0 * m
    rep = doe.response_surface(ccd.assign(y=y), "y", ["temp", "time"])
    B = np.array([[-2, 0.25], [0.25, -3]])
    xs = -0.5 * np.linalg.solve(B, np.array([1.0, -1.0]))  # on the design's scale (factorial points at +/-1)
    assert rep.values["stationary_point"]["temp"] == pytest.approx(160 + 10 * xs[0])
    assert rep.values["stationary_point"]["time"] == pytest.approx(40 + 10 * xs[1])
    assert rep.values["predicted"] == pytest.approx(
        80 - 2 * xs[0] ** 2 - 3 * xs[1] ** 2 + 0.5 * xs[0] * xs[1] + xs[0] - xs[1]
    )
    assert rep.values["kind"] == "maximum"
    # The analysis codes the smallest and largest level as -1 and +1 (axial points here), a factor sqrt(2).
    assert rep.values["eigenvalues"] == pytest.approx(sorted(2 * np.linalg.eigvalsh(B)))
    _texts(rep)
    sad = doe.response_surface(ccd.assign(y=t**2 - m**2), "y", ["temp", "time"], goal="min")
    assert sad.values["kind"] == "saddle point" and "steepest ascent" in " ".join(sad.explain().split())
    assert (
        doe.response_surface(ccd.assign(y=t**2 + m**2), "y", ["temp", "time"], goal="min").values["kind"]
        == "minimum"
    )
    fact = doe.factorial_design(2, randomize=False).tables["design"][["A", "B"]].assign(y=[1.0, 2, 3, 4])
    with pytest.raises(ValueError, match="second-order"):
        doe.response_surface(fact, "y", ["A", "B"])


def test_design_orthogonality_property():
    for k in range(2, 7):
        d = doe.factorial_design(k, randomize=False).tables["design"]
        X = d[[f"{c}_coded" for c in "ABCDEFG"[:k]]].to_numpy()
        for i, j in itertools.combinations(range(k), 2):
            assert X[:, i] @ X[:, j] == 0
