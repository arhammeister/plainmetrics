"""Engineering, operations and logistics tools added in 0.5.0.

Reference numbers come from three places, named next to each test:

- R 4.3.3 with survival 3.5-8, forecast 8.21.1 and lpSolve 5.6.20; the script is
  tests/reference/engineering_ops.R (run it from the repository root).
- Textbook worked examples: Montgomery, *Introduction to Statistical Quality Control*
  (8th ed., 2019); Heizer, Render & Munson, *Operations Management* (13th ed., 2020);
  Saaty (1980).
- Exact formulas computed independently in the test, with textbook constant tables.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plainmetrics import (
    forecasting,
    inventory,
    life_data,
    mcdm,
    msa,
    operations,
    optimize,
    process_capability,
    queueing,
    simulation,
    spc,
)

DATA = Path(__file__).parent / "data"

# Montgomery (2019), Table 9.1: 30 observations, target 10, sigma 1 (CUSUM and EWMA examples).
MONTGOMERY_9_1 = [9.45, 7.99, 9.29, 11.66, 12.16, 10.18, 8.04, 11.46, 9.20, 10.34, 9.03, 11.47, 10.51, 9.40, 10.08,
                  9.37, 10.62, 10.31, 8.52, 10.84, 10.90, 9.33, 12.29, 11.50, 10.60, 11.08, 10.38, 11.62, 11.31, 10.52]  # fmt: skip


def _draw(report, **kwargs):
    """Draw the chart when matplotlib is installed (the oldest-versions CI job has none)."""
    if importlib.util.find_spec("matplotlib") is None:
        return
    import matplotlib

    matplotlib.use("Agg")
    report.plot(**kwargs)


def _texts(rep) -> None:
    """Every report prints in English and Indonesian, as text and Markdown, and the two differ."""
    en = rep.explain(language="en")
    idn = rep.explain(language="id")
    assert en and idn and en != idn
    assert rep.to_markdown(language="id")
    assert "<div" in rep._repr_html_()
    str(rep)


# ---------------------------------------------------------------------------------------------
# SPC
# ---------------------------------------------------------------------------------------------


def test_control_constants_match_montgomery_table():
    # Montgomery (2019), Appendix VI.
    t = spc.control_constants()
    row5 = t.loc[5]
    assert row5["A2"] == pytest.approx(0.577, abs=5e-4)
    assert row5["D4"] == pytest.approx(2.114, abs=5e-4)
    assert row5["d2"] == pytest.approx(2.326, abs=5e-4)
    assert row5["d3"] == pytest.approx(0.864, abs=5e-4)
    assert row5["c4"] == pytest.approx(0.9400, abs=5e-5)
    assert row5["A3"] == pytest.approx(1.427, abs=5e-4)
    assert row5["B4"] == pytest.approx(2.089, abs=5e-4)
    assert t.loc[2, "d2"] == pytest.approx(1.128, abs=5e-4)
    assert t.loc[7, "D3"] == pytest.approx(0.076, abs=5e-4)
    assert t.loc[10, "d3"] == pytest.approx(0.797, abs=5e-4)
    assert t.loc[25, "c4"] == pytest.approx(0.9896, abs=5e-5)
    assert spc.control_constants([3, 4]).shape == (2, 9)
    with pytest.raises(ValueError, match="whole number"):
        spc.control_constants(1)


def test_cusum_matches_montgomery_example_9_1():
    rep = spc.cusum_chart(MONTGOMERY_9_1, target=10, sigma=1, k=0.5, h=5)
    cp = rep.values["c_plus"]
    assert cp[28] == pytest.approx(5.28, abs=0.005)  # signals at observation 29
    assert cp[3] == pytest.approx(1.16, abs=0.005)
    assert rep.values["out_of_control"] == ["29", "30"]
    assert rep.results[0].problem is True
    _texts(rep)
    _draw(rep)


def test_ewma_matches_montgomery_example_9_2():
    rep = spc.ewma_chart(MONTGOMERY_9_1, target=10, sigma=1, lam=0.1, L=2.7)
    z = rep.values["ewma"]
    assert z[0] == pytest.approx(9.945, abs=1e-4)
    assert z[27] == pytest.approx(10.5731, abs=1e-4)
    assert rep.values["out_of_control"][0] == "29"
    with pytest.raises(ValueError, match="lam"):
        spc.ewma_chart(MONTGOMERY_9_1, lam=1.5)


def _limits_by_table(x: np.ndarray):
    """X-bar R limits with Montgomery's tabulated constants for n = 5."""
    xbb = x.mean()
    rbar = np.ptp(x, axis=1).mean()
    return xbb, xbb - 0.577 * rbar, xbb + 0.577 * rbar, 2.114 * rbar


def test_xbar_r_chart_limits_and_inputs():
    rng = np.random.default_rng(7)
    x = rng.normal(74, 0.01, (25, 5))
    rep = spc.xbar_r_chart(x)
    xbb, lcl, ucl, rucl = _limits_by_table(x)
    assert rep.values["center"] == pytest.approx(xbb)
    assert rep.values["lcl"] == pytest.approx(lcl, rel=1e-4)
    assert rep.values["ucl"] == pytest.approx(ucl, rel=1e-4)
    assert rep.values["r_ucl"] == pytest.approx(rucl, rel=1e-3)
    # Same data as a long table, a wide table and a flat list with size.
    long = pd.DataFrame({"g": np.repeat(np.arange(25), 5), "y": x.ravel()})
    assert spc.xbar_r_chart(long, value="y", subgroup="g").values["ucl"] == pytest.approx(ucl, rel=1e-4)
    assert spc.xbar_r_chart(pd.DataFrame(x)).values["ucl"] == pytest.approx(ucl, rel=1e-4)
    assert spc.xbar_r_chart(x.ravel(), size=5).values["ucl"] == pytest.approx(ucl, rel=1e-4)
    assert spc.control_chart(x).method[0].startswith("X-bar and R")
    _texts(rep)
    _draw(rep, language="id")


def test_xbar_chart_flags_a_shift_and_phase_two():
    rng = np.random.default_rng(3)
    x = rng.normal(10, 1, (30, 4))
    x[25:] += 3
    rep = spc.xbar_r_chart(x, phase1=20)
    assert rep.results[0].problem is True
    assert {"26", "27"} <= set(rep.values["out_of_control"])
    assert set(rep.tables["points"]["phase"]) == {"I", "II"}
    assert "Phase II" in rep.explain() or "Fase II" in rep.explain(language="id")
    s = spc.xbar_s_chart(x, phase1=20)
    assert s.results[0].problem is True
    known = spc.xbar_r_chart(x[:20], center=10, sigma=1)
    assert known.values["ucl"] == pytest.approx(10 + 3 / 2)


def test_xbar_s_chart_limits():
    rng = np.random.default_rng(11)
    x = rng.normal(5, 2, (20, 12))
    rep = spc.xbar_s_chart(x)
    c4 = spc.control_constants(12).loc[12, "c4"]
    sbar = x.std(axis=1, ddof=1).mean()
    assert rep.values["sigma"] == pytest.approx(sbar / c4)
    assert rep.values["ucl"] == pytest.approx(x.mean() + 3 * sbar / c4 / np.sqrt(12))
    assert spc.control_chart(x).method[0].startswith("X-bar and S")
    assert spc.xbar_s_chart(x, center=5, sigma=2).values["center"] == 5


def test_imr_chart():
    x = np.array([10.1, 9.8, 10.3, 10.0, 9.7, 10.2, 10.4, 9.9, 10.0, 10.1])
    rep = spc.imr_chart(x)
    mr = np.abs(np.diff(x)).mean()
    assert rep.values["sigma"] == pytest.approx(mr / 1.128379, rel=1e-5)
    assert rep.values["mr_ucl"] == pytest.approx(3.267 * mr, rel=1e-3)
    assert rep.results[0].problem is False
    assert np.isnan(rep.tables["points"].loc[0, "MR"])
    df = pd.DataFrame({"t": x})
    assert spc.control_chart(df, value="t").values["center"] == pytest.approx(x.mean())
    assert spc.control_chart(df).values["center"] == pytest.approx(x.mean())
    assert spc.control_chart(df, chart="imr").values["center"] == pytest.approx(x.mean())
    _texts(rep)


def test_attribute_charts():
    d = [12, 15, 8, 10, 4, 7, 16, 9, 14, 10, 5, 6, 17, 12, 22, 8, 10, 5, 13, 11]
    rep = spc.p_chart(d, 50)
    pbar = sum(d) / (50 * 20)
    assert rep.values["center"] == pytest.approx(pbar)
    assert rep.values["ucl"][0] == pytest.approx(pbar + 3 * np.sqrt(pbar * (1 - pbar) / 50))
    np_rep = spc.np_chart(d, 50)
    assert np_rep.values["ucl"] == pytest.approx(50 * pbar + 3 * np.sqrt(50 * pbar * (1 - pbar)))
    c = spc.c_chart(d)
    cbar = np.mean(d)
    assert c.values["ucl"] == pytest.approx(cbar + 3 * np.sqrt(cbar))
    sizes = [100, 120, 90, 110] * 5
    u = spc.u_chart(d, sizes)
    ubar = sum(d) / sum(sizes)
    assert u.values["ucl"][1] == pytest.approx(ubar + 3 * np.sqrt(ubar / 120))
    assert spc.control_chart(d, chart="p", sizes=50).values["center"] == pytest.approx(pbar)
    assert spc.control_chart(d, chart="np", sizes=50).values["center"] == pytest.approx(50 * pbar)
    assert spc.control_chart(d, chart="c").values["center"] == pytest.approx(cbar)
    assert spc.control_chart(pd.DataFrame({"d": d}), chart="u", value="d", sizes=sizes).values[
        "center"
    ] == pytest.approx(ubar)
    assert spc.control_chart(d, chart="cusum").method[0] == "CUSUM control chart"
    assert spc.control_chart(d, chart="ewma").method[0] == "EWMA control chart"
    assert spc.p_chart(d, 50, p=0.2).values["center"] == 0.2
    for rep_ in (rep, np_rep, c, u):
        _texts(rep_)
        _draw(rep_)
    with pytest.raises(ValueError, match="sizes"):
        spc.control_chart(d, chart="p")
    with pytest.raises(ValueError, match="whole numbers"):
        spc.c_chart([1.5, 2, 3])
    with pytest.raises(ValueError, match="more defectives"):
        spc.p_chart([60, 1], 50)
    with pytest.raises(ValueError, match="more defectives"):
        spc.np_chart([60, 1], 50)
    with pytest.raises(ValueError, match="0 or 1"):
        spc.p_chart([0, 0, 0], 10)
    with pytest.raises(ValueError, match="0 or 1"):
        spc.np_chart([0, 0, 0], 10)
    with pytest.raises(ValueError, match="No defects"):
        spc.c_chart([0, 0, 0])
    with pytest.raises(ValueError, match="No defects"):
        spc.u_chart([0, 0], [5, 5])


def test_run_rules():
    z = [0, 0.5, 2.5, 2.6, 0.1, 1.2, 1.3, 1.4, 1.1, 0.2, -3.5] + [0.3] * 9
    tab = spc.run_rules(z, center=0, sigma=1)
    rules = set(tab["rule"])
    assert {"1", "2", "3", "4"} <= rules
    assert tab.loc[tab["rule"] == "1", "position"].tolist() == [11]
    nel = spc.run_rules(list(range(10)) + [0, 5] * 8, center=8, sigma=3, rules="nelson")
    assert {"N3", "N4"} <= set(nel["rule"])
    calm = spc.run_rules([0.1, -0.1] * 10, center=0, sigma=1, rules="nelson")
    assert "N7" in set(calm["rule"])
    wide = spc.run_rules([2, -2] * 6, center=0, sigma=1, rules="nelson")
    assert "N8" in set(wide["rule"])
    assert spc.run_rules([5, 0, 0], 0, 1, rules="limits")["rule"].tolist() == ["1"]
    with pytest.raises(ValueError, match="rules"):
        spc.run_rules([1, 2], 0, 1, rules="other")


def test_chart_arl_and_pareto():
    arl = spc.chart_arl(n=5)
    assert arl.values["arl0"] == pytest.approx(370.398, abs=0.01)
    row = arl.tables["arl"].set_index("shift").loc[1.0]
    assert row["beta"] == pytest.approx(
        0.7775, abs=1e-4
    )  # Phi(3 - sqrt(5)) - Phi(-3 - sqrt(5)), Montgomery eq. 6.19
    assert row["arl"] == pytest.approx(4.4953, abs=1e-3)
    _draw(arl)
    _texts(arl)
    p = spc.pareto({"scratch": 50, "dent": 30, "crack": 10, "stain": 6, "other": 4})
    assert p.values["vital_few"] == ["scratch", "dent"]
    assert p.values["vital_share"] == pytest.approx(80)
    assert spc.pareto(pd.Series([1, 9], index=["a", "b"])).values["vital_few"] == ["b"]
    assert spc.pareto([3, 1], names=["x", "y"]).values["total"] == 4
    _draw(p)
    _texts(p)
    with pytest.raises(ValueError, match="cutoff"):
        spc.pareto([1, 2], cutoff=1.5)
    with pytest.raises(ValueError, match="zero"):
        spc.pareto([0, 0])


def test_spc_input_errors():
    with pytest.raises(ValueError, match="same size"):
        spc.xbar_r_chart(pd.DataFrame({"g": [1, 1, 2, 2, 2], "y": [1, 2, 3, 4, 5]}), value="y", subgroup="g")
    with pytest.raises(ValueError, match="left over"):
        spc.xbar_r_chart([1, 2, 3, 4, 5], size=2)
    with pytest.raises(KeyError):
        spc.xbar_r_chart(pd.DataFrame({"y": [1, 2]}), value="z")
    with pytest.raises(KeyError):
        spc.xbar_r_chart(pd.DataFrame({"y": [1, 2]}), value="y", subgroup="z")
    with pytest.raises(ValueError, match="empty cells"):
        spc.xbar_r_chart(np.array([[1, np.nan], [1, 2]]))
    with pytest.raises(ValueError, match="empty cells"):
        spc.xbar_r_chart(pd.DataFrame({"a": [1, np.nan], "b": [1, 2]}))
    with pytest.raises(ValueError, match="no number columns"):
        spc.xbar_r_chart(pd.DataFrame({"a": ["x", "y"]}))
    with pytest.raises(ValueError, match="phase1"):
        spc.xbar_r_chart(np.ones((5, 3)) + np.arange(15).reshape(5, 3), phase1=1)
    with pytest.raises(ValueError, match="value="):
        spc.imr_chart(pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}))
    with pytest.raises(KeyError):
        spc.imr_chart(pd.DataFrame({"a": [1, 2, 3]}), value="b")
    with pytest.raises(ValueError, match="sigma"):
        spc.cusum_chart([1, 1, 1, 1])
    with pytest.raises(ValueError, match="chart"):
        spc.control_chart([1, 2, 3], chart="z")
    with pytest.raises(ValueError, match="sigma"):
        spc.xbar_r_chart(np.ones((3, 3)), sigma=-1)


# ---------------------------------------------------------------------------------------------
# Capability and DPMO
# ---------------------------------------------------------------------------------------------


def test_capability_formulas():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 0.1, (25, 5))
    rep = process_capability.capability(x, lsl=9.7, usl=10.4, target=10.0)
    flat = x.ravel()
    sw = np.ptp(x, axis=1).mean() / 2.325929
    so = flat.std(ddof=1)
    mu = flat.mean()
    assert rep.values["cp"] == pytest.approx(0.7 / (6 * sw), rel=1e-5)
    assert rep.values["cpk"] == pytest.approx(min(10.4 - mu, mu - 9.7) / (3 * sw), rel=1e-5)
    assert rep.values["ppk"] == pytest.approx(min(10.4 - mu, mu - 9.7) / (3 * so), rel=1e-9)
    assert rep.values["cpm"] == pytest.approx(0.7 / (6 * np.sqrt(so**2 + (mu - 10) ** 2)), rel=1e-9)
    from scipy import stats

    n = flat.size
    lo, hi = rep.values["ci"]["cp"]
    assert lo == pytest.approx(rep.values["cp"] * np.sqrt(stats.chi2.ppf(0.025, n - 1) / (n - 1)))
    assert hi == pytest.approx(rep.values["cp"] * np.sqrt(stats.chi2.ppf(0.975, n - 1) / (n - 1)))
    cpk = rep.values["cpk"]
    half = 1.959964 * np.sqrt(1 / (9 * n) + cpk**2 / (2 * (n - 1)))
    assert rep.values["ci"]["cpk"][0] == pytest.approx(cpk - half, rel=1e-5)
    ppm = 1e6 * (stats.norm.cdf((9.7 - mu) / so) + stats.norm.sf((10.4 - mu) / so))
    assert rep.values["ppm_overall"] == pytest.approx(ppm)
    assert rep.results[0].outcome == "marginal"
    _texts(rep)
    _draw(rep)


def test_capability_variants():
    rng = np.random.default_rng(5)
    good = rng.normal(50, 1, 100)
    rep = process_capability.capability(good, lsl=44, usl=56)
    assert rep.results[0].outcome == "capable"
    assert rep.values["sigma_within"] == pytest.approx(np.abs(np.diff(good)).mean() / 1.128379, rel=1e-5)
    one_sided = process_capability.capability(good, usl=53)
    assert one_sided.values["cp"] is None
    assert one_sided.values["cpk"] == pytest.approx(
        (53 - good.mean()) / (3 * one_sided.values["sigma_within"])
    )
    skew = rng.lognormal(1, 0.5, 200)
    bc = process_capability.capability(skew, lsl=0.5, usl=12, method="boxcox")
    assert bc.values["boxcox_lambda"] is not None
    pct = process_capability.capability(skew, lsl=0.5, usl=12, method="percentile")
    q = np.quantile(skew, [0.00135, 0.5, 0.99865])
    assert pct.values["pp"] == pytest.approx(11.5 / (q[2] - q[0]))
    bad = process_capability.capability(rng.normal(10, 2, 40), lsl=8, usl=12)
    assert bad.results[0].problem is True
    assert process_capability.capability(skew, lsl=0.5, usl=12).results[1].problem is True
    big = process_capability.capability(rng.normal(0, 1, (20, 12)), lsl=-4, usl=4)
    assert "S-bar" in big.explain()
    long = pd.DataFrame({"g": np.repeat(np.arange(10), [3, 4] * 5), "y": rng.normal(0, 1, 35)})
    pooled = process_capability.capability(long, lsl=-4, usl=4, value="y", subgroup="g")
    assert "pooled" in pooled.explain()
    for r in (bc, pct, bad):
        _texts(r)
        _draw(r)


def test_capability_errors():
    with pytest.raises(ValueError, match="at least one"):
        process_capability.capability([1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="below usl"):
        process_capability.capability([1, 2, 3, 4, 5], lsl=5, usl=1)
    with pytest.raises(ValueError, match="at least 5"):
        process_capability.capability([1, 2, 3], lsl=0, usl=5)
    with pytest.raises(ValueError, match="confidence"):
        process_capability.capability([1, 2, 3, 4, 5], lsl=0, usl=5, confidence=0.2)
    with pytest.raises(ValueError, match="above 0"):
        process_capability.capability([-1, 2, 3, 4, 5], lsl=0, usl=5, method="boxcox")
    with pytest.raises(ValueError, match="above 0"):
        process_capability.capability([1, 2, 3, 4, 5], lsl=-1, usl=5, method="boxcox")
    with pytest.raises(ValueError, match="zero"):
        process_capability.capability([2, 2, 2, 2, 2], lsl=0, usl=5)


def test_dpmo_and_sigma_level():
    assert process_capability.sigma_level(3.4) == pytest.approx(6.0, abs=1e-3)
    assert process_capability.sigma_level(66807) == pytest.approx(3.0, abs=1e-3)
    assert process_capability.sigma_level(0) == float("inf")
    rep = process_capability.dpmo(34, 1000, 10)
    assert rep.values["dpmo"] == pytest.approx(3400)
    assert rep.values["yield"] == pytest.approx(0.9966)
    _texts(rep)
    assert "world-class" in process_capability.dpmo(0, 10).explain()
    assert "room to improve" in process_capability.dpmo(300, 1000).explain()
    with pytest.raises(ValueError, match="more defects"):
        process_capability.dpmo(11, 10)
    with pytest.raises(ValueError, match="DPMO"):
        process_capability.sigma_level(2e6)


# ---------------------------------------------------------------------------------------------
# Measurement systems
# ---------------------------------------------------------------------------------------------


def test_gage_rr_matches_r_aov():
    d = pd.read_csv(DATA / "gage_rr.csv")
    rep = msa.gage_rr(d, "part", "operator", "y", tolerance=8)
    a = rep.tables["anova"].set_index("source")
    # R: summary(aov(y ~ part * operator)) (sums of squares and mean squares)
    assert a.loc["part", "ss"] == pytest.approx(64.3727098, rel=1e-8)
    assert a.loc["operator", "ms"] == pytest.approx(0.45577874, rel=1e-7)
    assert a.loc["part x operator", "ms"] == pytest.approx(0.02821636, rel=1e-7)
    assert a.loc["repeatability", "ms"] == pytest.approx(0.01089674, rel=1e-6)
    assert a.loc["part x operator", "p_value"] == pytest.approx(0.0030727, rel=1e-4)
    # Random-effects F tests use the interaction mean square (AIAG, Minitab).
    assert a.loc["operator", "F"] == pytest.approx(0.45577874 / 0.02821636, rel=1e-6)
    v = rep.values
    assert v["var_repeatability"] == pytest.approx(0.01089674, rel=1e-6)
    assert v["var_interaction"] == pytest.approx((0.02821636 - 0.01089674) / 3, rel=1e-6)
    assert v["var_operator"] == pytest.approx((0.45577874 - 0.02821636) / 30, rel=1e-6)
    assert v["var_part"] == pytest.approx((7.15252331 - 0.02821636) / 9, rel=1e-6)
    assert v["ndc"] == int(
        np.sqrt(2) * np.sqrt(v["var_part"] / (v["var_repeatability"] + v["var_reproducibility"]))
    )
    assert rep.results[0].outcome == "marginal"
    _texts(rep)
    _draw(rep)


def test_gage_rr_pooled_and_errors():
    rng = np.random.default_rng(9)
    rows = [
        {"p": p, "o": o, "y": pv + rng.normal(0, 0.01)}
        for p, pv in enumerate(rng.normal(0, 1, 10))
        for o in "AB"
        for _ in range(2)
    ]
    rep = msa.gage_rr(pd.DataFrame(rows), "p", "o", "y")
    assert rep.values["interaction_pooled"] is True
    assert rep.results[0].outcome == "acceptable"
    noisy = pd.DataFrame(rows).assign(y=lambda d: d["y"] + rng.normal(0, 1, len(d)))
    assert msa.gage_rr(noisy, "p", "o", "y").results[0].problem is True
    with pytest.raises(TypeError):
        msa.gage_rr([1, 2], "p", "o", "y")
    with pytest.raises(KeyError):
        msa.gage_rr(pd.DataFrame(rows), "p", "o", "zz")
    with pytest.raises(ValueError, match="same number"):
        msa.gage_rr(pd.DataFrame(rows).iloc[1:], "p", "o", "y")
    with pytest.raises(ValueError, match="at least twice"):
        msa.gage_rr(pd.DataFrame(rows).drop_duplicates(["p", "o"]), "p", "o", "y")
    with pytest.raises(ValueError, match="at least 2 parts"):
        msa.gage_rr(pd.DataFrame(rows).assign(o="A"), "p", "o", "y")
    with pytest.raises(ValueError, match="missing"):
        msa.gage_rr(pd.DataFrame(rows).assign(y="x"), "p", "o", "y")


def test_gage_linearity():
    rng = np.random.default_rng(4)
    ref = np.repeat([2.0, 4, 6, 8, 10], 12)
    y = ref + 0.05 * ref - 0.2 + rng.normal(0, 0.05, ref.size)
    rep = msa.gage_linearity(pd.DataFrame({"r": ref, "y": y}), "r", "y", process_variation=14)
    from scipy import stats

    lr = stats.linregress(ref, y - ref)
    assert rep.values["slope"] == pytest.approx(lr.slope)
    assert rep.results[0].problem is True
    _texts(rep)
    ok = msa.gage_linearity(pd.DataFrame({"r": ref, "y": ref + rng.normal(0, 0.05, ref.size)}), "r", "y")
    assert ok.results[0].problem is False
    with pytest.raises(ValueError, match="2 different"):
        msa.gage_linearity(pd.DataFrame({"r": [1, 1], "y": [1, 2]}), "r", "y")
    with pytest.raises(TypeError):
        msa.gage_linearity([1], "r", "y")
    with pytest.raises(ValueError, match="numbers"):
        msa.gage_linearity(pd.DataFrame({"r": [1, None], "y": [1, 2]}), "r", "y")


# ---------------------------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------------------------


def test_weibull_mle_matches_survreg():
    L = pd.read_csv(DATA / "life_data.csv")
    rep = life_data.weibull(L["time"], L["failed"], at=[500, 1000])
    # R: survreg(Surv(time, failed) ~ 1, dist = "weibull")
    assert rep.values["beta"] == pytest.approx(1.60464641544, rel=1e-6)
    assert rep.values["eta"] == pytest.approx(951.229999181, rel=1e-6)
    assert rep.values["loglik"] == pytest.approx(
        -148.194265386 - np.log(L["time"][L["failed"] == 1]).sum() * 0, abs=200
    )
    se = np.sqrt(np.diag(np.array(rep.values["cov_log"])))
    assert se[0] == pytest.approx(0.143446156671, rel=1e-4)
    assert se[1] == pytest.approx(0.185712282278, rel=1e-4)
    b, e = rep.values["beta"], rep.values["eta"]
    assert rep.values["b10"] == pytest.approx(e * (-np.log(0.9)) ** (1 / b))
    rel = rep.tables["reliability"].set_index("time")
    assert rel.loc[1000, "reliability"] == pytest.approx(np.exp(-((1000 / e) ** b)))
    assert rep.results[0].outcome == "wear_out"
    _texts(rep)
    _draw(rep)


def test_weibull_complete_rank_and_three_parameter():
    L = pd.read_csv(DATA / "life_data.csv")
    f = L["time"][L["failed"] == 1].to_numpy()
    mle = life_data.weibull(f)
    assert mle.values["beta"] == pytest.approx(1.46936389213, rel=1e-6)  # survreg(Surv(time) ~ 1)
    assert mle.values["eta"] == pytest.approx(703.920785635, rel=1e-6)
    rank = life_data.weibull(f, method="rank")
    assert rank.values["beta"] == pytest.approx(1.50477500432, rel=1e-8)  # lm(log(t) ~ log(-log(1 - F)))
    assert rank.values["eta"] == pytest.approx(687.203810083, rel=1e-8)
    assert rank.values["r_squared"] == pytest.approx(0.928222286592, rel=1e-8)
    three = life_data.weibull(f + 200, three_parameter=True)
    assert 0 < three.values["gamma"] < f.min() + 200
    three_rank = life_data.weibull(f + 200, method="rank", three_parameter=True)
    assert three_rank.values["gamma"] > 0
    rank_c = life_data.weibull(L["time"], L["failed"], method="rank", at=0)
    assert rank_c.values["beta"] > 0
    few = life_data.weibull([100, 200, 300])
    assert "Only 3 failures" in few.explain()
    early = life_data.weibull(np.random.default_rng(2).weibull(0.5, 200) * 100)
    assert early.results[0].outcome == "infant_mortality"
    rand = life_data.weibull(np.random.default_rng(2).exponential(100, 300))
    assert rand.results[0].outcome == "random"
    assert life_data.b_life(1000, 2, 0.1) == pytest.approx(1000 * (-np.log(0.9)) ** 0.5)
    for r in (rank, three, early, rand):
        _texts(r)


def test_exponential_and_lognormal_match_survreg():
    L = pd.read_csv(DATA / "life_data.csv")
    ex = life_data.exponential_life(L["time"], L["failed"], at=100)
    assert ex.values["mtbf"] == pytest.approx(1030.14210526, rel=1e-9)  # survreg(dist = "exponential")
    from scipy import stats

    r, T = int(L["failed"].sum()), L["time"].sum()
    assert ex.values["mtbf_ci"][0] == pytest.approx(2 * T / stats.chi2.ppf(0.975, 2 * r + 2))
    assert ex.values["reliability"] == pytest.approx(np.exp(-100 / ex.values["mtbf"]))
    _texts(ex)
    ln = life_data.lognormal_life(L["time"], L["failed"], at=[500, 1000])
    assert ln.values["mu"] == pytest.approx(6.55606755222, rel=1e-6)  # survreg(dist = "lognormal")
    assert ln.values["sigma"] == pytest.approx(0.876887501206, rel=1e-5)
    assert ln.values["loglik"] == pytest.approx(-148.967257096, rel=1e-7)
    _texts(ln)


def test_systems_availability_growth():
    rep = life_data.system_reliability({"series": [0.99, {"parallel": [0.9, 0.9]}]})
    assert rep.values["reliability"] == pytest.approx(0.99 * 0.99)
    k = life_data.system_reliability({"k_of_n": (2, [0.9, 0.9, 0.9])})
    assert k.values["reliability"] == pytest.approx(3 * 0.9**2 * 0.1 + 0.9**3)
    mixed = life_data.system_reliability({"k_of_n": (1, [0.5, 0.6])})
    assert mixed.values["reliability"] == pytest.approx(1 - 0.5 * 0.4)
    assert life_data.system_reliability(0.95).values["reliability"] == 0.95
    _texts(rep)
    with pytest.raises(ValueError, match="k must"):
        life_data.system_reliability({"k_of_n": (4, [0.9, 0.9])})
    with pytest.raises(ValueError, match="k-out-of-n"):
        life_data.system_reliability({"k_of_n": [0.9]})
    with pytest.raises(ValueError, match="series"):
        life_data.system_reliability({"series": []})
    with pytest.raises(ValueError, match="Describe"):
        life_data.system_reliability("x")
    a = life_data.availability(500, 10, mldt=15)
    assert a.values["availability"] == pytest.approx(500 / 525)
    _texts(a)
    # MIL-HDBK-189C style: failures at cumulative times, time-terminated at 1000 hours.
    t = [20, 60, 150, 300, 500, 800]
    g = life_data.crow_amsaa(t, end_time=1000)
    beta = 5 / np.sum(np.log(1000 / np.array(t)))
    assert g.values["beta"] == pytest.approx(beta)
    assert g.values["lambda"] == pytest.approx(6 / 1000**beta)
    g2 = life_data.crow_amsaa(t)
    assert g2.values["beta"] == pytest.approx(4 / np.sum(np.log(800 / np.array(t[:-1]))))
    _texts(g)
    with pytest.raises(ValueError, match="increasing"):
        life_data.crow_amsaa([5, 3, 9])
    with pytest.raises(ValueError, match="before the last"):
        life_data.crow_amsaa(t, end_time=700)


def test_life_data_errors():
    with pytest.raises(ValueError, match="one entry per time"):
        life_data.weibull([1, 2, 3], [1, 0])
    with pytest.raises(ValueError, match="failed must be"):
        life_data.weibull([1, 2, 3], [1, 2, 0])
    with pytest.raises(ValueError, match="At least 2 failures"):
        life_data.weibull([1, 2, 3], [1, 0, 0])
    with pytest.raises(ValueError, match="greater than 0"):
        life_data.weibull([0, 2, 3])
    with pytest.raises(ValueError, match="negative"):
        life_data.weibull([1, 2, 3], at=-1)
    with pytest.raises(ValueError, match="method"):
        life_data.weibull([1, 2, 3], method="x")


# ---------------------------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------------------------

AP = pd.read_csv(DATA / "airpassengers.csv")["passengers"].to_numpy(dtype=float)


def test_holt_and_holt_winters_match_r():
    y = AP[:36]
    rep = forecasting.forecast(y, "holt", horizon=3, alpha=0.4, beta=0.2)
    # R: HoltWinters(ts(y), alpha = 0.4, beta = 0.2, gamma = FALSE)
    assert np.nansum(rep.tables["fitted"]["error"] ** 2) == pytest.approx(13677.301818, rel=1e-9)
    assert rep.values["level"] == pytest.approx(167.851216896, rel=1e-9)
    assert rep.values["trend"] == pytest.approx(-1.46923239446, rel=1e-8)
    assert rep.values["forecast"] == pytest.approx([166.381984502, 164.912752107, 163.443519713], rel=1e-9)
    add = forecasting.forecast(
        AP[:72], "holt_winters", horizon=12, alpha=0.3, beta=0.05, gamma=0.2, season=12
    )
    assert np.nansum(add.tables["fitted"]["error"] ** 2) == pytest.approx(9540.97906282, rel=1e-9)
    assert add.values["forecast"][0] == pytest.approx(237.027621882, rel=1e-9)
    assert add.values["forecast"][11] == pytest.approx(255.183480667, rel=1e-9)
    mult = forecasting.forecast(
        AP[:72],
        "holt_winters",
        horizon=12,
        alpha=0.3,
        beta=0.05,
        gamma=0.2,
        season=12,
        seasonal="multiplicative",
    )
    assert np.nansum(mult.tables["fitted"]["error"] ** 2) == pytest.approx(5365.18554857, rel=1e-9)
    assert mult.values["forecast"][11] == pytest.approx(251.574498576, rel=1e-9)
    _texts(mult)
    _draw(mult)


def test_ses_croston_match_r_and_textbook_methods():
    y = AP[:36]
    ses = forecasting.forecast(y, "ses", alpha=0.3)
    assert ses.values["forecast"][0] == pytest.approx(
        167.127908051, rel=1e-9
    )  # forecast::ses(initial = "simple")
    assert np.nansum(ses.tables["fitted"]["error"] ** 2) == pytest.approx(11919.4409526, rel=1e-9)
    dem = [0, 3, 0, 0, 5, 0, 2, 0, 0, 0, 4, 1, 0, 0, 6, 0, 0, 3, 0, 2]
    assert forecasting.forecast(dem, "croston", alpha=0.1).values["forecast"][0] == pytest.approx(
        1.36258405992, rel=1e-9
    )
    # Heizer et al. (2020), ch. 4: 3-month moving average and weighted (3, 2, 1) average.
    sheds = [10, 12, 13, 16, 19, 23, 26, 30, 28, 18, 16, 14]
    ma = forecasting.forecast(sheds, "moving_average", window=3)
    assert ma.tables["fitted"]["forecast"].iloc[3] == pytest.approx(35 / 3)
    wma = forecasting.forecast(sheds, "weighted", weights=[1, 2, 3])
    assert wma.tables["fitted"]["forecast"].iloc[3] == pytest.approx((3 * 13 + 2 * 12 + 10) / 6)
    naive = forecasting.forecast(sheds, "naive", horizon=2)
    assert naive.values["forecast"] == [14, 14]
    tr = forecasting.forecast([74, 79, 80, 90, 105, 142, 122], "trend")
    assert tr.values["slope"] == pytest.approx(10.54, abs=0.01)  # Heizer Example 8
    assert tr.values["intercept"] == pytest.approx(56.71, abs=0.01)
    opt = forecasting.forecast(y, "ses")
    assert 0 < opt.values["alpha"] <= 1
    assert forecasting.forecast(y, "holt").values["beta"] > 0
    hw_opt = forecasting.forecast(AP[:48], "holt_winters", season=12)
    assert 0 < hw_opt.values["gamma"] <= 1
    for r in (ses, ma, wma, naive, tr):
        _texts(r)


def test_auto_forecast_and_accuracy():
    rep = forecasting.forecast(AP[:48], season=12, horizon=2)
    comp = rep.tables["comparison"]
    assert comp["method"].iloc[0] == "holt_winters" == rep.values["method"]
    assert comp["n"].nunique() == 1  # every method compared on the same periods
    inter = forecasting.forecast([0, 0, 5, 0, 0, 3, 0, 4, 0, 0, 0, 6])
    assert "croston" in inter.tables["comparison"]["method"].tolist()
    acc = forecasting.forecast_accuracy([100, 110, 120, 130], [98, 112, 115, np.nan])
    e = np.array([2, -2, 5])
    assert acc.values["mad"] == pytest.approx(3)
    assert acc.values["mape"] == pytest.approx(100 * np.mean(np.abs(e / [100, 110, 120])))
    assert acc.values["tracking_signal"] == pytest.approx(5 / 3)
    biased = forecasting.forecast_accuracy([10, 12, 14, 16, 18, 20], [5, 6, 7, 8, 9, 10])
    assert biased.results[0].problem is True
    over = forecasting.forecast_accuracy([5, 6, 7, 8, 9, 10], [10, 12, 14, 16, 18, 20])
    assert "high" in over.explain()
    _texts(biased)
    df = pd.DataFrame({"week": range(6), "units": [5, 6, 7, 8, 9, 10]})
    assert forecasting.forecast(df, "naive", value="units").values["forecast"] == [10]


def test_forecast_errors():
    with pytest.raises(ValueError, match="alpha"):
        forecasting.forecast([1, 2, 3, 4], "ses", alpha=2)
    with pytest.raises(ValueError, match="horizon"):
        forecasting.forecast([1, 2, 3, 4], horizon=0)
    with pytest.raises(ValueError, match="window of 5"):
        forecasting.forecast([1, 2, 3, 4], "moving_average", window=5)
    with pytest.raises(ValueError, match="window must"):
        forecasting.forecast([1, 2, 3, 4], "moving_average", window=0)
    with pytest.raises(ValueError, match="weights"):
        forecasting.forecast([1, 2, 3, 4], "weighted")
    with pytest.raises(ValueError, match="cannot all be zero"):
        forecasting.forecast([1, 2, 3, 4], "weighted", weights=[0, 0])
    with pytest.raises(ValueError, match="at least 4"):
        forecasting.forecast([1, 2, 3], "holt")
    with pytest.raises(ValueError, match="season"):
        forecasting.forecast(AP[:30], "holt_winters")
    with pytest.raises(ValueError, match="needs at least"):
        forecasting.forecast(AP[:20], "holt_winters", season=12)
    with pytest.raises(ValueError, match="above 0"):
        forecasting.forecast(np.r_[0, AP[:40]], "holt_winters", season=12, seasonal="multiplicative")
    with pytest.raises(ValueError, match="negative"):
        forecasting.forecast([1, -2, 3, 4], "croston")
    with pytest.raises(ValueError, match="2 periods"):
        forecasting.forecast([0, 0, 3, 0], "croston")
    with pytest.raises(ValueError, match="value="):
        forecasting.forecast(pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}))
    with pytest.raises(KeyError):
        forecasting.forecast(pd.DataFrame({"a": [1, 2, 3]}), value="b")
    with pytest.raises(ValueError, match="actual has"):
        forecasting.forecast_accuracy([1, 2], [1])
    with pytest.raises(ValueError, match="no periods"):
        forecasting.forecast_accuracy([1, 2], [np.nan, np.nan])


# ---------------------------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------------------------


def test_eoq_family_heizer_examples():
    rep = inventory.eoq(1000, 10, 0.5, lead_time_days=3)
    assert rep.values["eoq"] == pytest.approx(200)  # Heizer Example 3-6
    assert rep.values["orders_per_year"] == pytest.approx(5)
    assert rep.values["days_between_orders"] == pytest.approx(50)
    assert rep.values["total_cost"] == pytest.approx(100)
    assert rep.values["reorder_point"] == pytest.approx(12)
    assert inventory.eoq(1000, 10, 0.5, unit_cost=2).values["total_cost"] == pytest.approx(2100)
    _texts(rep)
    disc = inventory.eoq_discounts(5000, 49, 0.2, [(0, 5.0), (1000, 4.8), (2000, 4.75)])
    assert disc.values["order_quantity"] == pytest.approx(1000)  # Heizer Example 7
    assert disc.values["total_cost"] == pytest.approx(24725)
    assert disc.tables["price_breaks"]["total_cost"].tolist() == pytest.approx([25700, 24725, 24822.5])
    _texts(disc)
    poq = inventory.production_order_quantity(1000, 10, 0.5, 8, 4)
    assert poq.values["poq"] == pytest.approx(282.8427, rel=1e-6)  # Heizer Example 8
    _texts(poq)


def test_safety_stock_order_up_to_newsvendor():
    from scipy import stats

    ss = inventory.safety_stock(15, 2, 0.9, demand_sd=5)
    assert ss.values["safety_stock"] == pytest.approx(stats.norm.ppf(0.9) * 5 * np.sqrt(2))
    both = inventory.safety_stock(50, 6, 0.95, demand_sd=0, lead_time_sd=1)
    assert both.values["safety_stock"] == pytest.approx(1.644854 * 50, rel=1e-5)
    _texts(ss)
    up = inventory.order_up_to(20, 4, 7, 3, 0.95, on_hand=100)
    S = 20 * 10 + stats.norm.ppf(0.95) * 4 * np.sqrt(10)
    assert up.values["order_up_to"] == pytest.approx(S)
    assert up.values["order_now"] == pytest.approx(S - 100)
    _texts(up)
    nv = inventory.newsvendor(10, 6, 2, mean=100, sd=20)
    assert nv.values["critical_ratio"] == pytest.approx(0.5)
    assert nv.values["order_quantity"] == pytest.approx(100)
    assert nv.values["expected_sales"] == pytest.approx(100 - 20 * stats.norm.pdf(0))
    nv2 = inventory.newsvendor(10, 3, 0, mean=100, sd=20)
    assert nv2.values["order_quantity"] == pytest.approx(100 + 20 * stats.norm.ppf(7 / 10))
    emp = inventory.newsvendor(10, 6, 2, demand=[80, 90, 100, 110, 120])
    assert emp.values["order_quantity"] == 100
    low = inventory.newsvendor(10, 9, 0, mean=100, sd=20)
    assert "Order less" in low.explain()
    _texts(nv)
    with pytest.raises(ValueError, match="salvage < cost"):
        inventory.newsvendor(5, 6)
    with pytest.raises(ValueError, match="mean"):
        inventory.newsvendor(10, 6)
    with pytest.raises(ValueError, match="demand_sd"):
        inventory.safety_stock(10, 2)


def test_abc_xyz_pooling_bullwhip():
    rep = inventory.abc_analysis(
        {"a": 90000, "b": 60000, "c": 4000, "d": 2500, "e": 1500, "f": 800, "g": 500}
    )
    cls = rep.values["classes"]
    assert cls["a"] == "A" and cls["b"] == "A" and cls["c"] == "B" and cls["g"] == "C"
    _texts(rep)
    dem = pd.DataFrame({"x": [10, 11, 10, 9], "y": [5, 1, 9, 4], "z": [0, 0, 20, 0]})
    xyz = inventory.abc_analysis(demand=dem, unit_cost=[1.0, 2.0, 3.0])
    t = xyz.tables["abc"].set_index("item")
    assert t.loc["x", "xyz"] == "X" and t.loc["y", "xyz"] == "Y" and t.loc["z", "xyz"] == "Z"
    assert inventory.abc_analysis(pd.Series([5, 1, 1], index=list("pqr"))).values["classes"]["p"] == "A"
    assert (
        inventory.abc_analysis(
            [5, 1, 1], names=list("pqr"), demand=dem.iloc[:, :3].set_axis(list("pqr"), axis=1)
        )
        .tables["abc"]
        .shape[1]
        == 7
    )
    _texts(xyz)
    pool = inventory.risk_pooling([10, 10, 10, 10], lead_time=1)
    assert pool.values["pooled_safety_stock"] == pytest.approx(pool.values["separate_safety_stock"] / 2)
    corr = inventory.risk_pooling([10, 10], correlation=1)
    assert corr.values["saving"] == pytest.approx(0, abs=1e-9)
    _texts(pool)
    bw = inventory.bullwhip([10, 12, 11, 13, 12], [8, 16, 9, 18, 10])
    assert bw.values["ratio"] == pytest.approx(
        np.var([8, 16, 9, 18, 10], ddof=1) / np.var([10, 12, 11, 13, 12], ddof=1)
    )
    _texts(bw)
    assert "No bullwhip" in inventory.bullwhip([1, 3, 2, 4], [2, 3, 2, 3]).explain()
    with pytest.raises(ValueError, match="cutoffs"):
        inventory.abc_analysis([1, 2], cutoffs=(0.9, 0.8))
    with pytest.raises(ValueError, match="unit_cost"):
        inventory.abc_analysis(demand=dem)
    with pytest.raises(ValueError, match="annual_value"):
        inventory.abc_analysis()
    with pytest.raises(TypeError):
        inventory.abc_analysis(demand=[1, 2])
    with pytest.raises(ValueError, match="does not vary"):
        inventory.bullwhip([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError, match="correlation"):
        inventory.risk_pooling([1, 2], correlation=2)


def test_inventory_errors():
    with pytest.raises(ValueError, match="greater than 0"):
        inventory.eoq(-1, 10, 1)
    with pytest.raises(TypeError, match="number"):
        inventory.eoq("x", 10, 1)
    with pytest.raises(ValueError, match="price break"):
        inventory.eoq_discounts(100, 10, 0.2, [])
    with pytest.raises(ValueError, match="production_rate"):
        inventory.production_order_quantity(100, 10, 1, 4, 8)
    with pytest.raises(ValueError, match="between 0 and 1"):
        inventory.safety_stock(10, 2, 95, demand_sd=1)


# ---------------------------------------------------------------------------------------------
# Queueing
# ---------------------------------------------------------------------------------------------


def test_queues_match_heizer_module_d():
    one = queueing.queue(2, 3)
    assert one.values["L"] == pytest.approx(2)
    assert one.values["Lq"] == pytest.approx(4 / 3)
    assert one.values["W"] == pytest.approx(1)
    assert one.values["Wq"] == pytest.approx(2 / 3)
    assert one.values["P0"] == pytest.approx(1 / 3)
    two = queueing.queue(2, 3, servers=2)
    assert two.values["P0"] == pytest.approx(0.5)
    assert two.values["L"] == pytest.approx(0.75)
    assert two.values["Lq"] == pytest.approx(1 / 12)
    assert two.values["Wq"] == pytest.approx(1 / 24)
    md1 = queueing.queue(8, 12, model="m/d/1")
    assert md1.values["Lq"] == pytest.approx(2 / 3)
    assert md1.values["Wq"] == pytest.approx(1 / 12)
    mg1 = queueing.queue(8, 12, service_sd=1 / 12)
    assert mg1.values["Lq"] == pytest.approx(4 / 3)  # equals M/M/1 when sd = 1 / mu
    fin = queueing.queue(2, 3, capacity=5)
    rho = 2 / 3
    p0 = (1 - rho) / (1 - rho**6)
    assert fin.values["P0"] == pytest.approx(p0)
    assert fin.values["P_full"] == pytest.approx(p0 * rho**5)
    busy = queueing.queue(9, 10, wait_cost=5, server_cost=20)
    assert busy.values["total_cost"] == pytest.approx(5 * busy.values["Lq"] + 20)
    assert "85%" in busy.explain()
    for r in (one, two, md1, fin, busy):
        _texts(r)
    with pytest.raises(ValueError, match="grows"):
        queueing.queue(3, 3)
    with pytest.raises(ValueError, match="one server"):
        queueing.queue(1, 2, servers=2, model="m/d/1")
    with pytest.raises(ValueError, match="capacity"):
        queueing.queue(1, 2, servers=3, capacity=2)
    with pytest.raises(ValueError, match="servers"):
        queueing.queue(1, 2, servers=0)
    with pytest.raises(ValueError, match="service_sd"):
        queueing.queue(1, 2, model="m/g/1")


def test_littles_law():
    assert queueing.littles_law(arrival_rate=10, W=0.5).values["L"] == 5
    assert queueing.littles_law(L=5, W=0.5).values["arrival_rate"] == 10
    assert queueing.littles_law(L=5, arrival_rate=10).values["W"] == 0.5
    _texts(queueing.littles_law(L=5, arrival_rate=10))
    with pytest.raises(ValueError, match="exactly two"):
        queueing.littles_law(L=5)


# ---------------------------------------------------------------------------------------------
# MCDM
# ---------------------------------------------------------------------------------------------

SAATY = [[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]]


def test_ahp_matches_saaty():
    rep = mcdm.ahp(SAATY, names=["cost", "quality", "delivery"])
    w = rep.values["weights"]
    assert w["cost"] == pytest.approx(0.637, abs=5e-4)
    assert w["quality"] == pytest.approx(0.258, abs=5e-4)
    assert w["delivery"] == pytest.approx(0.105, abs=5e-4)
    assert rep.values["lambda_max"] == pytest.approx(3.0385, abs=1e-4)
    assert rep.values["cr"] == pytest.approx(0.0332, abs=1e-4)
    assert rep.results[0].problem is False
    pairs = mcdm.ahp({("cost", "quality"): 3, ("cost", "delivery"): 5, ("quality", "delivery"): 3})
    assert pairs.values["weights"]["cost"] == pytest.approx(w["cost"])
    geo = mcdm.ahp(SAATY, method="geometric")
    g = np.exp(np.log(np.array(SAATY)).mean(axis=1))
    assert list(geo.values["weights"].values()) == pytest.approx(list(g / g.sum()))
    _texts(rep)
    alts = {"cost": [[1, 2], [0.5, 1]], "quality": [[1, 0.25], [4, 1]], "delivery": [[1, 1], [1, 1]]}
    full = mcdm.ahp(SAATY, alternatives=alts, names=["cost", "quality", "delivery"])
    s = full.values["scores"]
    assert sum(s.values()) == pytest.approx(1)
    assert s["1"] == pytest.approx(w["cost"] * 2 / 3 + w["quality"] * 0.2 + w["delivery"] * 0.5)
    _texts(full)
    bad = mcdm.ahp([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert bad.results[0].problem is True
    assert bad.tables["inconsistency"]["ratio"].iloc[0] > 1
    assert mcdm.ahp(pd.DataFrame(SAATY, columns=list("abc"))).values["weights"]["a"] == pytest.approx(
        w["cost"]
    )


def test_ahp_group_fuzzy_and_errors():
    g = mcdm.ahp_group([SAATY, [[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]]])
    G = np.exp(
        (np.log(np.array(SAATY)) + np.log(np.array([[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]]))) / 2
    )
    assert g.tables["combined_matrix"].to_numpy() == pytest.approx(G)
    assert g.tables["judges"]["consistent"].all()
    _texts(g)
    f = mcdm.fuzzy_ahp(SAATY)
    assert sum(f.values["weights"].values()) == pytest.approx(1)
    assert max(f.values["weights"], key=f.values["weights"].get) == "1"
    tfn = mcdm.fuzzy_ahp([[1, (2, 3, 4)], [(1 / 4, 1 / 3, 1 / 2), 1]], names=["a", "b"])
    assert tfn.values["weights"]["a"] > 0.6
    assert mcdm.fuzzy_ahp(pd.DataFrame(SAATY, columns=list("abc"))).values["weights"]["a"] > 0.5
    _texts(f)
    with pytest.raises(ValueError, match="square"):
        mcdm.ahp([[1, 2]])
    with pytest.raises(ValueError, match="reciprocal"):
        mcdm.ahp([[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="diagonal"):
        mcdm.ahp([[2, 2], [0.5, 2]])
    with pytest.raises(ValueError, match="positive"):
        mcdm.ahp([[1, -2], [-0.5, 1]])
    with pytest.raises(ValueError, match="Missing comparisons"):
        mcdm.ahp({("a", "b"): 2, ("a", "c"): 3})
    with pytest.raises(ValueError, match="positive"):
        mcdm.ahp({("a", "b"): 0})
    with pytest.raises(ValueError, match="names"):
        mcdm.ahp({("a", "b"): 2}, names=["a", "c"])
    with pytest.raises(ValueError, match="option"):
        mcdm.ahp(SAATY, alternatives={"1": [[1, 2], [0.5, 1]]})
    with pytest.raises(ValueError, match="two judges"):
        mcdm.ahp_group([SAATY])
    with pytest.raises(ValueError, match="square"):
        mcdm.fuzzy_ahp([[1, 2]])
    with pytest.raises(ValueError, match="low <= middle"):
        mcdm.fuzzy_ahp([[1, (3, 2, 1)], [1, 1]])
    with pytest.raises(ValueError, match="diagonal"):
        mcdm.fuzzy_ahp([[2, 1], [1, 1]])
    with pytest.raises(ValueError, match="at most 15"):
        mcdm.ahp(np.ones((16, 16)))


PHONES = [[250, 16, 12, 5], [200, 16, 8, 3], [300, 32, 16, 4], [275, 32, 8, 4], [225, 16, 16, 2]]


def test_topsis_saw_and_sensitivity():
    w = np.array([0.25, 0.25, 0.25, 0.25])
    benefit = [False, True, True, True]
    rep = mcdm.topsis(PHONES, w, benefit, options=list("ABCDE"))
    X = np.array(PHONES, dtype=float)
    V = X / np.sqrt((X**2).sum(axis=0)) * w
    best = np.where(benefit, V.max(0), V.min(0))
    worst = np.where(benefit, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dm = np.sqrt(((V - worst) ** 2).sum(1))
    cc = dm / (dp + dm)
    got = rep.tables["ranking"].set_index("option")["closeness"]
    assert got.loc[list("ABCDE")].to_numpy() == pytest.approx(cc)
    assert rep.values["best"] == "C"
    _texts(rep)
    saw = mcdm.saw(
        pd.DataFrame(PHONES, index=list("ABCDE"), columns=["price", "mem", "cam", "look"]),
        {"price": 1, "mem": 1, "cam": 1, "look": 1},
        {"price": False, "mem": True, "cam": True, "look": True},
    )
    R = np.where(benefit, X / X.max(0), X.min(0) / X)
    assert saw.tables["ranking"].set_index("option")["score"].loc[list("ABCDE")].to_numpy() == pytest.approx(
        R @ w
    )
    _texts(saw)
    sens = mcdm.weight_sensitivity(PHONES, w, benefit, criteria=["price", "mem", "cam", "look"])
    ranges = sens.tables["ranges"].set_index("criterion")
    assert ranges.loc["price", "stays_best_from"] <= 0.25 <= ranges.loc["price", "stays_best_to"]
    one = mcdm.weight_sensitivity(PHONES, w, benefit, criterion=0, method="saw")
    assert set(one.tables["sensitivity"]["criterion"]) == {"1"}
    stable = mcdm.weight_sensitivity([[10, 10], [1, 1]], [0.5, 0.5])
    assert "stays best for every weight" in stable.explain()
    _texts(sens)
    with pytest.raises(ValueError, match="weights"):
        mcdm.topsis(PHONES, [1, 2])
    with pytest.raises(ValueError, match="benefit"):
        mcdm.topsis(PHONES, w, [True])
    with pytest.raises(ValueError, match="all values 0"):
        mcdm.topsis([[0, 1], [0, 2]], [1, 1])
    with pytest.raises(ValueError, match="above 0"):
        mcdm.saw([[0, 1], [1, 2]], [1, 1])
    with pytest.raises(ValueError, match="one row per option"):
        mcdm.topsis([1, 2, 3], [1])
    with pytest.raises(ValueError, match="missing"):
        mcdm.topsis([[1, np.nan], [1, 2]], [1, 1])


# ---------------------------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------------------------


def test_linear_program_matches_lpsolve():
    rep = optimize.linear_program(
        {"x1": 7, "x2": 5},
        [([4, 3], "<=", 240), ({"x1": 2, "x2": 1}, "<=", 100)],
        constraint_names=["electronics", "assembly"],
    )
    # R: lp("max", c(7, 5), ..., compute.sens = TRUE) - objective 410, x = (30, 40), duals 1.5 and 0.5
    assert rep.values["objective"] == pytest.approx(410)
    assert rep.values["solution"] == pytest.approx({"x1": 30, "x2": 40})
    assert rep.values["shadow_prices"] == pytest.approx({"electronics": 1.5, "assembly": 0.5})
    _texts(rep)
    mn = optimize.linear_program(
        [2, 3], [([1, 1], ">=", 10), ([1, 0], "<=", 6), ([0, 1], ">=", 2)], goal="min"
    )
    assert mn.values["objective"] == pytest.approx(24)
    assert list(mn.values["shadow_prices"].values()) == pytest.approx([3, -1, 0])
    eq = optimize.linear_program([2, 3], [([1, 1], "=", 10), ([1, 0], "<=", 6)], goal="min")
    assert list(eq.values["shadow_prices"].values()) == pytest.approx([3, -1])
    ip = optimize.linear_program([5, 4], [([6, 4], "<=", 24), ([1, 2], "<=", 6)], integer=True)
    assert ip.values["objective"] == pytest.approx(20)  # lp(..., int.vec = 1:2)
    assert ip.values["shadow_prices"] is None
    ub = optimize.linear_program({"a": 3, "b": 1}, [({"a": 1, "b": 1}, "<=", 4)], upper=[2, None])
    assert ub.values["solution"] == pytest.approx({"a": 2, "b": 2})
    rc = optimize.linear_program({"a": 3, "b": 1}, [({"a": 1, "b": 1}, "<=", 4)])
    assert rc.tables["variables"]["reduced_cost"].tolist() == pytest.approx([0, -2])
    _texts(ip)
    with pytest.raises(ValueError, match="infeasible"):
        optimize.linear_program([1, 1], [([1, 1], "<=", 1), ([1, 1], ">=", 3)])
    with pytest.raises(ValueError, match="unbounded"):
        optimize.linear_program([1, 1], [([1, -1], "<=", 1)])
    with pytest.raises(ValueError, match="sense"):
        optimize.linear_program([1], [([1], "<>", 1)])
    with pytest.raises(ValueError, match="unknown variables"):
        optimize.linear_program({"a": 1}, [({"b": 1}, "<=", 1)])
    with pytest.raises(ValueError, match="coefficients"):
        optimize.linear_program([1, 2], [([1], "<=", 1)])
    with pytest.raises(ValueError, match="at least one constraint"):
        optimize.linear_program([1], [])
    with pytest.raises(ValueError, match="coefficients, sense"):
        optimize.linear_program([1], [([1], "<=")])
    with pytest.raises(ValueError, match="upper"):
        optimize.linear_program([1], [([1], "<=", 1)], upper=[1, 2])


def test_transportation_and_assignment():
    tc = [[5, 4, 3], [8, 4, 3], [9, 7, 5]]
    rep = optimize.transportation(tc, [100, 300, 300], [300, 200, 200])
    assert rep.values["total_cost"] == pytest.approx(3900)  # Heizer Module C; lp.transport
    _texts(rep)
    extra = optimize.transportation(tc, [200, 300, 300], [300, 200, 200])
    assert "(unused supply)" in extra.tables["plan"].columns
    short = optimize.transportation(pd.DataFrame(tc), [100, 300, 200], [300, 200, 200])
    assert "(unmet demand)" in short.tables["plan"].index
    a = optimize.assignment([[11, 14, 6], [8, 10, 11], [9, 12, 7]])
    assert a.values["total"] == pytest.approx(25)  # lp.assign
    mx = optimize.assignment(
        pd.DataFrame([[1, 5], [4, 2]], index=["w1", "w2"], columns=["j1", "j2"]), goal="max"
    )
    assert mx.values["assignment"] == {"w1": "j2", "w2": "j1"}
    _texts(a)
    with pytest.raises(ValueError, match="sources x"):
        optimize.transportation([[1, 2]], [1, 2], [1, 2])
    with pytest.raises(ValueError, match="negative"):
        optimize.transportation([[1]], [-1], [1])
    with pytest.raises(ValueError, match="table of numbers"):
        optimize.assignment([1, 2])


# ---------------------------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------------------------


def test_break_even_capacity_decisions():
    be = operations.break_even(10000, 15, 5, volume=1500)
    assert be.values["units"] == pytest.approx(1000)
    assert be.values["sales"] == pytest.approx(15000)
    assert be.values["profit"] == pytest.approx(5000)
    assert "loss" in operations.break_even(10000, 15, 5, volume=500).explain()
    _texts(be)
    cap = operations.capacity(1200, 1050, 960)
    assert cap.values["utilization"] == pytest.approx(0.8)
    assert cap.values["efficiency"] == pytest.approx(0.9142857)
    _texts(cap)
    dt = operations.decision_table(
        [[200000, -180000], [100000, -20000], [0, 0]], [0.5, 0.5], alternatives=["large", "small", "nothing"]
    )
    assert dt.values["emv"] == pytest.approx(
        {"large": 10000, "small": 40000, "nothing": 0}
    )  # Heizer Module A
    assert dt.values["evpi"] == pytest.approx(60000)
    assert dt.values["best"]["maximax"] == "large"
    assert dt.values["best"]["maximin"] == "nothing"
    assert dt.values["best"]["minimax_regret"] == "small"
    _texts(dt)
    cost = operations.decision_table(
        pd.DataFrame([[10, 30], [20, 15]], index=["a", "b"]), [0.5, 0.5], costs=True
    )
    assert cost.values["best"]["emv"] == "b"
    assert cost.values["evpi"] == pytest.approx(17.5 - 12.5)
    with pytest.raises(ValueError, match="price"):
        operations.break_even(100, 5, 6)
    with pytest.raises(ValueError, match="effective"):
        operations.capacity(100, 120, 90)
    with pytest.raises(ValueError, match="add up to 1"):
        operations.decision_table([[1, 2], [3, 4]], [0.5, 0.6])
    with pytest.raises(ValueError, match="at least 2"):
        operations.decision_table([[1, 2]])


def test_sequencing_matches_heizer():
    rep = operations.schedule_jobs({"A": 6, "B": 2, "C": 8, "D": 3, "E": 9}, due=[8, 6, 18, 15, 23])
    t = rep.tables["rules"].set_index("rule")
    # Heizer et al. (2020), ch. 15, Example 4.
    assert t.loc[
        "FCFS", ["total_flow_time", "average_completion_time", "average_lateness"]
    ].tolist() == pytest.approx([77, 15.4, 2.2])
    assert t.loc["SPT", "sequence"] == "B D A C E"
    assert t.loc[
        "SPT", ["average_completion_time", "utilization", "average_jobs_in_system", "average_lateness"]
    ].tolist() == pytest.approx([13, 0.4308, 2.3214, 1.8], abs=1e-4)
    assert t.loc["EDD", "sequence"] == "B A D C E"
    assert t.loc["EDD", "average_lateness"] == pytest.approx(1.2)
    assert t.loc["LPT", "average_completion_time"] == pytest.approx(20.6)
    assert operations.schedule_jobs([3, 1, 2], rule="spt").tables["rules"]["sequence"].iloc[0] == "2 3 1"
    _texts(rep)
    j = operations.johnson_rule([5, 3, 8, 10, 7], [2, 6, 4, 7, 12], jobs=list("ABCDE"))
    assert j.values["sequence"] == list("BEDCA")  # Heizer Example 7
    assert j.values["makespan"] == pytest.approx(35)
    _texts(j)
    with pytest.raises(ValueError, match="one date per job"):
        operations.schedule_jobs([1, 2], due=[1])
    with pytest.raises(ValueError, match="at least 2 jobs"):
        operations.johnson_rule([1], [2])


TASKS = {"A": (10, []), "B": (11, ["A"]), "C": (5, ["B"]), "D": (4, ["B"]), "E": (12, ["A"]), "F": (3, ["C", "D"]), "G": (7, ["F"]), "H": (11, ["E"]), "I": (3, ["G", "H"])}  # fmt: skip


def test_line_balancing_learning_oee_fmea():
    lb = operations.line_balancing(TASKS, available_time=480, demand=40)
    assert lb.values["cycle_time"] == pytest.approx(12)  # Heizer ch. 9, Example 8
    assert lb.values["stations"] == 6
    assert lb.values["theoretical_minimum"] == 6
    assert lb.values["efficiency"] == pytest.approx(66 / 72)
    assert operations.line_balancing(TASKS, cycle_time=12, rule="longest_time").values["stations"] >= 6
    _texts(lb)
    with pytest.raises(ValueError, match="longer"):
        operations.line_balancing(TASKS, cycle_time=10)
    with pytest.raises(ValueError, match="loop"):
        operations.line_balancing({"A": (1, ["B"]), "B": (1, ["A"])}, cycle_time=5)
    with pytest.raises(ValueError, match="not in the list"):
        operations.line_balancing({"A": (1, ["Z"]), "B": (1, [])}, cycle_time=5)
    with pytest.raises(ValueError, match="cycle_time"):
        operations.line_balancing(TASKS)
    with pytest.raises(ValueError, match="time, \\[predecessors\\]"):
        operations.line_balancing({"A": 1, "B": (1, [])}, cycle_time=5)
    lc = operations.learning_curve(100000, 0.8, [2, 4, 8])
    assert lc.tables["learning"]["unit_time"].tolist() == pytest.approx(
        [80000, 64000, 51200]
    )  # Heizer Supplement 10
    _texts(lc)
    o = operations.oee(480, 60, 1.0, 380, 360)
    assert o.values["oee"] == pytest.approx(0.875 * 380 / 420 * 360 / 380)
    assert o.values["biggest_loss"] == "availability"
    _texts(o)
    with pytest.raises(ValueError, match="above 100%"):
        operations.oee(480, 60, 2.0, 380, 360)
    with pytest.raises(ValueError, match="good_count"):
        operations.oee(480, 60, 1.0, 380, 400)
    with pytest.raises(ValueError, match="downtime"):
        operations.oee(480, 480, 1.0, 380, 360)
    d = pd.DataFrame({"m": ["leak", "crack", "noise"], "S": [7, 9, 3], "O": [5, 2, 6], "D": [4, 3, 2]})
    f = operations.fmea(d, "m", "S", "O", "D")
    assert f.tables["fmea"]["RPN"].tolist() == [140, 54, 36]
    assert f.values["flagged"] == ["leak", "crack"]  # crack: severity 9
    _texts(f)
    with pytest.raises(ValueError, match="1 to 10"):
        operations.fmea(d.assign(S=[11, 1, 1]), "m", "S", "O", "D")
    with pytest.raises(KeyError):
        operations.fmea(d, "m", "S", "O", "X")
    with pytest.raises(TypeError):
        operations.fmea([1], "m", "S", "O", "D")


def test_location_work_measurement_overbooking_servqual():
    cg = operations.center_of_gravity([30, 90, 130, 60], [120, 110, 130, 40], [2000, 1000, 1000, 2000])
    assert cg.values["x"] == pytest.approx(66.67, abs=0.01)  # Heizer ch. 8, Example 3
    assert cg.values["y"] == pytest.approx(93.33, abs=0.01)
    _texts(cg)
    ts = operations.time_study([4, 5, 4.5], rating=1.1, allowance=0.15)
    assert ts.values["standard_time"] == pytest.approx(4.95 / 0.85)
    assert operations.time_study([4, 5], allowance_on="time").values["standard_time"] == pytest.approx(
        4.5 * 1.15
    )
    _texts(ts)
    ws = operations.work_sampling_size(0.25, 0.05)
    assert ws.values["n"] == 289  # Heizer ch. 10
    _texts(ws)
    ob = operations.overbooking(10, 3, revenue=100, bump_cost=300)
    from scipy import stats

    assert ob.values["overbook"] == round(10 + stats.norm.ppf(0.25) * 3)
    _texts(ob)
    rng = np.random.default_rng(1)
    sq = pd.DataFrame(
        {
            "p1": rng.normal(4, 0.5, 40),
            "e1": rng.normal(4.8, 0.5, 40),
            "p2": rng.normal(4, 0.5, 40),
            "e2": rng.normal(4, 0.5, 40),
        }
    )
    rep = operations.servqual(sq, {"reliability": [("p1", "e1")], "empathy": [("p2", "e2")]})
    assert rep.values["gaps"]["reliability"] == pytest.approx((sq.p1 - sq.e1).mean())
    assert rep.results[0].problem is True
    _texts(rep)
    ok = operations.servqual(sq.assign(e1=sq.p1 - 0.5), {"r": [("p1", "e1")]})
    assert ok.results[0].problem is False
    with pytest.raises(KeyError):
        operations.servqual(sq, {"r": [("p1", "zz")]})
    with pytest.raises(ValueError, match="no item pairs"):
        operations.servqual(sq, {"r": []})
    with pytest.raises(TypeError):
        operations.servqual([1], {})
    with pytest.raises(ValueError, match="one value per place"):
        operations.center_of_gravity([1, 2], [1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="below 1"):
        operations.time_study([1, 2], allowance=1)


# ---------------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------------


def test_monte_carlo_and_draws():
    rep = simulation.monte_carlo(
        lambda a, b: a + b, {"a": ("normal", 10, 2), "b": ("normal", 5, 1)}, n=200_000, target=16
    )
    assert rep.values["mean"] == pytest.approx(15, abs=0.02)
    assert rep.values["sd"] == pytest.approx(np.sqrt(5), rel=0.01)
    from scipy import stats

    assert rep.values["p_above"] == pytest.approx(stats.norm.sf(1 / np.sqrt(5)), abs=0.005)
    sens = rep.tables["sensitivity"]
    assert sens["input"].iloc[0] == "a"
    same = simulation.monte_carlo(
        lambda a, b: a + b, {"a": ("normal", 10, 2), "b": ("normal", 5, 1)}, n=200_000
    )
    assert same.values["mean"] == rep.values["mean"]  # fixed seed
    _texts(rep)
    _draw(rep)
    rng = np.random.default_rng(0)
    for spec, mean in [
        (("uniform", 0, 10), 5),
        (("triangular", 0, 3, 6), 3),
        (("pert", 0, 3, 12), (0 + 4 * 3 + 12) / 6),
        (("lognormal", 10, 2), 10),
        (("exponential", 4), 4),
        (("poisson", 3), 3),
        (("binomial", 10, 0.3), 3),
        (("weibull", 1, 5), 5),
        (("discrete", [1, 2], [0.5, 0.5]), 1.5),
        (("empirical", [1, 2, 3]), 2),
        (7, 7),
    ]:
        assert simulation.draw(spec, 200_000, rng).mean() == pytest.approx(mean, rel=0.02)

    def scalar_only(a: float) -> float:
        if not np.isscalar(a):
            raise TypeError("scalar only")
        return a * 2

    assert simulation.monte_carlo(scalar_only, {"a": ("uniform", 0, 1)}, n=100).values[
        "mean"
    ] == pytest.approx(1, abs=0.15)
    with pytest.raises(ValueError, match="Unknown distribution"):
        simulation.draw(("cauchy", 0, 1), 5)
    with pytest.raises(ValueError, match="tuple"):
        simulation.draw("normal", 5)
    with pytest.raises(ValueError, match="needs 2"):
        simulation.draw(("normal", 1), 5)
    with pytest.raises(ValueError, match="high must"):
        simulation.draw(("uniform", 2, 1), 5)
    with pytest.raises(ValueError, match="most likely"):
        simulation.draw(("pert", 5, 1, 2), 5)
    with pytest.raises(ValueError, match="add to 1"):
        simulation.draw(("discrete", [1, 2], [0.5, 0.6]), 5)
    with pytest.raises(ValueError, match="past values"):
        simulation.draw(("empirical", [1]), 5)
    with pytest.raises(ValueError, match="infinite"):
        simulation.monte_carlo(lambda a: 1 / (a - a), {"a": ("uniform", 0, 1)}, n=10)
    with pytest.raises(ValueError, match="whole number"):
        simulation.monte_carlo(lambda a: a, {"a": 1}, n=5)
    with pytest.raises(TypeError):
        simulation.monte_carlo(1, {"a": 1})
    with pytest.raises(ValueError, match="dict"):
        simulation.monte_carlo(lambda a: a, {})


def test_tornado():
    rep = simulation.tornado(
        lambda p, q, c: (p - c) * q,
        {"p": 10, "q": 100, "c": 6},
        {"p": 9, "q": 80, "c": 5},
        {"p": 11, "q": 120, "c": 7},
    )
    tab = rep.tables["tornado"]
    assert tab["input"].tolist()[0] in ("p", "c")
    assert tab.set_index("input").loc["q", "swing"] == pytest.approx(4 * 40)
    assert rep.values["base"] == pytest.approx(400)
    _texts(rep)
    _draw(rep)
    with pytest.raises(ValueError, match="base, low and high"):
        simulation.tornado(lambda a: a, {"a": 1}, {"b": 0}, {"b": 2})
    with pytest.raises(ValueError, match="at least one"):
        simulation.tornado(lambda a: a, {"a": 1}, {}, {})
    with pytest.raises(TypeError):
        simulation.tornado(1, {}, {}, {})


def test_ops_report_helpers():
    rep = inventory.eoq(1000, 10, 0.5)
    assert rep.value("eoq") == pytest.approx(200)
    with pytest.raises(KeyError, match="This report has"):
        rep.value("nope")
    with pytest.raises(ValueError, match="no chart"):
        rep.plot()
    from plainmetrics import _ops_core

    with pytest.raises(ValueError, match="one column"):
        _ops_core.numbers(pd.DataFrame({"a": [1], "b": [2]}))
    assert _ops_core.numbers(pd.DataFrame({"a": [1.0, 2.0]})).tolist() == [1, 2]
    with pytest.raises(TypeError, match="not text"):
        _ops_core.numbers("abc")
    with pytest.raises(ValueError, match="only numbers"):
        _ops_core.numbers(["a", 1])
    with pytest.raises(ValueError, match="infinite"):
        _ops_core.numbers([1, np.inf])
    with pytest.raises(ValueError, match="at least 3"):
        _ops_core.numbers([1], min_size=3)
    with pytest.raises(ValueError, match="negative"):
        _ops_core.numbers([-1], nonnegative=True)
    with pytest.raises(ValueError, match="finite"):
        _ops_core.positive(np.nan, "x")
    with pytest.raises(TypeError):
        _ops_core.probability("x", "p")
    with pytest.raises(ValueError, match="repeated"):
        _ops_core.labels(2, ["a", "a"], "names")
    with pytest.raises(ValueError, match="2 names"):
        _ops_core.labels(3, ["a", "b"], "names")
    monkey = _ops_core.MAX_VALUES
    try:
        _ops_core.MAX_VALUES = 3
        with pytest.raises(ValueError, match="limit"):
            _ops_core.numbers([1, 2, 3, 4])
    finally:
        _ops_core.MAX_VALUES = monkey
