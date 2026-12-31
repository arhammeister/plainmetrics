"""DEA, stochastic frontiers and nonlinear least squares (0.4.0).

References (tests/reference/efficiency.R): DEA scores from lpSolve, an independent
linear programming solver; stochastic frontier likelihoods written out by hand in R
and maximised with optim(); nonlinear least squares from R's nls().
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def hospitals():
    return pd.read_csv(DATA / "hospitals.csv").set_index("unit")


@pytest.fixture(scope="module")
def frontier_data():
    return pd.read_csv(DATA / "sfa_sim.csv")


CRS_IN = [
    1,
    1,
    0.8827083333,
    1,
    0.7634994823,
    0.8347712418,
    0.9019607843,
    0.7963338201,
    0.9603921569,
    0.8706467662,
    0.9550980392,
    0.9582043344,
]
VRS_IN = [1, 1, 0.8958333333, 1, 0.8818181818, 0.9389355742, 1, 0.798833194, 0.9893333333, 1, 1, 1]
CRS_OUT_PHI = [
    1,
    1,
    1.132877036,
    1,
    1.309758583,
    1.197932978,
    1.108695652,
    1.255754779,
    1.041241323,
    1.148571429,
    1.047012934,
    1.04361874,
]


def test_dea_scores_match_lpsolve(hospitals):
    X, Y = hospitals[["doctors", "nurses"]], hospitals[["outpatients", "inpatients"]]
    crs = pm.dea(X, Y)
    assert crs.efficiency.to_numpy() == pytest.approx(CRS_IN, abs=1e-8)
    vrs = pm.dea(X, Y, rts="vrs")
    assert vrs.efficiency.to_numpy() == pytest.approx(VRS_IN, abs=1e-8)
    out = pm.dea(X, Y, orientation="output")
    assert out.frame["phi"].to_numpy() == pytest.approx(CRS_OUT_PHI, abs=1e-8)
    # Under CRS the input and output scores are reciprocal (Cooper, Seiford and Tone, 2007).
    assert out.efficiency.to_numpy() == pytest.approx(crs.efficiency.to_numpy(), abs=1e-8)
    assert crs.scale_efficiency.to_numpy() == pytest.approx(np.array(CRS_IN) / np.array(VRS_IN), abs=1e-8)


def test_dea_peers_slacks_and_targets(hospitals):
    X, Y = hospitals[["doctors", "nurses"]], hospitals[["outpatients", "inpatients"]]
    r = pm.dea(X, Y)
    assert r.frame.loc["A", "peers"] == "A"
    assert set(r.frame.loc["E", "peers"].split(", ")) <= {"A", "B", "D"}
    # The benchmark (lambdas times the peers) uses no more input than the target and makes at least the output.
    lam = r.lambdas.to_numpy()
    assert np.all(lam @ X.to_numpy() <= r.targets.iloc[:, :2].to_numpy() + 1e-6)
    assert np.all(lam @ Y.to_numpy() >= Y.to_numpy() - 1e-6)
    assert np.all(r.frame.filter(like="slack_").to_numpy() >= -1e-9)
    text = str(r)
    assert "3 of 12 units are on the frontier" in text and "E (0.763)" in text
    assert "24% less" in text
    assert "unit di frontier" in r.explain("id") or "frontier" in r.explain("id")
    drs = pm.dea(X, Y, rts="drs")
    irs = pm.dea(X, Y, rts="irs")
    # NIRS and NDRS scores lie between CRS and VRS.
    assert np.all(drs.efficiency >= crs_eff(X, Y) - 1e-9) and np.all(
        irs.efficiency <= pm.dea(X, Y, "vrs").efficiency + 1e-9
    )
    assert drs.scale_efficiency is None
    assert "times its output" in str(pm.dea(X, Y, orientation="output"))


def crs_eff(X, Y):
    return pm.dea(X, Y).efficiency


def test_dea_single_ratio_case():
    # One input and one output under CRS: efficiency = (y/x) / max(y/x) (Charnes, Cooper and Rhodes, 1978).
    x = np.array([2.0, 4.0, 5.0, 10.0])
    y = np.array([1.0, 4.0, 3.0, 5.0])
    r = pm.dea(x, y)
    ratio = y / x
    assert r.efficiency.to_numpy() == pytest.approx(ratio / ratio.max())


def test_dea_inputs_are_checked(hospitals):
    X, Y = hospitals[["doctors", "nurses"]], hospitals[["outpatients", "inpatients"]]
    with pytest.raises(ValueError, match="rts"):
        pm.dea(X, Y, rts="big")
    with pytest.raises(ValueError, match="orientation"):
        pm.dea(X, Y, orientation="sideways")
    with pytest.raises(ValueError, match="negative"):
        pm.dea(-X, Y)
    with pytest.raises(ValueError, match="rows"):
        pm.dea(X.iloc[:5], Y)
    with pytest.raises(ValueError, match="missing"):
        pm.dea(X.replace(20, np.nan), Y)
    with pytest.raises(ValueError, match="positive"):
        pm.dea(X * 0, Y)
    with pytest.raises(ValueError, match="two units"):
        pm.dea([[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="names"):
        pm.dea(X, Y, names=["a"])


def test_sfa_half_normal_matches_r(frontier_data):
    d = frontier_data
    r = pm.sfa(d.lny, d[["lnk", "lnl"]])
    # R (hand-written likelihood, optim): b = (0.9730733466, 0.4060772102, 0.518754246),
    # sigma_v = 0.1508210147, sigma_u = 0.309416267, log-likelihood 5.354398837.
    assert r.params.to_numpy() == pytest.approx(
        [0.9730733466, 0.4060772102, 0.518754246, 0.1508210147, 0.309416267], abs=1e-5
    )
    assert r.llf == pytest.approx(5.354398837, abs=1e-6)
    # R: Battese-Coelli efficiencies of units 1-3 and their mean.
    assert r.efficiency.iloc[:3].to_numpy() == pytest.approx(
        [0.6557553861, 0.8134699304, 0.8204413959], abs=1e-5
    )
    assert r.efficiency.mean() == pytest.approx(0.7923881014, abs=1e-5)
    assert np.all((r.efficiency_jlms > 0) & (r.efficiency_jlms < 1))
    assert r.gamma == pytest.approx(0.309416267**2 / (0.309416267**2 + 0.1508210147**2), abs=1e-4)
    assert r.lambda_ == pytest.approx(0.309416267 / 0.1508210147, abs=1e-3)


def test_sfa_exponential_and_cost(frontier_data):
    d = frontier_data
    e = pm.sfa(d.lny, d[["lnk", "lnl"]], dist="exponential")
    # R: b = (0.848188102, 0.4058047496, 0.5187531458), sigma_v 0.2045279885, sigma_u 0.1230429414, llf 4.278958367.
    assert e.params.to_numpy() == pytest.approx(
        [0.848188102, 0.4058047496, 0.5187531458, 0.2045279885, 0.1230429414], abs=1e-5
    )
    assert e.llf == pytest.approx(4.278958367, abs=1e-6)
    c = pm.sfa(-d.lny, d[["lnk", "lnl"]], cost=True)
    # Flipping the sign of y turns the production frontier into a cost frontier with the same sigmas.
    assert c.params["sigma_u"] == pytest.approx(0.309416267, abs=1e-5)
    rep = pm.explain(c)
    assert pm.model_kind(c) == "sfa"
    assert "cost frontier" in rep.model and "above the best practice" in rep.fit[0]


def test_sfa_checks_and_report(frontier_data):
    d = frontier_data
    r = pm.sfa(d.lny, d[["lnk", "lnl"]])
    rep = pm.explain(r)
    assert rep.model == "Stochastic frontier analysis (production frontier, half-normal inefficiency)"
    keys = [x.key for x in rep.results]
    assert keys == ["sfa_skewness", "sfa_inefficiency"]
    lr = rep.results[1]
    assert lr.statistic == pytest.approx(2 * (r.llf - r.llf_ols))
    from scipy import stats

    assert lr.p_value == pytest.approx(0.5 * stats.chi2.sf(lr.statistic, 1))
    assert lr.problem is False
    assert "lnk: a 1% rise goes with about 0.406% more frontier output" in rep.coefficient("lnk").sentence
    assert "Rata-rata efisiensi" in rep.summary(language="id")
    # No inefficiency at all: symmetric noise only, so the skewness has the wrong sign or the LR test finds nothing.
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    y = 1 + 0.5 * x + rng.normal(scale=0.2, size=300) + 0.05 * rng.exponential(size=300)
    flat = pm.sfa(y, x)
    assert pm.skewness_check(flat).problem is True or pm.inefficiency_test(flat).problem is True


def test_sfa_inputs(frontier_data):
    d = frontier_data
    with pytest.raises(ValueError, match="dist"):
        pm.sfa(d.lny, d[["lnk"]], dist="gamma")
    with pytest.raises(ValueError, match="rows"):
        pm.sfa(d.lny, d[["lnk"]].iloc[:50])
    with pytest.raises(ValueError, match="missing"):
        pm.sfa(d.lny.replace(d.lny.iloc[0], np.nan), d[["lnk"]])
    with pytest.raises(ValueError, match="at least"):
        pm.sfa(d.lny.iloc[:8], d[["lnk"]].iloc[:8])
    with pytest.raises(TypeError):
        pm.inefficiency_test(object())
    with pytest.raises(TypeError):
        pm.skewness_check(object())
    arr = pm.sfa(d.lny.to_numpy(), d.lnk.to_numpy())
    assert list(arr.params.index) == ["const", "x1", "sigma_v", "sigma_u"]


def test_nls_matches_r_nls():
    P = pd.read_csv(DATA / "puromycin.csv")
    P = P[P.state == "treated"]
    res = pm.nls(lambda conc, Vm, K: Vm * conc / (K + conc), P.conc, P.rate, {"Vm": 200, "K": 0.05})
    # R: nls(rate ~ Vm * conc / (K + conc)): Vm 212.68358 (se 6.947146256), K 0.06412102739 (se 0.00828092242),
    # sigma 10.93365819 on 10 df.
    # R stops at its default tolerance (1e-5 relative), so agreement is to about 5 digits.
    assert res.params.to_numpy() == pytest.approx([212.68358, 0.06412102739], rel=1e-5)
    assert res.bse.to_numpy() == pytest.approx([6.947146256, 0.00828092242], rel=1e-5)
    assert res.sigma == pytest.approx(10.93365819, rel=1e-8)
    assert res.df_resid == 10 and res.converged
    assert res.cov_params().shape == (2, 2)
    rep = pm.explain(res)
    assert pm.model_kind(res) == "nls"
    assert [r.key for r in rep.results] == ["shapiro_wilk", "runs_test"]
    assert "rate" in rep.fit[1]
    assert "Kuadrat terkecil nonlinear" in rep.summary(language="id")
    assert "Nonlinear least squares" in str(res)


def test_nls_inputs_and_bounds():
    x = np.linspace(0, 5, 40)
    y = 3 * np.exp(-0.7 * x) + np.random.default_rng(0).normal(scale=0.05, size=40)
    res = pm.nls(lambda x, a, b: a * np.exp(-b * x), x, y, {"a": 1, "b": 0.1}, bounds=([0, 0], [10, 5]))
    assert res.params["a"] == pytest.approx(3, abs=0.1)
    with pytest.raises(TypeError):
        pm.nls("a * x", x, y, {"a": 1})
    with pytest.raises(ValueError, match="dictionary"):
        pm.nls(lambda x, a: a * x, x, y, {})
    with pytest.raises(ValueError, match="no parameter"):
        pm.nls(lambda x, a: a * x, x, y, {"c": 1})
    with pytest.raises(ValueError, match="missing"):
        pm.nls(lambda x, a: a * x, x, np.r_[y[:-1], np.nan], {"a": 1})
    with pytest.raises(ValueError, match="more observations"):
        pm.nls(lambda x, a, b: a * x + b, x[:2], y[:2], {"a": 1, "b": 1})
    with pytest.raises(ValueError, match="starting values"), np.errstate(invalid="ignore"):
        pm.nls(lambda x, a: np.log(a) * x, x, y, {"a": -1.0})
    with pytest.raises(ValueError, match="returned"):
        pm.nls(lambda x, a: np.r_[a * x, 1.0], x, y, {"a": 1})
