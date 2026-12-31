"""Tests for plainmetrics.efa (exploratory factor analysis).

Reference values come from R 4.3.3 with psych 2.4.1 and GPArotation 2024.2-1,
run on psych::bfi (items = bfi[1:25], N = 2800) and datasets::Harman74.cor
(n.obs = 145). The R code for each case is written next to the test, e.g.
``# R: fa(bfi[1:25], nfactors=5)``. Numbers are in ``REF`` at the bottom of
this file (exported with jsonlite::toJSON(digits=NA)).

Tolerances: plainmetrics runs the same optimiser settings as psych (L-BFGS-B,
parscale 0.01, factr 1e7), so every number agrees to about 1e-12 before
rounding (scipy 1.15 to 1.18 tested). REF keeps 6 decimals for loadings and 10
for most statistics; the tests use 1e-5 for loadings and 1e-5 (relative) for
fit statistics, which leaves room for other scipy versions of L-BFGS-B.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _efa_core as core
from plainmetrics._methods_core import ADVICE_KEYS, MethodReport
from plainmetrics.efa import (
    EFAResult,
    MAPResult,
    ParallelResult,
    bartlett_sphericity,
    efa,
    kmo,
    map_test,
    parallel_analysis,
)

# The module itself (pm.efa is the function once it is exported from plainmetrics).
efa_mod = importlib.import_module("plainmetrics.efa")

ITEMS = [f"{t}{i}" for t in "ACENO" for i in range(1, 6)]


@pytest.fixture(scope="module")
def bfi() -> pd.DataFrame:
    return pm.datasets.load("bfi")


@pytest.fixture(scope="module")
def items(bfi: pd.DataFrame) -> pd.DataFrame:
    return bfi[ITEMS]


@pytest.fixture(scope="module")
def harman() -> pd.DataFrame:
    return pm.datasets.load("harman74")


@pytest.fixture(scope="module")
def fit5(items: pd.DataFrame) -> EFAResult:
    return efa(items, n_factors=5)


@pytest.fixture(scope="module")
def fit6(items: pd.DataFrame) -> EFAResult:
    return efa(items, n_factors=6)


@pytest.fixture(scope="module")
def fit1(items: pd.DataFrame) -> EFAResult:
    # R: fa(bfi[1:25], nfactors=1)
    return efa(items, n_factors=1)


@pytest.fixture(scope="module")
def fit_vm(items: pd.DataFrame) -> EFAResult:
    # R: fa(bfi[1:25], nfactors=5, rotate="varimax")
    return efa(items, n_factors=5, rotation="varimax")


def _close(ours: object, ref: object, tol: float) -> None:
    a = np.asarray(ours, dtype=float)
    b = np.asarray(ref, dtype=float)
    assert a.size == b.size
    b = b.reshape(a.shape)
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def _compare(fit: EFAResult, ref: dict, tol: float = 1e-5, fit_tol: float = 1e-5) -> None:
    """Compare a fit with an R psych::fa result (same factor names, order and signs)."""
    assert fit.factor_names == ref["colnames"]
    _close(fit.loadings.to_numpy(), ref["loadings"], tol)
    _close(fit.communalities, ref["h2"], tol)
    _close(fit.complexity, ref["com"], 10 * tol)
    _close(fit.variance.to_numpy()[: len(ref["vacc"])], ref["vacc"], tol)
    _close(fit.reduced_eigenvalues, ref["values"], tol)
    if "Phi" in ref:
        assert fit.phi is not None
        _close(fit.phi.to_numpy(), ref["Phi"], tol)
    else:
        assert fit.phi is None
    f = fit.fit
    pairs = {
        "objective": "objective",
        "chi_square": "STATISTIC",
        "dof": "dof",
        "null_objective": "null.model",
        "null_chi_square": "null.chisq",
        "tli": "TLI",
        "bic": "BIC",
        "sabic": "SABIC",
        "rmsr": "rms",
        "crms": "crms",
        "empirical_chi_square": "chi",
        "fit": "fit",
        "fit_off": "fit.off",
        "harmonic_n": "nh",
    }
    for ours, theirs in pairs.items():
        if theirs in ref:
            assert f[ours] == pytest.approx(ref[theirs], rel=fit_tol, abs=fit_tol), ours
    if "EBIC" in ref:  # empirical chi-square x N: tiny loading differences show up here
        assert f["ebic"] == pytest.approx(ref["EBIC"], abs=1e-3)
    if "RMSEA" in ref:
        r = [np.nan if v is None else v for v in ref["RMSEA"][:3]]
        _close([f["rmsea"], f["rmsea_lower"], f["rmsea_upper"]], r, 1e-6)
    if "PVAL" in ref:
        assert f["p_value"] == pytest.approx(ref["PVAL"], rel=1e-3, abs=1e-300)
    _close(fit.score_adequacy["multiple_R2"], ref["R2"], tol)


# ---------------------------------------------------------------------------------------------------
# Numbers against R psych
# ---------------------------------------------------------------------------------------------------


def test_default_minres_oblimin_matches_psych(fit5: EFAResult) -> None:
    # R: fa(bfi[1:25], nfactors=5)  (fm="minres", rotate="oblimin", use="pairwise")
    _compare(fit5, REF["bfi_minres_oblimin"])
    _close(
        fit5.structure.to_numpy(),
        np.asarray(REF["bfi_minres_oblimin"]["loadings"]) @ np.asarray(REF["bfi_minres_oblimin"]["Phi"]),
        1e-5,
    )
    assert fit5.uniquenesses.to_numpy() == pytest.approx(1 - fit5.communalities.to_numpy())
    assert fit5.n_obs == 2800
    # R: f$hyperplane; mean(f$complexity)
    assert fit5.hyperplane.tolist() == [15, 14, 18, 15, 18]
    assert fit5.mean_complexity == pytest.approx(1.507776, abs=1e-6)


@pytest.mark.parametrize(
    ("case", "kwargs"),
    [
        (
            "bfi_ml_varimax",
            {"method": "ml", "rotation": "varimax"},
        ),  # R: fa(bfi[1:25], 5, fm="ml", rotate="varimax")
        (
            "bfi_pa_promax",
            {"method": "pa", "rotation": "promax"},
        ),  # R: fa(bfi[1:25], 5, fm="pa", rotate="promax")
        (
            "bfi_uls_quartimax",
            {"method": "uls", "rotation": "quartimax"},
        ),  # R: fa(..., fm="uls", rotate="quartimax")
        ("bfi_minres_geominQ", {"rotation": "geomin"}),  # R: fa(bfi[1:25], 5, rotate="geominQ")
        ("bfi_minres_geominT", {"rotation": "geominT"}),  # R: fa(bfi[1:25], 5, rotate="geominT")
        ("bfi_minres_none", {"rotation": "none"}),  # R: fa(bfi[1:25], 5, rotate="none")
        ("bfi_ml_oblimin", {"method": "ml"}),  # R: fa(bfi[1:25], 5, fm="ml")
    ],
)
def test_methods_and_rotations_match_psych(items: pd.DataFrame, case: str, kwargs: dict) -> None:
    fit = efa(items, n_factors=5, scores=None, n_iter=2, **kwargs)
    _compare(fit, REF[case])


def test_one_factor_matches_psych(fit1: EFAResult) -> None:
    # R: fa(bfi[1:25], nfactors=1)
    fit = fit1
    _compare(fit, REF["bfi_minres_1"])
    assert fit.rotation == "none"
    keys = [c.key for c in fit.checks]
    assert "efa_rotation" not in keys and "efa_cross_loadings" not in keys


def test_listwise_matches_psych(items: pd.DataFrame) -> None:
    # R: fa(na.omit(bfi[1:25]), nfactors=5)
    fit = efa(items, n_factors=5, missing="listwise")
    _compare(fit, REF["bfi_listwise"])
    assert fit.n_obs == 2436
    assert any("listwise" in n[0] for n in fit.notes)
    assert fit.scores is not None and len(fit.scores) == 2436


def test_correlation_matrix_input_matches_psych(harman: pd.DataFrame) -> None:
    # R: fa(Harman74.cor$cov, nfactors=4, n.obs=145); fm="ml", rotate="promax"; fm="pa", rotate="varimax"
    _compare(efa(harman, n_factors=4, n_obs=145), REF["harman_minres"])
    _compare(efa(harman, n_factors=4, n_obs=145, method="ml", rotation="promax"), REF["harman_ml_promax"])
    _compare(efa(harman, n_factors=4, n_obs=145, method="pa", rotation="varimax"), REF["harman_pa_varimax"])


def test_matrix_without_n_obs(harman: pd.DataFrame) -> None:
    # R: fa(Harman74.cor$cov, nfactors=4)  -> no chi-square, TLI, RMSEA or BIC
    fit = efa(harman, n_factors=4)
    ref = REF["harman_nonobs"]
    _close(fit.loadings.to_numpy(), ref["loadings"], 1e-5)
    assert fit.fit["rmsr"] == pytest.approx(ref["rms"], abs=1e-8)
    assert np.isnan(fit.fit["chi_square"]) and np.isnan(fit.fit["tli"]) and np.isnan(fit.fit["rmsea"])
    assert fit.parallel is None and fit.n_obs is None
    keys = {c.key: c for c in fit.checks}
    assert keys["efa_bartlett"].problem is None and keys["efa_sample_size"].problem is None
    assert "efa_fit" not in keys
    assert fit.scores is None and any("raw answers" in n[0] for n in fit.notes)
    assert "Catatan" in fit.explain(
        language="id"
    ) and "Skor faktor membutuhkan jawaban mentah" in fit.summary("id")
    text = fit.explain()
    assert "need the number of people" in text


def test_ndarray_and_covariance_input() -> None:
    # R: fa(ability.cov$cov, nfactors=2, n.obs=112, fm="ml")  (a covariance matrix; psych uses cov2cor)
    cov = np.array(
        [
            [24.641, 5.991, 33.520, 6.023, 20.755, 29.701],
            [5.991, 6.700, 18.137, 1.782, 4.936, 7.204],
            [33.520, 18.137, 149.831, 19.424, 31.430, 50.753],
            [6.023, 1.782, 19.424, 12.711, 4.757, 9.075],
            [20.755, 4.936, 31.430, 4.757, 52.604, 66.762],
            [29.701, 7.204, 50.753, 9.075, 66.762, 135.292],
        ]
    )
    fit = efa(cov, n_factors=2, n_obs=112, method="ml")
    ref = REF["ability_cov"]
    # ML on this small matrix is flat near the optimum: agreement is 3e-6 here
    _close(fit.loadings.to_numpy(), ref["loadings"], 5e-6)
    _close(fit.phi.to_numpy(), ref["Phi"], 5e-6)  # type: ignore[union-attr]
    assert fit.fit["chi_square"] == pytest.approx(ref["STATISTIC"], abs=1e-4)
    assert fit.fit["tli"] == pytest.approx(ref["TLI"], abs=1e-5)
    assert fit.variables == [f"V{i}" for i in range(1, 7)]
    assert any("covariance" in n[0] for n in fit.notes)
    # the same matrix as correlations gives the same answer, R: fa(cov2cor(ability.cov$cov), 2, n.obs=112, fm="ml")
    fit2 = efa(core.cov2cor(cov), n_factors=2, n_obs=112, method="ml")
    _close(fit2.loadings.to_numpy(), REF["ability_ml"]["loadings"], 5e-6)


def test_factor_scores_match_psych(items: pd.DataFrame, fit5: EFAResult, fit_vm: EFAResult) -> None:
    # R: f <- fa(bfi[1:25], 5); f$scores[c(1,2,3,10,100),]; scores="Bartlett"; scores="tenBerge"
    rows = [0, 1, 2, 9, 99]
    assert fit5.scores is not None
    _close(fit5.scores.iloc[rows].to_numpy(), REF["scores"]["scores_reg"], 1e-5)
    st = REF["scores_stats"]
    _close(fit5.scores.mean().to_numpy(), st["mean"], 1e-6)
    _close(fit5.scores.std().to_numpy(), st["sd"], 1e-7)
    assert int(fit5.scores.iloc[:, 0].isna().sum()) == st["nna"]
    assert list(fit5.scores.index[:3]) == list(items.index[:3])
    bart = efa(items, n_factors=5, scores="bartlett", n_iter=2)
    _close(bart.scores.iloc[rows].to_numpy(), REF["scores"]["scores_bart"], 1e-5)  # type: ignore[union-attr]
    tb = efa(items, n_factors=5, scores="tenBerge", n_iter=2)
    _close(tb.scores.iloc[rows].to_numpy(), REF["scores"]["scores_tb"], 1e-5)  # type: ignore[union-attr]
    # ten Berge weights keep the factor correlations: cov2cor(W'RW) = Phi (ten Berge et al., 1999)
    w = tb.score_weights.to_numpy()
    r = tb.correlation.to_numpy()
    _close(core.cov2cor(w.T @ r @ w), tb.phi.to_numpy(), 1e-6)  # type: ignore[union-attr]
    # R: fa(bfi[1:25], 5, rotate="varimax")$scores[1:3,]
    vm = fit_vm
    assert vm.hyperplane.tolist() == [15, 10, 17, 15, 17]  # R: fa(bfi[1:25], 5, rotate="varimax")$hyperplane
    _close(vm.scores.iloc[:3].to_numpy(), REF["scores"]["scores_varimax"], 1e-5)  # type: ignore[union-attr]
    none = efa(items, n_factors=5, scores=None, n_iter=2)
    assert none.scores is None and none.score_method is None


def test_spearman_matches_psych(items: pd.DataFrame) -> None:
    # R: cor(bfi[1:25], use="pairwise", method="spearman"); fa(bfi[1:25], 5, cor="spearman")
    r = core.correlation_matrix(items.to_numpy(float), "spearman")
    _close(r[:3, :3], REF["spearman"]["r3"], 1e-12)
    fit = efa(items, n_factors=5, correlation="spearman", scores=None, n_iter=2)
    _close(fit.loadings.to_numpy(), REF["spearman"]["loadings"], 1e-5)
    assert fit.fit["chi_square"] == pytest.approx(REF["spearman"]["STATISTIC"], abs=1e-5)
    assert fit.fit["rmsr"] == pytest.approx(REF["spearman"]["rms"], abs=1e-11)
    # complete data: spearman = pearson of ranks
    x = np.random.default_rng(0).normal(size=(50, 4))
    assert core.correlation_matrix(x, "spearman") == pytest.approx(
        pd.DataFrame(x).corr("spearman").to_numpy()
    )


def test_principal_axis_iterations_match_psych(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    # R: f <- fa(bfi[1:25], 1, fm="pa"); length(f$communality.iterations)
    fit = efa(items, n_factors=1, method="pa", n_iter=2)
    _close(fit.loadings.to_numpy(), REF["pa1"]["loadings"], 1e-7)
    assert fit.iterations == REF["pa1"]["iters"]
    # R: fa(Harman74.cor$cov, 3, fm="pa", max.iter=3) -> "maximum iteration exceeded"
    fit3 = efa(harman, n_factors=3, n_obs=145, method="pa", max_iter=3)
    _close(fit3.loadings.to_numpy(), REF["pa_maxiter"]["loadings"], 1e-7)
    assert fit3.iterations == REF["pa_maxiter"]["iters"]
    conv = {c.key: c for c in fit3.checks}["efa_convergence"]
    assert conv.problem is True and not fit3.converged
    assert "did not converge" in conv.verdict
    d = pm.advise(fit3).decision("efa")
    assert "improper" in d.text("title") and d.recommended == "A" and "n_factors=2" in d.option("A").code


def test_alpha_per_factor_matches_psych(fit5: EFAResult) -> None:
    # R: keys <- factor2cluster(f$loadings); x <- bfi[items]; x[,rev] <- 7 - x[,rev]; alpha(x)$total
    rel = fit5.reliability
    for f, ref in REF["alpha"].items():
        assert rel.loc[f, "alpha_raw"] == pytest.approx(ref[0], abs=1e-7)
        assert rel.loc[f, "alpha_std"] == pytest.approx(ref[1], abs=1e-7)
    assert rel.loc["MR1", "reversed"] == "E1, E2"
    assert rel.loc["MR2", "n_items"] == 5


def test_kmo_matches_psych(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    # R: KMO(bfi[1:25]); KMO(Harman74.cor$cov)
    res = kmo(items)
    assert res.statistic == pytest.approx(REF["kmo"]["MSA"], abs=1e-9)
    _close(list(res.details["msa"].values()), REF["kmo"]["MSAi"], 1e-9)
    assert res.key == "efa_kmo" and res.problem is False
    assert "meritorious" in res.verdict and "sangat baik" in res.text("verdict", "id")
    assert res.details["items"].key == "efa_msa"
    assert list(res.details["msa_table"].index) == ITEMS
    rh = kmo(harman)
    assert rh.statistic == pytest.approx(REF["kmo_harman"]["MSA"], abs=1e-9)
    _close(list(rh.details["msa"].values()), REF["kmo_harman"]["MSAi"], 1e-9)


def test_bartlett_matches_psych(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    # R: cortest.bartlett(cor(bfi[1:25], use="pairwise"), n=2800); cortest.bartlett(Harman74.cor$cov, n=145)
    res = bartlett_sphericity(items)
    assert res.statistic == pytest.approx(REF["bartlett"]["chisq"], abs=1e-5)
    assert res.details["df"] == REF["bartlett"]["df"]
    assert res.p_value == pytest.approx(0.0, abs=1e-300) and res.problem is False
    rh = bartlett_sphericity(harman, n_obs=145)
    assert rh.statistic == pytest.approx(REF["bartlett_harman"]["chisq"], abs=1e-7)
    assert rh.details["df"] == 276
    no_n = bartlett_sphericity(harman)
    assert no_n.problem is None and no_n.p_value is None
    with pytest.raises(ValueError, match="alpha"):
        bartlett_sphericity(items, alpha=2)


def test_smc_and_eigenvalues_match_psych(items: pd.DataFrame, fit5: EFAResult) -> None:
    # R: smc(bfi[1:25]); fa.parallel(bfi[1:25])$pc.values and $fa.values
    r = fit5.correlation.to_numpy()
    _close(core.smc(r), REF["smc"], 1e-10)
    _close(fit5.eigenvalues, REF["parallel"]["pc.values"], 1e-9)
    pa = fit5.parallel
    assert pa is not None
    _close(pa.table["pc_observed"], REF["parallel"]["pc.values"], 1e-9)
    _close(pa.table["fa_observed"], REF["parallel"]["fa.values"], 1e-9)


def test_map_matches_psych(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    # R: VSS(bfi[1:25], n=8)$map; VSS(Harman74.cor$cov, n=8, n.obs=145)$map; n=24
    res = map_test(items)
    assert isinstance(res, MAPResult)
    _close(res.table["map"], REF["map"], 1e-9)
    assert res.n_factors == int(np.argmin(REF["map"])) + 1 == 5
    _close(map_test(harman).table["map"], REF["map_harman"], 1e-9)
    full = map_test(harman, max_factors=24)
    ref = [v for v in REF["map_all"] if v is not None]
    _close(full.table["map"], ref, 1e-9)
    assert len(full.table) == 23
    assert res.step0 > res.table["map"].min()
    assert repr(res) == "MAPResult(n_factors=5)"


def test_parallel_analysis_matches_psych_plausibly(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    # R: set.seed(1); fa.parallel(bfi[1:25]) -> nfact = 6, ncomp = 6 (random: compared by plausibility)
    pa = parallel_analysis(items, n_iter=20, seed=1)
    assert isinstance(pa, ParallelResult)
    assert pa.n_factors == REF["parallel"]["nfact"] and pa.n_components == REF["parallel"]["ncomp"]
    # psych's simulated means (pc.sim, fa.sim) are random too; ours should be within 0.03. The first
    # factor eigenvalue of pure noise is unstable (a few random sets give a near-Heywood one-factor
    # solution, in psych too), so it only has to be within 0.1.
    _close(pa.table["pc_sim_mean"], REF["parallel"]["pc.sim"], 0.03)
    _close(pa.table["fa_sim_mean"].iloc[1:], REF["parallel"]["fa.sim"][1:], 0.03)
    assert abs(pa.table["fa_sim_mean"].iloc[0] - REF["parallel"]["fa.sim"][0]) < 0.1
    assert {"pc_resampled_q", "fa_resampled_q"} <= set(pa.table.columns) and pa.resampled
    assert pa.kaiser == 6
    # R: set.seed(1); fa.parallel(Harman74.cor$cov, n.obs=145) -> nfact = 4, ncomp = 3
    ph = parallel_analysis(harman, n_obs=145, seed=1)
    assert (ph.n_factors, ph.n_components) == (
        REF["parallel_harman"]["nfact"],
        REF["parallel_harman"]["ncomp"],
    )
    _close(ph.table["fa_observed"], REF["parallel_harman"]["fa.values"], 1e-9)
    assert not ph.resampled and "pc_resampled_q" not in ph.table
    # same seed, same answer
    again = parallel_analysis(harman, n_obs=145, seed=1)
    pd.testing.assert_frame_equal(ph.table, again.table)
    mean_based = parallel_analysis(harman, n_obs=145, seed=1, quantile=0.5)
    assert mean_based.n_factors >= ph.n_factors
    assert repr(ph).startswith("ParallelResult(n_factors=4")


# ---------------------------------------------------------------------------------------------------
# Defaults, options and edge cases
# ---------------------------------------------------------------------------------------------------


def test_default_number_of_factors_from_parallel_analysis(items: pd.DataFrame, bfi: pd.DataFrame) -> None:
    fit = efa(bfi, columns=ITEMS)
    assert fit.n_factors == 6 and fit.n_factors_chosen_by == "parallel"
    assert "chosen by parallel analysis" in fit.explain()
    assert repr(fit).startswith("EFAResult(n_factors=6")


def test_aliases_and_rotation_none(items: pd.DataFrame) -> None:
    a = efa(items, n_factors=3, rotation="quartimin", scores=None, n_iter=2)
    b = efa(items, n_factors=3, rotation="OBLIMIN", scores=None, n_iter=2)
    pd.testing.assert_frame_equal(a.loadings, b.loadings)
    c = efa(items, n_factors=3, rotation=None, scores=None, n_iter=2)
    assert c.rotation == "none" and c.phi is None
    rot = {r.key: r for r in c.checks}["efa_rotation"]
    assert rot.problem is True and rot.outcome == "none"
    d = efa(items, n_factors=3, rotation="geominQ", scores=None, n_iter=2)
    e = efa(items, n_factors=3, rotation="geomin", scores=None, n_iter=2)
    pd.testing.assert_frame_equal(d.loadings, e.loadings)
    assert efa(items, n_factors=3, method="ML", scores=None, n_iter=2).method == "ml"


def test_orthogonal_rotation_check(fit_vm: EFAResult) -> None:
    vm = fit_vm
    rot = {r.key: r for r in vm.checks}["efa_rotation"]
    assert rot.problem is True and rot.outcome == "orthogonal_bad"
    assert vm.structure.equals(vm.loadings)
    # two nearly independent factors: varimax is fine
    rng = np.random.default_rng(5)
    f = rng.normal(size=(600, 2))
    x = np.column_stack(
        [f[:, 0] + rng.normal(scale=0.6, size=600) for _ in range(4)]
        + [f[:, 1] + rng.normal(scale=0.6, size=600) for _ in range(4)]
    )
    ok = efa(pd.DataFrame(x, columns=[f"x{i}" for i in range(8)]), n_factors=2, rotation="varimax")
    r2 = {r.key: r for r in ok.checks}
    assert r2["efa_rotation"].problem is False and r2["efa_rotation"].outcome == "orthogonal_ok"
    ob = efa(pd.DataFrame(x, columns=[f"x{i}" for i in range(8)]), n_factors=2)
    r3 = {r.key: r for r in ob.checks}
    assert r3["efa_rotation"].problem is False and "below .32" in r3["efa_rotation"].verdict
    assert r3["efa_n_factors"].problem is False and r3["efa_cross_loadings"].problem is False
    assert r3["efa_few_items"].problem is False and r3["efa_heywood"].problem is False
    assert pm.advise(ob).decisions == [] or all(d.issue == "efa" for d in pm.advise(ob).decisions)


def test_heywood_case_is_flagged_and_advised() -> None:
    r = np.array([[1, 0.8, 0.8, 0.3], [0.8, 1, 0.6, 0.3], [0.8, 0.6, 1, 0.3], [0.3, 0.3, 0.3, 1.0]])
    fit = efa(r, n_factors=1, n_obs=200)
    hey = {c.key: c for c in fit.checks}["efa_heywood"]
    assert hey.problem is True and "V1" in hey.verdict and "Heywood" in hey.verdict
    adv = pm.advise(fit)
    d = adv.decision("efa")
    assert (
        "improper" in d.text("title") and d.recommended == "B"
    )  # one factor: "one factor fewer" is impossible
    assert "not possible here" in d.option("A").when
    assert "tidak layak" in d.text("title", "id")


def test_not_positive_definite_matrix_is_smoothed() -> None:
    r = np.array([[1, 0.9, 0.9, 0.3], [0.9, 1, 0.5, 0.3], [0.9, 0.5, 1, 0.3], [0.3, 0.3, 0.3, 1.0]])
    fit = efa(r, n_factors=1, n_obs=200)
    assert any("positive definite" in n[0] for n in fit.notes)
    assert np.isfinite(fit.kmo_value) and fit.smoothed
    assert np.isfinite(kmo(r).statistic)  # type: ignore[arg-type]
    assert kmo(r).details["smoothed"] is True
    sm, changed = core.cor_smooth(r)
    assert changed and np.linalg.eigvalsh(sm).min() > 0 and np.allclose(np.diag(sm), 1)


def test_poor_data_gets_suitability_advice() -> None:
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.standard_normal((150, 6)), columns=list("abcdef"))
    fit = efa(x, n_factors=1)
    keys = {c.key: c for c in fit.checks}
    assert keys["efa_kmo"].problem is True and keys["efa_bartlett"].problem is True
    assert keys["efa_msa"].problem is True and keys["efa_weak_items"].problem is True
    d = pm.advise(fit).decision("efa")
    assert d.recommended == "C" and "suitability" in d.text("title")
    text = pm.advise(fit).explain()
    assert "Do not factor these items" in text


def test_borderline_kmo_and_small_sample() -> None:
    rng = np.random.default_rng(11)
    f = rng.normal(size=(60, 1))
    x = pd.DataFrame(f * 0.5 + rng.normal(size=(60, 6)), columns=[f"q{i}" for i in range(6)])
    fit = efa(x, n_factors=1)
    keys = {c.key: c for c in fit.checks}
    assert keys["efa_sample_size"].problem is True
    assert "too few" in keys["efa_sample_size"].verdict
    res, _, val, _ = efa_mod._kmo_results(
        ["a", "b", "c"], np.array([[1, 0.2, 0.1], [0.2, 1, 0.15], [0.1, 0.15, 1]])
    )
    assert val < 0.6
    assert res.problem in (None, True)
    lab = efa_mod._kmo_label(0.55)
    assert lab[0].startswith("miserable")
    res2, *_ = efa_mod._kmo_results(["a", "b", "c", "d"], _block([0.45, 0.45, 0.45, 0.2]))
    assert res2.outcome in ("borderline", "poor", "ok")


def _block(load: list[float]) -> np.ndarray:
    lam = np.asarray(load)
    r = np.outer(lam, lam)
    np.fill_diagonal(r, 1.0)
    return r


def test_kmo_outcomes_cover_every_band() -> None:
    seen = set()
    for a in (0.3, 0.45, 0.6, 0.75, 0.9):
        r = _block([a] * 4 + [0.05])
        res, items, val, msa = efa_mod._kmo_results([f"v{i}" for i in range(5)], r)
        seen.add(res.outcome)
        seen.add(items.outcome)
    assert "ok" in seen and len(seen) >= 2
    r = np.array([[1, 0.01, 0.02], [0.01, 1, 0.015], [0.02, 0.015, 1]])
    res, *_ = efa_mod._kmo_results(["a", "b", "c"], r)
    # tiny correlations give a KMO near .50
    assert 0.4 < res.statistic < 0.6  # type: ignore[operator]
    for v, word in [
        (0.95, "marvellous"),
        (0.85, "meritorious"),
        (0.75, "middling"),
        (0.65, "mediocre"),
        (0.3, "unacceptable"),
    ]:
        assert efa_mod._kmo_label(v)[0].startswith(word)


def test_borderline_sample_size_with_low_communalities() -> None:
    rng = np.random.default_rng(21)
    f = rng.normal(size=(150, 1))
    x = pd.DataFrame(f * 0.55 + rng.normal(size=(150, 20)), columns=[f"q{i}" for i in range(20)])
    fit = efa(x, n_factors=1)
    ss = {c.key: c for c in fit.checks}["efa_sample_size"]
    assert ss.problem is None and ss.outcome == "borderline"


def test_few_items_and_cross_loadings(fit6: EFAResult) -> None:
    fit = fit6
    keys = {c.key: c for c in fit.checks}
    assert keys["efa_few_items"].problem is True and "MR6" in keys["efa_few_items"].verdict
    assert keys["efa_cross_loadings"].problem is True
    d = pm.advise(fit).decision("efa")
    assert d.issue == "efa" and len(d.options) == 3


def test_problem_items_decision(fit5: EFAResult) -> None:
    fit = fit5
    # replace the number-of-factors check by an agreeing one so the item dilemma is weighed
    results = [c for c in fit.checks if c.key != "efa_n_factors"]
    d = efa_mod._advise_efa(results, None)
    assert "problem items" in d.text("title")
    assert d.recommended is None
    assert any(o.letter == "B" and "content validity" in o.label for o in d.options)


def test_rotation_decision_and_fallback(fit_vm: EFAResult, fit5: EFAResult) -> None:
    vm = fit_vm
    results = [c for c in vm.checks if c.key in ("efa_rotation", "efa_kmo")]
    d = efa_mod._advise_efa(results, None)
    assert "rotation" in d.text("title") and d.recommended == "A"
    fit = fit5
    only_fit = [c for c in fit.checks if c.key in ("efa_fit", "efa_kmo")]
    d2 = efa_mod._advise_efa(only_fit, None)
    assert "worth a look" in d2.text("title") and d2.recommended is None
    assert d2.sources == ["hu_bentler1999", "browne_cudeck1993"]
    fine = [c for c in fit.checks if c.problem is False]
    assert efa_mod._advise_efa(fine, None) is None


def test_close_call_cross_loading() -> None:
    rng = np.random.default_rng(8)
    f = rng.normal(size=(800, 2))
    cols = [f[:, 0] * 0.8 + rng.normal(scale=0.6, size=800) for _ in range(4)]
    cols += [f[:, 1] * 0.8 + rng.normal(scale=0.6, size=800) for _ in range(4)]
    cols.append(f[:, 0] * 0.5 + f[:, 1] * 0.32 + rng.normal(scale=0.8, size=800))
    x = pd.DataFrame(np.column_stack(cols), columns=[f"x{i}" for i in range(9)])
    fit = efa(x, n_factors=2, rotation="varimax")
    cl = {c.key: c for c in fit.checks}["efa_cross_loadings"]
    assert cl.outcome in ("close", "cross")


def test_fit_check_bands(fit1: EFAResult, fit6: EFAResult) -> None:
    one = fit1
    fc = {c.key: c for c in one.checks}["efa_fit"]
    assert fc.problem is True and fc.outcome == "poor"
    six = fit6
    assert {c.key: c for c in six.checks}["efa_fit"].problem is False


def test_alpha_bands_and_missing_alpha(harman: pd.DataFrame) -> None:
    fit = efa(harman, n_factors=4, n_obs=145)
    rel = fit.reliability
    assert rel["alpha_raw"].isna().all() and rel["alpha_std"].notna().any()
    a = {c.key: c for c in fit.checks}["efa_alpha"]
    assert a.details["kind"] == "alpha_std"


def test_zero_degrees_of_freedom() -> None:
    r = _block([0.7, 0.6, 0.5])
    fit = efa(r, n_factors=1, n_obs=100)
    assert fit.fit["dof"] == 0
    assert np.isnan(fit.fit["crms"]) and np.isnan(fit.fit["tli"])
    assert "efa_fit" not in {c.key for c in fit.checks}
    assert "no degrees of freedom" in fit.explain()


def test_items_of_and_tables(fit5: EFAResult) -> None:
    assert fit5.items_of("MR2") == ["N1", "N2", "N3", "N5", "N4"]
    assert fit5.items_of("MR2", cut=0.6) == ["N1", "N2", "N3"]
    with pytest.raises(KeyError, match="Factors: MR2"):
        fit5.items_of("F9")
    tab = fit5.loadings_table()
    assert list(tab.columns[-3:]) == ["h2", "u2", "com"]
    assert tab.loc["N1", "MR1"] != tab.loc["N1", "MR1"]  # hidden (NaN)
    full = fit5.loadings_table(cut=0, sort=False)
    assert list(full.index) == ITEMS and full.notna().all().all()
    assert fit5.fit_table().loc["TLI", "value"] == pytest.approx(REF["bfi_minres_oblimin"]["TLI"], abs=1e-6)
    assert list(fit5.scree_table().columns[:3]) == ["pc_observed", "pc_sim_mean", "pc_sim_q"]
    assert fit5.is_oblique and fit5.main_factor()["A1"] == "MR5"
    assert fit5.residuals.shape == (25, 25)
    assert fit5.score_weights.shape == (25, 5)
    rep = fit5.report()
    assert isinstance(rep, MethodReport)
    for name in ("loadings", "phi", "fit", "reliability", "msa", "map", "eigenvalues", "variance"):
        assert isinstance(rep.table(name), pd.DataFrame)
    with pytest.raises(KeyError, match="This report has"):
        rep.table("nope")


def test_scree_table_without_parallel(harman: pd.DataFrame) -> None:
    fit = efa(harman, n_factors=4)
    st = fit.scree_table()
    assert list(st.columns) == ["pc_observed"] and len(st) == 24


# ---------------------------------------------------------------------------------------------------
# Text: English and Bahasa Indonesia, explain(), advise()
# ---------------------------------------------------------------------------------------------------


def test_print_reads_like_an_explanation(fit5: EFAResult) -> None:
    text = str(fit5)
    for phrase in (
        "Exploratory factor analysis: 5 factor(s)",
        "Suitability of the data",
        "Number of factors",
        "MR2 is mainly N1 (0.81)",
        "Correlations between the factors",
        "RMSEA = 0.056, 90% CI 0.054 to 0.058",
        "Cronbach's alpha",
        "[!!] Cross-loadings",
        "Tabachnick and Fidell (2019)",
        "Kaiser (1974)",
    ):
        assert phrase in text, phrase
    sid = fit5.explain(language="id")
    for phrase in (
        "Analisis faktor eksploratori",
        "Kelayakan data",
        "MR2 terutama berisi",
        "Korelasi antarfaktor",
        "Pemeriksaan analisis faktor eksploratori",
        "responden",
    ):
        assert phrase in sid, phrase
    student = fit5.explain(level="student")
    assert "How to read it" in student
    assert "Cara membacanya" in fit5.explain(
        level="student", language="id"
    ) or "Cara membaca" in fit5.explain(level="student", language="id")
    assert fit5.summary().count("[") > 5
    md = fit5.to_markdown()
    assert md.startswith("### Exploratory factor analysis")
    assert "<h4" in fit5._repr_html_()


def test_every_check_has_indonesian_text(
    fit5: EFAResult, fit6: EFAResult, fit_vm: EFAResult, fit1: EFAResult
) -> None:
    fits = [fit5, fit6, fit_vm, fit1]
    for fit in fits:
        for c in fit.checks:
            for part in ("test", "checks", "verdict", "meaning", "next_step"):
                assert c.texts["id"][part], (c.key, part)
                assert (
                    c.texts["id"][part] != getattr(c, part) or part == "test" and c.key == "efa_bartlett"
                ), (c.key, part)


def test_write_up(fit5: EFAResult) -> None:
    en = fit5.write_up()
    assert "minimum residual" in en and "Parallel analysis suggested 6" in en and "41.5%" in en
    assert "RMSEA = 0.056" in en and "Cronbach's alpha was 0.81 (MR2)" in en
    idn = fit5.write_up("id")
    assert "Analisis paralel menyarankan 6" in idn and "dipertahankan" in idn


def test_write_up_matrix_and_one_factor(harman: pd.DataFrame, items: pd.DataFrame) -> None:
    w = efa(harman, n_factors=4).write_up()
    assert "Kaiser criterion suggested" in w and "Bartlett" not in w
    w1 = efa(items, n_factors=1, n_iter=2).write_up()
    assert "Factor correlations" not in w1


def test_explain_and_advise_integration(fit5: EFAResult) -> None:
    assert ADVICE_KEYS["efa_kmo"] == "efa" and ADVICE_KEYS["efa_alpha"] == "efa"
    assert str(pm.explain(fit5)).startswith("Exploratory factor analysis")
    adv = pm.advise(fit5)
    d = adv.decision("efa")
    assert "number of factors" in d.text("title")
    assert d.recommended == "B"
    assert "Horn, 1965" in adv.explain()
    assert "jumlah faktor" in d.text("title", "id")
    assert all(s in pm._advice_core.SOURCES for s in d.sources)


def test_advise_all_clear_line() -> None:
    rng = np.random.default_rng(5)
    f = rng.normal(size=(600, 2))
    x = np.column_stack(
        [f[:, 0] + rng.normal(scale=0.6, size=600) for _ in range(4)]
        + [f[:, 1] + rng.normal(scale=0.6, size=600) for _ in range(4)]
    )
    fit = efa(pd.DataFrame(x, columns=[f"x{i}" for i in range(8)]), n_factors=2)
    fine = [c for c in fit.checks if c.problem is False]
    from plainmetrics._advice_core import DecisionReport

    rep = DecisionReport(title="t", results=fine, clear=["efa"])
    assert "Exploratory factor analysis" in rep.summary()
    assert "Analisis faktor eksploratori" in rep.summary(language="id")


def test_standalone_results_explain(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    pa = parallel_analysis(harman, n_obs=145)
    text = str(pa)
    assert "Parallel analysis suggests 4 factor(s)" in text
    assert "Analisis paralel menyarankan" in pa.explain(language="id")
    assert pa.check().key == "efa_parallel"
    mp = map_test(items)
    assert "The MAP test suggests 5 factor(s)" in str(mp)
    assert "Uji MAP menyarankan" in mp.summary(language="id")
    assert "<div" in mp._repr_html_() and mp.to_markdown().startswith("###")
    tiny = map_test(_block([0.01, 0.01, 0.01, 0.01]))
    assert "already as small" in tiny.check().meaning
    agree = ParallelResult(
        table=pa.table,
        n_factors=3,
        n_components=3,
        kaiser=3,
        n_iter=20,
        quantile=0.95,
        n_obs=145,
        seed=1,
        method="minres",
        resampled=False,
    )
    assert agree.check().problem is False


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------


def test_plots(fit5: EFAResult, harman: pd.DataFrame) -> None:
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    ax = fit5.plot()
    assert ax.get_xlabel() == "Factor / component number"
    assert len(ax.get_lines()) == 5
    ax2 = fit5.plot("loadings")
    assert ax2.get_title(loc="left") == "Factor loadings"
    ax3 = efa(harman, n_factors=4).plot("scree")
    assert len(ax3.get_lines()) == 2
    pa = parallel_analysis(harman, n_obs=145, n_iter=5)
    fig, axis = plt.subplots()
    assert pa.plot(ax=axis) is axis
    with pytest.raises(ValueError, match="Choose 'scree' or 'loadings'"):
        fit5.plot("pie")
    plt.close("all")


# ---------------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------------


def test_helpful_errors(items: pd.DataFrame, bfi: pd.DataFrame, harman: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="method='nope' is not available. Choose one of: minres"):
        efa(items, 2, method="nope")
    with pytest.raises(ValueError, match="rotation='spin'"):
        efa(items, 2, rotation="spin")
    with pytest.raises(ValueError, match="scores='magic'"):
        efa(items, 2, scores="magic")
    with pytest.raises(ValueError, match="polychoric"):
        efa(items, 2, correlation="polychoric")
    with pytest.raises(ValueError, match="correlation='kendall'"):
        efa(items, 2, correlation="kendall")
    with pytest.raises(ValueError, match="missing='drop'"):
        efa(items, 2, missing="drop")
    with pytest.raises(KeyError, match="Column\\(s\\) not found: Z9. The data has: A1"):
        efa(bfi, 2, columns=["A1", "Z9"])
    with pytest.raises(ValueError, match="not numbers: sex"):
        efa(items.assign(sex="m"), 2)
    with pytest.raises(ValueError, match="at least 3 items"):
        efa(items[["A1", "A2"]], 1)
    with pytest.raises(ValueError, match="too many for 25 items"):
        efa(items, 20)
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError, match="n_factors must be a whole number"):
            efa(items, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="give n_obs="):
        efa(harman)
    with pytest.raises(ValueError, match="n_obs must be a whole number"):
        efa(harman, 2, n_obs=2)
    with pytest.raises(ValueError, match="same value for everyone.*: K"):
        efa(items.assign(K=1.0), 2)
    with pytest.raises(ValueError, match="fewer than 3 answers: E"):
        efa(items.assign(E=[1.0, 2.0] + [np.nan] * (len(items) - 2)), 2)
    with pytest.raises(ValueError, match="cut must be between 0 and 1"):
        efa(items, 2, cut=1.5)
    with pytest.raises(TypeError, match="pandas DataFrame"):
        efa([[1, 2, 3]], 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2-D array"):
        efa(np.arange(5.0), 1)
    with pytest.raises(ValueError, match="several people"):
        efa(pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0], "c": [1.0, 1.5]}), 1)
    gap = pd.DataFrame(
        {
            "a": [1.0, 2, 3, 4, np.nan, np.nan, np.nan],
            "b": [np.nan, np.nan, np.nan, 1.0, 2, 3, 4],
            "c": [1.0, 2, 3, 4, 5, 6, 7],
            "d": [2.0, 1, 4, 3, 6, 5, 7],
        }
    )
    with pytest.raises(ValueError, match="correlation of a and b cannot be computed"):
        efa(gap, 1)
    with pytest.raises(ValueError, match="Only 1 row\\(s\\)"):
        efa(gap, 1, missing="listwise")
    with pytest.raises(ValueError, match="n_iter must be"):
        parallel_analysis(items, n_iter=0)
    with pytest.raises(ValueError, match="quantile must be between"):
        parallel_analysis(items, quantile=1.0)
    with pytest.raises(ValueError, match="needs the number of people"):
        parallel_analysis(harman)
    with pytest.raises(ValueError, match="max_factors must be"):
        map_test(items, max_factors=0)


def test_notes_for_ignored_options(items: pd.DataFrame, harman: pd.DataFrame) -> None:
    fit = efa(items, 2, n_obs=100, scores=None, n_iter=2)
    assert any("n_obs was ignored" in n[0] for n in fit.notes)
    m = efa(harman, 2, n_obs=145, correlation="spearman")
    assert any("correlation= was not used" in n[0] for n in m.notes)
    assert m.correlation_type == "given matrix"


def test_internal_helpers() -> None:
    assert efa_mod._max_factors(25) == 18 and efa_mod._max_factors(3) == 1 and efa_mod._max_factors(6) == 3
    assert efa_mod._list([], "en") == ""
    assert efa_mod._list([str(i) for i in range(10)], "id", limit=3).endswith("(+7 lainnya)")
    assert core.first_not_above(np.array([3.0, 2.0]), np.array([1.0, 1.0])) == 2
    assert not core.is_correlation(np.ones((2, 3)))
    assert not core.is_correlation(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    p = core.pinv(np.array([[1.0, 1.0], [1.0, 1.0]]))
    assert p == pytest.approx(np.full((2, 2), 0.25))
    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, np.nan], [4.0, 3.0]])
    r = core.correlation_matrix(x, "spearman")
    assert r[0, 1] == pytest.approx(pd.DataFrame(x).corr("spearman").iloc[0, 1])


def test_module_exports() -> None:
    for name in efa_mod.__all__:
        assert hasattr(efa_mod, name)
    assert set(efa_mod.CHECK_KEYS) <= set(ADVICE_KEYS)


REF = {
    "ability_cov": {
        "Phi": [[1, 0.464554], [0.464554, 1]],
        "STATISTIC": 6.106616,
        "TLI": 0.968407,
        "loadings": [
            [0.386367, 0.474509],
            [-0.011002, 0.645871],
            [-0.026286, 0.89611],
            [-0.018015, 0.48829],
            [0.99009, -0.037073],
            [0.790572, 0.052605],
        ],
    },
    "ability_ml": {
        "BIC": -12.7673789861,
        "EBIC": -14.6489852897,
        "EPVAL": 0.376409663501844,
        "PVAL": 0.191326315584571,
        "Phi": [[1, 0.464554], [0.464554, 1]],
        "R2": [0.9546410744, 0.845351166],
        "RMSEA": [0.0679840525, 0, 0.171122691, 0.9],
        "SABIC": -0.1259619731,
        "STATISTIC": 6.1066164991,
        "TLI": 0.9684065481,
        "chi": 4.2250101954,
        "colnames": ["ML1", "ML2"],
        "com": [1.92111, 1.00058, 1.00172, 1.00272, 1.0028, 1.00886],
        "crms": 0.068668866,
        "dof": 4,
        "fit": 0.8856369805,
        "fit.off": 0.9934607458,
        "h2": [0.544776, 0.410668, 0.781818, 0.230578, 0.947549, 0.666411],
        "loadings": [
            [0.386367, 0.474509],
            [-0.011002, 0.645871],
            [-0.026286, 0.89611],
            [-0.018015, 0.48829],
            [0.99009, -0.037073],
            [0.790572, 0.052605],
        ],
        "nh": 112,
        "null.chisq": 268.3537653065,
        "null.model": 2.4809284928,
        "objective": 0.0571602168,
        "rms": 0.0354604499,
        "vacc": [
            [1.824805, 1.756996],
            [0.304134, 0.292833],
            [0.304134, 0.596967],
            [0.509466, 0.490534],
            [0.509466, 1],
        ],
        "values": [2.741919, 0.830306, 0.125421, 0.02236, -0.008998, -0.129207],
    },
    "alpha": {
        "MR1": [0.7617328, 0.7616173],
        "MR2": [0.8139629, 0.8145354],
        "MR3": [0.726735, 0.7301602],
        "MR4": [0.6001725, 0.6077073],
        "MR5": [0.7030184, 0.7126594],
    },
    "bartlett": {"chisq": 20163.7885647752, "df": 300, "p.value": 0},
    "bartlett_harman": {"chisq": 1545.861863331, "df": 276, "p.value": 2.39956107245221e-175},
    "bfi_listwise": {
        "BIC": 95.8700518439,
        "EBIC": -310.7475365825,
        "EPVAL": 1.13177706409917e-135,
        "PVAL": 8.56604103563799e-212,
        "Phi": [
            [1, 0.216943, -0.190893, -0.04622, -0.001485],
            [0.216943, 1, -0.236512, -0.3297, -0.166402],
            [-0.190893, -0.236512, 1, 0.202061, 0.197942],
            [-0.04622, -0.3297, 0.202061, 1, 0.195534],
            [-0.001485, -0.166402, 0.197942, 0.195534, 1],
        ],
        "R2": [0.8576910747, 0.7941570237, 0.7789715946, 0.7814224399, 0.7168493143],
        "RMSEA": [0.0548019214, 0.0522992716, 0.0573646558, 0.9],
        "SABIC": 683.6581844342,
        "STATISTIC": 1538.5208881775,
        "TLI": 0.8768372936,
        "chi": 1131.903299751,
        "colnames": ["MR2", "MR1", "MR3", "MR5", "MR4"],
        "com": [
            1.88407,
            1.02764,
            1.05593,
            1.73505,
            1.47783,
            1.20403,
            1.17682,
            1.10247,
            1.13097,
            1.41346,
            1.2172,
            1.08275,
            2.65287,
            1.51614,
            2.67736,
            1.07235,
            1.03467,
            1.08033,
            2.32592,
            1.99956,
            1.09877,
            1.67815,
            1.1638,
            2.64544,
            1.20854,
        ],
        "crms": 0.0354376699,
        "dof": 185,
        "fit": 0.8237280497,
        "fit.off": 0.9826148616,
        "h2": [
            0.203905,
            0.462803,
            0.539693,
            0.301904,
            0.47002,
            0.348395,
            0.453872,
            0.324289,
            0.476699,
            0.435383,
            0.347809,
            0.545502,
            0.441055,
            0.541257,
            0.407146,
            0.681396,
            0.608004,
            0.544475,
            0.505804,
            0.349315,
            0.317339,
            0.267451,
            0.474644,
            0.246035,
            0.296283,
        ],
        "loadings": [
            [0.203601, -0.178752, 0.066001, -0.435023, -0.050939],
            [-0.018655, 0.001322, 0.070359, 0.655799, 0.025164],
            [-0.022073, -0.10416, 0.026865, 0.678473, 0.027802],
            [-0.054183, -0.082917, 0.189673, 0.448082, -0.155478],
            [-0.118091, -0.227452, 0.001339, 0.537244, 0.050731],
            [0.071902, 0.031667, 0.554939, -0.004257, 0.157865],
            [0.152105, 0.086529, 0.669419, 0.078471, 0.044634],
            [0.028758, 0.056751, 0.574383, 0.085291, -0.072903],
            [0.15535, -0.003746, -0.643618, 0.038288, -0.037834],
            [0.176831, 0.147268, -0.562859, 0.020981, 0.096513],
            [-0.062372, 0.554814, 0.101924, -0.092454, -0.09733],
            [0.094657, 0.667084, -0.023589, -0.063772, -0.067839],
            [0.087915, -0.407979, 0.001741, 0.241244, 0.302028],
            [0.001683, -0.586722, 0.020506, 0.298951, -0.06255],
            [0.157486, -0.417743, 0.265669, 0.058775, 0.21587],
            [0.832439, -0.105169, -0.001029, -0.107408, -0.047181],
            [0.779681, -0.031407, 0.012812, -0.094253, 0.021929],
            [0.702853, 0.107574, -0.033113, 0.082155, 0.015185],
            [0.470806, 0.404862, -0.137525, 0.101313, 0.084315],
            [0.483488, 0.208228, -0.003763, 0.203149, -0.156777],
            [0.005539, -0.089674, 0.069628, 0.013375, 0.51775],
            [0.189214, -0.067435, -0.080914, 0.157108, -0.472523],
            [0.031998, -0.153336, 0.010998, 0.079887, 0.619114],
            [0.109772, 0.334785, -0.029528, 0.171228, 0.363246],
            [0.124724, -0.10274, -0.033201, 0.049421, -0.540103],
        ],
        "nh": 2436,
        "null.chisq": 18146.065577235,
        "null.model": 7.4803430755,
        "objective": 0.6350963419,
        "rms": 0.0278285383,
        "vacc": [
            [2.576258, 2.20733, 2.096886, 2.072777, 1.637226],
            [0.10305, 0.088293, 0.083875, 0.082911, 0.065489],
            [0.10305, 0.191344, 0.275219, 0.35813, 0.423619],
            [0.243262, 0.208426, 0.197997, 0.195721, 0.154594],
            [0.243262, 0.451688, 0.649685, 0.845406, 1],
        ],
        "values": [
            4.599606,
            2.268086,
            1.548737,
            1.218379,
            0.95567,
            0.45905,
            0.238122,
            0.190832,
            0.100098,
            0.087433,
            0.064283,
            0.031694,
            -0.00402,
            -0.021907,
            -0.04829,
            -0.054094,
            -0.060523,
            -0.077273,
            -0.087402,
            -0.104485,
            -0.118911,
            -0.123543,
            -0.140463,
            -0.153363,
            -0.177237,
        ],
    },
    "bfi_minres_1": {
        "BIC": 9679.7786701793,
        "EBIC": 21207.9909877366,
        "EPVAL": 0,
        "PVAL": 0,
        "R2": 0.8477732373,
        "RMSEA": [0.1226729284, 0.1208146494, 0.124586391, 0.9],
        "SABIC": 10553.5471150732,
        "STATISTIC": 11862.5567116242,
        "TLI": 0.3634629162,
        "chi": 23387.0014438251,
        "colnames": ["MR1"],
        "com": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "crms": 0.1240800316,
        "dof": 275,
        "fit": 0.4884870417,
        "fit.off": 0.6698002882,
        "h2": [
            0.049544,
            0.20317,
            0.267965,
            0.157508,
            0.33075,
            0.099045,
            0.098794,
            0.09122,
            0.194685,
            0.229252,
            0.162945,
            0.365006,
            0.279516,
            0.333321,
            0.262997,
            0.151626,
            0.145455,
            0.138813,
            0.253283,
            0.105667,
            0.105286,
            0.036036,
            0.154747,
            0.003044,
            0.040964,
        ],
        "loadings": [
            [-0.222585],
            [0.450744],
            [0.517653],
            [0.396873],
            [0.575109],
            [0.314715],
            [0.314315],
            [0.302026],
            [-0.441231],
            [-0.478803],
            [-0.403664],
            [-0.604157],
            [0.528693],
            [0.577339],
            [0.512833],
            [-0.389392],
            [-0.381386],
            [-0.372576],
            [-0.503273],
            [-0.325065],
            [0.324478],
            [-0.189833],
            [0.393379],
            [-0.055169],
            [-0.202395],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 4.2530827768,
        "rms": 0.1187975858,
        "vacc": [[4.26064], [0.170426]],
        "values": [
            4.26064,
            1.9128,
            1.264853,
            0.945887,
            0.709384,
            0.257499,
            0.007427,
            -0.021888,
            -0.089941,
            -0.136133,
            -0.164346,
            -0.212626,
            -0.22517,
            -0.242289,
            -0.260054,
            -0.274711,
            -0.298076,
            -0.314842,
            -0.326252,
            -0.339468,
            -0.368862,
            -0.373019,
            -0.431978,
            -0.443818,
            -0.574373,
        ],
    },
    "bfi_minres_geominQ": {
        "BIC": 340.528466086,
        "EBIC": -73.7159644302,
        "EPVAL": 5.59383365743847e-184,
        "PVAL": 4.33681828853977e-264,
        "Phi": [
            [1, -0.112808, 0.258277, 0.227305, 0.053967],
            [-0.112808, 1, -0.086277, 0.014072, 0.062488],
            [0.258277, -0.086277, 1, 0.1708, 0.13897],
            [0.227305, 0.014072, 0.1708, 1, 0.117945],
            [0.053967, 0.062488, 0.13897, 0.117945, 1],
        ],
        "R2": [0.8161297892, 0.8491059498, 0.7589276404, 0.7199138838, 0.684410715],
        "RMSEA": [0.0559901517, 0.0536667087, 0.0583661184, 0.9],
        "SABIC": 928.3363290147,
        "STATISTIC": 1808.9427848762,
        "TLI": 0.8672650702,
        "chi": 1392.1637969385,
        "colnames": ["MR1", "MR2", "MR3", "MR5", "MR4"],
        "com": [
            1.32921,
            1.22521,
            1.47605,
            2.11888,
            1.95982,
            1.18528,
            1.08193,
            1.07364,
            1.35768,
            1.63172,
            1.09909,
            1.12646,
            1.57623,
            1.2795,
            1.81254,
            1.23854,
            1.18134,
            1.01964,
            1.8642,
            1.43645,
            1.43739,
            1.68436,
            1.55923,
            2.3715,
            1.15514,
        ],
        "crms": 0.0369096796,
        "dof": 185,
        "fit": 0.8144674387,
        "fit.off": 0.9803441204,
        "h2": [
            0.191636,
            0.447164,
            0.522895,
            0.280035,
            0.463797,
            0.33012,
            0.450436,
            0.318181,
            0.450635,
            0.427224,
            0.347967,
            0.543507,
            0.438893,
            0.531314,
            0.402639,
            0.652281,
            0.59998,
            0.547068,
            0.488086,
            0.349605,
            0.312635,
            0.25743,
            0.464275,
            0.251233,
            0.300112,
        ],
        "loadings": [
            [0.054936, 0.136393, 0.062011, -0.426322, -0.059458],
            [0.169999, 0.046434, 0.07949, 0.582842, 0.019172],
            [0.293019, 0.034795, 0.023612, 0.590784, 0.005689],
            [0.142714, -0.026029, 0.19201, 0.394673, -0.154053],
            [0.377675, -0.075825, -0.002675, 0.476982, 0.010081],
            [0.00569, 0.003571, 0.534271, -0.031493, 0.159767],
            [-0.045952, 0.093996, 0.659278, 0.054979, 0.06009],
            [-0.047737, -0.006997, 0.560429, 0.082556, -0.048055],
            [0.003496, 0.246457, -0.596031, 0.008584, -0.062373],
            [-0.114763, 0.26338, -0.534123, -0.00077, 0.087863],
            [-0.605324, -0.011051, 0.125548, -0.010403, -0.045774],
            [-0.701128, 0.175976, 0.012998, 0.005708, 0.004795],
            [0.549586, 0.052798, -0.019146, 0.166432, 0.232124],
            [0.651147, -0.020614, 0.005971, 0.200258, -0.132641],
            [0.489632, 0.070643, 0.249395, -0.020966, 0.168288],
            [0.093473, 0.785926, 0.019206, -0.248449, -0.048966],
            [0.046706, 0.754574, 0.025865, -0.220518, 0.016013],
            [-0.050219, 0.727255, -0.014766, -0.038513, 0.030873],
            [-0.329602, 0.540069, -0.108214, 0.04349, 0.107978],
            [-0.165666, 0.538871, 0.020037, 0.12472, -0.129913],
            [0.221536, -0.019366, 0.057216, -0.00083, 0.48404],
            [0.003948, 0.233121, -0.062341, 0.110123, -0.451161],
            [0.31124, -0.002271, -0.001077, 0.05284, 0.575329],
            [-0.192769, 0.173278, -0.015875, 0.166157, 0.384135],
            [-0.006506, 0.148384, -0.012635, 0.0088, -0.53482],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6491809743,
        "rms": 0.0289844799,
        "vacc": [
            [2.684499, 2.660418, 1.920012, 1.666009, 1.438209],
            [0.10738, 0.106417, 0.0768, 0.06664, 0.057528],
            [0.10738, 0.213797, 0.290597, 0.357238, 0.414766],
            [0.258893, 0.256571, 0.185166, 0.16067, 0.138701],
            [0.258893, 0.515463, 0.700629, 0.861299, 1],
        ],
        "values": [
            4.492894,
            2.248699,
            1.505244,
            1.187898,
            0.934413,
            0.491626,
            0.239721,
            0.190177,
            0.099851,
            0.097689,
            0.059863,
            0.027017,
            -0.003061,
            -0.0269,
            -0.047259,
            -0.053834,
            -0.069327,
            -0.074368,
            -0.092266,
            -0.109249,
            -0.120356,
            -0.131884,
            -0.142106,
            -0.161737,
            -0.173596,
        ],
    },
    "bfi_minres_geominT": {
        "BIC": 340.528466086,
        "EBIC": -73.7159644302,
        "EPVAL": 5.59383365743903e-184,
        "PVAL": 4.33681828853977e-264,
        "R2": [0.8230422503, 0.8470382761, 0.7207181974, 0.6739845857, 0.6595840089],
        "RMSEA": [0.0559901517, 0.0536667087, 0.0583661184, 0.9],
        "SABIC": 928.3363290147,
        "STATISTIC": 1808.9427848762,
        "TLI": 0.8672650702,
        "chi": 1392.1637969385,
        "colnames": ["MR1", "MR2", "MR3", "MR4", "MR5"],
        "com": [
            1.22989,
            1.92953,
            2.02333,
            2.92617,
            2.00742,
            1.46474,
            1.21036,
            1.16901,
            1.72157,
            2.1614,
            1.10707,
            1.31312,
            1.37771,
            1.18109,
            1.69406,
            1.29456,
            1.22161,
            1.02845,
            1.66834,
            1.28549,
            1.61233,
            1.49173,
            1.73202,
            2.46075,
            1.11039,
        ],
        "crms": 0.0369096796,
        "dof": 185,
        "fit": 0.8144674387,
        "fit.off": 0.9803441204,
        "h2": [
            0.191636,
            0.447164,
            0.522895,
            0.280035,
            0.463797,
            0.33012,
            0.450436,
            0.318181,
            0.450635,
            0.427224,
            0.347967,
            0.543507,
            0.438893,
            0.531314,
            0.402639,
            0.652281,
            0.59998,
            0.547068,
            0.488086,
            0.349605,
            0.312635,
            0.25743,
            0.464275,
            0.251233,
            0.300112,
        ],
        "loadings": [
            [-0.069263, 0.095613, 0.03229, -0.064942, -0.415255],
            [0.374217, 0.051086, 0.116022, 0.039039, 0.538081],
            [0.484003, 0.027453, 0.064618, 0.021068, 0.532225],
            [0.300791, -0.051542, 0.206253, -0.125365, 0.358673],
            [0.523966, -0.097744, 0.034403, 0.022336, 0.421925],
            [0.132294, -0.030796, 0.518468, 0.207001, 0.003341],
            [0.13256, 0.052415, 0.639317, 0.120185, 0.083346],
            [0.107484, -0.047165, 0.542088, 0.006109, 0.102501],
            [-0.134897, 0.291113, -0.576203, -0.120722, -0.033267],
            [-0.229472, 0.329906, -0.514048, 0.033235, -0.019471],
            [-0.574887, 0.053083, 0.106907, -0.03476, 0.044909],
            [-0.684775, 0.266784, -0.000943, 0.002145, 0.058399],
            [0.608042, 0.010621, 0.010657, 0.23206, 0.122881],
            [0.698758, -0.105761, 0.025841, -0.125034, 0.12476],
            [0.548081, -0.001744, 0.254308, 0.189012, -0.042957],
            [0.024957, 0.753459, 0.00159, -0.064905, -0.282387],
            [-0.006688, 0.73449, 0.011224, 0.001176, -0.245628],
            [-0.053309, 0.734456, -0.018068, 0.016548, -0.064813],
            [-0.32225, 0.602553, -0.105252, 0.088761, 0.047062],
            [-0.120823, 0.554386, 0.017783, -0.133044, 0.098216],
            [0.265214, -0.013835, 0.076906, 0.485672, 0.017699],
            [-0.003746, 0.206995, -0.070091, -0.454186, 0.05806],
            [0.363749, 0.00678, 0.029051, 0.571836, 0.063842],
            [-0.112199, 0.239784, 0.004636, 0.37991, 0.191819],
            [-0.041612, 0.107216, -0.031451, -0.533443, -0.036528],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6491809743,
        "rms": 0.0289844799,
        "vacc": [
            [3.158312, 2.738604, 1.731468, 1.429952, 1.310812],
            [0.126332, 0.109544, 0.069259, 0.057198, 0.052432],
            [0.126332, 0.235877, 0.305135, 0.362333, 0.414766],
            [0.304587, 0.264111, 0.166983, 0.137905, 0.126415],
            [0.304587, 0.568698, 0.735681, 0.873585, 1],
        ],
        "values": [
            4.492894,
            2.248699,
            1.505244,
            1.187898,
            0.934413,
            0.491626,
            0.239721,
            0.190177,
            0.099851,
            0.097689,
            0.059863,
            0.027017,
            -0.003061,
            -0.0269,
            -0.047259,
            -0.053834,
            -0.069327,
            -0.074368,
            -0.092266,
            -0.109249,
            -0.120356,
            -0.131884,
            -0.142106,
            -0.161737,
            -0.173596,
        ],
    },
    "bfi_minres_none": {
        "BIC": 340.528466086,
        "EBIC": -73.7159644302,
        "EPVAL": 5.59383365743791e-184,
        "PVAL": 4.33681828853977e-264,
        "R2": [0.8945614188, 0.8256118435, 0.7198882628, 0.6543899252, 0.6299158681],
        "RMSEA": [0.0559901517, 0.0536667087, 0.0583661184, 0.9],
        "SABIC": 928.3363290147,
        "STATISTIC": 1808.9427848762,
        "TLI": 0.8672650702,
        "chi": 1392.1637969385,
        "colnames": ["MR1", "MR2", "MR3", "MR4", "MR5"],
        "com": [
            1.85989,
            3.02079,
            2.81415,
            2.55033,
            1.87498,
            2.14975,
            2.78334,
            3.0086,
            2.47898,
            2.60509,
            3.20582,
            1.92767,
            2.13338,
            2.16832,
            2.10412,
            2.24307,
            2.09243,
            1.77525,
            2.2974,
            2.61839,
            3.16495,
            2.61278,
            2.94835,
            3.86902,
            2.33733,
        ],
        "crms": 0.0369096796,
        "dof": 185,
        "fit": 0.8144674387,
        "fit.off": 0.9803441204,
        "h2": [
            0.191636,
            0.447164,
            0.522895,
            0.280035,
            0.463797,
            0.33012,
            0.450436,
            0.318181,
            0.450635,
            0.427224,
            0.347967,
            0.543507,
            0.438893,
            0.531314,
            0.402639,
            0.652281,
            0.59998,
            0.547068,
            0.488086,
            0.349605,
            0.312635,
            0.25743,
            0.464275,
            0.251233,
            0.300112,
        ],
        "loadings": [
            [-0.22485, -0.005947, 0.101278, 0.008914, -0.361533],
            [0.458947, 0.284985, -0.135712, 0.126122, 0.347839],
            [0.528477, 0.301643, -0.224843, 0.107584, 0.300815],
            [0.395522, 0.118161, -0.085143, 0.266516, 0.177074],
            [0.574055, 0.193464, -0.244241, 0.055855, 0.184541],
            [0.322672, 0.116638, 0.445906, 0.106634, -0.046853],
            [0.329484, 0.192448, 0.483637, 0.266275, 0.005718],
            [0.309599, 0.065931, 0.358092, 0.299073, 0.017532],
            [-0.458516, 0.117809, -0.436739, -0.183696, 0.045089],
            [-0.490797, 0.149816, -0.281253, -0.267219, 0.115709],
            [-0.40492, -0.187327, 0.276177, 0.108813, 0.246579],
            [-0.61028, -0.047712, 0.254643, 0.048877, 0.31868],
            [0.527913, 0.326941, -0.134688, -0.169588, -0.080064],
            [0.583138, 0.193882, -0.331115, 0.115184, -0.17541],
            [0.509954, 0.284036, 0.086046, -0.032657, -0.231169],
            [-0.437438, 0.620846, 0.030649, 0.089311, -0.257998],
            [-0.424012, 0.60948, 0.074254, 0.045506, -0.202841],
            [-0.409628, 0.612152, 0.042293, 0.049813, -0.016541],
            [-0.52386, 0.404195, 0.087727, -0.047295, 0.200876],
            [-0.342626, 0.419732, -0.011058, 0.200356, 0.12559],
            [0.329031, 0.205298, 0.187151, -0.356533, -0.009207],
            [-0.197538, 0.089148, -0.276379, 0.365995, -0.011109],
            [0.407262, 0.283201, 0.145858, -0.443575, 0.013321],
            [-0.059601, 0.261393, 0.196402, -0.244026, 0.285011],
            [-0.210102, -0.037605, -0.254326, 0.423925, -0.1008],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6491809743,
        "rms": 0.0289844799,
        "vacc": [
            [4.492894, 2.248699, 1.505244, 1.187898, 0.934413],
            [0.179716, 0.089948, 0.06021, 0.047516, 0.037377],
            [0.179716, 0.269664, 0.329873, 0.377389, 0.414766],
            [0.433294, 0.216864, 0.145166, 0.114561, 0.090115],
            [0.433294, 0.650159, 0.795324, 0.909885, 1],
        ],
        "values": [
            4.492894,
            2.248699,
            1.505244,
            1.187898,
            0.934413,
            0.491626,
            0.239721,
            0.190177,
            0.099851,
            0.097689,
            0.059863,
            0.027017,
            -0.003061,
            -0.0269,
            -0.047259,
            -0.053834,
            -0.069327,
            -0.074368,
            -0.092266,
            -0.109249,
            -0.120356,
            -0.131884,
            -0.142106,
            -0.161737,
            -0.173596,
        ],
    },
    "bfi_minres_oblimin": {
        "BIC": 340.528466086,
        "EBIC": -73.7159644302,
        "EPVAL": 5.59383365743847e-184,
        "PVAL": 4.33681828853977e-264,
        "Phi": [
            [1, -0.213066, -0.186932, -0.037595, -0.010657],
            [-0.213066, 1, 0.22957, 0.328946, 0.166653],
            [-0.186932, 0.22957, 1, 0.203023, 0.194505],
            [-0.037595, 0.328946, 0.203023, 1, 0.193199],
            [-0.010657, 0.166653, 0.194505, 0.193199, 1],
        ],
        "R2": [0.8519997714, 0.7930452772, 0.7692676215, 0.7698865363, 0.7079792236],
        "RMSEA": [0.0559901517, 0.0536667087, 0.0583661184, 0.9],
        "SABIC": 928.3363290147,
        "STATISTIC": 1808.9427848762,
        "TLI": 0.8672650702,
        "chi": 1392.1637969385,
        "colnames": ["MR2", "MR1", "MR3", "MR5", "MR4"],
        "com": [
            1.97302,
            1.03678,
            1.07291,
            1.74231,
            1.4892,
            1.18868,
            1.17233,
            1.11405,
            1.18255,
            1.43979,
            1.21443,
            1.06923,
            2.5527,
            1.49344,
            2.60071,
            1.07672,
            1.03588,
            1.07296,
            2.27033,
            1.95768,
            1.12967,
            1.74724,
            1.16992,
            2.6863,
            1.20558,
        ],
        "crms": 0.0369096796,
        "dof": 185,
        "fit": 0.8144674387,
        "fit.off": 0.9803441204,
        "h2": [
            0.191636,
            0.447164,
            0.522895,
            0.280035,
            0.463797,
            0.33012,
            0.450436,
            0.318181,
            0.450635,
            0.427224,
            0.347967,
            0.543507,
            0.438893,
            0.531314,
            0.402639,
            0.652281,
            0.59998,
            0.547068,
            0.488086,
            0.349605,
            0.312635,
            0.25743,
            0.464275,
            0.251233,
            0.300112,
        ],
        "loadings": [
            [0.212934, 0.165827, 0.066712, -0.413709, -0.057989],
            [-0.023009, -0.002155, 0.077159, 0.640257, 0.032083],
            [-0.028994, 0.115972, 0.024604, 0.660498, 0.030763],
            [-0.056634, 0.064474, 0.19285, 0.432827, -0.14822],
            [-0.111934, 0.233487, 0.005545, 0.531804, 0.043937],
            [0.068538, -0.027494, 0.546242, -0.022958, 0.147876],
            [0.148625, -0.085136, 0.666399, 0.081408, 0.038653],
            [0.033576, -0.061291, 0.566555, 0.092333, -0.067678],
            [0.17407, 0.00184, -0.613731, 0.040364, -0.048386],
            [0.18881, -0.142144, -0.553004, 0.017881, 0.091533],
            [-0.059289, -0.557151, 0.106446, -0.082662, -0.102549],
            [0.098726, -0.676089, -0.015897, -0.048314, -0.057876],
            [0.083135, 0.418081, -0.000885, 0.245541, 0.283205],
            [0.013514, 0.59083, 0.024344, 0.28745, -0.077224],
            [0.152098, 0.420946, 0.271487, 0.052049, 0.206027],
            [0.814701, 0.102897, 0.004481, -0.111411, -0.046698],
            [0.776642, 0.039541, 0.011013, -0.094254, 0.014983],
            [0.706462, -0.100315, -0.035405, 0.078695, 0.022857],
            [0.473684, -0.386312, -0.135164, 0.094921, 0.080087],
            [0.486047, -0.202085, -0.003685, 0.206535, -0.149673],
            [0.018384, 0.102563, 0.073484, 0.015413, 0.507752],
            [0.194941, 0.056998, -0.077781, 0.162681, -0.455869],
            [0.030915, 0.151931, 0.017395, 0.082592, 0.609443],
            [0.126042, -0.323359, -0.024367, 0.173578, 0.371277],
            [0.131865, 0.098404, -0.025029, 0.04318, -0.542289],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6491809743,
        "rms": 0.0289844799,
        "vacc": [
            [2.569949, 2.199292, 2.029041, 1.985249, 1.585617],
            [0.102798, 0.087972, 0.081162, 0.07941, 0.063425],
            [0.102798, 0.19077, 0.271931, 0.351341, 0.414766],
            [0.247846, 0.2121, 0.195681, 0.191457, 0.152917],
            [0.247846, 0.459945, 0.655626, 0.847083, 1],
        ],
        "values": [
            4.492894,
            2.248699,
            1.505244,
            1.187898,
            0.934413,
            0.491626,
            0.239721,
            0.190177,
            0.099851,
            0.097689,
            0.059863,
            0.027017,
            -0.003061,
            -0.0269,
            -0.047259,
            -0.053834,
            -0.069327,
            -0.074368,
            -0.092266,
            -0.109249,
            -0.120356,
            -0.131884,
            -0.142106,
            -0.161737,
            -0.173596,
        ],
    },
    "bfi_ml_oblimin": {
        "BIC": 281.4688245022,
        "EBIC": 8.8158486955,
        "EPVAL": 1.2915378371529e-199,
        "PVAL": 1.39448407027952e-252,
        "Phi": [
            [1, -0.028741, 0.234962, -0.20739, -0.006351],
            [-0.028741, 1, -0.313118, 0.197815, 0.230066],
            [0.234962, -0.313118, 1, -0.220729, -0.174587],
            [-0.20739, 0.197815, -0.220729, 1, 0.201245],
            [-0.006351, 0.230066, -0.174587, 0.201245, 1],
        ],
        "R2": [0.8641287485, 0.7782315325, 0.7811506938, 0.7704758468, 0.7177147011],
        "RMSEA": [0.0549625539, 0.0526367695, 0.0573409376, 0.9],
        "SABIC": 869.2766874308,
        "STATISTIC": 1749.8831432924,
        "TLI": 0.8720923815,
        "chi": 1474.6956100642,
        "colnames": ["ML2", "ML5", "ML1", "ML3", "ML4"],
        "com": [
            1.99613,
            1.05442,
            1.04128,
            1.65405,
            1.32571,
            1.22735,
            1.24171,
            1.14437,
            1.09668,
            1.35338,
            1.26397,
            1.07851,
            3.03477,
            1.79114,
            3.06563,
            1.05226,
            1.02643,
            1.16339,
            2.44779,
            2.38754,
            1.05068,
            1.87868,
            1.09108,
            2.41005,
            1.22972,
        ],
        "crms": 0.0379879887,
        "dof": 185,
        "fit": 0.8120912903,
        "fit.off": 0.9791788585,
        "h2": [
            0.149797,
            0.401476,
            0.511475,
            0.285676,
            0.483215,
            0.320795,
            0.426731,
            0.31716,
            0.465171,
            0.434743,
            0.368548,
            0.548085,
            0.440523,
            0.518548,
            0.404694,
            0.705479,
            0.657412,
            0.525159,
            0.477873,
            0.338391,
            0.323728,
            0.244221,
            0.472862,
            0.257042,
            0.274225,
        ],
        "loadings": [
            [0.204028, -0.359538, -0.142, 0.040018, -0.036553],
            [-0.022725, 0.603126, 0.012281, 0.090424, 0.03193],
            [-0.034913, 0.667602, -0.073317, 0.031335, 0.039607],
            [-0.058185, 0.456057, -0.03541, 0.198925, -0.146757],
            [-0.137081, 0.577414, -0.174215, -0.003063, 0.0595],
            [0.059514, -0.00146, 0.054702, 0.531902, 0.158961],
            [0.127477, 0.106192, 0.125463, 0.637605, 0.064073],
            [0.038281, 0.106329, 0.077146, 0.564243, -0.06153],
            [0.116476, 0.064077, 0.036412, -0.642948, -0.027958],
            [0.140263, 0.010861, 0.162375, -0.570385, 0.095197],
            [-0.089928, -0.102506, 0.564704, 0.098574, -0.109757],
            [0.059857, -0.091122, 0.666674, -0.027835, -0.067661],
            [0.056362, 0.302732, -0.341337, -0.015689, 0.314656],
            [0.001228, 0.361983, -0.527187, 0.012089, -0.04614],
            [0.181204, 0.081503, -0.393985, 0.274207, 0.223409],
            [0.852167, -0.088408, -0.094005, 0.005183, -0.046435],
            [0.816604, -0.084086, -0.03669, 0.01645, 0.010368],
            [0.665038, 0.103469, 0.14462, -0.055231, 0.027903],
            [0.412583, 0.088904, 0.420053, -0.156678, 0.081971],
            [0.438937, 0.223529, 0.247595, -0.023299, -0.136425],
            [-0.005855, 0.021567, -0.056758, 0.058747, 0.533827],
            [0.164195, 0.211261, -0.025257, -0.097433, -0.440704],
            [0.005845, 0.085498, -0.103381, 0.004695, 0.632727],
            [0.080274, 0.144949, 0.356922, -0.0385, 0.378634],
            [0.111893, 0.100837, -0.073803, -0.046067, -0.521803],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6279860554,
        "rms": 0.0298312559,
        "vacc": [
            [2.489533, 2.101322, 2.070071, 2.048598, 1.643506],
            [0.099581, 0.084053, 0.082803, 0.081944, 0.06574],
            [0.099581, 0.183634, 0.266437, 0.348381, 0.414121],
            [0.240464, 0.202967, 0.199948, 0.197874, 0.158746],
            [0.240464, 0.443431, 0.643379, 0.841254, 1],
        ],
        "values": [
            4.495029,
            2.261406,
            1.501488,
            1.184702,
            0.931009,
            0.486939,
            0.241847,
            0.18939,
            0.101457,
            0.097835,
            0.058974,
            0.024911,
            0.001917,
            -0.025256,
            -0.038383,
            -0.048692,
            -0.065867,
            -0.074765,
            -0.095576,
            -0.116832,
            -0.119053,
            -0.130219,
            -0.146248,
            -0.170586,
            -0.192398,
        ],
    },
    "bfi_ml_varimax": {
        "BIC": 281.4688245022,
        "EBIC": 8.8158486955,
        "EPVAL": 1.29153783715303e-199,
        "PVAL": 1.39448407027952e-252,
        "R2": [0.8590629847, 0.7519746243, 0.7338348982, 0.713775212, 0.678896797],
        "RMSEA": [0.0549625539, 0.0526367695, 0.0573409376, 0.9],
        "SABIC": 869.2766874308,
        "STATISTIC": 1749.8831432924,
        "TLI": 0.8720923815,
        "chi": 1474.6956100642,
        "colnames": ["ML2", "ML1", "ML3", "ML5", "ML4"],
        "com": [
            1.27044,
            1.3669,
            1.43652,
            1.96513,
            1.78703,
            1.34368,
            1.22086,
            1.11861,
            1.35784,
            1.73909,
            1.14128,
            1.39121,
            2.58399,
            1.79678,
            2.39514,
            1.20522,
            1.14836,
            1.05047,
            1.99192,
            1.5052,
            1.40222,
            1.62099,
            1.54411,
            2.67388,
            1.10114,
        ],
        "crms": 0.0379879887,
        "dof": 185,
        "fit": 0.8120912903,
        "fit.off": 0.9791788585,
        "h2": [
            0.149797,
            0.401476,
            0.511475,
            0.285676,
            0.483215,
            0.320795,
            0.426731,
            0.31716,
            0.465171,
            0.434743,
            0.368548,
            0.548085,
            0.440523,
            0.518548,
            0.404694,
            0.705479,
            0.657412,
            0.525159,
            0.477873,
            0.338391,
            0.323728,
            0.244221,
            0.472862,
            0.257042,
            0.274225,
        ],
        "loadings": [
            [0.113231, 0.03736, 0.00235, -0.363635, -0.057822],
            [0.037568, 0.178954, 0.150511, 0.584051, 0.065354],
            [0.019252, 0.274341, 0.107058, 0.647978, 0.067118],
            [-0.052133, 0.153975, 0.232682, 0.441286, -0.101859],
            [-0.112828, 0.340475, 0.078167, 0.584832, 0.080148],
            [-0.002022, 0.040597, 0.52284, 0.05258, 0.207403],
            [0.075724, -0.001453, 0.620757, 0.136529, 0.130443],
            [-0.019532, 0.006238, 0.547148, 0.131736, 0.003711],
            [0.230411, -0.085583, -0.628877, -0.020657, -0.094047],
            [0.27626, -0.186636, -0.564613, -0.060904, 0.033077],
            [0.032657, -0.587016, 0.038218, -0.123184, -0.07911],
            [0.230648, -0.678969, -0.094455, -0.148559, -0.053821],
            [0.014352, 0.482188, 0.06272, 0.33612, 0.301497],
            [-0.104316, 0.601268, 0.084114, 0.370188, -0.045033],
            [0.048466, 0.485755, 0.314252, 0.125231, 0.227925],
            [0.800478, 0.094426, -0.036596, -0.217626, -0.08425],
            [0.78235, 0.052427, -0.02363, -0.203497, -0.024943],
            [0.715759, -0.07753, -0.08059, -0.018144, 0.003564],
            [0.558473, -0.356424, -0.186619, -0.011657, 0.063087],
            [0.522419, -0.183016, -0.048466, 0.106846, -0.134944],
            [-0.003499, 0.179648, 0.105203, 0.096375, 0.52066],
            [0.174097, -0.010581, -0.112976, 0.111661, -0.434244],
            [0.015593, 0.258544, 0.069692, 0.165314, 0.611219],
            [0.215748, -0.21963, -0.024145, 0.145122, 0.374985],
            [0.085093, -0.010321, -0.074383, 0.013263, -0.511046],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6279860554,
        "rms": 0.0298312559,
        "vacc": [
            [2.667596, 2.253519, 1.967235, 1.946795, 1.517884],
            [0.106704, 0.090141, 0.078689, 0.077872, 0.060715],
            [0.106704, 0.196845, 0.275534, 0.353406, 0.414121],
            [0.257663, 0.217668, 0.190015, 0.188041, 0.146613],
            [0.257663, 0.475331, 0.665346, 0.853387, 1],
        ],
        "values": [
            4.495029,
            2.261406,
            1.501488,
            1.184702,
            0.931009,
            0.486939,
            0.241847,
            0.18939,
            0.101457,
            0.097835,
            0.058974,
            0.024911,
            0.001917,
            -0.025256,
            -0.038383,
            -0.048692,
            -0.065867,
            -0.074765,
            -0.095576,
            -0.116832,
            -0.119053,
            -0.130219,
            -0.146248,
            -0.170586,
            -0.192398,
        ],
    },
    "bfi_pa_promax": {
        "BIC": 340.6839259956,
        "EBIC": -73.7152075224,
        "EPVAL": 5.59199477390404e-184,
        "PVAL": 4.04412215042855e-264,
        "Phi": [
            [1, -0.243605, -0.219804, -0.014761, 0.01996],
            [-0.243605, 1, 0.388617, 0.347056, 0.146694],
            [-0.219804, 0.388617, 1, 0.245332, 0.194641],
            [-0.014761, 0.347056, 0.245332, 1, 0.156039],
            [0.01996, 0.146694, 0.194641, 0.156039, 1],
        ],
        "R2": [0.8537387578, 0.8268207374, 0.7781827551, 0.7445283177, 0.6910707998],
        "RMSEA": [0.0559928317, 0.0536693946, 0.0583687923, 0.9],
        "SABIC": 928.4917889242,
        "STATISTIC": 1809.0982447858,
        "TLI": 0.8672523635,
        "chi": 1392.1645538462,
        "colnames": ["PA2", "PA1", "PA3", "PA5", "PA4"],
        "com": [
            1.50666,
            1.10209,
            1.30265,
            1.95409,
            1.81975,
            1.19123,
            1.15706,
            1.112,
            1.23654,
            1.40275,
            1.14458,
            1.10085,
            1.61168,
            1.28677,
            1.84519,
            1.34082,
            1.2271,
            1.00385,
            1.73301,
            1.48903,
            1.35626,
            1.54011,
            1.50934,
            2.72919,
            1.09148,
        ],
        "crms": 0.0369096896,
        "dof": 185,
        "fit": 0.8144672206,
        "fit.off": 0.9803441097,
        "h2": [
            0.191768,
            0.44727,
            0.52268,
            0.280049,
            0.463804,
            0.330145,
            0.450214,
            0.318226,
            0.450686,
            0.427257,
            0.347966,
            0.543281,
            0.438955,
            0.531393,
            0.402678,
            0.651791,
            0.600098,
            0.547144,
            0.488126,
            0.349656,
            0.312671,
            0.257501,
            0.463949,
            0.251232,
            0.300237,
        ],
        "loadings": [
            [0.156883, 0.11704, 0.06929, -0.443155, -0.064423],
            [0.045231, 0.106747, 0.069193, 0.601484, 0.004217],
            [0.032255, 0.236657, 0.004177, 0.608561, -0.009308],
            [-0.026008, 0.096652, 0.190268, 0.40196, -0.164668],
            [-0.075347, 0.329475, -0.028427, 0.488233, 0.002473],
            [0.067674, -0.033121, 0.559049, -0.044108, 0.147751],
            [0.159326, -0.091146, 0.693676, 0.044496, 0.039256],
            [0.03792, -0.09247, 0.589076, 0.073334, -0.061074],
            [0.189984, 0.064991, -0.620387, 0.025841, -0.063624],
            [0.219307, -0.067403, -0.549967, 0.017571, 0.08642],
            [-0.029398, -0.632059, 0.162715, -0.004756, -0.038509],
            [0.149695, -0.712769, 0.052301, 0.019022, 0.004801],
            [0.088473, 0.542758, -0.050405, 0.166653, 0.218996],
            [-0.007644, 0.656767, -0.028697, 0.196701, -0.144639],
            [0.130873, 0.490206, 0.236727, -0.033073, 0.151187],
            [0.812056, 0.193346, 0.03138, -0.247818, -0.094684],
            [0.782912, 0.135198, 0.039631, -0.218627, -0.027579],
            [0.742069, 0.013294, -0.000443, -0.027614, -0.011018],
            [0.532733, -0.299788, -0.088553, 0.061477, 0.082884],
            [0.530811, -0.1342, 0.038011, 0.139157, -0.161982],
            [0.031499, 0.197046, 0.045439, -0.003488, 0.481253],
            [0.195172, 0.040594, -0.060084, 0.116961, -0.466036],
            [0.052416, 0.283723, -0.02097, 0.05293, 0.570607],
            [0.189852, -0.224685, -0.007871, 0.180362, 0.375574],
            [0.110021, 0.035801, -0.007321, 0.009088, -0.544446],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6492367647,
        "rms": 0.0289844878,
        "vacc": [
            [2.672654, 2.538293, 1.953002, 1.74632, 1.458506],
            [0.106906, 0.101532, 0.07812, 0.069853, 0.05834],
            [0.106906, 0.208438, 0.286558, 0.356411, 0.414751],
            [0.25776, 0.244802, 0.188354, 0.168421, 0.140663],
            [0.25776, 0.502561, 0.690916, 0.859337, 1],
        ],
        "values": [
            4.492826,
            2.248582,
            1.505193,
            1.187833,
            0.934343,
            0.491657,
            0.239696,
            0.190185,
            0.099856,
            0.097612,
            0.059803,
            0.026914,
            -0.003162,
            -0.026907,
            -0.047337,
            -0.053773,
            -0.069319,
            -0.074567,
            -0.092274,
            -0.109199,
            -0.12034,
            -0.13201,
            -0.142123,
            -0.161572,
            -0.173614,
        ],
    },
    "bfi_uls_quartimax": {
        "BIC": 340.528466086,
        "EBIC": -73.7159644302,
        "EPVAL": 5.59383365743791e-184,
        "PVAL": 4.33681828853977e-264,
        "R2": [0.7940957562, 0.8475951482, 0.7321412486, 0.677416313, 0.6731188526],
        "RMSEA": [0.0559901517, 0.0536667087, 0.0583661184, 0.9],
        "SABIC": 928.3363290147,
        "STATISTIC": 1808.9427848762,
        "TLI": 0.8672650702,
        "chi": 1392.1637969385,
        "colnames": ["ULS1", "ULS2", "ULS3", "ULS5", "ULS4"],
        "com": [
            1.47845,
            1.57585,
            1.82544,
            2.67088,
            2.26993,
            1.27055,
            1.14588,
            1.13505,
            1.48971,
            1.95426,
            1.06128,
            1.20455,
            1.74262,
            1.2818,
            1.97497,
            1.06762,
            1.041,
            1.06458,
            2.03609,
            1.62845,
            1.58224,
            1.64556,
            1.66054,
            2.56238,
            1.13511,
        ],
        "crms": 0.0369096796,
        "dof": 185,
        "fit": 0.8144674387,
        "fit.off": 0.9803441204,
        "h2": [
            0.191636,
            0.447164,
            0.522895,
            0.280035,
            0.463797,
            0.33012,
            0.450436,
            0.318181,
            0.450635,
            0.427224,
            0.347967,
            0.543507,
            0.438893,
            0.531314,
            0.402639,
            0.652281,
            0.59998,
            0.547068,
            0.488086,
            0.349605,
            0.312635,
            0.25743,
            0.464275,
            0.251233,
            0.300112,
        ],
        "loadings": [
            [-0.017193, 0.172502, 0.028202, -0.393252, -0.078364],
            [0.280737, -0.031735, 0.128092, 0.589044, 0.062954],
            [0.395738, -0.049837, 0.08398, 0.594832, 0.054081],
            [0.243634, -0.096255, 0.210188, 0.392015, -0.116438],
            [0.461666, -0.150057, 0.064467, 0.470016, 0.055432],
            [0.086569, -0.007579, 0.53957, 0.022471, 0.175862],
            [0.066087, 0.063536, 0.648409, 0.120757, 0.083757],
            [0.0589, -0.0413, 0.546163, 0.118637, -0.025229],
            [-0.105597, 0.265189, -0.601842, -0.007979, -0.082953],
            [-0.21581, 0.296414, -0.537542, -0.004888, 0.061752],
            [-0.581127, 0.018303, 0.063529, -0.029121, -0.070987],
            [-0.702165, 0.215106, -0.05783, 0.003327, -0.029074],
            [0.567591, 0.01544, 0.062606, 0.205276, 0.265401],
            [0.683405, -0.090227, 0.064011, 0.210433, -0.088034],
            [0.518348, 0.041631, 0.302253, 0.039707, 0.198211],
            [0.009217, 0.794388, -0.027705, -0.130016, -0.058931],
            [-0.029665, 0.766776, -0.015613, -0.104332, 0.005038],
            [-0.099197, 0.728081, -0.050685, 0.063131, 0.023909],
            [-0.367144, 0.559791, -0.146515, 0.103234, 0.08833],
            [-0.168708, 0.519477, -0.025469, 0.183567, -0.130158],
            [0.228681, -0.005553, 0.127182, 0.041225, 0.492376],
            [0.001358, 0.193117, -0.111421, 0.10606, -0.44325],
            [0.316346, 0.008104, 0.089965, 0.100864, 0.588105],
            [-0.175446, 0.188267, 0.008855, 0.202097, 0.379585],
            [-0.013691, 0.114041, -0.074475, -0.006502, -0.530406],
        ],
        "nh": 2761.9007128763,
        "null.chisq": 20163.7885647752,
        "null.model": 7.2275961162,
        "objective": 0.6491809743,
        "rms": 0.0289844799,
        "vacc": [
            [2.827301, 2.703896, 1.908379, 1.488279, 1.441292],
            [0.113092, 0.108156, 0.076335, 0.059531, 0.057652],
            [0.113092, 0.221248, 0.297583, 0.357114, 0.414766],
            [0.272665, 0.260764, 0.184044, 0.14353, 0.138998],
            [0.272665, 0.533428, 0.717472, 0.861002, 1],
        ],
        "values": [
            4.492894,
            2.248699,
            1.505244,
            1.187898,
            0.934413,
            0.491626,
            0.239721,
            0.190177,
            0.099851,
            0.097689,
            0.059863,
            0.027017,
            -0.003061,
            -0.0269,
            -0.047259,
            -0.053834,
            -0.069327,
            -0.074368,
            -0.092266,
            -0.109249,
            -0.120356,
            -0.131884,
            -0.142106,
            -0.161737,
            -0.173596,
        ],
    },
    "harman_minres": {
        "BIC": -697.6360608282,
        "EBIC": -792.303481824,
        "EPVAL": 0.998667172263743,
        "PVAL": 0.0193199272630415,
        "Phi": [
            [1, 0.412431, 0.297533, 0.40356],
            [0.412431, 1, 0.265957, 0.378857],
            [0.297533, 0.265957, 1, 0.320205],
            [0.40356, 0.378857, 0.320205, 1],
        ],
        "R2": [0.9179347828, 0.814671881, 0.853793062, 0.7663489247],
        "RMSEA": [0.0388682823, 0.0171302823, 0.0561352658, 0.9],
        "SABIC": -109.0660334341,
        "STATISTIC": 228.036415262,
        "TLI": 0.9496704619,
        "chi": 133.3689942662,
        "colnames": ["MR1", "MR3", "MR2", "MR4"],
        "com": [
            1.02859,
            1.03383,
            1.22415,
            1.2461,
            1.04616,
            1.03668,
            1.03512,
            1.39383,
            1.03185,
            1.09074,
            1.69598,
            1.24534,
            2.06378,
            1.19263,
            1.01036,
            1.78901,
            1.16707,
            2.47952,
            1.77168,
            2.71866,
            2.21706,
            2.70868,
            1.99931,
            2.24502,
        ],
        "crms": 0.0497246766,
        "dof": 186,
        "fit": 0.903515611,
        "fit.off": 0.9842953549,
        "h2": [
            0.55018,
            0.229844,
            0.338471,
            0.349796,
            0.638776,
            0.676086,
            0.728503,
            0.512968,
            0.743895,
            0.743176,
            0.469861,
            0.551716,
            0.510718,
            0.363998,
            0.307466,
            0.451195,
            0.414376,
            0.414667,
            0.234719,
            0.416871,
            0.422155,
            0.399504,
            0.511945,
            0.487815,
        ],
        "loadings": [
            [0.042249, 0.686003, 0.041831, 0.056243],
            [0.053096, 0.455343, -0.022144, 0.013724],
            [0.08733, 0.543849, -0.147686, 0.055238],
            [0.176414, 0.517236, -0.038879, -0.022293],
            [0.760305, 0.014991, 0.112742, -0.01998],
            [0.7951, 0.00405, -0.05546, 0.091993],
            [0.873564, 0.005758, 0.048645, -0.104734],
            [0.556462, 0.218834, 0.112022, -0.011398],
            [0.859262, -0.019854, -0.076752, 0.073664],
            [0.076239, -0.161434, 0.858465, 0.036644],
            [0.06268, 0.013032, 0.490929, 0.299903],
            [-0.102971, 0.218758, 0.695791, -0.020924],
            [0.070016, 0.421634, 0.463957, -0.0567],
            [0.13718, -0.111844, -0.001966, 0.575451],
            [0.036306, -0.009736, -0.011487, 0.546298],
            [-0.049198, 0.334133, -0.08831, 0.523338],
            [0.037637, -0.081259, 0.145447, 0.594894],
            [-0.122714, 0.246259, 0.246484, 0.428576],
            [0.06326, 0.165789, 0.08693, 0.319236],
            [0.328082, 0.309803, -0.038309, 0.207632],
            [0.069066, 0.371646, 0.333892, 0.102339],
            [0.311658, 0.299862, -0.005268, 0.202372],
            [0.302718, 0.438766, 0.083439, 0.104483],
            [0.287435, 0.07355, 0.414268, 0.17084],
        ],
        "nh": 145,
        "null.chisq": 1545.8618633309,
        "null.model": 11.4367092232,
        "objective": 1.7210295491,
        "rms": 0.0408200844,
        "vacc": [
            [3.986259, 2.818598, 2.426952, 2.236891],
            [0.166094, 0.117442, 0.101123, 0.093204],
            [0.166094, 0.283536, 0.384659, 0.477862],
            [0.347577, 0.245764, 0.211615, 0.195043],
            [0.347577, 0.593342, 0.804957, 1],
        ],
        "values": [
            7.645647,
            1.689613,
            1.217753,
            0.915685,
            0.403269,
            0.35597,
            0.279172,
            0.265566,
            0.234752,
            0.136707,
            0.079174,
            0.044653,
            0.013132,
            -0.02655,
            -0.038903,
            -0.07655,
            -0.100873,
            -0.134283,
            -0.171368,
            -0.185468,
            -0.205057,
            -0.245522,
            -0.30181,
            -0.326008,
        ],
    },
    "harman_ml_promax": {
        "BIC": -698.9886313611,
        "EBIC": -789.9312805342,
        "EPVAL": 0.997819837626414,
        "PVAL": 0.0223955907821057,
        "Phi": [
            [1.0, 0.586994, 0.478693, 0.536382],
            [0.586994, 1, 0.528446, 0.588181],
            [0.478693, 0.528446, 1, 0.563027],
            [0.536382, 0.588181, 0.563027, 1],
        ],
        "R2": [0.9231615896, 0.8591125226, 0.88960694, 0.8097829534],
        "RMSEA": [0.038217698, 0.0158196441, 0.0556205522, 0.9],
        "SABIC": -110.418603967,
        "STATISTIC": 226.6838447291,
        "TLI": 0.9512898733,
        "chi": 135.741195556,
        "colnames": ["ML1", "ML3", "ML2", "ML4"],
        "com": [
            1.02731,
            1.00952,
            1.12688,
            1.12117,
            1.03761,
            1.06246,
            1.05148,
            1.47292,
            1.07544,
            1.34983,
            1.69582,
            1.16439,
            2.11171,
            1.17482,
            1.03103,
            2.06995,
            1.16035,
            2.59712,
            1.40374,
            2.64315,
            1.91887,
            2.61903,
            1.62876,
            1.94812,
        ],
        "crms": 0.0501649477,
        "dof": 186,
        "fit": 0.9030048421,
        "fit.off": 0.9840160203,
        "h2": [
            0.561537,
            0.219905,
            0.356485,
            0.348781,
            0.647994,
            0.688493,
            0.717399,
            0.514639,
            0.743407,
            0.76031,
            0.44902,
            0.564921,
            0.509273,
            0.354024,
            0.304003,
            0.450901,
            0.401845,
            0.407354,
            0.238497,
            0.40838,
            0.417096,
            0.398972,
            0.502737,
            0.500235,
        ],
        "loadings": [
            [-0.065616, 0.784724, 0.047487, -0.042573],
            [-0.015266, 0.500279, -0.014268, -0.027447],
            [-0.017401, 0.689202, -0.171661, -0.020806],
            [0.103832, 0.590703, -0.023317, -0.0976],
            [0.801598, -0.034945, 0.093529, -0.045492],
            [0.835638, -0.008697, -0.115623, 0.090628],
            [0.907216, -0.005798, 0.025305, -0.143201],
            [0.544808, 0.210851, 0.129275, -0.08319],
            [0.891172, -0.016795, -0.150803, 0.082194],
            [0.079256, -0.410617, 0.988393, 0.000908],
            [0.029711, -0.090093, 0.49946, 0.291256],
            [-0.167826, 0.104339, 0.825759, -0.125626],
            [0.006599, 0.398818, 0.526813, -0.174032],
            [0.100787, -0.146838, -0.066634, 0.649654],
            [-0.004621, -0.029031, -0.069397, 0.605587],
            [-0.155791, 0.369479, -0.13045, 0.552712],
            [0.002512, -0.149446, 0.104684, 0.648929],
            [-0.202912, 0.193099, 0.25191, 0.428271],
            [0.011868, 0.148099, 0.049375, 0.345994],
            [0.270214, 0.326014, -0.04938, 0.189529],
            [-0.009392, 0.30817, 0.397747, 0.048607],
            [0.256285, 0.324361, -0.04193, 0.191543],
            [0.224026, 0.449012, 0.104512, 0.053134],
            [0.273111, -0.069905, 0.463584, 0.15853],
        ],
        "nh": 145,
        "null.chisq": 1545.8618633309,
        "null.model": 11.4367092232,
        "objective": 1.7108214697,
        "rms": 0.0411815127,
        "vacc": [
            [3.722175, 2.875837, 2.716437, 2.15176],
            [0.155091, 0.119827, 0.113185, 0.089657],
            [0.155091, 0.274917, 0.388102, 0.477759],
            [0.324621, 0.25081, 0.236908, 0.187661],
            [0.324621, 0.575431, 0.812339, 1],
        ],
        "values": [
            7.645713,
            1.692751,
            1.223489,
            0.912197,
            0.400888,
            0.353969,
            0.278768,
            0.266878,
            0.237388,
            0.132263,
            0.084775,
            0.043566,
            0.011295,
            -0.025229,
            -0.035204,
            -0.07873,
            -0.100135,
            -0.13709,
            -0.173376,
            -0.183387,
            -0.206904,
            -0.247832,
            -0.304832,
            -0.325012,
        ],
    },
    "harman_nonobs": {
        "BIC": {},
        "Phi": [
            [1, 0.412431, 0.297533, 0.40356],
            [0.412431, 1, 0.265957, 0.378857],
            [0.297533, 0.265957, 1, 0.320205],
            [0.40356, 0.378857, 0.320205, 1],
        ],
        "R2": [0.9179347828, 0.814671881, 0.853793062, 0.7663489247],
        "RMSEA": {},
        "SABIC": {},
        "STATISTIC": {},
        "TLI": {},
        "colnames": ["MR1", "MR3", "MR2", "MR4"],
        "com": [
            1.02859,
            1.03383,
            1.22415,
            1.2461,
            1.04616,
            1.03668,
            1.03512,
            1.39383,
            1.03185,
            1.09074,
            1.69598,
            1.24534,
            2.06378,
            1.19263,
            1.01036,
            1.78901,
            1.16707,
            2.47952,
            1.77168,
            2.71866,
            2.21706,
            2.70868,
            1.99931,
            2.24502,
        ],
        "crms": 0.0497246766,
        "dof": 186,
        "fit": 0.903515611,
        "fit.off": 0.9842953549,
        "h2": [
            0.55018,
            0.229844,
            0.338471,
            0.349796,
            0.638776,
            0.676086,
            0.728503,
            0.512968,
            0.743895,
            0.743176,
            0.469861,
            0.551716,
            0.510718,
            0.363998,
            0.307466,
            0.451195,
            0.414376,
            0.414667,
            0.234719,
            0.416871,
            0.422155,
            0.399504,
            0.511945,
            0.487815,
        ],
        "loadings": [
            [0.042249, 0.686003, 0.041831, 0.056243],
            [0.053096, 0.455343, -0.022144, 0.013724],
            [0.08733, 0.543849, -0.147686, 0.055238],
            [0.176414, 0.517236, -0.038879, -0.022293],
            [0.760305, 0.014991, 0.112742, -0.01998],
            [0.7951, 0.00405, -0.05546, 0.091993],
            [0.873564, 0.005758, 0.048645, -0.104734],
            [0.556462, 0.218834, 0.112022, -0.011398],
            [0.859262, -0.019854, -0.076752, 0.073664],
            [0.076239, -0.161434, 0.858465, 0.036644],
            [0.06268, 0.013032, 0.490929, 0.299903],
            [-0.102971, 0.218758, 0.695791, -0.020924],
            [0.070016, 0.421634, 0.463957, -0.0567],
            [0.13718, -0.111844, -0.001966, 0.575451],
            [0.036306, -0.009736, -0.011487, 0.546298],
            [-0.049198, 0.334133, -0.08831, 0.523338],
            [0.037637, -0.081259, 0.145447, 0.594894],
            [-0.122714, 0.246259, 0.246484, 0.428576],
            [0.06326, 0.165789, 0.08693, 0.319236],
            [0.328082, 0.309803, -0.038309, 0.207632],
            [0.069066, 0.371646, 0.333892, 0.102339],
            [0.311658, 0.299862, -0.005268, 0.202372],
            [0.302718, 0.438766, 0.083439, 0.104483],
            [0.287435, 0.07355, 0.414268, 0.17084],
        ],
        "null.chisq": {},
        "null.model": 11.4367092232,
        "objective": 1.7210295491,
        "rms": 0.0408200844,
        "vacc": [
            [3.986259, 2.818598, 2.426952, 2.236891],
            [0.166094, 0.117442, 0.101123, 0.093204],
            [0.166094, 0.283536, 0.384659, 0.477862],
            [0.347577, 0.245764, 0.211615, 0.195043],
            [0.347577, 0.593342, 0.804957, 1],
        ],
        "values": [
            7.645647,
            1.689613,
            1.217753,
            0.915685,
            0.403269,
            0.35597,
            0.279172,
            0.265566,
            0.234752,
            0.136707,
            0.079174,
            0.044653,
            0.013132,
            -0.02655,
            -0.038903,
            -0.07655,
            -0.100873,
            -0.134283,
            -0.171368,
            -0.185468,
            -0.205057,
            -0.245522,
            -0.30181,
            -0.326008,
        ],
    },
    "harman_pa_varimax": {
        "BIC": -697.6356854963,
        "EBIC": -792.3025133049,
        "EPVAL": 0.998666896883363,
        "PVAL": 0.0193191278679566,
        "R2": [0.8691654893, 0.7590514004, 0.8240566827, 0.6783934835],
        "RMSEA": [0.0388684613, 0.0171306322, 0.0561354079, 0.9],
        "SABIC": -109.0656581022,
        "STATISTIC": 228.0367905939,
        "TLI": 0.9496700126,
        "chi": 133.3699627854,
        "colnames": ["PA1", "PA3", "PA2", "PA4"],
        "com": [
            1.38168,
            1.25463,
            1.23403,
            1.46401,
            1.41141,
            1.3701,
            1.20414,
            2.16802,
            1.28309,
            1.19673,
            2.1145,
            1.19427,
            2.1822,
            1.33387,
            1.25392,
            1.9925,
            1.44035,
            2.69108,
            2.77242,
            2.93022,
            2.80313,
            3.0443,
            2.69722,
            2.89739,
        ],
        "crms": 0.0497248571,
        "dof": 186,
        "fit": 0.9035180624,
        "fit.off": 0.9842952409,
        "h2": [
            0.550119,
            0.229881,
            0.338521,
            0.349891,
            0.63883,
            0.676083,
            0.728496,
            0.512971,
            0.743867,
            0.739691,
            0.470254,
            0.552801,
            0.510954,
            0.36391,
            0.307421,
            0.451428,
            0.414353,
            0.41466,
            0.234719,
            0.41692,
            0.422118,
            0.39951,
            0.511964,
            0.487902,
        ],
        "loadings": [
            [0.150121, 0.682091, 0.197679, 0.152503],
            [0.112704, 0.452378, 0.082046, 0.076167],
            [0.14702, 0.551076, -0.011297, 0.114427],
            [0.229502, 0.533085, 0.089932, 0.070376],
            [0.730733, 0.194382, 0.216026, 0.142854],
            [0.757236, 0.211766, 0.071197, 0.229701],
            [0.813879, 0.192581, 0.153869, 0.073039],
            [0.568264, 0.343422, 0.230534, 0.137706],
            [0.808549, 0.199577, 0.051487, 0.218252],
            [0.17111, -0.104789, 0.821583, 0.156309],
            [0.175407, 0.104988, 0.539252, 0.37104],
            [0.023945, 0.199711, 0.710074, 0.090214],
            [0.178322, 0.421859, 0.542967, 0.079859],
            [0.205884, 0.04905, 0.083515, 0.558696],
            [0.119071, 0.116543, 0.076754, 0.52323],
            [0.072284, 0.419496, 0.057092, 0.516688],
            [0.139372, 0.062807, 0.223467, 0.583992],
            [0.020823, 0.306049, 0.342101, 0.451141],
            [0.145775, 0.245292, 0.177913, 0.34878],
            [0.380557, 0.419478, 0.10439, 0.291955],
            [0.178439, 0.404392, 0.42947, 0.20567],
            [0.367331, 0.405696, 0.131661, 0.287496],
            [0.374505, 0.518349, 0.230823, 0.223034],
            [0.364583, 0.187043, 0.487525, 0.286907],
        ],
        "nh": 145,
        "null.chisq": 1545.8618633309,
        "null.model": 11.4367092232,
        "objective": 1.7210323818,
        "rms": 0.0408202326,
        "vacc": [
            [3.636064, 2.932597, 2.668428, 2.230176],
            [0.151503, 0.122192, 0.111184, 0.092924],
            [0.151503, 0.273694, 0.384879, 0.477803],
            [0.317082, 0.255736, 0.2327, 0.194482],
            [0.317082, 0.572818, 0.805518, 1],
        ],
        "values": [
            7.645601,
            1.689053,
            1.216864,
            0.915748,
            0.40325,
            0.356021,
            0.279288,
            0.265667,
            0.234906,
            0.136697,
            0.079217,
            0.044039,
            0.013049,
            -0.026777,
            -0.039384,
            -0.076464,
            -0.101163,
            -0.134647,
            -0.171349,
            -0.185059,
            -0.204881,
            -0.245467,
            -0.301708,
            -0.325973,
        ],
    },
    "kmo": {
        "MSA": 0.8458974926,
        "MSAi": [
            0.7447239242,
            0.83774032,
            0.8730536489,
            0.8698499903,
            0.9012646842,
            0.8339756031,
            0.788076754,
            0.848531095,
            0.8220118006,
            0.8609074719,
            0.8340542765,
            0.8819190948,
            0.8938778815,
            0.8715778479,
            0.8919188696,
            0.7811098,
            0.7839859091,
            0.8598059588,
            0.8848144982,
            0.8618155597,
            0.84884098,
            0.7772084487,
            0.8420618045,
            0.7646370365,
            0.7573680846,
        ],
    },
    "kmo_harman": {
        "MSA": 0.8813335024,
        "MSAi": [
            0.8978013335,
            0.8426122071,
            0.7799350274,
            0.8468740317,
            0.8757393729,
            0.8949593166,
            0.8891066369,
            0.9150277532,
            0.880817089,
            0.8085252849,
            0.8495071374,
            0.8362993621,
            0.8944581873,
            0.8504096574,
            0.8753181372,
            0.8896798106,
            0.8506564236,
            0.884225476,
            0.8327328383,
            0.9335137029,
            0.9090277212,
            0.925879369,
            0.9070958957,
            0.9232880806,
        ],
    },
    "map": [
        0.0241586371,
        0.0180975561,
        0.016883389,
        0.0154993997,
        0.0148010291,
        0.0158816452,
        0.0192908056,
        0.0221463793,
    ],
    "map_all": [
        0.0245381549,
        0.0216105381,
        0.0174872046,
        0.0173795046,
        0.0208178059,
        0.0236970901,
        0.0278346059,
        0.0301214172,
        0.0343581754,
        0.0396969877,
        0.0470058957,
        0.0555549604,
        0.0659935104,
        0.0775184315,
        0.0913764561,
        0.1071849933,
        0.1340531882,
        0.1709888527,
        0.205652774,
        0.2640910685,
        0.3560172177,
        0.486980093,
        1.0,
        None,
    ],
    "map_harman": [
        0.0245381549,
        0.0216105381,
        0.0174872046,
        0.0173795046,
        0.0208178059,
        0.0236970901,
        0.0278346059,
        0.0301214172,
    ],
    "pa1": {
        "iters": 4,
        "loadings": [
            [-0.2225865],
            [0.4507134],
            [0.5176076],
            [0.3968621],
            [0.5750504],
            [0.3147165],
            [0.314312],
            [0.3020309],
            [-0.4412689],
            [-0.4788431],
            [-0.4036398],
            [-0.6041222],
            [0.5286307],
            [0.5772914],
            [0.5127837],
            [-0.3894671],
            [-0.3814567],
            [-0.3726446],
            [-0.5033558],
            [-0.3251066],
            [0.324465],
            [-0.1898453],
            [0.3933563],
            [-0.055183],
            [-0.2023986],
        ],
    },
    "pa_maxiter": {
        "iters": 3,
        "loadings": [
            [0.0190738, 0.6911354, 0.004741],
            [0.0317211, 0.4593153, -0.0570764],
            [0.0630104, 0.5840428, -0.1835483],
            [0.1532745, 0.4969168, -0.0895545],
            [0.7631421, -0.0119668, 0.1079336],
            [0.8013403, 0.0501751, -0.0245636],
            [0.8694851, -0.0610024, 0.0177886],
            [0.5443303, 0.2015101, 0.089239],
            [0.8646645, 0.0185793, -0.0494663],
            [0.0726194, -0.1712398, 0.8560741],
            [0.0628786, 0.1450647, 0.5938432],
            [-0.113293, 0.167693, 0.6485751],
            [0.0513527, 0.3497414, 0.4005253],
            [0.1564225, 0.2031714, 0.1802066],
            [0.0586323, 0.2816174, 0.1556023],
            [-0.039031, 0.6054248, 0.0511648],
            [0.0623862, 0.2382278, 0.3182455],
            [-0.1262562, 0.4682226, 0.3573507],
            [0.0598523, 0.3380005, 0.1727404],
            [0.3182198, 0.4275441, -0.0037952],
            [0.047831, 0.4055076, 0.3354095],
            [0.3008847, 0.4118918, 0.0310398],
            [0.2819388, 0.4907133, 0.0748105],
            [0.2807629, 0.1426589, 0.4664059],
        ],
    },
    "parallel": {
        "fa.sim": [
            0.1969882291,
            0.1547334393,
            0.1378569909,
            0.122440553,
            0.1029109627,
            0.0888916543,
            0.0743310513,
            0.0628964659,
            0.0517026092,
            0.0407759923,
            0.0264777797,
            0.0149832792,
            0.0048498851,
            -0.0050813459,
            -0.0175948915,
            -0.0282255446,
            -0.0397343749,
            -0.0504279376,
            -0.0651338107,
            -0.0763941156,
            -0.0890550171,
            -0.1026309575,
            -0.1164452449,
            -0.1355299893,
            -0.1565968334,
        ],
        "fa.values": [
            4.2606395732,
            1.9127996489,
            1.2648526551,
            0.9458865057,
            0.7093837718,
            0.2574986596,
            0.00742661,
            -0.0218883412,
            -0.0899413935,
            -0.1361328557,
            -0.1643461642,
            -0.2126259572,
            -0.2251702954,
            -0.2422889805,
            -0.2600535152,
            -0.2747110777,
            -0.2980755863,
            -0.3148424654,
            -0.3262524504,
            -0.3394677446,
            -0.3688619014,
            -0.3730193789,
            -0.4319779043,
            -0.443818297,
            -0.5743727547,
        ],
        "ncomp": 6,
        "nfact": 6,
        "pc.sim": [
            1.1690352702,
            1.1491715612,
            1.132364595,
            1.115801879,
            1.0954683027,
            1.0832755487,
            1.067421662,
            1.0564340259,
            1.0452123496,
            1.0335905723,
            1.019702472,
            1.0081710465,
            0.9980702454,
            0.9875956435,
            0.9752911242,
            0.9642898374,
            0.9528023118,
            0.9415280222,
            0.9282974267,
            0.9166953909,
            0.9027247522,
            0.8887289532,
            0.8758290971,
            0.8573127176,
            0.8351851928,
        ],
        "pc.values": [
            5.0369025427,
            2.7440854804,
            2.1076321947,
            1.8318415077,
            1.5356864338,
            1.1131589026,
            0.846236722,
            0.8114074713,
            0.7349482218,
            0.6956449294,
            0.6810035535,
            0.6571432165,
            0.6281130021,
            0.596412873,
            0.5626283929,
            0.5405207325,
            0.5236707198,
            0.4984540318,
            0.4899129532,
            0.4549418714,
            0.4328324253,
            0.4092023207,
            0.4071931844,
            0.3852111266,
            0.2752151898,
        ],
    },
    "parallel_harman": {
        "fa.values": [
            7.4871555943,
            1.4270335615,
            0.9855309643,
            0.7299321799,
            0.2843754063,
            0.2384055118,
            0.1457166013,
            0.1311205396,
            0.0748221322,
            0.0325772376,
            -0.0407207016,
            -0.0797753143,
            -0.1462673263,
            -0.1876078298,
            -0.2108863261,
            -0.2619493049,
            -0.302805961,
            -0.3066273989,
            -0.3574403285,
            -0.3671195449,
            -0.4025568953,
            -0.4172200498,
            -0.4537899704,
            -0.5147470586,
        ],
        "ncomp": 3,
        "nfact": 4,
        "pc.values": [
            8.135444083,
            2.0960407537,
            1.6926048832,
            1.5018342974,
            1.0252044048,
            0.9429365174,
            0.901216945,
            0.815944895,
            0.7902185856,
            0.7068670348,
            0.6393667338,
            0.5433084067,
            0.5330397383,
            0.5094264733,
            0.477463035,
            0.3897346607,
            0.3819639385,
            0.3403649893,
            0.3337787005,
            0.3157519362,
            0.2971980265,
            0.2681326012,
            0.1896637547,
            0.1724946052,
        ],
    },
    "scores": {
        "scores_bart": [
            [-0.268298, 0.366865, -1.666145, -1.061761, -2.158914],
            [0.153944, 0.72368, -0.814606, -0.150844, -0.239927],
            [0.790111, 0.297046, -0.015038, -0.864097, 0.379217],
            [1.121127, 0.782156, 1.565938, 0.557707, 0.360044],
            [-1.872643, -0.55108, -0.938307, -1.217444, -0.744886],
        ],
        "scores_reg": [
            [-0.214109, 0.069247, -1.332089, -0.853647, -1.580924],
            [0.150085, 0.481397, -0.599503, -0.084789, -0.187607],
            [0.628279, 0.109642, -0.048008, -0.556169, 0.250273],
            [0.83721, 0.628445, 1.162686, 0.563407, 0.400181],
            [-1.5474, -0.467946, -0.716883, -0.994664, -0.630399],
        ],
        "scores_tb": [
            [-0.246777, 0.202207, -1.490915, -0.94446, -1.841941],
            [0.165403, 0.593174, -0.699831, -0.121573, -0.22004],
            [0.688623, 0.186978, -0.033462, -0.679779, 0.310265],
            [0.94627, 0.692898, 1.339421, 0.569386, 0.392891],
            [-1.708389, -0.501297, -0.824064, -1.091197, -0.674387],
        ],
        "scores_varimax": [
            [-0.427866, 0.062137, -1.22256, -0.679223, -1.476615],
            [0.071376, 0.573938, -0.629344, -0.200373, -0.255505],
            [0.532819, 0.288182, 0.026957, -0.750865, 0.235169],
        ],
    },
    "scores_stats": {
        "mean": [0.006882257, -0.0158137, 0.000161483, -0.006959492, 0.013117332],
        "nna": 364,
        "sd": [0.9264638, 0.89734, 0.8866002, 0.8899511, 0.8410527],
    },
    "smc": [
        0.1988939593,
        0.3756081419,
        0.4155209137,
        0.2496540719,
        0.4075417379,
        0.27698946,
        0.3507499402,
        0.2454327117,
        0.4007174269,
        0.3684341943,
        0.3300683384,
        0.4479505239,
        0.3964145589,
        0.4600834614,
        0.3605519776,
        0.5719198835,
        0.5594166445,
        0.4734577856,
        0.4254961345,
        0.3126293003,
        0.2588572893,
        0.2090521476,
        0.3450731321,
        0.181408427,
        0.233550894,
    ],
    "spearman": {
        "STATISTIC": 1791.77562,
        "loadings": [
            [0.191649, 0.173771, 0.042939, -0.452486, -0.06217],
            [-0.027723, 0.001643, 0.086391, 0.637415, 0.027735],
            [-0.029167, 0.123804, 0.030768, 0.662544, 0.044426],
            [-0.03544, 0.066049, 0.217079, 0.424739, -0.159155],
            [-0.109561, 0.236059, 0.012967, 0.552539, 0.036612],
            [0.053853, -0.040326, 0.557146, -0.017707, 0.161835],
            [0.157401, -0.078178, 0.66871, 0.06913, 0.049005],
            [0.048031, -0.065332, 0.574866, 0.098929, -0.070287],
            [0.159308, 0.001418, -0.64347, 0.026241, -0.044452],
            [0.188451, -0.133223, -0.565751, 0.009462, 0.108241],
            [-0.063846, -0.560732, 0.10713, -0.102545, -0.079882],
            [0.10187, -0.673147, -0.017189, -0.056524, -0.051531],
            [0.078977, 0.415251, 0.001438, 0.277679, 0.270087],
            [0.009756, 0.57784, 0.031077, 0.295649, -0.078628],
            [0.152138, 0.423524, 0.282579, 0.040645, 0.20733],
            [0.808708, 0.110188, 0.005755, -0.124824, -0.045246],
            [0.775833, 0.041329, 0.016323, -0.092579, 0.022322],
            [0.709338, -0.092842, -0.037591, 0.079216, 0.010287],
            [0.48245, -0.370606, -0.13375, 0.089213, 0.079821],
            [0.486868, -0.20842, -0.015153, 0.212104, -0.170906],
            [0.014942, 0.112373, 0.069899, 0.019719, 0.534219],
            [0.177498, 0.03817, -0.084324, 0.15232, -0.476208],
            [0.031433, 0.160277, 0.01116, 0.079663, 0.620038],
            [0.136143, -0.323523, -0.030081, 0.182385, 0.424202],
            [0.116784, 0.089091, -0.036025, 0.030684, -0.590656],
        ],
        "r3": [
            [1, -0.370685050121, -0.296342582118],
            [-0.370685050121, 1, 0.500650826443],
            [-0.296342582118, 0.500650826443, 1],
        ],
        "rms": 0.028017331025,
    },
}
