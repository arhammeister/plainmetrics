"""Bayesian checks. Convergence numbers are compared with ArviZ when it is installed."""

import numpy as np
import pytest

import plainmetrics as pm
from plainmetrics import bayes
from plainmetrics.bayes import _ebfmi, _ess, _hdi, _rhat


def _from_dict(groups, **kwargs):
    """Build ArviZ results from a dict of groups, in ArviZ 1.x or 0.x."""
    az = pytest.importorskip("arviz")
    if int(az.__version__.split(".")[0]) >= 1:
        return az.from_dict(groups, **kwargs)
    return az.from_dict(**groups, **kwargs)


def _ar(rng, phi, shape):
    x = np.zeros(shape)
    e = rng.normal(size=shape)
    for t in range(1, shape[1]):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def _az_value(tree_or_ds, name):
    """Read one scalar from ArviZ 0.x (Dataset) or 1.x (DataTree) output."""
    obj = tree_or_ds[name]
    return float(np.asarray(getattr(obj, "values", obj)))


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9, 0.97])
def test_rhat_and_ess_match_arviz(rng, phi):
    az = pytest.importorskip("arviz")
    x = _ar(rng, phi, (4, 800))
    x[1] += 0.2 * phi  # a little disagreement between chains
    idata = _from_dict({"posterior": {"b": x}})
    assert _rhat(x) == pytest.approx(_az_value(az.rhat(idata), "b"), rel=1e-10)
    assert _ess(x, "bulk") == pytest.approx(_az_value(az.ess(idata, method="bulk"), "b"), rel=1e-8)
    assert _ess(x, "tail") == pytest.approx(_az_value(az.ess(idata, method="tail", prob=0.05), "b"), rel=1e-8)


def test_hdi_and_bfmi_match_arviz(rng):
    az = pytest.importorskip("arviz")
    x = rng.gamma(2.0, size=(4, 1000))
    idata = _from_dict({"posterior": {"b": x}, "sample_stats": {"energy": x}})
    new_api = int(az.__version__.split(".")[0]) >= 1
    ref = (az.hdi(idata, prob=0.94) if new_api else az.hdi(idata, hdi_prob=0.94))["b"]
    lo, hi = _hdi(x, 0.94)
    ref = np.asarray(getattr(ref, "values", ref)).ravel()
    assert (lo, hi) == (pytest.approx(ref[0]), pytest.approx(ref[1]))
    ref_bfmi = az.bfmi(idata)
    if hasattr(ref_bfmi, "children"):  # ArviZ 1.x returns a DataTree
        ref_bfmi = ref_bfmi["energy"].values
    ref_bfmi = np.asarray(ref_bfmi, dtype=float)
    assert _ebfmi(x) == pytest.approx(ref_bfmi.ravel(), rel=1e-10)


def test_rhat_flags_disagreeing_chains(rng):
    x = rng.normal(size=(4, 500))
    x[0] += 1.0
    r = bayes.rhat({"b": x, "a": rng.normal(size=(4, 500))})
    assert r.problem is True
    assert r.details["rhat"]["b"] > 1.01
    assert "b (" in r.verdict
    ok = bayes.rhat({"b": rng.normal(size=(4, 500))})
    assert ok.problem is False


def test_ess_flags_sticky_chains(rng):
    r = bayes.ess({"b": _ar(rng, 0.995, (4, 500))})
    assert r.problem is True
    assert r.details["needed"] == 400
    assert bayes.ess({"b": rng.normal(size=(4, 500))}).problem is False


def test_vector_parameters_are_labelled(rng):
    r = bayes.rhat({"group": rng.normal(size=(2, 300, 3))})
    assert set(r.details["rhat"]) == {"group[0]", "group[1]", "group[2]"}


@pytest.fixture
def idata(rng):
    pytest.importorskip("arviz")
    C, D, N = 4, 500, 80
    x = rng.normal(size=N)
    y = 1 + 0.5 * x + rng.normal(size=N)
    a = rng.normal(1, 0.1, (C, D))
    b = rng.normal(0.5, 0.1, (C, D))
    s = np.abs(rng.normal(1, 0.08, (C, D)))
    mu = a[..., None] + b[..., None] * x
    ll = -0.5 * np.log(2 * np.pi * s[..., None] ** 2) - (y - mu) ** 2 / (2 * s[..., None] ** 2)
    yrep = mu + s[..., None] * rng.normal(size=(C, D, N))
    div = np.zeros((C, D), bool)
    div[0, :3] = True
    return _from_dict(
        {
            "posterior": {"Intercept": a, "x": b, "sigma": s, "group": rng.normal(0, 0.3, (C, D, 3))},
            "sample_stats": {
                "diverging": div,
                "energy": rng.normal(size=(C, D)),
                "tree_depth": np.full((C, D), 3),
            },
            "log_likelihood": {"y": ll},
            "posterior_predictive": {"y": yrep},
            "observed_data": {"y": y},
        },
        dims={"group": ["grp"]},
        coords={"grp": ["A", "B", "C"]},
    )


def test_diagnose_runs_every_check(idata):
    rep = bayes.diagnose(idata)
    tests = [r.test.split(" (")[0] for r in rep.results]
    assert tests == [
        "R-hat",
        "Effective sample size",
        "Divergent transitions",
        "E-BFMI",
        "Tree depth",
        "Posterior predictive check",
        "PSIS-LOO cross-validation",
    ]
    div = rep.results[2]
    assert div.problem is True and div.details["divergences"] == 3
    assert rep.results[5].problem is False  # simulated from the right model
    assert rep.results[6].problem is False
    assert "group[A]" in rep.results[0].details["rhat"]  # coordinates used as labels


def test_loo_matches_arviz(idata):
    az = pytest.importorskip("arviz")
    r = bayes.loo(idata)
    ref = az.loo(idata)
    assert r.statistic == pytest.approx(float(getattr(ref, "elpd", getattr(ref, "elpd_loo", np.nan))))


def test_ppc_flags_wrong_spread(rng):
    pytest.importorskip("arviz")
    y = rng.normal(scale=3, size=100)
    yrep = rng.normal(scale=1, size=(2, 300, 100))
    d = _from_dict(
        {
            "posterior": {"m": rng.normal(size=(2, 300))},
            "posterior_predictive": {"y": yrep},
            "observed_data": {"y": y},
        }
    )
    r = bayes.ppc(d)
    assert r.problem is True
    assert "standard deviation" in r.verdict


def test_explain_bayesian(idata):
    rep = pm.explain(idata, rope=(-0.1, 0.1))
    assert rep.model.startswith("Bayesian")
    c = rep.coefficient("x")
    post = np.asarray(
        idata["posterior"]["x"].values if hasattr(idata, "children") else idata.posterior["x"].values
    )
    assert c.estimate == pytest.approx(post.mean())
    assert c.details["prob_positive"] == pytest.approx((post > 0).mean())
    assert c.details["prob_in_rope"] == pytest.approx(((post >= -0.1) & (post <= 0.1)).mean())
    assert c.clear is True and c.p_value is None
    g = rep.coefficient("group[A]")
    assert g.clear is False
    assert "94% probability it lies between" in c.sentence
    assert "too small to matter" in c.sentence
    assert len(rep.results) == 7
    assert "credible interval" in rep.reading


def test_explain_bayesian_options(idata):
    rep = pm.explain(idata, var_names=["x"], hdi_prob=0.9, rope={"x": (0, 0.2)}, checks=False)
    assert [c.name for c in rep.coefficients] == ["x"]
    assert "90% probability" in rep.coefficients[0].sentence
    assert rep.results == []
    with pytest.raises(ValueError, match="hdi_prob"):
        pm.explain(idata, hdi_prob=1.5)


def test_missing_groups_are_explained(rng):
    rep = bayes.diagnose({"b": rng.normal(size=(4, 300))})
    assert [r.test.split(" (")[0] for r in rep.results] == ["R-hat", "Effective sample size"]
    with pytest.raises(ValueError, match="divergence"):
        bayes.divergences(_tree_without_stats(rng))


def _tree_without_stats(rng):
    pytest.importorskip("arviz")
    return _from_dict({"posterior": {"b": rng.normal(size=(2, 100))}})


def test_wrong_input_message():
    with pytest.raises(TypeError, match="InferenceData"):
        bayes.rhat([1, 2, 3])


def test_suggest_for_bayes(idata):
    assert "pm.explain(idata)" in str(pm.suggest(idata))


def test_energy_and_tree_depth_problems(rng):
    pytest.importorskip("arviz")
    sticky = np.cumsum(rng.normal(size=(2, 400)), axis=1)  # energy that barely moves between draws
    hit = np.zeros((2, 400), bool)
    hit[:, :50] = True
    d = _from_dict(
        {
            "posterior": {"b": rng.normal(size=(2, 400))},
            "sample_stats": {"energy": sticky, "reached_max_treedepth": hit},
        }
    )
    e = bayes.energy(d)
    assert e.problem is True and min(e.details["ebfmi"]) < 0.3
    t = bayes.tree_depth(d)
    assert t.problem is True and t.details["share_at_max"] == pytest.approx(0.125)


def test_ppc_counts_include_zeros(rng):
    pytest.importorskip("arviz")
    y = rng.poisson(1.0, size=200)
    yrep = rng.poisson(1.0, size=(2, 300, 200))
    d = _from_dict(
        {
            "posterior": {"m": rng.normal(size=(2, 300))},
            "posterior_predictive": {"y": yrep},
            "observed_data": {"y": y},
        }
    )
    r = bayes.ppc(d)
    assert "share of zeros" in r.details["ppp"]
    assert r.problem is False
    zi = np.where(rng.random(200) < 0.4, 0, y)
    bad = bayes.ppc(
        _from_dict(
            {
                "posterior": {"m": rng.normal(size=(2, 300))},
                "posterior_predictive": {"y": yrep},
                "observed_data": {"y": zi},
            }
        )
    )
    assert bad.problem is True


def test_one_chain_note(rng):
    r = bayes.rhat({"b": rng.normal(size=(1, 1000))})
    assert "one chain" in r.meaning
