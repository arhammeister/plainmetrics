"""Context-aware advice: field benchmarks, variable roles and how the advice adapts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm

DF = pd.read_csv(Path(__file__).parent / "data" / "process_sim.csv")
MODEL = smf.ols("y ~ x + m1 + w + cov + m2", data=DF).fit()


def test_fields_in_both_languages_and_benchmarks():
    assert pm.context("manajemen").field == "management"
    assert pm.context("Pemasaran").field == "marketing"
    assert pm.context("akuntansi").field == "finance"
    assert pm.context("kesehatan masyarakat").field == "health"
    assert pm.context().field == "general"
    assert pm.context("psychology").benchmark("r")["medium"] == 0.20  # Gignac & Szodorai (2016)
    assert pm.context("economics").benchmark("r")["medium"] == 0.30  # Cohen (1988)
    assert pm.context("education").benchmark("d")["source"] == "kraft"
    assert pm.context("health").benchmark("interaction_f2")["large"] == 0.025  # Kenny (2018)
    assert pm.context().benchmark("f2")["medium"] == 0.15
    ed = pm.context("education")
    assert (
        ed.size_of(0.03, "d")[0] == "small"
        and ed.size_of(0.1, "d")[0] == "medium"
        and ed.size_of(0.25, "d")[0] == "large"
    )
    g = pm.context()
    assert g.size_of(0.05)[0] == "very small" and g.size_of(-0.6) == ("large", "besar")
    with pytest.raises(ValueError, match="kind"):
        g.benchmark("q")
    with pytest.raises(ValueError, match="Unknown field"):
        pm.context("astrology")
    with pytest.raises(TypeError, match="text"):
        pm.context(3)
    with pytest.raises(ValueError, match="data_type"):
        pm.context(data_type="x")
    with pytest.raises(ValueError, match="both"):
        pm.context(predictors=["a"], controls=["a"])
    with pytest.raises(ValueError, match="outcome"):
        pm.context(outcome="y", predictors=["y"])


def test_roles_and_description():
    ctx = pm.context(
        "management",
        theme="training",
        outcome="y",
        predictors="x",
        mediators=["m1"],
        moderators="w",
        controls=["cov"],
    )
    assert (
        ctx.role_of("y") == "outcome" and ctx.role_of("m1") == "mediator" and ctx.role_of("cov") == "control"
    )
    assert ctx.role_of("zzz") is None
    assert "Gignac" in str(ctx) and "training" in str(ctx)
    assert "Bidang: manajemen" in ctx.describe("id")


def test_explain_with_context_adds_effect_sizes_and_role_checks():
    ctx = pm.context(
        "management",
        outcome="y",
        predictors=["x"],
        mediators=["m1"],
        moderators=["w"],
        controls=["cov", "m2"],
    )
    rep = pm.explain(MODEL, context=ctx)
    keys = [r.key for r in rep.results]
    for k in (
        "context_effect_size",
        "context_mediator_in_model",
        "context_moderator_without_interaction",
        "context_controls",
        "context_survey",
    ):
        assert k in keys
    eff = rep.results[0].details["effects"]["x"]
    t = MODEL.tvalues["x"]
    assert eff["partial_r"] == pytest.approx(t / np.sqrt(t * t + MODEL.df_resid))
    assert eff["f2"] == pytest.approx(t * t / MODEL.df_resid)
    assert "pm.mediation(df, x='x', m='m1', y='y'" in rep.results[1].next_step
    assert "Bosco" in rep.results[0].meaning
    assert rep.results[0].text("verdict", "id").startswith("x: r parsial")
    with pytest.raises(TypeError, match="pm.context"):
        pm.explain(MODEL, context="management")


def test_field_specific_notes():
    m = smf.ols("y ~ x + cov", data=DF).fit()
    econ = pm.explain(m, context=pm.context("economics"))
    assert "McCloskey" in econ.results[0].meaning
    assert not any(r.key == "context_survey" for r in econ.results)
    health = pm.explain(m, context=pm.context("health"))
    assert "clinically" in health.results[0].meaning
    edu = pm.explain(m, context=pm.context("education"))
    assert any(r.key == "context_nested" for r in edu.results)
    wrong = pm.explain(m, context=pm.context(outcome="sales"))
    assert any(r.key == "context_outcome" and r.problem is True for r in wrong.results)
    with_inter = smf.ols("y ~ x * w", data=DF).fit()
    ok = pm.explain(with_inter, context=pm.context(moderators=["w"], predictors=["x"]))
    assert not any(r.key == "context_moderator_without_interaction" for r in ok.results)


def test_advise_with_context_suggests_next_analyses():
    ctx = pm.context(
        "management",
        outcome="y",
        predictors=["x"],
        mediators=["m1"],
        moderators=["w"],
        controls=["cov", "m2"],
    )
    adv = pm.advise(MODEL, context=ctx)
    d = adv.decision("context")
    assert d.status == "choice" and d.recommended == "A"
    assert d.option("A").code.startswith("pm.mediation(")
    assert d.option("B").code.startswith("pm.moderation(")
    assert d.explain(language="id")
    edu = pm.advise(
        smf.ols("y ~ x + cov", data=DF).fit(), context=pm.context("education", data_type="experiment")
    )
    assert any("cluster" in o.code for o in edu.decision("context").options)
    plain = pm.advise(smf.ols("y ~ x + cov", data=DF).fit(), context=pm.context("economics"))
    assert "context" in plain.clear
    with pytest.raises(TypeError, match="pm.context"):
        pm.advise(MODEL, context={"field": "x"})


def test_overlapping_controls_need_no_action():
    rng = np.random.default_rng(1)
    d = DF.copy()
    d["c1"] = d["cov"] + rng.normal(scale=0.05, size=len(d))
    d["c2"] = d["cov"] + rng.normal(scale=0.05, size=len(d))
    m = smf.ols("y ~ x + c1 + c2", data=d).fit()
    without = pm.advise(m).decision("multicollinearity")
    assert without.recommended != "A"
    with_ctx = pm.advise(
        m, context=pm.context(outcome="y", predictors=["x"], controls=["c1", "c2"])
    ).decision("multicollinearity")
    assert with_ctx.status == "watch" and with_ctx.recommended == "A"
    assert "Allison" in with_ctx.why and "allison" in with_ctx.sources
    d["x2"] = d["c1"] + rng.normal(scale=0.05, size=len(d))
    m3 = smf.ols("y ~ x2 + c1 + c2", data=d).fit()
    part = pm.advise(m3, context=pm.context(predictors=["x2"], controls=["c1", "c2"])).decision(
        "multicollinearity"
    )
    assert part.links and "controls" in part.text("links")


def test_process_accepts_context():
    rep = pm.moderation(DF, "x", "w", "y", checks=False, context=pm.context("marketing"))
    assert "Kenny" in rep.findings[0].meaning
