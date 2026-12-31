"""Mediation, moderation and conditional process models, checked against R.

Point estimates, Sobel standard errors, simple slopes, Johnson-Neyman points and R-squared changes are
compared with R 4.3.3 (lm, and lavaan 0.6.17 for the parallel-mediation bootstrap) on the simulated data in
tests/data/process_sim.csv. The R script is tests/reference/process.R; the data come from
tests/reference/make_process_sim.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import plainmetrics as pm

DF = pd.read_csv(Path(__file__).parent / "data" / "process_sim.csv")
Q = [float(np.percentile(DF["w"], q)) for q in (16, 50, 84)]


def _ests(rep, kind):
    return [e.estimate for e in rep.effects if e.kind == kind]


def test_parallel_mediation_matches_r():
    rep = pm.mediation(DF, "x", ["m1", "m2"], "y", covariates="cov", checks=False)
    assert _ests(rep, "indirect") == pytest.approx([0.21953821, 0.13242693], abs=1e-8)
    ind1 = rep.effects[0]
    assert ind1.extra["sobel_se"] == pytest.approx(0.04313824, abs=1e-8)  # R lm: sqrt(b^2 Va + a^2 Vb)
    assert rep.effect("direct").estimate == pytest.approx(0.41966062, abs=1e-8)
    assert rep.effect("total").estimate == pytest.approx(0.77162576, abs=1e-8)
    contrast = rep.effect("contrast")
    assert contrast.estimate == pytest.approx(0.08711127, abs=1e-8)
    # lavaan bootstrap (2000 samples, percentile): ind1 [0.124, 0.321], diff [-0.037, 0.220].
    assert ind1.ci[0] == pytest.approx(0.124, abs=0.015) and ind1.ci[1] == pytest.approx(0.321, abs=0.02)
    assert contrast.ci[0] == pytest.approx(-0.037, abs=0.02) and contrast.ci[1] == pytest.approx(
        0.220, abs=0.02
    )
    tot = rep.effect("total_indirect")
    assert tot.estimate == pytest.approx(0.21953821 + 0.13242693, abs=1e-8)
    # Total effect = direct + total indirect (exact for OLS with the same covariates).
    assert rep.effect("total").estimate == pytest.approx(
        rep.effect("direct").estimate + tot.estimate, abs=1e-10
    )
    std = [e for e in rep.effects if e.kind == "standardized_indirect"][0]
    assert std.estimate == pytest.approx(0.21953821 * DF["x"].std() / DF["y"].std(), abs=1e-8)


def test_serial_mediation_matches_r():
    rep = pm.mediation(DF, "x", ["m1", "m2"], "y", serial=True, checks=False)
    assert _ests(rep, "indirect") == pytest.approx([0.21809912, 0.08386125, 0.05291951], abs=1e-8)
    assert rep.model == 6
    labels = [e.label for e in rep.effects if e.kind == "indirect"]
    assert "x -> m1 -> m2 -> y" in labels
    assert all(e.extra["sobel_se"] > 0 for e in rep.effects if e.kind == "indirect")


@pytest.mark.parametrize("center", [False, True])
def test_first_stage_moderated_mediation_matches_r(center):
    rep = pm.moderated_mediation(DF, "x", "m1", "y", "w", stage="a", center=center, checks=False)
    assert rep.model == 7
    assert _ests(rep, "index") == pytest.approx([0.23283718], abs=1e-8)
    assert _ests(rep, "conditional_indirect") == pytest.approx([0.02058576, 0.28002464, 0.49674312], abs=1e-8)
    assert [e.at["w"] for e in rep.effects if e.kind == "conditional_indirect"] == pytest.approx(Q)


def test_second_stage_and_dual_stage_match_r():
    rep = pm.moderated_mediation(DF, "x", "m1", "y", "w", stage="b", center=False, checks=False)
    assert rep.model == 14
    assert _ests(rep, "index") == pytest.approx([0.12114638], abs=1e-8)
    assert _ests(rep, "conditional_indirect") == pytest.approx([0.13317194, 0.26815932, 0.38091906], abs=1e-8)
    rep = pm.moderated_mediation(DF, "x", "m1", "y", "w", stage="ab", checks=False)
    assert rep.model == 58
    assert _ests(rep, "conditional_indirect") == pytest.approx([0.01011534, 0.27707031, 0.69817682], abs=1e-8)
    assert _ests(rep, "index") == []  # curved in W: no single index
    assert rep.effect("contrast").estimate == pytest.approx(0.69817682 - 0.01011534, abs=1e-8)


def test_simple_moderation_matches_r():
    rep = pm.moderation(DF, "x", "w", "y", checks=False)
    assert rep.model == 1
    slopes = [e for e in rep.effects if e.kind == "conditional_effect"]
    assert [e.estimate for e in slopes] == pytest.approx([0.42183395, 0.77933979, 1.07797708], abs=1e-8)
    assert [e.se for e in slopes] == pytest.approx([0.11151777, 0.07710422, 0.10793909], abs=1e-8)
    inter = rep.effect("interaction")
    assert inter.estimate == pytest.approx(0.32084879, abs=1e-8)
    assert inter.extra["r2_change"] == pytest.approx(0.04191511, abs=1e-8)
    jn = rep.johnson_neyman[0]
    assert jn["bounds"] == pytest.approx(
        [0.48510632], abs=1e-7
    )  # the other root, -2.559, is outside the data
    # At the Johnson-Neyman point the t statistic equals the critical value.
    fit = rep.equations["y"]
    mw = DF["w"].mean()
    b, V = fit.params, fit.cov_params()
    w0 = jn["bounds"][0] - mw
    est = b["x"] + b["x*w"] * w0
    se = np.sqrt(V.loc["x", "x"] + 2 * w0 * V.loc["x", "x*w"] + w0**2 * V.loc["x*w", "x*w"])
    assert abs(est / se) == pytest.approx(stats.t.ppf(0.975, fit.df_resid), abs=1e-6)


def test_two_and_three_way_moderation():
    rep = pm.moderation(DF, "x", "w", "y", z="z", three_way=True, checks=False)
    assert rep.model == 3
    inter = rep.effect("interaction")
    assert inter.estimate == pytest.approx(-0.16738374, abs=1e-8)
    assert inter.p_value == pytest.approx(0.27806847, abs=1e-7)
    slope = [
        e
        for e in rep.effects
        if e.kind == "conditional_effect" and e.at["z"] == 1 and e.at["w"] == pytest.approx(Q[1])
    ]
    assert slope[0].estimate == pytest.approx(0.86112410, abs=1e-8)
    assert any(e.kind == "conditional_interaction" for e in rep.effects)
    two = pm.moderation(DF, "x", "w", "y", z="z", checks=False)
    assert two.model == 2
    assert len([e for e in two.effects if e.kind == "interaction"]) == 2
    assert len(two.johnson_neyman) == 2  # one per value of the binary z


def test_mediated_moderation_decomposes_exactly():
    rep = pm.mediated_moderation(DF, "x", "w", "m1", "y", checks=False)
    idx = rep.effect("index").estimate
    total = rep.effect("total_interaction").estimate
    direct = rep.effect("direct_interaction").estimate
    assert idx == pytest.approx(0.21479453, abs=1e-8)
    assert total == pytest.approx(0.32084879, abs=1e-8)
    assert direct == pytest.approx(0.10605426, abs=1e-8)
    assert total == pytest.approx(idx + direct, abs=1e-10)
    assert rep.findings[0].key == "mediated_moderation"
    assert "Moderasi yang dimediasi" in rep.summary(language="id")


def test_other_models_run_and_explain():
    for model, kw in [
        (5, {"w": "w"}),
        (8, {"w": "w"}),
        (15, {"w": "w"}),
        (59, {"w": "w"}),
        (21, {"w": "w", "z": "z"}),
    ]:
        rep = pm.process(DF, "x", "y", model=model, m="m1", checks=False, boot=1000, **kw)
        assert rep.findings and rep.effects
        for lang in ("en", "id"):
            assert rep.explain(language=lang) and rep.summary(language=lang)
            assert rep.write_up(language=lang)
        assert rep.to_markdown() and rep._repr_html_()
    rep21 = pm.moderated_mediation(DF, "x", "m1", "y", "w", z="z", checks=False, boot=1000)
    assert rep21.model == 21
    assert {e.extra["moderator"] for e in rep21.effects if e.kind == "index"} == {"w", "z"}


def test_options_probe_values_hc_bc_and_tables():
    rep = pm.moderation(DF, "x", "w", "y", probe="meansd", checks=False)
    at = [e.at["w"] for e in rep.effects if e.kind == "conditional_effect"]
    m, s = DF["w"].mean(), DF["w"].std()
    assert at == pytest.approx([m - s, m, m + s])
    rep = pm.moderation(DF, "x", "w", "y", values={"w": [1, 2]}, checks=False)
    assert [e.at["w"] for e in rep.effects if e.kind == "conditional_effect"] == [1.0, 2.0]
    robust = pm.moderation(DF, "x", "w", "y", hc="HC3", checks=False)
    plain = pm.moderation(DF, "x", "w", "y", checks=False)
    assert robust.effect("interaction").estimate == pytest.approx(plain.effect("interaction").estimate)
    assert robust.effect("interaction").se != pytest.approx(plain.effect("interaction").se)
    assert "HC3" in robust.summary()
    bc = pm.mediation(DF, "x", "m1", "y", ci_type="bc", checks=False)
    pc = pm.mediation(DF, "x", "m1", "y", checks=False)
    assert bc.effect("indirect").ci != pc.effect("indirect").ci
    again = pm.mediation(DF, "x", "m1", "y", checks=False)
    assert again.effect("indirect").ci == pc.effect("indirect").ci  # same seed, same interval
    assert set(pc.paths().columns) >= {"outcome", "term", "coef", "se", "p_value"}
    assert not pc.effects_frame("indirect").empty
    with pytest.raises(KeyError):
        pc.effect("index")
    nob = pm.mediation(DF, "x", "m1", "y", boot=0, checks=False)
    assert np.isnan(nob.effect("indirect").ci[0])


def test_binary_moderator_probed_at_both_values():
    rep = pm.moderation(DF, "x", "z", "y", checks=False)
    assert [e.at["z"] for e in rep.effects if e.kind == "conditional_effect"] == [0.0, 1.0]
    assert rep.johnson_neyman == []
    with pytest.raises(ValueError, match="continuous moderator"):
        rep.plot()


def test_plot_and_checks():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    rep = pm.moderation(DF, "x", "w", "y")
    assert rep.plot() is not None
    assert rep.results  # regression checks were run
    assert all("equation" in r.details for r in rep.results)


def test_findings_text_and_types():
    rep = pm.mediation(DF, "x", "m1", "y", checks=False)
    f = rep.findings[0]
    assert f.mark == "[->]"
    assert f.details["mediation_type"] == "complementary"
    assert "melalui" in f.text("verdict", "id")
    rng = np.random.default_rng(0)
    d = DF.copy()
    d["noise"] = rng.normal(size=len(d))
    d["only"] = 0.8 * d["x"] + rng.normal(size=len(d))
    d["yy"] = 0.7 * d["only"] + rng.normal(size=len(d))
    assert (
        pm.mediation(d, "x", "noise", "y", checks=False).findings[0].details["mediation_type"]
        == "direct_only"
    )
    assert (
        pm.mediation(d, "x", "only", "yy", checks=False).findings[0].details["mediation_type"]
        == "indirect_only"
    )
    d["neg"] = 0.8 * d["x"] + rng.normal(size=len(d))
    d["yneg"] = -0.8 * d["neg"] + 0.9 * d["x"] + rng.normal(size=len(d))
    assert (
        pm.mediation(d, "x", "neg", "yneg", checks=False).findings[0].details["mediation_type"]
        == "competitive"
    )
    d["n2"] = rng.normal(size=len(d))
    d["n3"] = rng.normal(size=len(d))
    assert (
        pm.mediation(d, "n2", "noise", "n3", checks=False).findings[0].details["mediation_type"]
        == "no_effect"
    )


def test_advise_on_process_reports():
    rng = np.random.default_rng(0)
    d = DF.copy()
    d["noise"] = rng.normal(size=len(d))
    adv = pm.advise(pm.mediation(d, "x", "noise", "y"))
    dec = adv.decision("mediation")
    assert dec.status == "unclear" and dec.recommended == "A"
    weak = pm.advise(pm.moderation(DF, "x", "z", "y"))
    assert weak.decision("moderation").recommended == "A"
    strong = pm.advise(pm.moderation(DF, "x", "w", "y", checks=False))
    assert "moderation" in strong.clear
    for dd in adv.decisions + weak.decisions:
        assert dd.explain(language="id") and dd.to_markdown()


def test_sobel_disagreement_and_modmed_mixed_decisions():
    from plainmetrics._advice_more import _indirect_decision, _modmed_decision
    from plainmetrics._msgresult import make_result
    from plainmetrics._process_text import M

    def fake(key, **details):
        return make_result(
            key=key,
            name=M("Indirect effect a -> b", "x"),
            checks=M("c", "c"),
            verdict=M("v", "v"),
            meaning=M("m", "m"),
            next_step=M("n", "n"),
            statistic=0.1,
            problem=None,
            details=details,
        )

    d = _indirect_decision(fake("indirect_effect", significant=True, sobel_agrees=False))
    assert d.status == "mixed" and d.recommended == "A"
    assert _indirect_decision(fake("indirect_effect", significant=True, sobel_agrees=True)) is None
    mm = _modmed_decision(
        fake("moderated_mediation", significant=False, conditional_significant=[False, True])
    )
    assert mm.status == "mixed"
    assert (
        _modmed_decision(fake("moderated_mediation", significant=True, conditional_significant=[True]))
        is None
    )


def test_errors_are_helpful():
    with pytest.raises(TypeError, match="DataFrame"):
        pm.process(DF.to_numpy(), "x", "y", m="m1")
    with pytest.raises(KeyError, match="not in the data"):
        pm.mediation(DF, "x", "zz", "y")
    with pytest.raises(ValueError, match="two roles"):
        pm.mediation(DF, "x", "x", "y")
    with pytest.raises(ValueError, match="two values"):
        pm.mediation(DF, "x", "m1", "z")
    t = DF.assign(g=["a", "b"] * 150)
    with pytest.raises(TypeError, match="dummies"):
        pm.mediation(t, "x", "g", "y")
    with pytest.raises(ValueError, match="not available"):
        pm.process(DF, "x", "y", model=99, m="m1")
    with pytest.raises(ValueError, match="needs at least one mediator"):
        pm.process(DF, "x", "y", model=4)
    with pytest.raises(ValueError, match="takes no mediator"):
        pm.process(DF, "x", "y", model=1, m="m1", w="w")
    with pytest.raises(ValueError, match="needs a moderator W"):
        pm.process(DF, "x", "y", model=7, m="m1")
    with pytest.raises(ValueError, match="needs a second moderator"):
        pm.process(DF, "x", "y", model=21, m="m1", w="w")
    with pytest.raises(ValueError, match="has no moderator"):
        pm.process(DF, "x", "y", model=4, m="m1", w="w")
    with pytest.raises(ValueError, match="no second moderator"):
        pm.process(DF, "x", "y", model=7, m="m1", w="w", z="z")
    with pytest.raises(ValueError, match="two or more mediators"):
        pm.process(DF, "x", "y", model=6, m="m1")
    with pytest.raises(ValueError, match="up to four"):
        pm.process(DF.assign(a=1.0 * DF.x, b=DF.y * 2), "x", "y", model=6, m=["m1", "m2", "cov", "w", "z"])
    with pytest.raises(ValueError, match="Say which"):
        pm.process(DF, "x", "y", m="m1", w="w")
    with pytest.raises(ValueError, match="ci_type"):
        pm.mediation(DF, "x", "m1", "y", ci_type="x")
    with pytest.raises(ValueError, match="between 0 and 1"):
        pm.mediation(DF, "x", "m1", "y", ci=95)
    with pytest.raises(ValueError, match="at least 1000"):
        pm.mediation(DF, "x", "m1", "y", boot=10)
    with pytest.raises(ValueError, match="whole number"):
        pm.mediation(DF, "x", "m1", "y", boot=-1)
    with pytest.raises(ValueError, match="probe"):
        pm.moderation(DF, "x", "w", "y", probe="x")
    with pytest.raises(ValueError, match="at least one value"):
        pm.moderation(DF, "x", "w", "y", values={"w": []})
    with pytest.raises(ValueError, match="z="):
        pm.moderation(DF, "x", "w", "y", three_way=True)
    with pytest.raises(ValueError, match="stage"):
        pm.moderated_mediation(DF, "x", "m1", "y", "w", stage="q")
    with pytest.raises(ValueError, match="leave stage"):
        pm.moderated_mediation(DF, "x", "m1", "y", "w", stage="b", z="z")
    with pytest.raises(ValueError, match="same value"):
        pm.mediation(DF.assign(k=1.0), "x", "k", "y")
    with pytest.raises(ValueError, match="Too few"):
        pm.mediation(DF.head(4), "x", "m1", "y")


def test_missing_rows_are_dropped_and_noted():
    d = DF.copy()
    d.loc[0, "m1"] = np.nan
    rep = pm.mediation(d, "x", "m1", "y", checks=False)
    assert rep.settings["n"] == len(DF) - 1
    assert any("missing" in n for n in rep.notes)


def test_real_data_example_political_democracy():
    pdem = pm.datasets.political_democracy()
    z = (pdem - pdem.mean()) / pdem.std()
    d = pd.DataFrame(
        {
            "industrialization": z[["x1", "x2", "x3"]].mean(axis=1),
            "democracy60": z[["y1", "y2", "y3", "y4"]].mean(axis=1),
            "democracy65": z[["y5", "y6", "y7", "y8"]].mean(axis=1),
        }
    )
    rep = pm.mediation(d, "industrialization", "democracy60", "democracy65")
    assert rep.effect("indirect").significant
    assert rep.findings[0].details["mediation_type"] in ("indirect_only", "complementary")
