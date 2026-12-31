"""Path diagrams for PLS-SEM, CFA and SEM (pm.path_diagram)."""

from __future__ import annotations

import io

import pytest

import plainmetrics as pm
from plainmetrics._pathdiagram import Diagram, draw, fmt, pls_diagram, sem_diagram, stars

PLS_MODEL = """
COMP =~ comp_1 + comp_2 + comp_3
LIKE =~ like_1 + like_2 + like_3
CUSA =~ cusa
CUSL =~ cusl_1 + cusl_2 + cusl_3
CUSA ~ COMP + LIKE
CUSL ~ COMP + LIKE + CUSA
"""
PD_MODEL = """
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
"""
HS_MODEL = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"


@pytest.fixture(scope="module")
def plt():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def _texts(fig) -> list[str]:
    return [t.get_text() for ax in fig.axes for t in ax.texts] + [ax.get_title() for ax in fig.axes]


def test_stars_and_numbers():
    assert [stars(p) for p in (0.0001, 0.005, 0.03, 0.2, None, float("nan"))] == [
        "***",
        "**",
        "*",
        "",
        "",
        "",
    ]
    assert fmt(0.5044, 0.0001) == "0.50***"
    assert fmt(-0.114, 0.02, "id") == "-0,11*"


def test_pls_diagram_content_and_svg(plt):
    fit = pm.pls_sem(pm.datasets.load("corp_rep"), PLS_MODEL, bootstrap=100, seed=1)
    d = pls_diagram(fit, "en")
    assert d.constructs == ["COMP", "LIKE", "CUSA", "CUSL"]
    assert ("CUSA", "CUSL") in [(a, b) for a, b, _ in d.paths]
    # The label is the path coefficient rounded to 2 decimals, with stars from the bootstrap p-value.
    row = fit.paths.set_index(["from", "to"]).loc[("CUSA", "CUSL")]
    assert {(a, b): lab for a, b, lab in d.paths}[("CUSA", "CUSL")] == fmt(row["estimate"], row["p"])
    assert d.r2["CUSL"] == pytest.approx(fit.r2.loc["CUSL", "r2"])
    assert all(not formative for items in d.items.values() for _, _, formative in items)
    fig = pm.path_diagram(fit)
    texts = _texts(fig)
    assert "PLS-SEM path model" in texts and "CUSL" in texts and "comp_1" in texts
    assert any(t.startswith("R² = 0.56") for t in texts)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    assert b"<svg" in buf.getvalue()[:400]
    assert fit.plot("diagram") is not None
    id_texts = _texts(pm.path_diagram(fit, language="id"))
    assert "Model jalur PLS-SEM" in id_texts and any("R² = 0,56" in t for t in id_texts)


def test_pls_formative_moderation_and_no_bootstrap(plt):
    model = """
    QUAL <~ qual_1 + qual_2 + qual_3 + qual_4
    COMP =~ comp_1 + comp_2 + comp_3
    CUSA =~ cusa
    COMP ~ QUAL
    CUSA ~ COMP + QUAL + COMP:QUAL
    """
    fit = pm.pls_sem(pm.datasets.load("corp_rep"), model, bootstrap=0)
    d = pls_diagram(fit, "en")
    assert all(formative for _, _, formative in d.items["QUAL"])
    assert d.dashed and not d.has_p
    texts = _texts(pm.path_diagram(fit))
    assert any("run the bootstrap" in t for t in texts)


def test_sem_and_cfa_diagrams(plt):
    fit = pm.sem(PD_MODEL, pm.datasets.load("political_democracy"))
    d = sem_diagram(fit, "en")
    assert set(d.constructs) == {"ind60", "dem60", "dem65"}
    assert ("y1", "y5") in [(a, b) for a, b, _ in d.item_covs]
    assert d.fixed_note and d.title == "SEM (standardized)"
    est = fit.estimates
    std = est[(est.lhs == "dem65") & (est.op == "~") & (est.rhs == "dem60")].iloc[0]
    assert {(a, b): lab for a, b, lab in d.paths}[("dem60", "dem65")] == fmt(std["std.all"], std["pvalue"])
    raw = sem_diagram(fit, "en", standardized=False)
    assert raw.title == "SEM"
    assert pm.path_diagram(fit, standardized=False, figsize=(9, 6)).get_size_inches()[0] == pytest.approx(9)
    hs = pm.datasets.load("holzinger_swineford_1939")
    cfa = pm.cfa(HS_MODEL, hs)
    dc = sem_diagram(cfa, "id")
    assert len(dc.construct_covs) == 3 and dc.title == "CFA (terstandar)" and not dc.paths
    assert cfa.plot("diagram") is not None
    # A higher-order factor measures factors: drawn as arrows between ovals, not as item boxes.
    hoc = sem_diagram(pm.cfa(HS_MODEL + "; g =~ visual + textual + speed", hs), "en")
    assert ("g", "visual") in [(a, b) for a, b, _ in hoc.paths] and "g" not in hoc.items
    # Observed-only path analysis: boxes for the variables.
    path = sem_diagram(pm.sem("x5 ~ x1 + x2; x9 ~ x5 + x1", hs), "en")
    assert path.observed == {"x1", "x2", "x5", "x9"}
    pm.path_diagram(pm.sem("x5 ~ x1 + x2; x9 ~ x5 + x1", hs))


def test_draw_into_axes_and_errors(plt):
    fig, ax = plt.subplots()
    d = Diagram(constructs=["A", "B"], items={"A": [("a1", "0.80", False)]}, paths=[("A", "B", "0.30")])
    assert draw(d, ax=ax) is fig
    with pytest.raises(ValueError, match="nothing to draw"):
        draw(Diagram(constructs=[]))
    with pytest.raises(TypeError, match="pm.pls_sem"):
        pm.path_diagram(pm.kmeans(pm.datasets.load("usarrests").set_index("State"), k=2, seed=1))
    with pytest.raises(ValueError, match="language"):
        pm.path_diagram(object(), language="fr")
