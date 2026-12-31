"""Choosing a test, compare(), advise() wiring, plots and plain language (0.4.0)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_readability import _fk_grade

import plainmetrics as pm

DATA = Path(__file__).parent / "data"


@pytest.fixture
def warp():
    return pd.read_csv(DATA / "warpbreaks.csv")


def test_which_test_from_description():
    d = pm.which_test(groups=3, normal=True, equal_spread=False)
    assert d.recommended == "B" and "welch" in d.option().code
    assert pm.which_test(groups=2, normal=False, min_group_size=12).recommended == "C"
    assert pm.which_test(groups=2, normal=False, equal_spread=False, min_group_size=12).recommended == "D"
    assert (
        pm.which_test(groups=3, paired=True, normal=False, min_group_size=10)
        .option()
        .code.startswith("pm.friedman")
    )
    assert pm.which_test(groups=2, outcome="ordinal").recommended == "C"
    assert pm.which_test(groups=2, outcome="binary").option().code.startswith("pm.chi_square")
    assert pm.which_test(groups=2, outcome="binary", paired=True).option().code.startswith("pm.mcnemar")
    assert pm.which_test(groups=3, outcome="category", paired=True).recommended == "B"
    e = pm.which_test(groups=4, ordered_groups=True)
    assert e.options[-1].letter == "E"
    assert "Welch" in str(d) and "Pilihan" in d.explain(language="id")
    with pytest.raises(ValueError, match="outcome"):
        pm.which_test(groups=2, outcome="text")
    with pytest.raises(ValueError, match="how many groups"):
        pm.which_test()
    with pytest.raises(ValueError, match="at least 2"):
        pm.which_test(groups=1)


def test_which_test_from_data(warp):
    d = pm.which_test(warp, y="breaks", group="tension")
    assert d.results and d.recommended in ("B", "C")
    with pytest.raises(ValueError, match="paired"):
        pm.which_test(warp, y="breaks", group="tension", paired=True)


@pytest.mark.parametrize(
    "after", ["anova", "welch", "kruskal", "friedman", "rm_anova", "cochran", "chi_square"]
)
def test_which_posthoc_every_design(after):
    d = pm.which_posthoc(after)
    assert d.recommended and d.option().code.startswith("pm.")
    assert d.issue == "posthoc_choice"


def test_which_posthoc_situations():
    assert pm.which_posthoc("anova", control=True).option().label.startswith("Dunnett")
    assert pm.which_posthoc("anova", planned=True).recommended == "C"
    assert pm.which_posthoc("anova", complex_contrasts=True).recommended == "D"
    assert pm.which_posthoc("anova", equal_sizes=False).recommended == "E"
    assert pm.which_posthoc("anova", equal_spread=False).option().label == "Games-Howell"
    assert pm.which_posthoc("kruskal", control=True).recommended == "D"
    with pytest.raises(ValueError, match="after"):
        pm.which_posthoc("t-test")


def test_compare_one_call(warp):
    rep = pm.compare(warp, "breaks", "tension")
    keys = [r.key for r in rep.results]
    assert "posthoc" in keys and rep.decisions[0].issue == "group_comparison"
    two = pm.compare(warp, "breaks", "wool")
    assert any(r.key in ("independent_ttest", "mann_whitney", "brunner_munzel") for r in two.results)
    ctrl = pm.compare(warp, "breaks", "tension", control="L")
    assert "control" in ctrl.results[-1].test
    o = pd.read_csv(DATA / "obk_long.csv").groupby(["id", "phase"], as_index=False)["value"].mean()
    rm = pm.compare(o, "value", "phase", subject="id")
    assert rm.title == "Comparing conditions"
    flat = pd.DataFrame({"g": list("AABB"), "y": [1, 2, 1.5, 2.5]})
    with pytest.raises(TypeError):
        pm.compare([1, 2], "y", "g")
    assert pm.compare(pd.concat([flat] * 5), "y", "g").results


def test_advise_weighs_group_assumptions(warp):
    rep = pm.advise(pm.group_assumptions(data=warp, y="breaks", group="tension"))
    d = rep.decision("group_comparison")
    assert d.recommended in ("B", "C")
    assert any("Delacre" in s for s in d.references)


def test_plots(warp):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = pm.anova_oneway(data=warp, y="breaks", group="tension")
    assert pm.plot_groups(data=warp, y="breaks", group="tension", result=r).axes
    assert pm.plot_interaction(warp, "breaks", "tension", "wool").axes
    ph = pm.posthoc(data=warp, y="breaks", group="tension")
    assert pm.plot_posthoc(ph).axes
    assert pm.plot_posthoc(pm.posthoc(data=warp, y="breaks", group="tension", method="dunn")).axes
    with pytest.raises(ValueError):
        pm.plot_posthoc(r)
    with pytest.raises(KeyError):
        pm.plot_interaction(warp, "breaks", "nope", "wool")
    plt.close("all")


def test_group_explanations_read_at_grade_8(warp):
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 30), rng.normal(0.8, 1, 30)
    results = [
        pm.ttest(a, b),
        pm.mann_whitney(a, b),
        pm.kruskal_wallis(data=warp, y="breaks", group="tension"),
        pm.anova_oneway(data=warp, y="breaks", group="tension"),
        pm.chi_square([[20, 10], [8, 22]]),
        pm.wilcoxon_signed_rank(a, b),
        pm.levene(a, b),
        pm.spearman(a, b),
    ]
    texts = [t for r in results for t in (r.checks, r.verdict, r.meaning)]
    assert np.mean([_fk_grade(t) for t in texts]) <= 8.0
