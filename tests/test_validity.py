"""Tests for pm.content_validity, pm.lawshe_cvr, pm.aikens_v, pm.criterion_validity and pm.nomological_validity.

References:
* Polit, Beck & Owen (2007), Table 4: I-CVI, chance agreement pc and modified kappa for 3-9 experts.
* Ayre & Scally (2014), Table 2: exact critical CVR values (one-tailed alpha = 0.05).
* Aiken's V: exact p-values against full enumeration, the score interval against statsmodels' Wilson interval
  (Penfield & Giacobbi's interval is the Wilson interval of V with n * k "trials").
* Criterion and nomological validity: R 4.3.3 cor.test, anova(lm, lm) and p.adjust
  (tests/reference/validity.R -> tests/data/validity_reference.json).
"""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

import plainmetrics as pm
from plainmetrics.validity import aiken_interval, aiken_p, cvr_critical, icvi_cutoff

REF = json.loads((Path(__file__).parent / "data" / "validity_reference.json").read_text(encoding="utf-8"))

# (experts, agreeing, I-CVI, pc, kappa) printed to 2-3 decimals in Polit, Beck & Owen (2007), Table 4.
POLIT = [
    (3, 3, 1.00, 0.125, 1.00),
    (3, 2, 0.67, 0.375, 0.47),
    (4, 3, 0.75, 0.250, 0.67),
    (5, 4, 0.80, 0.156, 0.76),
    (6, 5, 0.83, 0.094, 0.82),
    (6, 4, 0.67, 0.234, 0.56),
    (7, 6, 0.86, 0.055, 0.85),
    (8, 6, 0.75, 0.109, 0.72),
    (9, 8, 0.89, 0.018, 0.89),
    (9, 7, 0.78, 0.070, 0.76),
]
# Ayre & Scally (2014), Table 2: experts -> (number essential needed, critical CVR).
AYRE = {
    5: (5, 1.0),
    6: (6, 1.0),
    7: (7, 1.0),
    8: (7, 0.75),
    9: (8, 0.778),
    10: (9, 0.8),
    11: (9, 0.636),
    12: (10, 0.667),
    13: (10, 0.538),
    14: (11, 0.571),
    15: (12, 0.6),
    20: (15, 0.5),
    25: (18, 0.44),
    30: (20, 0.333),
    35: (23, 0.314),
    40: (26, 0.3),
}


def ratings_for(n: int, agree: int, item: str = "q1") -> pd.DataFrame:
    return pd.DataFrame({item: [4] * agree + [2] * (n - agree)})


@pytest.mark.parametrize(("n", "a", "icvi", "pc", "kappa"), POLIT)
def test_content_validity_matches_polit_table(n, a, icvi, pc, kappa):
    t = pm.content_validity(ratings_for(n, a)).details["items"].loc["q1"]
    assert round(t["i_cvi"], 2) == icvi
    assert round(t["pc"], 3) == pc
    assert round(t["kappa"], 2) == kappa
    assert t["kappa"] == pytest.approx((a / n - math.comb(n, a) * 0.5**n) / (1 - math.comb(n, a) * 0.5**n))


def test_content_validity_scale_level_and_verdicts():
    r = pd.DataFrame({"q1": [4, 4, 3, 4, 4, 3], "q2": [4, 3, 4, 4, 2, 4], "q3": [1, 2, 2, 3, 1, 2]})
    res = pm.content_validity(r)
    items = res.details["items"]
    assert list(items["i_cvi"].round(4)) == [1.0, round(5 / 6, 4), round(1 / 6, 4)]
    assert res.details["s_cvi_ave"] == pytest.approx((1 + 5 / 6 + 1 / 6) / 3)
    assert res.details["s_cvi_ua"] == pytest.approx(1 / 3)
    assert res.details["weak_items"] == ["q3"]
    assert res.problem is True and "q3" in res.verdict
    good = pm.content_validity(pd.DataFrame({"a": [4, 4, 3, 4, 4], "b": [3, 4, 4, 4, 3]}))
    assert good.outcome == "excellent" and good.problem is False
    mid = pm.content_validity(pd.DataFrame({c: [4] * 5 + [2] for c in "ab"} | {"c": [4] * 6}))
    assert mid.outcome == "acceptable"
    assert "Indeks validitas isi" in mid.text("name", "id")


def test_content_validity_cutoffs_and_missing():
    assert icvi_cutoff(5) == 1.0 and icvi_cutoff(6) == 0.78
    r = pd.DataFrame({"a": [4, 4, 4, np.nan], "b": [4, 3, 3, 4]})
    t = pm.content_validity(r).details["items"]
    assert t.loc["a", "experts"] == 3 and t.loc["a", "i_cvi"] == 1.0


@pytest.mark.parametrize(
    ("bad", "kw", "err"),
    [
        ("text", {}, TypeError),
        (pd.DataFrame({"a": ["x", "y", "z"]}), {}, TypeError),
        (pd.DataFrame({"a": [1, 5, 3]}), {}, ValueError),
        (pd.DataFrame({"a": [1.5, 3, 3]}), {}, ValueError),
        (pd.DataFrame({"a": [4, 4]}), {}, ValueError),
        (pd.DataFrame(), {}, ValueError),
        (pd.DataFrame({"a": [4, 4, 4]}), {"scale": 1}, ValueError),
        (pd.DataFrame({"a": [4, 4, 4]}), {"relevant": (1, 2, 3, 4)}, ValueError),
        (pd.DataFrame({"a": [np.nan, np.nan, np.nan]}), {}, ValueError),
    ],
)
def test_content_validity_errors(bad, kw, err):
    with pytest.raises(err):
        pm.content_validity(bad, **kw)


def test_content_validity_accepts_numpy():
    t = pm.content_validity(np.array([[4, 3], [4, 4], [3, 4]])).details["items"]
    assert list(t.index) == ["item_1", "item_2"]


@pytest.mark.parametrize(("n", "expected"), AYRE.items())
def test_cvr_critical_matches_ayre_scally(n, expected):
    ne, crit = cvr_critical(n)
    assert ne == expected[0]
    assert round(crit, 3) == pytest.approx(expected[1], abs=1e-3)


def test_lawshe_cvr_items_and_cvi():
    r = pd.DataFrame({"q1": [3] * 9 + [2], "q2": [3] * 6 + [2] * 4, "q3": [3] * 10})
    res = pm.lawshe_cvr(r)
    t = res.details["items"]
    assert t.loc["q1", "cvr"] == pytest.approx(0.8) and bool(t.loc["q1", "keep"])
    assert t.loc["q2", "cvr"] == pytest.approx(0.2) and not bool(t.loc["q2", "keep"])
    assert res.details["cvi"] == pytest.approx(0.9)
    assert res.problem is True and "q2" in res.verdict
    ok = pm.lawshe_cvr(pd.DataFrame({"q": [3] * 8}))
    assert ok.problem is False and "CVI" in ok.next_step


@pytest.mark.parametrize(
    ("bad", "kw"),
    [
        (pd.DataFrame({"a": [3, 3, 3]}), {}),
        (pd.DataFrame({"a": [3]}), {}),
        (pd.DataFrame({"a": [3] * 8}), {"alpha": 0.7}),
        (pd.DataFrame({"a": [3] * 8}), {"essential": 4}),
        (pd.DataFrame({"a": [3] * 8}), {"scale": 1}),
    ],
)
def test_lawshe_errors(bad, kw):
    with pytest.raises(ValueError):
        pm.lawshe_cvr(bad, **kw)


def test_aiken_exact_p_matches_enumeration():
    for n, k in [(3, 2), (4, 3), (5, 4)]:
        sums = [sum(c) for c in itertools.product(range(k + 1), repeat=n)]
        for s in range(n * k + 1):
            assert aiken_p(s, n, k) == pytest.approx(np.mean([x >= s for x in sums]), abs=1e-12)


def test_aiken_interval_is_wilson():
    for n, k, s in [(5, 4, 17), (10, 4, 35), (7, 6, 30)]:
        v = s / (n * k)
        lo, hi = aiken_interval(v, n, k, 0.95)
        wl, wh = proportion_confint(s, n * k, alpha=0.05, method="wilson")
        assert lo == pytest.approx(wl, abs=1e-12) and hi == pytest.approx(wh, abs=1e-12)


def test_aikens_v_table_and_verdicts():
    r = pd.DataFrame({"q1": [5, 5, 4, 5, 4, 5, 5], "q2": [2, 3, 1, 4, 2, 3, 2]})
    res = pm.aikens_v(r)
    t = res.details["items"]
    assert t.loc["q1", "V"] == pytest.approx((4 + 4 + 3 + 4 + 3 + 4 + 4) / 28)
    assert bool(t.loc["q1", "keep"]) and not bool(t.loc["q2", "keep"])
    assert res.problem is True and "q2" in res.verdict
    good = pm.aikens_v(pd.DataFrame({"q": [5] * 8}))
    assert good.problem is False and good.details["items"].loc["q", "p"] == pytest.approx(5.0**-8)
    seven = pm.aikens_v(pd.DataFrame({"q": [7, 6, 7, 7, 6]}), low=1, high=7, cutoff=0.7)
    assert seven.details["cutoff"] == 0.7


@pytest.mark.parametrize("kw", [{"ci": 1.2}, {"low": 3, "high": 2}, {"cutoff": 1.5}])
def test_aiken_errors(kw):
    with pytest.raises(ValueError):
        pm.aikens_v(pd.DataFrame({"q": [5, 4, 5]}), **kw)
    with pytest.raises(ValueError):
        pm.aikens_v(pd.DataFrame({"q": [5]}))


@pytest.fixture(scope="module")
def corp() -> pd.DataFrame:
    return pm.datasets.load("corp_rep")


def test_criterion_validity_matches_r(corp):
    res = pm.criterion_validity(corp, ["like_1", "like_2", "like_3"], "cusl_1", controls=["comp_1", "comp_2"])
    d = res.details
    assert d["n"] == REF["n"]
    assert d["r"] == pytest.approx(REF["r"], abs=1e-12)
    assert d["p"] == pytest.approx(REF["p"], rel=1e-8)
    assert [d["ci_low"], d["ci_high"]] == pytest.approx(REF["ci95"], abs=1e-12)
    assert d["delta_r2"] == pytest.approx(REF["delta_r2"], abs=1e-12)
    assert d["f"] == pytest.approx(REF["f"], rel=1e-10)
    assert d["p_incremental"] == pytest.approx(REF["p_incremental"], rel=1e-8)
    assert res.outcome == "supported" and "adds" in res.verdict
    r90 = pm.criterion_validity(corp, ["like_1", "like_2", "like_3"], "cusl_1", ci=0.9, kind="predictive")
    assert [r90.details["ci_low"], r90.details["ci_high"]] == pytest.approx(REF["ci90"], abs=1e-10)
    assert "prediktif" in r90.text("verdict", "id")


def test_criterion_validity_weak_and_none():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    df = pd.DataFrame({"s": x, "weak": 0.2 * x + rng.normal(size=400), "none": rng.normal(size=400)})
    assert pm.criterion_validity(df, "s", "weak").outcome == "weak"
    none = pm.criterion_validity(df, "s", "none", controls=["weak"])
    assert none.outcome == "not_supported" and "adds little" in none.verdict


@pytest.mark.parametrize(
    ("args", "kw", "err"),
    [
        (("not a frame", "a", "b"), {}, TypeError),
        ((None, "a", "zz"), {}, KeyError),
        ((None, "a", "t"), {}, TypeError),
        ((None, "a", "b"), {"kind": "later"}, ValueError),
        ((None, "a", "c"), {}, ValueError),
        ((None, [], "b"), {}, ValueError),
        ((None, "a", "b"), {"alpha": 0}, ValueError),
    ],
)
def test_criterion_errors(args, kw, err):
    df = pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "b": [2.0, 1, 4, 3, 5], "c": [1.0] * 5, "t": list("abcde")})
    args = tuple(df if a is None else a for a in args)
    with pytest.raises(err):
        pm.criterion_validity(*args, **kw)
    with pytest.raises(ValueError):
        pm.criterion_validity(df.head(3), "a", "b")


def test_nomological_matches_r(corp):
    cons = {
        "like": ["like_1", "like_2", "like_3"],
        "comp": ["comp_1", "comp_2", "comp_3"],
        "cusa": "cusa",
        "cuslm": ["cusl_1", "cusl_2", "cusl_3"],
    }
    df = corp.dropna(subset=[c for v in cons.values() for c in ([v] if isinstance(v, str) else v)])
    exp = {("like", "cusa"): "+", ("comp", "cuslm"): "positive", ("cusa", "cuslm"): "+"}
    res = pm.nomological_validity(df, cons, exp)
    t = res.details["relations"]
    assert list(t["r"]) == pytest.approx(REF["nomological"]["r"], abs=1e-12)
    assert list(t["p"]) == pytest.approx(REF["nomological"]["p"], rel=1e-6)
    assert list(t["p_adjusted"]) == pytest.approx(REF["nomological"]["holm"], rel=1e-6)
    assert res.outcome == "supported" and res.statistic == 1.0
    bon = pm.nomological_validity(
        df, cons, [("like", "cusa", "+"), ("comp", "cuslm", "+"), ("cusa", "cuslm", "+")], adjust="bonferroni"
    )
    assert list(bon.details["relations"]["p_adjusted"]) == pytest.approx(
        REF["nomological"]["bonferroni"], rel=1e-6
    )
    part = pm.nomological_validity(
        df, cons, {("like", "cusa"): "-", ("comp", "cuslm"): "+", ("cusa", "cuslm"): "+"}, adjust="none"
    )
    assert part.outcome == "partly" and "like-cusa" in part.verdict
    bad = pm.nomological_validity(
        df, cons, {("like", "cusa"): "-", ("comp", "cuslm"): "neg", ("cusa", "cuslm"): "+"}
    )
    assert bad.outcome == "not_supported" and bad.problem is True


@pytest.mark.parametrize(
    ("cons", "exp", "kw", "err"),
    [
        ({"a": "a", "b": "b"}, "a-b", {}, TypeError),
        ({"a": "a", "b": "b"}, [("a", "b")], {}, TypeError),
        ({"a": "a", "b": "b"}, [("a", "b", "?")], {}, ValueError),
        ({"a": "a", "b": "b"}, [], {}, ValueError),
        ({"a": "a"}, [("a", "b", "+")], {}, KeyError),
        ({}, [("a", "b", "+")], {}, TypeError),
        ({"a": "a", "b": "b"}, [("a", "b", "+")], {"adjust": "fdr"}, ValueError),
    ],
)
def test_nomological_errors(cons, exp, kw, err):
    df = pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "b": [2.0, 1, 4, 3, 5]})
    with pytest.raises(err):
        pm.nomological_validity(df, cons, exp, **kw)
    with pytest.raises(TypeError):
        pm.nomological_validity("x", {"a": "a"}, [("a", "a", "+")])
    with pytest.raises(ValueError):
        pm.nomological_validity(df.head(3), {"a": "a", "b": "b"}, [("a", "b", "+")])


def test_both_languages_render():
    res = pm.lawshe_cvr(pd.DataFrame({"q1": [3] * 8, "q2": [1] * 8}))
    assert "Rasio validitas isi" in res.text("name", "id")
    assert "q2" in res.text("verdict", "id")
    out = res.explain(language="id") if hasattr(res, "explain") else str(res)
    assert out


def test_validity_example_runs():
    import runpy

    path = Path(__file__).resolve().parents[1] / "examples" / "validity_example.py"
    runpy.run_path(str(path), run_name="__main__")


@pytest.mark.parametrize("page", ["docs/how-to/validity.md", "docs/id/validitas.md"])
def test_doc_snippets_run(page):
    """Every Python block of the validity pages runs, in order, as a student would paste them."""
    import contextlib
    import io
    import re

    text = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
    ns: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
            exec(compile(block, page, "exec"), ns)  # noqa: S102 - our own documentation
    pm.language("en")
