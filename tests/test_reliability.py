"""Scale reliability, checked against R.

Reference values come from R 4.3.3 with psych 2.4.1 (alpha, alpha.ci), lavaan 0.6.17 (cfa with
std.lv = TRUE, standardized loadings) and semTools 0.5.6 (compRelSEM, htmt) on the Holzinger and
Swineford (1939) data. The script is tests/reference/reliability.R.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import scales as rel

HS = pm.datasets.holzinger()
VISUAL = ["x1", "x2", "x3"]
TEXTUAL = ["x4", "x5", "x6"]
SPEED = ["x7", "x8", "x9"]
SCALES = {"visual": VISUAL, "textual": TEXTUAL, "speed": SPEED}

# (items, raw alpha, std alpha, alpha if deleted, r.drop, Feldt CI, lavaan std loadings, omega)
R_REF = [
    (
        VISUAL,
        0.626117,
        0.627184,
        [0.5069876, 0.6115415, 0.4583777],
        [0.4490315, 0.3749680, 0.4842812],
        (0.546503, 0.693753),
        [0.620931, 0.478870, 0.709689],
        0.632553,
    ),
    (
        TEXTUAL,
        0.882707,
        0.884844,
        [0.8306932, 0.8257303, 0.8434592],
        [0.7759813, 0.7871859, 0.7653525],
        (0.857731, 0.903925),
        [0.847001, 0.865607, 0.831735],
        0.885881,
    ),
    (
        SPEED,
        0.688455,
        0.689604,
        [0.6197500, 0.5070702, 0.6536123],
        [0.4861799, 0.5721533, 0.4555321],
        (0.622115, 0.744814),
        [0.607683, 0.801006, 0.560565],
        0.696135,
    ),
    (
        ["x1", "x2", "x3", "x4"],
        0.624024,
        0.624517,
        [0.4534540, 0.5903934, 0.5310829, 0.6261171],
        [0.5341921, 0.3542561, 0.4360923, 0.3021763],
        (0.549547, 0.688896),
        [0.782279, 0.423970, 0.568699, 0.423776],
        0.640722,
    ),
]


@pytest.mark.parametrize("items,a,std,drop,rdrop,ci,lam,om", R_REF)
def test_alpha_matches_psych(items, a, std, drop, rdrop, ci, lam, om):
    res = pm.cronbach_alpha(HS[items])
    assert res.statistic == pytest.approx(a, abs=1e-6)
    assert res.details["standardized"] == pytest.approx(std, abs=1e-6)
    assert list(res.details["if_deleted"].values()) == pytest.approx(drop, abs=1e-6)
    assert list(res.details["item_total"].values()) == pytest.approx(rdrop, abs=1e-6)
    assert res.details["ci"] == pytest.approx(ci, abs=1e-6)


@pytest.mark.parametrize("items,a,std,drop,rdrop,ci,lam,om", R_REF)
def test_omega_and_loadings_match_lavaan_semtools(items, a, std, drop, rdrop, ci, lam, om):
    res = pm.omega(HS[items])
    assert res.statistic == pytest.approx(om, abs=2e-6)
    assert list(res.details["loadings"].values()) == pytest.approx(lam, abs=2e-5)
    lam = np.array(lam)
    rc = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam**2).sum())
    assert pm.composite_reliability(HS[items]).statistic == pytest.approx(rc, abs=2e-5)
    assert pm.ave(HS[items]).statistic == pytest.approx(np.mean(lam**2), abs=2e-5)


def test_htmt_matches_semtools():
    res = pm.htmt(HS, SCALES)
    t = res.details["table"]
    assert t.loc["textual", "visual"] == pytest.approx(0.424323, abs=1e-5)  # semTools htmt(htmt2 = FALSE)
    assert t.loc["speed", "visual"] == pytest.approx(0.466550, abs=1e-5)
    assert t.loc["speed", "textual"] == pytest.approx(0.289568, abs=1e-5)
    t2 = pm.htmt(HS, SCALES, kind="htmt2").details["table"]
    assert t2.loc["textual", "visual"] == pytest.approx(0.384089, abs=1e-5)  # semTools htmt(htmt2 = TRUE)
    assert t2.loc["speed", "textual"] == pytest.approx(0.279684, abs=1e-5)
    assert res.problem is False


def test_rho_a_equals_standardized_alpha_under_equal_loadings():
    # Dijkstra & Henseler (2015): with equal loadings (compound symmetry) rho_A equals standardized alpha.
    k, r = 5, 0.4
    R = np.full((k, k), r)
    np.fill_diagonal(R, 1)
    w = np.ones(k)
    expected = k * r / (1 + (k - 1) * r)
    assert rel.rho_a_value(R, w) == pytest.approx(expected)
    assert rel.standardized_alpha_value(R) == pytest.approx(expected)
    assert rel.rho_a_value(np.eye(1), [0.7]) == 1.0


def test_rho_a_with_given_weights_and_scale_invariance():
    w = [0.4, 0.4, 0.4]
    a = pm.rho_a(HS[TEXTUAL], weights=w)
    b = pm.rho_a(HS[TEXTUAL], weights=[2, 2, 2])
    assert a.statistic == pytest.approx(b.statistic)
    assert a.details["weights_from"] == "given"
    # Equal weights reduce rho_A to standardized alpha on these data.
    assert a.statistic == pytest.approx(pm.cronbach_alpha(HS[TEXTUAL]).details["standardized"], abs=0.01)
    with pytest.raises(ValueError, match="one weight per item"):
        pm.rho_a(HS[TEXTUAL], weights=[1, 2])
    one = pm.rho_a(HS[TEXTUAL])
    assert one.details["weights_from"] == "one_block"
    assert (
        pm.cronbach_alpha(HS[TEXTUAL]).statistic
        <= one.statistic
        <= pm.composite_reliability(HS[TEXTUAL]).statistic
    )


def test_number_helpers():
    cov = np.cov(HS[TEXTUAL].to_numpy(), rowvar=False)
    assert rel.alpha_value(cov) == pytest.approx(0.882707, abs=1e-6)
    assert np.isnan(rel.alpha_value(np.eye(1)))
    assert np.isnan(rel.standardized_alpha_value(np.eye(1)))
    assert rel.omega_value([1, 1], [1, 1]) == pytest.approx(4 / 6)
    assert rel.ave_value([0.8, 0.6]) == pytest.approx(0.5)
    R = np.corrcoef(HS[VISUAL + TEXTUAL].to_numpy(), rowvar=False)
    assert np.isnan(rel.htmt_value(R, [0], [1, 2]))
    assert np.isnan(rel.htmt_value(R, [0], [1, 2], kind="htmt2"))


def test_report_tables_and_text():
    rep = pm.reliability(HS, SCALES)
    tab = rep.table()
    assert list(tab.index) == ["visual", "textual", "speed"]
    assert tab.loc["textual", "alpha"] == pytest.approx(0.882707, abs=1e-6)
    assert set(tab.columns) >= {"alpha", "alpha_std", "omega", "rho_A", "rho_C", "AVE", "items", "n"}
    items = rep.items()
    assert items.loc[("visual", "x2"), "alpha_if_deleted"] == pytest.approx(0.6115415, abs=1e-6)
    assert rep.htmt() is not None
    text = str(rep)
    assert "Reliability at a glance" in text and "HTMT" in text
    assert "Ringkasan reliabilitas" in rep.summary(language="id")
    assert "alpha" in rep.to_markdown()
    assert "<table" in rep._repr_html_()
    assert len(rep.problems) == 2  # AVE of visual and speed
    single = pm.reliability(HS[TEXTUAL])
    assert single.htmt() is None
    assert single.table().index[0] == "scale"


def test_bands_and_messages_in_both_languages():
    good = pm.cronbach_alpha(HS[TEXTUAL])
    assert good.problem is False and "hang together" in good.verdict
    assert "kompak" in good.text("verdict", "id")
    assert good.name("id").startswith("Alpha Cronbach")
    low = pm.cronbach_alpha(HS[VISUAL])
    assert low.problem is None and low.outcome == "low"
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    poor = pm.cronbach_alpha(noise)
    assert poor.problem is True and poor.outcome in ("poor", "reversed")
    base = rng.normal(size=300)
    twins = pd.DataFrame({f"q{i}": base + rng.normal(scale=0.05, size=300) for i in range(4)})
    high = pm.cronbach_alpha(twins)
    assert high.outcome == "too_high" and high.problem is True
    assert "0.95" in high.verdict
    for lang in ("en", "id"):
        for r in (good, low, poor, high, pm.ave(HS[VISUAL]), pm.ave(HS[TEXTUAL])):
            assert r.explain(language=lang)


def test_reverse_coding_and_detection():
    d = HS.copy()
    d["x5r"] = 10 - d["x5"]
    bad = pm.reliability(d[["x4", "x5r", "x6"]])
    assert all(r.problem is True for r in bad.results)
    assert "x5r" in bad.results[0].next_step
    assert "x5r" in bad.results[0].text("next_step", "id")
    fixed = pm.reliability(d[["x4", "x5r", "x6"]], reverse=["x5r"], scale_range=(0, 10))
    assert fixed.table().loc["scale", "alpha"] == pytest.approx(0.882707, abs=1e-6)
    auto = pm.cronbach_alpha(d[["x4", "x5r", "x6"]], reverse="x5r")
    assert auto.statistic > 0.8
    with pytest.raises(KeyError, match="not in the scale"):
        pm.cronbach_alpha(d[["x4", "x6"]], reverse=["nope"])
    two = pd.DataFrame({"a": [1, 2, 3, 4, 5.0], "b": [5, 4, 3, 2, 1.5]})
    assert pm.ave(two).details["negative_items"] == ["b"]


def test_two_items_and_missing_rows_and_heywood_note():
    two = pm.reliability(HS[["x4", "x5"]])
    lam = two.items()["loading"].to_numpy()
    assert lam[0] == pytest.approx(lam[1])
    d = HS[TEXTUAL].copy()
    d.iloc[0, 0] = np.nan
    rep = pm.reliability(d)
    assert rep.table().loc["scale", "n"] == 300
    assert any("missing" in n for n in rep.notes)
    assert rep.results[0].details["rows_dropped"] == 1


def test_errors():
    with pytest.raises(TypeError, match="several items"):
        pm.cronbach_alpha(HS["x1"])
    with pytest.raises(TypeError, match="numbers"):
        pm.cronbach_alpha(pd.DataFrame({"a": ["x", "y", "z"], "b": [1, 2, 3]}))
    with pytest.raises(ValueError, match="at least two items"):
        pm.cronbach_alpha(HS[["x1"]])
    with pytest.raises(ValueError, match="Too few"):
        pm.cronbach_alpha(HS[VISUAL].head(2))
    with pytest.raises(ValueError, match="same answer"):
        pm.cronbach_alpha(pd.DataFrame({"a": [1, 1, 1, 1.0], "b": [1, 2, 3, 4.0]}))
    with pytest.raises(KeyError, match="not in the data"):
        pm.reliability(HS, {"a": ["x1", "zz"]})
    with pytest.raises(ValueError, match="more than one scale"):
        pm.reliability(HS, {"a": ["x1", "x2"], "b": ["x2", "x3"]})
    with pytest.raises(ValueError, match="at least two"):
        pm.htmt(HS, {"a": VISUAL})
    with pytest.raises(ValueError, match="kind"):
        pm.htmt(HS, SCALES, kind="x")


def test_htmt_flags_overlapping_scales_and_advice():
    rng = np.random.default_rng(3)
    f = rng.normal(size=400)
    d = pd.DataFrame({f"a{i}": f + rng.normal(scale=0.5, size=400) for i in range(3)})
    for i in range(3):
        d[f"b{i}"] = f + rng.normal(scale=0.5, size=400)
    res = pm.htmt(d, {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"]})
    assert res.problem is True and res.statistic > 0.9
    adv = pm.advise(res)
    dec = adv.decision("discriminant_validity")
    assert dec.recommended == "B"
    assert dec.explain(language="id")
    single = pm.htmt(d, {"A": ["a0"], "B": ["b0", "b1"]})
    assert single.problem is None


def test_advise_reliability_decisions():
    adv = pm.advise(pm.reliability(HS, SCALES))
    issues = [d.issue for d in adv.decisions]
    assert issues.count("reliability") == 2
    assert "discriminant_validity" in adv.clear
    for d in adv.decisions:
        assert d.status in ("problem", "mixed", "watch")
        assert d.explain(language="id") and d.to_markdown() and d._repr_html_()
    d = HS.copy()
    d["x5r"] = 10 - d["x5"]
    rev = pm.advise(pm.reliability(d[["x4", "x5r", "x6"]])).decisions[0]
    assert rev.recommended == "A" and "x5r" in rev.option("A").code
    assert pm.advise(pm.reliability(HS[TEXTUAL])).decisions == []


def test_advise_mixed_and_high_and_ave_only():
    rng = np.random.default_rng(7)
    n = 500
    f = rng.normal(size=n)
    # Two strong items and two weak, noisy ones: alpha is low, rho_A is fine, so the measures disagree.
    d = pd.DataFrame(
        {
            "q1": 0.9 * f + rng.normal(scale=0.44, size=n),
            "q2": 0.85 * f + rng.normal(scale=0.5, size=n),
            "q3": 0.9 * f + rng.normal(scale=2.9, size=n),
            "q4": 0.9 * f + rng.normal(scale=2.9, size=n),
        }
    )
    rep = pm.reliability(d)
    mixed = pm.advise(rep).decisions[0]
    assert mixed.status == "mixed" and mixed.recommended == "A"
    assert "omega" in mixed.option("A").text("label")
    assert any("Heywood" in note for note in rep.notes)
    assert pm.advise(rep).write_up()
    base = rng.normal(size=300)
    twins = pd.DataFrame({f"q{i}": base + rng.normal(scale=0.05, size=300) for i in range(4)})
    hi = pm.advise(pm.reliability(twins)).decisions[0]
    assert hi.status == "watch" and hi.recommended is None
    # Reliable but AVE below 0.50: many moderately loading items.
    g = rng.normal(size=600)
    many = pd.DataFrame({f"m{i}": 0.6 * g + rng.normal(scale=0.8, size=600) for i in range(8)})
    dec = pm.advise(pm.reliability(many)).decisions[0]
    assert dec.status == "watch" and dec.recommended in ("B", "C")


def test_datasets():
    pd_ = pm.datasets.political_democracy()
    assert pd_.shape == (75, 11)
    assert HS.shape == (301, 15)
