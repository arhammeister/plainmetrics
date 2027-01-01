"""pm.describe and pm.correlation (added in 0.5.0), checked against Excel, R and SciPy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm

# Microsoft's documentation examples: SKEW(3,4,5,2,3,4,5,6,4,7) = 0.359543;
# KURT(3,4,5,2,3,4,5,6,4,7) = -0.151799637 (the same formulas as SPSS and SAS).
EXCEL = [3, 4, 5, 2, 3, 4, 5, 6, 4, 7]

# Anscombe's first data set (R datasets::anscombe x1, y1).
X1 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
Y1 = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]


@pytest.fixture(autouse=True)
def _english():
    pm.language("en")
    yield
    pm.language("en")


def test_describe_matches_excel_and_numpy():
    d = pm.describe(pd.DataFrame({"x": EXCEL, "g": list("aabbbccccc")}))
    row = d.table.loc["x"]
    assert row.skewness == pytest.approx(0.359543, abs=1e-6)
    assert row["kurtosis"] == pytest.approx(-0.151799637, abs=1e-9)
    assert row["mean"] == pytest.approx(4.3)
    assert row.sd == pytest.approx(np.std(EXCEL, ddof=1))
    assert row["median"] == 4 and row["min"] == 2 and row["max"] == 7 and row.n == 10
    text = d.text_table.loc["g"]
    assert text.groups == 3 and text.most_common == "c" and text["count"] == 5
    out = str(d)
    assert "Describing your data" in out and "Text columns" in out


def test_describe_agrees_with_pandas_on_random_data():
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, size=200)
    row = pm.describe(pd.DataFrame({"x": x})).table.loc["x"]
    assert row["skewness"] == pytest.approx(pd.Series(x).skew())
    assert row["kurtosis"] == pytest.approx(pd.Series(x).kurt())


def test_describe_notes_long_tails_and_edge_cases():
    frame = pd.DataFrame({"tail": [1, 1, 1, 1, 1, 2, 2, 50.0], "flag": [True, False] * 4, "same": [1.0] * 8})
    d = pm.describe(frame)
    assert "Long tail" in str(d.notes[0])
    assert np.isnan(d.table.loc["same", "skewness"]) and np.isnan(d.table.loc["same", "kurtosis"])
    assert d.table.loc["flag", "mean"] == 0.5
    tiny = pm.describe(pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan], "t": [None, None]}))
    assert np.isnan(tiny.table.loc["a", "skewness"]) and tiny.table.loc["b", "n"] == 0
    assert tiny.text_table.loc["t", "most_common"] == ""
    pm.language("id")
    assert "Deskripsi data Anda" in str(tiny)


def test_describe_errors():
    with pytest.raises(pm.DataProblem):
        pm.describe([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(pm.DataProblem, match="Did you mean"):
        pm.describe(pd.DataFrame({"price": [1, 2]}), ["prise"])


def test_pearson_matches_r_cor_test_on_anscombe():
    # R: cor.test(anscombe$x1, anscombe$y1) -> r = 0.8164205, t = 4.2415, df = 9, p-value = 0.00217,
    # 95 percent confidence interval: 0.4243912 0.9506933
    c = pm.correlation(pd.DataFrame({"x": X1, "y": Y1}))
    pair = c.pairs.iloc[0]
    assert pair.r == pytest.approx(0.8164205, abs=1e-7)
    assert pair.p == pytest.approx(0.00217, abs=5e-6)
    assert pair.ci_low == pytest.approx(0.4243912, abs=1e-6)
    assert pair.ci_high == pytest.approx(0.9506933, abs=1e-6)
    assert c.n.loc["x", "x"] == 11 and c.r.loc["x", "x"] == 1
    assert "strong positive" in str(c)


def test_spearman_and_kendall_match_scipy():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40), "c": rng.normal(size=40)})
    frame["b"] += frame["a"]
    from scipy import stats

    s = pm.correlation(frame, ["a", "b"], method="spearman")
    assert s.r.loc["a", "b"] == pytest.approx(stats.spearmanr(frame.a, frame.b).statistic)
    k = pm.correlation(frame, ["a", "b"], method="kendall")
    assert k.p.loc["a", "b"] == pytest.approx(stats.kendalltau(frame.a, frame.b).pvalue)
    everything = pm.correlation(frame)
    assert everything.r.shape == (3, 3) and len(everything.pairs) == 3
    assert "Spearman rho" in str(s) and "Kendall tau-b" in str(k)


def test_correlation_strength_words_and_missing_rows():
    frame = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, np.nan], "b": [2, 1, 4, 3, 6, 5, 9]})
    c = pm.correlation(frame)
    assert c.pairs.iloc[0].n == 6
    for r, word in ((0.05, "negligible"), (0.2, "weak"), (0.4, "moderate"), (-0.7, "strong")):
        from plainmetrics.descriptives import _strength

        assert _strength(r)[0] == word
    noise = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 1, 3]})
    assert "No clear link" in str(pm.correlation(noise))
    pm.language("id")
    assert "Korelasi" in str(c)


@pytest.mark.parametrize(
    "frame, kwargs, words",
    [
        (pd.DataFrame({"a": [1, 2, 3]}), {}, "at least two"),
        (pd.DataFrame({"a": [1, 2, 3], "t": ["x", "y", "z"]}), {"columns": ["a", "t"]}, "number columns"),
        (pd.DataFrame({"a": [1, 2], "b": [3, 5]}), {}, "fewer than 3"),
        (pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]}), {}, "one value"),
        (pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 4]}), {"method": "magic"}, "pearson"),
    ],
)
def test_correlation_errors(frame, kwargs, words):
    with pytest.raises(pm.DataProblem, match=words):
        pm.correlation(frame, **kwargs)
    with pytest.raises(pm.DataProblem):
        pm.correlation("table")  # type: ignore[arg-type]
