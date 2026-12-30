import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics._i18n import CATALOG


@pytest.fixture(autouse=True)
def _reset_options():
    yield
    pm.set_options(level="standard", language="en", show_guide_links=True)


# --- reading levels ----------------------------------------------------------


def test_levels(het_model):
    r = pm.breusch_pagan(het_model)
    standard = r.explain()
    student = r.explain(level="student")
    researcher = r.explain(level="researcher")
    assert "How to read it" in student and "How to read it" not in standard
    assert "Checks:" not in researcher and "What it means" not in researcher
    assert "Verdict:" in researcher and "Next step:" in researcher
    pm.set_options(level="student")
    assert "How to read it" in str(r)


def test_student_level_rule_of_thumb(clean_model):
    assert "rule of thumb" in pm.vif(clean_model).explain(level="student")


def test_bad_level_and_language():
    with pytest.raises(ValueError):
        pm.set_options(level="expert")
    with pytest.raises(ValueError):
        pm.set_options(language="fr")


# --- notebook and markdown output -----------------------------------------------


def test_html_and_markdown(het_model):
    r = pm.breusch_pagan(het_model)
    html = r._repr_html_()
    assert "Problem found" in html and "<table" in html
    md = r.to_markdown()
    assert md.startswith("**\\[!!\\] Breusch-Pagan")
    assert "- **Verdict:**" in md
    rep = pm.diagnose(het_model)
    assert "<h4" in rep._repr_html_()
    assert rep.to_markdown().startswith("### Regression check")


def test_html_escapes_text():
    r = pm.Result(
        test="<b>x</b>",
        checks="c",
        statistic=None,
        p_value=None,
        alpha=None,
        problem=None,
        verdict="v",
        meaning="m",
        next_step="n",
    )
    assert "<b>x</b>" not in r._repr_html_()


# --- write-up -------------------------------------------------------------------


def test_write_up_engel():
    data = sm.datasets.engel.load_pandas().data
    text = pm.diagnose(smf.ols("foodexp ~ income", data=data).fit()).write_up()
    assert text.startswith("Diagnostic tests were run with plainmetrics")
    assert (
        "Breusch-Pagan test showed that the error variance was not constant (LM = 109.26, p < .001)" in text
    )
    assert "HC3" in text


def test_write_up_rule_of_thumb_does_not_trigger_remedy():
    data = sm.datasets.longley.load_pandas().data
    m = smf.ols("TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR", data=data).fit()
    text = pm.diagnose(m, time_series=True).write_up()
    assert "Durbin-Watson statistic was 2.56" in text
    assert "Newey-West" not in text  # Breusch-Godfrey found nothing


def test_write_up_time_series():
    rng = np.random.default_rng(0)
    rep = pm.stationarity(np.cumsum(rng.normal(size=500)))
    text = rep.write_up()
    assert "did not reject a unit root" in text
    assert "rejected stationarity" in text


# --- languages --------------------------------------------------------------------


def _all_results():
    rng = np.random.default_rng(3)
    n = 300
    x = rng.uniform(1, 10, size=n)
    het = smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": 1 + x + rng.normal(scale=x)})).fit()
    df = pd.DataFrame({"a": rng.normal(size=n), "c": rng.normal(size=n)})
    df["b"] = df.a + 0.05 * rng.normal(size=n)
    df["y"] = df.a + df.c + rng.normal(size=n)
    coll = smf.ols("y ~ a + b + c", data=df).fit()
    walk = np.cumsum(rng.normal(size=300))
    out = [
        pm.breusch_pagan(het),
        pm.white(het),
        pm.goldfeld_quandt(het),
        pm.jarque_bera(het),
        pm.jarque_bera(walk),
        pm.shapiro_wilk(het),
        pm.reset(het),
        pm.durbin_watson(het),
        pm.breusch_godfrey(het),
        pm.ljung_box(walk),
        pm.adf(walk),
        pm.kpss(walk),
        pm.adf(rng.normal(size=300)),
        pm.engle_granger(walk, walk + rng.normal(size=300)),
        pm.vif(coll),
        pm.vif(df[["a", "c"]]),
    ]
    return out


def test_indonesian_renders_without_placeholders():
    for r in _all_results():
        text = r.explain(language="id", level="student")
        assert "{" not in text.replace("{'maxlags'", ""), text
        if r.key in CATALOG["id"]:
            assert "Yang diperiksa:" in text
            assert r.text("verdict", "id") != r.verdict


def test_indonesian_catalog_covers_each_outcome():
    for key, entry in CATALOG["id"].items():
        assert "checks" in entry, key
        for outcome, parts in entry.items():
            if outcome == "checks":
                continue
            assert set(parts) == {"verdict", "meaning", "next_step"}, (key, outcome)


def test_indonesian_report_and_fallback(het_model, rng):
    pm.set_options(language="id")
    rep = pm.diagnose(het_model)
    s = rep.summary()
    assert s.startswith("Pemeriksaan regresi (n = 400, 1 prediktor)")
    assert "Catatan:" in s
    # A test without a translation falls back to English text with translated labels.
    g = pm.granger(rng.normal(size=200), rng.normal(size=200), maxlag=2)
    assert "Kesimpulan:" in str(g)
    assert g.text("verdict", "id") == g.verdict


def test_to_dict_still_json_safe_with_new_fields(het_model):
    d = pm.breusch_pagan(het_model).to_dict()
    json.dumps(d)


# --- suggest ----------------------------------------------------------------------


def test_suggest_variants(clean_model, rng):
    assert "pm.diagnose(model)" in str(pm.suggest(clean_model))
    assert "time_series=True" in str(pm.suggest(clean_model, time_series=True))
    assert "pm.stationarity(series)" in str(pm.suggest(pd.Series(rng.normal(size=50))))
    idx = pd.date_range("2020-01-01", periods=60, freq="MS")
    ts = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)}, index=idx)
    assert "pm.engle_granger" in str(pm.suggest(ts))
    panel = pd.DataFrame(
        {"y": rng.normal(size=20)}, index=pd.MultiIndex.from_product([range(5), range(4)], names=["id", "t"])
    )
    assert "pm.hausman" in str(pm.suggest(panel))
    cross = pd.DataFrame({"x1": rng.normal(size=30), "x2": rng.normal(size=30)})
    assert "pm.vif" in str(pm.suggest(cross))
    assert "<ol>" in pm.suggest(cross)._repr_html_()
    with pytest.raises(TypeError):
        pm.suggest("not data")


# --- plots ------------------------------------------------------------------------


def test_plot(clean_model, het_model):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    fig = pm.plot(clean_model)
    assert len(fig.axes) == 4
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert any(t.startswith("Shape (RESET)") for t in titles)
    assert any("Overlap (VIF)" in t for t in titles)
    fig2 = pm.plot(het_model)  # one predictor: histogram instead of VIF
    assert any("one predictor" in ax.get_title(loc="left") for ax in fig2.axes)
    assert any("problem" in ax.get_title(loc="left") for ax in fig2.axes)
