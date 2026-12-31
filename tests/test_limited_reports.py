"""Reports, translations and decision advice for the 0.4.0 models."""

import json

import numpy as np
import pandas as pd
import pytest
from _r_reference import data

import plainmetrics as pm


@pytest.fixture(scope="module")
def models():
    return {
        "ordered": pm.ordered("y ~ x1 + x2", data("ordinal_nonparallel")),
        "multinomial": pm.multinomial("choice ~ x1 + x2", data("multinom")),
        "tobit": pm.tobit("y ~ x1 + x2", data("tobit")),
        "heckman": pm.heckman("s ~ z + x1 + x2", "wage ~ x1 + x2", data("heckman")),
        "heckman_noexcl": pm.heckman("s ~ x1 + x2", "wage ~ x1 + x2", data("heckman")),
        "beta": pm.beta_regression("y ~ x1 + x2", data("beta")),
        "fractional": pm.fractional("y ~ x1 + x2", data("fractional")),
        "zip": pm.zero_inflated("y ~ x1 + x2", data("zeroinfl"), inflate="~ z"),
        "gee": pm.gee("y ~ x + female + time", data("panel_binary").query("id <= 25"), group="id"),
        "re": pm.re_logit("y ~ x + female + time", data("panel_binary"), group="id"),
    }


def test_every_report_renders_in_both_languages(models):
    for name, m in models.items():
        rep = pm.explain(m)
        for lang in ("en", "id"):
            text = rep.explain(language=lang)
            md = rep.to_markdown(language=lang)
            assert text and md, name
            assert "{" not in text.replace("{'", ""), (name, lang)
        html = rep._repr_html_()
        assert html.startswith("<div>")
        d = rep.to_dict()
        json.dumps(d, default=str)
        assert d["kind"] == rep.kind
        assert d["coefficients"]


def test_indonesian_text_differs_from_english(models):
    rep = pm.explain(models["tobit"])
    en, idn = rep.summary("en"), rep.summary("id")
    assert en != idn
    assert "Apa kata koefisiennya" in idn
    assert "Pemeriksaan untuk model ini" in idn
    for c in rep.coefficients:
        assert c.details["sentence_id"] != c.sentence


def test_set_options_switches_the_whole_report(models):
    try:
        pm.set_options(language="id")
        text = str(pm.explain(models["beta"]))
        assert "Regresi beta" in text
        assert "Uji rasio likelihood" in text
    finally:
        pm.set_options(language="en")


def test_student_level_explains_how_to_read(models):
    rep = pm.explain(models["ordered"])
    brant = rep.results[0]
    assert "starts by assuming each predictor has the same effect" in brant.explain(level="student")
    assert "berangkat dari anggapan bahwa setiap prediktor" in brant.explain(level="student", language="id")
    ident = pm.heckman_identification(models["heckman"])
    assert "rule of thumb" in ident.explain(level="student")
    assert "aturan praktis" in ident.explain(level="student", language="id")


def test_write_up_mentions_new_checks(models):
    text = pm.explain(models["ordered"]).write_up()
    assert "Brant test" in text
    assert "parallel lines" in text


def test_checks_can_be_turned_off(models):
    rep = pm.explain(models["zip"], checks=False)
    assert not rep.results
    assert rep.summary() == rep.reading_text()


def test_alpha_changes_intervals_and_verdicts(models):
    a = pm.explain(models["tobit"], alpha=0.05).coefficient("x1")
    b = pm.explain(models["tobit"], alpha=0.10).coefficient("x1")
    assert (b.high - b.low) < (a.high - a.low)
    assert "90% confidence interval" in b.sentence


def test_markdown_escapes_and_html_shows_notes():
    rep = pm.explain(pm.tobit("y ~ x1 + x2", data("tobit"), right=3))
    assert "Note" in rep.to_markdown()
    assert "one limit" in rep._repr_html_()
    assert "Catatan" in rep.summary(language="id")


def test_model_kind_names_the_new_models(models):
    assert pm.model_kind(models["ordered"]) == "ordered"
    assert pm.model_kind(models["fractional"]) == "fractional"
    assert pm.model_kind(models["re"]) == "re_binary"


# ------------------------------------------------------------------ advise()


def _decision(models, key, family):
    return pm.advise(models[key]).decision(family)


def test_advise_ordinal(models):
    d = _decision(models, "ordered", "ordinal")
    assert d.recommended == "B"
    assert "Brant" in " ".join(d.references)
    assert "titik potong" in d.text("situation", "id")


def test_advise_ordinal_large_sample_keeps_model(models, monkeypatch):
    from plainmetrics import _advice_limited as al

    r = pm.brant(models["ordered"])

    class Ctx:
        n = 5000
        formula = None

    assert al._ordinal([r], Ctx()).recommended == "A"
    r.details["flagged"] = ["x1", "x2"]
    assert al._ordinal([r], Ctx()).recommended == "C"


def test_advise_multinomial(models):
    d = _decision(models, "multinomial", "multinomial")
    assert d.recommended == "A"
    assert "Cheng & Long, 2007" in d.why


def test_advise_selection(models):
    d = _decision(models, "heckman", "selection")
    assert d.status == "choice" and d.recommended == "A"
    d2 = _decision(models, "heckman_noexcl", "selection")
    assert d2.status == "problem" and d2.recommended == "B"
    assert "lemah teridentifikasi" in d2.text("situation", "id")


def test_advise_proportion_beta(models):
    d = _decision(models, "beta", "proportion")
    assert d.recommended == "A"
    assert "precision=" in d.option("A").code


def test_advise_proportion_fractional_reset():
    from plainmetrics import _advice_limited as al

    r = pm.fractional_reset(pm.fractional("y ~ x1 + x2", data("fractional")))
    r.problem = True
    d = al._proportion([r], None)
    assert d.recommended == "A"
    assert "Papke & Wooldridge" in d.why


def test_advise_zeros(models):
    d = _decision(models, "zip", "zeros")
    assert d.recommended == "A"
    assert "Wilson, 2015" in d.situation
    assert "Uji Vuong:" in d.text("situation", "id")


def test_advise_zeros_plain_model_wins(models):
    from plainmetrics import _advice_limited as al
    from plainmetrics.zeros import _plain_counterpart

    v = pm.vuong(_plain_counterpart(models["zip"]), models["zip"])
    v.key = "vuong"
    d = al._zeros([pm.vuong(models["zip"], _plain_counterpart(models["zip"]))], None)
    assert d is None
    flipped = pm.vuong(models["zip"], _plain_counterpart(models["zip"]))
    flipped.problem = True
    assert al._zeros([flipped], None).recommended == "C"


def test_advise_gee_few_clusters(models):
    d = _decision(models, "gee", "gee")
    assert d.recommended == "A"
    assert "bias_reduced" in d.option("A").code


def test_advise_random_effects_is_a_choice(models):
    d = _decision(models, "re", "random_effects")
    assert d.status == "choice" and d.recommended is None
    assert {o.letter for o in d.options} == {"A", "B", "C"}


def test_advise_censored_branches(models):
    from plainmetrics import _advice_limited as al

    norm = pm.tobit_normality(models["tobit"])
    norm.problem = True

    class Ctx:
        y_positive = False
        y_skew = 0.0

    assert al._censored([norm], Ctx()).recommended == "B"
    Ctx.y_skew = 2.0
    assert al._censored([norm], Ctx()).recommended == "A"
    reset = pm.tobit_reset(models["tobit"])
    reset.problem = True
    assert al._censored([reset], Ctx()).recommended is None
    assert al._censored([pm.tobit_reset(models["tobit"])], Ctx()) is None


def test_clean_families_are_listed_as_clear(models):
    rep = pm.advise(models["tobit"])
    assert "censored" in rep.clear


def test_register_is_idempotent():
    from plainmetrics import _advice_limited as al
    from plainmetrics import advisor

    before = list(advisor.ORDER)
    al.register(advisor._KEY_FAMILY, advisor.ORDER, advisor._HANDLERS)
    assert before == advisor.ORDER


def test_binary_columns_helper_handles_odd_models():
    from plainmetrics._limited import _binary_columns

    class Inner:
        exog = np.array([["a", "b"], ["c", "d"]], dtype=object)
        exog_names = ["p", "q"]

    class Res:
        model = Inner()

    assert _binary_columns(Res()) == set()
    assert _binary_columns(object()) == set()


def test_limited_kind_ignores_models_without_inner():
    from plainmetrics._limited import limited_kind

    assert limited_kind(object()) is None
    df = pd.DataFrame({"y": [0.2, 0.4, 0.6, 0.8] * 10, "x": np.arange(40.0)})
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    two_col = sm.GLM(
        np.column_stack([df.y * 10, 10 - df.y * 10]), sm.add_constant(df.x), family=sm.families.Binomial()
    ).fit()
    assert limited_kind(two_col) is None
    gauss = smf.glm("y ~ x", df).fit()
    assert limited_kind(gauss) is None


def test_new_model_explanations_read_at_grade_8(models):
    from test_readability import _fk_grade

    texts = []
    for m in models.values():
        rep = pm.explain(m)
        texts += [rep.about, rep.reading] + list(rep.fit)
        texts += [c.sentence for c in rep.coefficients]
        for r in rep.results:
            texts += [r.checks, r.verdict, r.meaning, r.next_step]
    grades = [_fk_grade(t) for t in texts]
    assert np.mean(grades) <= 8.0, f"average grade {np.mean(grades):.1f}"
