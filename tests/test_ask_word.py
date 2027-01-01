"""pm.ask (a research question in plain words) and the Word report (0.4.0)."""

import builtins
import os
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import plainmetrics as pm
from plainmetrics import word

docx = pytest.importorskip("docx")


@pytest.fixture(autouse=True)
def _english():
    pm.set_options(language="en")
    yield
    pm.set_options(language="en")


@pytest.fixture
def survey():
    rng = np.random.default_rng(11)
    n = 150
    price = rng.normal(10, 2, n)
    trust = 0.5 * price + rng.normal(0, 1, n)
    age = rng.normal(35, 8, n)
    gender = rng.choice(["Male", "Female"], n)
    loyalty = 1 + 0.3 * price + 0.6 * trust + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "price": price,
            "trust": trust,
            "age": age,
            "gender": gender,
            "customer_loyalty": loyalty,
            "trust_a": trust + rng.normal(0, 0.1, n),
        }
    ).drop(columns="trust_a")


@pytest.fixture
def cars():
    return pm.load("mtcars", show=False)


def _text(path):
    d = docx.Document(str(path))
    body = [p.text for p in d.paragraphs]
    cells = [c.text for t in d.tables for row in t.rows for c in row.cells]
    return "\n".join(body + cells), d


# --- pm.ask: questions it can read ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "y", "xs"),
    [
        ("Does price affect loyalty?", "customer_loyalty", ["price"]),
        ("the effect of price and trust on customer loyalty", "customer_loyalty", ["price", "trust"]),
        ("Is loyalty affected by price and trust?", "customer_loyalty", ["price", "trust"]),
        ("do prices predict loyalty", "customer_loyalty", ["price"]),
        ("pengaruh price terhadap loyalty", "customer_loyalty", ["price"]),
        ("apakah loyalty dipengaruhi oleh trustnya?", "customer_loyalty", ["trust"]),
    ],
)
def test_ask_regression(survey, question, y, xs):
    result = pm.ask(survey, question)
    assert result.method == "Linear regression (OLS)"
    assert result.question == " ".join(question.split())
    assert result.understood.startswith(f"outcome (Y) = {y}; predictor (X) = {', '.join(xs)}")
    assert result.code.startswith(f"pm.analyze(data, y={y!r}, x=")
    assert result.model is not None and result.options == []
    assert "I understood: outcome (Y)" in str(result)


def test_ask_mediator_moderator_and_groups(survey):
    med = pm.ask(survey, "does price affect loyalty through trust?")
    assert "mediator = trust" in med.understood and "mediator='trust'" in med.code
    med2 = pm.ask(survey, "does trust mediate the effect of price on loyalty")
    assert med2.understood == med.understood
    mod = pm.ask(survey, "does the effect of price on loyalty depend on age?")
    assert "moderator = age" in mod.understood
    mod2 = pm.ask(survey, "does age moderate the effect of price on loyalty")
    assert "moderator = age" in mod2.understood
    grp = pm.ask(survey, "does loyalty differ by gender?")
    assert grp.understood == "outcome (Y) = customer_loyalty; groups = gender."
    assert (
        grp.method == "Comparing groups"
        and grp.code == "pm.analyze(data, y='customer_loyalty', group='gender')"
    )
    grp_id = pm.ask(survey, "perbedaan loyalty berdasarkan gender")
    assert grp_id.understood == grp.understood


def test_ask_in_indonesian_columns():
    rng = np.random.default_rng(5)
    n = 120
    df = pd.DataFrame(
        {"harga": rng.normal(size=n), "kepercayaan": rng.normal(size=n), "usia": rng.normal(size=n)}
    )
    df["loyalitas_pelanggan"] = 0.4 * df["harga"] + 0.3 * df["kepercayaan"] + rng.normal(size=n)
    pm.language("id")
    result = pm.ask(df, "Apakah harga memengaruhi loyalitas melalui kepercayaan?")
    assert result.understood == (
        "variabel terikat (Y) = loyalitas_pelanggan; prediktor (X) = harga; mediator = kepercayaan."
    )
    assert "Yang saya tangkap" in str(result)
    mod = pm.ask(df, "apakah pengaruh harga terhadap loyalitas dimoderasi oleh usia")
    assert "moderator = usia" in mod.understood


# --- pm.ask: when it is not sure it runs nothing -------------------------------------------------


def test_ask_word_that_fits_two_columns(survey):
    data = survey.assign(trust_b=survey["trust"] * 2)
    data = data.rename(columns={"trust": "trust_a"})
    result = pm.ask(data, "does Trust affect loyalty?")
    assert result.model is None and result.method.startswith("Not run yet")
    assert result.options == [
        "pm.ask(data, 'does trust_a affect loyalty?')",
        "pm.ask(data, 'does trust_b affect loyalty?')",
    ]
    assert "fits more than one column" in result.why and "Run the one you mean" in str(result)


def test_ask_without_columns_or_roles(survey):
    none = pm.ask(survey, "hello there")
    assert none.options == [] and "could not find any of your column names" in none.why
    assert "The columns in your data: price" in str(none)
    pair = pm.ask(survey, "what is the relationship between price and trust?")
    assert pair.options == [
        "pm.analyze(data, y='trust', x='price')",
        "pm.analyze(data, y='price', x='trust')",
    ]
    one = pm.ask(survey, "the effect of price on happiness")
    assert one.options == [] and "Words that match no column: happiness" in one.why
    many = pm.ask(survey, "price trust age")
    assert len(many.options) == 3 and "could not tell which column is the outcome" in many.why
    no_x = pm.ask(survey, "what explains loyalty?")
    assert no_x.options[0].startswith("pm.analyze(data, y='customer_loyalty', x=['price'")
    assert "no predictor" in no_x.why
    pm.language("both")
    text = str(none)
    assert "Kolom dalam data Anda" in text and "The columns in your data" in text


def test_ask_does_not_misread_on(survey):
    grp = pm.ask(survey, "does loyalty differ based on gender?")
    assert grp.understood == "outcome (Y) = customer_loyalty; groups = gender."
    unsure = pm.ask(survey, "loyalty based on price")
    assert unsure.model is None and len(unsure.options) == 2
    avg = pm.ask(survey, "on average, does price affect loyalty?")
    assert avg.understood.startswith("outcome (Y) = customer_loyalty; predictor (X) = price")


def test_ask_errors(survey):
    with pytest.raises(pm.DataProblem, match="must be your table"):
        pm.ask([1, 2], "x")
    with pytest.raises(pm.DataProblem, match="in quotes"):
        pm.ask(survey, "   ")
    with pytest.raises(pm.DataProblem, match="longer than"):
        pm.ask(survey, "price " * 200)
    only = survey[["customer_loyalty"]]
    assert pm.ask(only, "what explains loyalty").options == []


# --- APA write-up: numbers checked against R -------------------------------------------------------


def test_apa_paragraph_matches_r_lm(cars):
    # R: summary(lm(mpg ~ wt + hp, mtcars)): wt -3.87783 (t = -6.129, p = 1.12e-06), hp -0.03177
    # (t = -3.519, p = .00145); R2 = 0.8268, adjusted 0.8148; F(2, 29) = 69.21, p = 9.109e-12.
    model = smf.ols("mpg ~ wt + hp", cars).fit()
    text = word.apa_paragraph(model)
    assert "multiple linear regression" in text
    assert "F(2, 29) = 69.21, p < .001" in text and "R² = .83, adjusted R² = .81" in text
    assert "wt significantly predicted mpg, b = -3.88, t(29) = -6.13, p < .001" in text
    assert "hp significantly predicted mpg, b = -0.032, t(29) = -3.52, p = .001" in text
    head, rows = word.regression_table(model)
    assert head == ["Predictor", "b", "SE", "t", "95% CI", "p"]
    assert rows[0][:4] == ["wt", "-3.878", "0.633", "-6.13"] and rows[0][5] == "< .001"
    assert rows[1][:4] == ["hp", "-0.032", "0.009", "-3.52"] and rows[1][5] == ".001"
    idn = word.apa_paragraph(model, language="id")
    assert "Regresi linear berganda" in idn and "SK 95% [-5.17, -2.58]" in idn
    simple = word.apa_paragraph(smf.ols("mpg ~ wt", cars).fit())
    assert simple.startswith("A simple linear regression")
    assert "Regresi linear sederhana" in word.apa_paragraph(smf.ols("mpg ~ wt", cars).fit(), language="id")


def test_apa_paragraph_matches_r_glm(cars):
    # R: glm(am ~ hp + wt, binomial, mtcars): hp 0.03626 (SE 0.01773, z = 2.044, p = .0409),
    # wt -8.08348 (SE 3.06868, z = -2.634, p = .0084); deviance 43.230 -> 10.059 on 2 df.
    model = smf.logit("am ~ hp + wt", cars).fit(disp=0)
    text = word.apa_paragraph(model)
    assert "binary logistic regression" in text and "χ²(2) = 33.17, p < .001" in text
    assert "McFadden's pseudo R² = .77" in text
    assert "hp significantly predicted am, b = 0.036, z = 2.04, p = .041, OR = 1.04" in text
    assert "wt significantly predicted am, b = -8.08, z = -2.63, p = .008, OR = 0.00031" in text
    head, rows = word.regression_table(model, "id")
    assert head == ["Prediktor", "b", "SE", "z", "OR", "SK 95% (OR)", "p"]
    assert rows[0][:5] == ["hp", "0.036", "0.018", "2.04", "1.037"]
    assert rows[1][:4] == ["wt", "-8.083", "3.069", "-2.63"]
    idn = word.apa_paragraph(model, language="id")
    assert "Regresi logistik biner" in idn and "secara signifikan memprediksi" in idn
    weak = word.apa_paragraph(smf.logit("am ~ qsec", cars).fit(disp=0))
    assert "not statistically significant" in weak and "did not significantly predict" in weak
    weak_id = word.apa_paragraph(smf.logit("am ~ qsec", cars).fit(disp=0), language="id")
    assert "tidak signifikan" in weak_id


def test_apa_helpers():
    assert (
        word.apa_p(0.0004) == "p < .001" and word.apa_p(0.0321) == "p = .032" and word.apa_p(None) == "p = -"
    )
    assert word.apa_p(float("nan")) == "p = -"
    assert (
        word.apa_number(None) == "-"
        and word.apa_number(float("inf")) == "-"
        and word.apa_number(1.234) == "1.23"
    )
    assert word.apa_b(0) == "0.00" and word.apa_b(0.05) == "0.050" and word.apa_b(0.0003091) == "0.00031"
    assert word.apa_b(float("nan")) == "-" and word.apa_b(-2.5) == "-2.50"
    assert word._no_zero(-0.05) == "-.05" and word._no_zero(1.5) == "1.50"
    assert word.clean("a\x00b\x1fc\x07") == "abc"


def test_apa_needs_ols_or_logit(cars):
    model = smf.poisson("carb ~ wt", cars).fit(disp=0)
    with pytest.raises(ValueError, match="OLS"):
        word.apa_paragraph(model)
    with pytest.raises(ValueError, match="OLS"):
        word.regression_table(model)


# --- the Word file ---------------------------------------------------------------------------------


def test_word_report_regression_both_languages(tmp_path, cars):
    result = pm.ask(cars, "does wt affect mpg?")
    path = result.save_word(tmp_path / "report.docx", language="both")
    assert path.exists() and path.name == "report.docx"
    text, d = _text(path)
    for part in (
        "Research question: does wt affect mpg?",
        "Read as: outcome (Y) = mpg; predictor (X) = wt.",
        "Results table",
        "Write-up (APA style)",
        "A simple linear regression was run",
        "Diagnostic tests were run",
        "Check plots",
        "Plain-language explanation",
        "Pertanyaan penelitian",
        "Dibaca sebagai: variabel terikat (Y) = mpg",
        "Tabel hasil",
        "Regresi linear sederhana dijalankan",
        "Penjelasan dalam bahasa sehari-hari",
        f"Made with plainmetrics {pm.__version__}",
    ):
        assert part in text, part
    assert len(d.inline_shapes) == 2  # the check plots, once in each language
    assert len(d.tables) == 4


def test_word_report_logit_in_indonesian(tmp_path, cars):
    result = pm.analyze(cars, y="vs", x=["mpg"])
    path = result.save_word(tmp_path / "laporan.docx", language="id", plots=False)
    text, d = _text(path)
    assert "Metode: Regresi logistik (logit)" in text and "Regresi logistik biner" in text
    assert "dari 4 pemeriksaan asumsi" in text and "SK 95% (OR)" in text
    assert len(d.inline_shapes) == 0


def test_word_report_follows_the_language_setting(tmp_path, cars):
    pm.language("id")
    path = pm.word_report(pm.analyze(cars, y="mpg", x="wt"), tmp_path / "a.docx", plots=False)
    text, _ = _text(path)
    assert "Analisis: apa yang menjelaskan mpg" in text and "English" not in text


def test_word_report_group_comparison_and_mediation(tmp_path, cars):
    compare = pm.analyze(cars, y="mpg", group="cyl")
    text, _ = _text(pm.word_report(compare, tmp_path / "c.docx", language="both"))
    assert "Comparing groups" in text and "Membandingkan kelompok" in text and "Checks" in text
    mediation = pm.analyze(cars, y="mpg", x="wt", mediator="hp")
    text, _ = _text(pm.word_report(mediation, tmp_path / "m.docx"))
    assert "PROCESS model 4" in text


def test_word_report_from_any_report(tmp_path, cars, clean_model):
    model = smf.ols("mpg ~ wt", cars).fit()
    text, _ = _text(pm.word_report(pm.explain(model), tmp_path / "e.docx", language="id"))
    assert "Laporan plainmetrics" in text and "Regresi linear (OLS)" in text
    text, _ = _text(pm.word_report(pm.diagnose(clean_model).results[0], tmp_path / "r.docx"))
    assert "Breusch-Pagan" in text

    class Plain:
        title = "x"

        def __str__(self):
            return "Line one\n\nLine two"

    text, _ = _text(pm.word_report(Plain(), tmp_path / "p.docx"))
    assert "Line one" in text and "Line two" in text


def test_word_report_markdown_and_unicode(tmp_path):
    doc = docx.Document()
    word._add_markdown(doc, "#### Head\n\n**bold** and *it* and \\_x\\_\n- item **b**\n---\n\nplain")
    texts = [p.text for p in doc.paragraphs]
    assert texts == ["Head", "bold and it and _x_", "item b", "plain"]
    assert doc.paragraphs[1].runs[0].bold and doc.paragraphs[1].runs[2].italic


def test_word_report_file_safety(tmp_path, cars):
    result = pm.analyze(cars, y="mpg", x="wt")
    with pytest.raises(pm.DataProblem, match="ends in .docx"):
        result.save_word(tmp_path / "report.py")
    folder = tmp_path / "folder.docx"
    folder.mkdir()
    with pytest.raises(pm.DataProblem, match="is a folder"):
        result.save_word(folder)
    with pytest.raises(pm.DataProblem, match="does not exist"):
        result.save_word(tmp_path / "missing" / "r.docx")
    with pytest.raises(pm.DataProblem, match="in quotes"):
        pm.word_report(result, 42)
    with pytest.raises(pm.DataProblem, match="'en', 'id' or 'both'"):
        result.save_word(tmp_path / "r.docx", language="fr")
    old = tmp_path / "old.docx"
    old.write_bytes(b"old")
    result.save_word(old, plots=False)
    assert old.read_bytes()[:2] == b"PK"  # replaced by a real Word file
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("tmp")] == []


def test_word_report_cleans_text_word_cannot_hold(tmp_path):
    df = pd.DataFrame({"a\x07b": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0]})
    result = pm.analyze(df, y="y", x="a\x07b")
    text, _ = _text(result.save_word(tmp_path / "w.docx", plots=False))
    assert "\x07" not in text


def test_word_report_removes_half_written_file(tmp_path, cars, monkeypatch):
    def fail(self, path):
        with open(path, "wb") as handle:
            handle.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(docx.document.Document, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        pm.analyze(cars, y="mpg", x="wt").save_word(tmp_path / "r.docx", plots=False)
    assert os.listdir(tmp_path) == []


def test_word_report_needs_python_docx(tmp_path, cars, monkeypatch):
    monkeypatch.setitem(sys.modules, "docx", None)
    with pytest.raises(pm.DataProblem, match="python-docx"):
        pm.analyze(cars, y="mpg", x="wt").save_word(tmp_path / "r.docx")


def test_word_report_without_matplotlib(tmp_path, cars, monkeypatch):
    real = builtins.__import__

    def no_mpl(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_mpl)
    assert word._plot_png(smf.ols("mpg ~ wt", cars).fit(), 0.05) is None
    assert word._plot_png(None, 0.05) is None


def test_write_up_when_signature_cannot_be_read():
    class Unreadable:
        @property
        def __signature__(self):
            raise ValueError("no signature")

        def __call__(self):
            return "The write-up."

    class Odd:
        results = []
        write_up = Unreadable()

    assert word._write_up(Odd(), None, 0.05, "en") == ["The write-up."]
    assert word._write_up(Odd(), None, 0.05, "id") == []
