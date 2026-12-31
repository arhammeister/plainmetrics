"""Questionnaire helpers added in 0.5.0: pm.questionnaire (method -> questionnaire) and
pm.read_questionnaire (questionnaire or answers -> methods).

Sample sizes are checked against published tables:
- inverse square root method: Hair, Hult, Ringle & Sarstedt (2022), A Primer on PLS-SEM, 3rd ed.,
  Exhibit 1.7 (619, 155, 69, 39, 25 at 5%; 251 at 1% and 113 at 10% for p_min 0.11-0.20);
- regression, moderation, ANOVA: G*Power 3.1 (Faul et al., 2009) a priori results
  (f2 = 0.15: 68 for 2 predictors, 77 for 3, 85 for 4, 92 for 5, 98 for 6; R2-increase test of 1 of 3
  predictors: 55 for f2 = 0.15 and 395 for f2 = 0.02; one-way ANOVA f = 0.25: 159 for 3 groups,
  180 for 4);
- t-test and correlation: Cohen (1988), Tables 2.4.1 (64 per group, d = 0.5) and 3.4.1 (85, r = 0.3);
- free parameters of a CFA: lavaan reports 21 for the Holzinger-Swineford three-factor model (and so
  does pm.cfa).
"""

from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest

import plainmetrics as pm
from plainmetrics import _questionnaire_items as lib
from plainmetrics.easy import DataProblem
from plainmetrics.questionnaire import (
    TECHNIQUES,
    _free_parameters,
    inverse_square_root,
    technique_key,
)
from plainmetrics.questionnaire_read import _CODE, _likert_map

# ---------------------------------------------------------------------------------------------------
# The item library
# ---------------------------------------------------------------------------------------------------


def test_library_is_complete_and_consistent():
    codes = [c.code for c in lib.CONSTRUCTS]
    assert len(codes) == len(set(codes))
    assert len(lib.CONSTRUCTS) >= 30
    for con in lib.CONSTRUCTS:
        assert len(con.items) == 5
        assert con.kind in lib.TARGETS
        for en, idn in (*con.items, con.reverse):
            assert en and idn and en != idn
            filled_en = lib.fill(en, "this shop")
            filled_id = lib.fill(idn, "toko ini")
            assert "{" not in filled_en and "{" not in filled_id
            assert filled_en[0].isupper() and filled_id[0].isupper()
        # The cite (Author, year) names the first author and year of the full reference.
        first_author = con.cite.split(",")[0].split(" &")[0].split(" et al.")[0]
        year = con.cite.rsplit(",", 1)[1].strip()
        assert con.source.startswith(first_author) and f"({year})" in con.source


def test_no_alias_points_at_two_constructs():
    seen: dict[str, str] = {}
    for con in lib.CONSTRUCTS:
        for word in {lib._norm(w) for w in (con.key, con.name[0], con.name[1], *con.aliases)}:
            assert seen.setdefault(word, con.key) == con.key, word


def test_every_statement_is_written_once():
    texts = [en for con in lib.CONSTRUCTS for en, _ in (*con.items, con.reverse)]
    assert len(texts) == len(set(texts))


@pytest.mark.parametrize(
    "published",
    [
        # Wording of well-known published items: the library must never contain it.
        "would improve my job performance",
        "i would find the system useful",
        "can be counted on to do what is right",
        "i feel i am being paid a fair amount",
        "i can quickly recall the symbol or logo",
        "at my work, i feel bursting with energy",
        "i would be very happy to spend the rest of my career",
        "performs the service right the first time",
        "employees are always willing to help",
        "i think a lot about leaving",
        "i intend to use the system in the next",
    ],
)
def test_items_are_not_copied_from_published_scales(published):
    all_text = " ".join(
        lib.fill(t, "the system").lower() for c in lib.CONSTRUCTS for p in (*c.items, c.reverse) for t in p
    )
    assert published not in all_text


def test_find_matches_english_and_indonesian_names():
    assert lib.find("Kepercayaan").key == "trust"
    assert lib.find("harga").key == "price_fairness"
    assert lib.find("KUALITAS-LAYANAN").key == "service_quality"
    assert lib.find("loyalitas pelanggan").key == "loyalty"
    assert lib.find("something new") is None


# ---------------------------------------------------------------------------------------------------
# Method names
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "key"),
    [
        ("PLS-SEM", "pls_sem"),
        ("SmartPLS", "pls_sem"),
        ("sem-pls", "pls_sem"),
        ("AMOS", "sem"),
        ("regresi linier berganda", "regression"),
        ("Uji t", "ttest"),
        ("t-test", "ttest"),
        ("one-way ANOVA", "anova"),
        ("Uji Validitas dan Reliabilitas", "reliability"),
        ("logistic regression", "logistic"),
        ("mediasi", "mediation"),
        ("CFA", "cfa"),
    ],
)
def test_technique_names(typed, key):
    assert technique_key(typed) == key


def test_unknown_technique_explains_the_choices():
    with pytest.raises(DataProblem, match="pls_sem"):
        technique_key("neural network")
    with pytest.raises(DataProblem, match="Did you mean 'anova'"):
        technique_key("anovaa")
    with pytest.raises(DataProblem):
        technique_key(3)


# ---------------------------------------------------------------------------------------------------
# Sample sizes against published values
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("p_min", "n"), [(0.1, 619), (0.2, 155), (0.3, 69), (0.4, 39), (0.5, 25)])
def test_inverse_square_root_matches_hair_et_al(p_min, n):
    assert inverse_square_root(p_min) == n


def test_inverse_square_root_other_levels():
    assert inverse_square_root(0.2, alpha=0.01) == 251
    assert inverse_square_root(0.2, alpha=0.1) == 113
    with pytest.raises(DataProblem):
        inverse_square_root(0.2, alpha=0.2)
    with pytest.raises(DataProblem):
        inverse_square_root(1.5)


def test_pls_sem_sample_size():
    plan = pm.questionnaire("pls_sem", ["service quality", "price", "satisfaction", "loyalty"])
    assert plan.sample_size == 155
    table = plan.sample_size_table()
    assert list(table["n"]) == [155, 77, 30]  # 3 arrows point at loyalty -> 77 (G*Power, f2 = 0.15)
    assert pm.questionnaire("pls_sem", "trust, loyalty", effect=0.1).sample_size == 619


@pytest.mark.parametrize(("constructs", "n"), [(3, 68), (5, 85), (6, 92), (7, 98)])
def test_regression_sample_size_matches_gpower(constructs, n):
    names = [c.key for c in lib.CONSTRUCTS[:constructs]]
    plan = pm.questionnaire("regression", names)
    assert plan.rules[0].n == n
    assert plan.rules[1].n == 50 + 8 * (constructs - 1)  # Green (1991)
    assert plan.sample_size == max(n, 50 + 8 * (constructs - 1))


def test_moderation_sample_size_matches_gpower():
    plan = pm.questionnaire("moderation", "trust, price, loyalty")
    assert [r.n for r in plan.rules] == [55, 395]
    assert plan.sample_size == 55


def test_group_and_correlation_sample_sizes():
    assert pm.questionnaire("ttest", "satisfaction").sample_size == 128
    assert pm.questionnaire("anova", "satisfaction").sample_size == 159
    assert pm.questionnaire("anova", "satisfaction", groups=4).sample_size == 180
    assert pm.questionnaire("correlation", "trust, loyalty").sample_size == 85


def test_cfa_parameters_match_lavaan_and_pm_cfa():
    plan = pm.questionnaire("cfa", "trust, satisfaction, loyalty", items=3)
    assert _free_parameters(plan.constructs) == 21
    fit = pm.cfa("v =~ x1 + x2 + x3\nt =~ x4 + x5 + x6\ns =~ x7 + x8 + x9", pm.datasets.holzinger())
    assert int(fit.fit_measures["npar"]) == 21
    assert plan.sample_size == 210  # max(200, 10 x 21)
    assert pm.questionnaire("sem", "trust, satisfaction, loyalty").sample_size == 270


def test_efa_logistic_reliability_sample_sizes():
    assert pm.questionnaire("efa", "trust, loyalty").sample_size == 100  # 10 statements: max(100, 50)
    assert pm.questionnaire("efa", "trust, loyalty, satisfaction, price, value").sample_size == 125
    assert pm.questionnaire("logistic", "trust, price, purchase intention").sample_size == 40  # Peduzzi
    assert pm.questionnaire("logistic", "trust, price, purchase intention", effect=0.2).sample_size == 100
    assert pm.questionnaire("reliability", "trust").sample_size == 30
    with pytest.raises(DataProblem, match="rarer answer"):
        pm.questionnaire("logistic", "trust, loyalty", effect=0.7)


# ---------------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------------


def test_items_use_the_target_and_codes():
    plan = pm.questionnaire(
        "regression", "price, trust, loyalty", target=("this coffee shop", "kedai kopi ini")
    )
    first = plan.items[0]
    assert (first.code, first.en, first.idn) == (
        "PRI1",
        "The prices at this coffee shop are fair.",
        "Harga di kedai kopi ini wajar.",
    )
    assert [c.code for c in plan.constructs] == ["PRI", "TRU", "LOY"]
    assert all(len(c.items) == 4 for c in plan.constructs)
    assert plan.paths == {"loyalty": ["price", "trust"]}
    assert plan.constructs[2].role[0] == "outcome (Y)"


def test_behaviour_target_and_default_targets():
    plan = pm.questionnaire(
        "regression", "attitude, subjective norm, perceived usefulness", behavior="buying organic food"
    )
    assert plan.items[0].en == "For me, buying organic food is a good idea."
    assert plan.constructs[2].items[0].en == "This app saves me time in my daily tasks."
    org = pm.questionnaire("regression", "job satisfaction, turnover intention")
    assert org.items[0].en == "I enjoy the work I do at my organization."
    assert [q.code for q in org.questions] == ["age_group", "gender", "tenure"]


def test_reverse_items_and_codebook():
    plan = pm.questionnaire("pls_sem", "trust, loyalty", reverse=True, items=3, scale_points=7)
    rev = [i for i in plan.items if i.reverse]
    assert [i.code for i in rev] == ["TRU4_R", "LOY4_R"]
    book = plan.codebook()
    assert "8 - answer" in book.set_index("variable").loc["TRU4_R", "note"]
    assert book.set_index("variable").loc["TRU1", "coding"].startswith("1 = Strongly disagree")
    assert "7 = Strongly agree" in book.set_index("variable").loc["TRU1", "coding"]
    assert 'data["TRU4_R"] = 8 - data["TRU4_R"]' in plan.code
    assert book.iloc[-1]["variable"] == "(empty)"
    assert book.set_index("variable").loc["gender", "coding"].startswith("1 = Female")


def test_unknown_construct_gets_placeholders_and_a_note():
    plan = pm.questionnaire("regression", "trust, green innovation climate")
    assert plan.unknown == ["green innovation climate"]
    assert plan.items[-1].en.startswith("[Write statement 4 for green innovation climate")
    assert plan.constructs[1].code == "GIC"
    assert any("No sample statements" in n[0] for n in plan.notes)
    rev = pm.questionnaire("regression", "trust, kindness", reverse=True)
    assert rev.items[-1].reverse and "reverse-worded" in rev.items[-1].en


def test_paths_and_roles():
    plan = pm.questionnaire(
        "pls_sem",
        ["service quality", "price", "satisfaction", "loyalty"],
        paths={"satisfaction": ["service quality", "price"], "loyalty": "satisfaction"},
    )
    assert plan.paths == {"satisfaction": ["service_quality", "price"], "loyalty": ["satisfaction"]}
    roles = {c.ident: c.role[0] for c in plan.constructs}
    assert roles == {
        "service_quality": "predictor (X)",
        "price": "predictor (X)",
        "satisfaction": "mediator (M)",
        "loyalty": "outcome (Y)",
    }
    assert plan.sample_size == 155
    out = pm.questionnaire("regression", "trust, loyalty, price", outcome="loyalty")
    assert out.paths == {"loyalty": ["trust", "price"]}
    med = pm.questionnaire("mediation", "service quality, satisfaction, trust, loyalty")
    assert med.paths["loyalty"] == ["service_quality", "satisfaction", "trust"]
    assert [c.role[0] for c in med.constructs][1:3] == ["mediator (M)", "mediator (M)"]


def test_plan_errors_are_helpful():
    with pytest.raises(DataProblem, match="Did you mean 'price'"):
        pm.questionnaire("pls_sem", "trust, price, loyalty", paths={"loyalty": ["prise"]})
    with pytest.raises(DataProblem, match="cannot explain itself"):
        pm.questionnaire("sem", "trust, loyalty", paths={"loyalty": ["loyalty"]})
    with pytest.raises(DataProblem, match="paths= is for"):
        pm.questionnaire("regression", "trust, loyalty", paths={"loyalty": ["trust"]})
    with pytest.raises(DataProblem, match="at least two"):
        pm.questionnaire("regression", "trust")
    with pytest.raises(DataProblem, match="at least three"):
        pm.questionnaire("mediation", "trust, loyalty")
    with pytest.raises(DataProblem, match="exactly three"):
        pm.questionnaire("moderation", "trust, loyalty")
    with pytest.raises(DataProblem, match="at least two"):
        pm.questionnaire("correlation", "trust")
    with pytest.raises(DataProblem, match="listed twice"):
        pm.questionnaire("regression", "trust, Trust")
    with pytest.raises(DataProblem, match="List the constructs"):
        pm.questionnaire("regression", [])
    with pytest.raises(DataProblem, match="List the constructs"):
        pm.questionnaire("regression", 5)  # type: ignore[arg-type]
    with pytest.raises(DataProblem, match="at most"):
        pm.questionnaire("regression", [f"c{i}" for i in range(16)])
    with pytest.raises(DataProblem, match="3, 4 or 5"):
        pm.questionnaire("regression", "trust, loyalty", items=2)
    with pytest.raises(DataProblem, match="4, 5, 6 or 7"):
        pm.questionnaire("regression", "trust, loyalty", scale_points=10)
    with pytest.raises(DataProblem, match="between 2 and 10"):
        pm.questionnaire("anova", "trust", groups=1)
    with pytest.raises(DataProblem, match="above 0"):
        pm.questionnaire("regression", "trust, loyalty", effect=-1)
    with pytest.raises(DataProblem, match="target"):
        pm.questionnaire("regression", "trust, loyalty", target=3)  # type: ignore[arg-type]


def test_group_and_logistic_questions():
    anova = pm.questionnaire("anova", "satisfaction", groups=3, demographics=False)
    assert [q.code for q in anova.questions] == ["group"]
    assert len(anova.questions[0].options) == 3
    logit = pm.questionnaire("logistic", "trust, price, purchase intention")
    assert [c.ident for c in logit.constructs] == ["trust", "price"]
    assert logit.questions[-1].code == "purchase_intention_yes"
    assert logit.questions[-1].kind == "yes_no"


def test_texts_in_both_languages():
    plan = pm.questionnaire("pls_sem", "kepercayaan, loyalitas", target=("this shop", "toko ini"))
    en, idn = plan.explain(language="en"), plan.explain(language="id")
    assert "Sample size" in en and "Ukuran sampel" in idn
    assert "Saya yakin toko ini jujur kepada saya." in idn
    assert "Morgan, R. M., & Hunt" in en
    assert "Questionnaire plan" in plan.summary() and "Coding" not in plan.summary()
    assert plan.to_markdown().startswith("### Questionnaire plan")
    html = plan._repr_html_()
    assert html.startswith("<div>") and "<li>" in html
    assert plan.scale_labels("id")[0] == "Sangat tidak setuju"
    assert list(plan.items_table("id").columns) == ["construct", "code", "statement", "reverse"]
    pm.language("both")
    try:
        text = str(plan)
        assert "English" in text and "Bahasa Indonesia" in text and "Ukuran sampel" in text
    finally:
        pm.language("en")


def test_html_is_escaped():
    plan = pm.questionnaire("regression", "trust, <b>loyalty</b>")
    assert "<b>" not in plan._repr_html_()


# ---------------------------------------------------------------------------------------------------
# Practice answers and the code to run later
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("technique", "constructs", "options"),
    [
        ("pls_sem", ["service quality", "price", "satisfaction", "loyalty"], {"reverse": True}),
        ("sem", "trust, satisfaction, loyalty", {}),
        ("cfa", "trust, satisfaction, loyalty", {}),
        ("efa", "trust, satisfaction", {}),
        ("regression", "price, trust, loyalty", {}),
        ("mediation", "service quality, satisfaction, loyalty", {}),
        ("moderation", "trust, price, loyalty", {}),
        ("ttest", "satisfaction, loyalty", {}),
        ("anova", "job satisfaction, work stress", {"groups": 4}),
        ("correlation", "job satisfaction, work stress", {}),
        ("logistic", "trust, price, purchase intention", {}),
        ("reliability", "trust, my own idea", {}),
    ],
)
def test_generated_code_runs_on_practice_data(technique, constructs, options):
    plan = pm.questionnaire(technique, constructs, **options)
    data = plan.practice_data(250)
    assert len(data) == 250
    body = plan._body().replace('result.save_word("chapter4_results.docx")', "pass")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(body, {"pm": pm, "data": data})  # noqa: S102 - the package's own generated code
    assert plan.code.startswith("import plainmetrics as pm")


def test_practice_data_is_reproducible_and_realistic():
    plan = pm.questionnaire("pls_sem", "trust, satisfaction, loyalty", reverse=True)
    a, b = plan.practice_data(300), plan.practice_data(300)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(plan.practice_data(300, seed=1))
    assert len(plan.practice_data()) == plan.sample_size
    items = [i.code for i in plan.items]
    assert a[items].isin(range(1, 6)).all().all()
    # Statements of one construct agree; the reverse-worded one goes the other way.
    assert a["TRU1"].corr(a["TRU2"]) > 0.3
    assert a["TRU1"].corr(a["TRU5_R"]) < -0.3
    with pytest.raises(DataProblem):
        plan.practice_data(5)


# ---------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["en", "id", "both"])
def test_word_file_round_trip(tmp_path, language):
    pytest.importorskip("docx")
    plan = pm.questionnaire(
        "logistic",
        ["service quality", "price", "purchase intention"],
        reverse=True,
        target="this coffee shop",
    )
    path = plan.save_word(tmp_path / "q.docx", language=language)
    assert path.exists()
    reading = pm.read_questionnaire(path)
    assert reading.kind == "form" and reading.n == 0
    names = (
        ("kualitas_layanan", "kewajaran_harga") if language == "id" else ("service_quality", "price_fairness")
    )
    assert reading.constructs == {
        names[0]: ["SQ1", "SQ2", "SQ3", "SQ4", "SQ5_R"],
        names[1]: ["PRI1", "PRI2", "PRI3", "PRI4", "PRI5_R"],
    }
    kinds = dict(zip(reading.questions["column"], reading.questions["kind"], strict=True))
    assert kinds["age_group"] == "category" and kinds["purchase_intention_yes"] == "yes_no"
    assert reading.questions.set_index("column").loc["SQ5_R", "reverse"]
    assert all(not o.ready for o in reading.options)
    import docx

    text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    if language != "en":
        assert "Responden yang terhormat" in text
    with_plan = pm.read_questionnaire(path, plan=plan)
    assert with_plan.constructs == {
        "service_quality": ["SQ1", "SQ2", "SQ3", "SQ4", "SQ5_R"],
        "price": ["PRI1", "PRI2", "PRI3", "PRI4", "PRI5_R"],
    }


def test_sheet_and_csv(tmp_path):
    pytest.importorskip("openpyxl")
    plan = pm.questionnaire("regression", "trust, loyalty", target=("this shop", "toko ini"))
    xlsx = plan.save_sheet(tmp_path / "q.xlsx")
    sheets = pd.read_excel(xlsx, sheet_name=None)
    assert list(sheets) == ["Google Forms", "Codebook", "Sample size"]
    form = sheets["Google Forms"]
    assert form.loc[form["code"] == "TRU1", "google_forms_type"].iloc[0].startswith("Multiple choice grid")
    csv = plan.save_sheet(tmp_path / "q.csv", language="id")
    back = pd.read_csv(csv, encoding="utf-8-sig")
    assert "Saya yakin toko ini jujur kepada saya." in set(back["question"])


def test_save_checks_the_file_name(tmp_path):
    plan = pm.questionnaire("regression", "trust, loyalty")
    with pytest.raises(DataProblem, match=".docx"):
        plan.save_word(tmp_path / "q.pdf")
    with pytest.raises(DataProblem, match="does not exist"):
        plan.save_word(tmp_path / "missing" / "q.docx")
    folder = tmp_path / "folder.docx"
    folder.mkdir()
    with pytest.raises(DataProblem, match="folder"):
        plan.save_word(folder)
    with pytest.raises(DataProblem, match="quotes"):
        plan.save_sheet(3)  # type: ignore[arg-type]
    with pytest.raises(DataProblem, match="language"):
        plan.save_sheet(tmp_path / "q.csv", language="fr")


def test_apps_script_escapes_everything():
    plan = pm.questionnaire("regression", "trust, loyalty", target='the "best" shop</script>\nalert(1)')
    script = plan.apps_script(language="both")
    assert "FormApp.create" in script and "addGridItem" in script and "setCollectEmail(false)" in script
    assert '\\"best\\"' in script and "\\nalert(1)" in script
    assert "\nalert(1)" not in script
    node = shutil.which("node")
    if node:
        # The script must be valid JavaScript.
        result = subprocess.run(  # noqa: S603 - fixed program, our own script on stdin
            [node, "--check", "-"], input=script, capture_output=True, text=True, timeout=60, check=False
        )
        assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------------------------------
# Reading answers
# ---------------------------------------------------------------------------------------------------


def _google_forms_export(n: int = 120) -> tuple[pd.DataFrame, object]:
    plan = pm.questionnaire(
        "regression", ["service quality", "price", "loyalty"], target=("this coffee shop", "kedai kopi ini")
    )
    data = plan.practice_data(n)
    words = dict(
        enumerate(["Sangat tidak setuju", "Tidak setuju", "Netral", "Setuju", "Sangat setuju"], start=1)
    )
    gf = pd.DataFrame(
        {
            "Cap waktu": pd.date_range("2027-01-01", periods=n, freq="h").strftime("%d/%m/%Y %H:%M:%S"),
            "Alamat email": [f"user{i}@example.com" for i in range(n)],
            "Berapa usia Anda?": data["age_group"],
        }
    )
    for con in plan.constructs:
        for item in con.items:
            gf[f"{con.known.name[1]} [{item.idn}]"] = data[item.code].map(words)
    gf["Apakah Anda punya kartu member?"] = np.where(np.arange(n) % 3 == 0, "Ya", "Tidak")
    gf["Saran Anda"] = [f"saran nomor {i} tentang kopi dan pelayanan di kedai" for i in range(n)]
    gf["Menu favorit (pilih semua)"] = np.where(np.arange(n) % 2 == 0, "Kopi susu, Teh", "Kopi hitam")
    return gf, plan


def test_reads_a_google_forms_export_in_indonesian():
    gf, plan = _google_forms_export()
    reading = pm.read_questionnaire(gf)
    kinds = dict(zip(reading.questions["question"], reading.questions["kind"], strict=True))
    assert kinds["Cap waktu"] == "timestamp"
    assert kinds["Alamat email"] == "personal"
    assert kinds["Berapa usia Anda?"] == "category"
    assert kinds["Apakah Anda punya kartu member?"] == "yes_no"
    assert kinds["Saran Anda"] == "open_text"
    assert kinds["Menu favorit (pilih semua)"] == "multi_select"
    assert sorted(reading.constructs) == ["kewajaran_harga", "kualitas_layanan", "loyalitas"]
    assert reading.constructs["loyalitas"] == ["loyalitas_1", "loyalitas_2", "loyalitas_3", "loyalitas_4"]
    # Scale words became the same numbers as the practice answers.
    original = plan.practice_data(120)["LOY1"].to_numpy()
    assert (reading.data["loyalitas_1"].to_numpy() == original).all()
    assert reading.data["apakah_anda_punya_kartu_member"].iloc[0] == 1.0
    keys = [o.key for o in reading.options]
    assert keys[:2] == ["reliability", "pls_sem"]
    assert "logistic:apakah_anda_punya_kartu_member" in keys
    assert not next(o for o in reading.options if o.key == "pls_sem").ready  # 120 < 155
    missing = " ".join(m[0] for m in reading.missing)
    assert "alamat_email" in missing and "open answers" in missing
    # With the plan, columns get the plan's codes and constructs.
    matched = pm.read_questionnaire(gf, plan=plan)
    assert matched.constructs == {
        "service_quality": ["SQ1", "SQ2", "SQ3", "SQ4"],
        "price": ["PRI1", "PRI2", "PRI3", "PRI4"],
        "loyalty": ["LOY1", "LOY2", "LOY3", "LOY4"],
    }
    pd.testing.assert_series_equal(
        matched.data["LOY1"], plan.practice_data(120)["LOY1"], check_dtype=False, check_names=False
    )


def test_reading_code_runs():
    gf, plan = _google_forms_export(200)
    reading = pm.read_questionnaire(gf, plan=plan)
    data = reading.scores()
    assert {"service_quality", "price", "loyalty"} <= set(data.columns)
    code = reading.code.split("data = reading.scores()", 1)[1]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code.replace("pm.pls_sem(data,", "pm.pls_sem(data, bootstrap=200,"), {"pm": pm, "data": data})  # noqa: S102
        eval(reading.which_method_code(), {"pm": pm})  # noqa: S307 - our own generated call


def test_scale_words_numbers_and_seven_points():
    seven = pd.Series(["Agak setuju", "Sangat setuju", "Netral", "Agak tidak setuju", None])
    mapped, points = _likert_map(seven)
    assert points == 7 and list(mapped.iloc[:4]) == [5, 7, 4, 3] and pd.isna(mapped.iloc[4])
    lead = pd.Series(["4 - Agree", "5 - Strongly agree", "1 - Strongly disagree"])
    mapped, points = _likert_map(lead)
    assert list(mapped) == [4, 5, 1] and points == 5
    english = pd.Series(["Strongly agree", "Agree", "Neutral", "Disagree"])
    assert list(_likert_map(english)[0]) == [5, 4, 3, 2]
    assert _likert_map(pd.Series(["red", "blue"]))[0] is None
    assert _likert_map(pd.Series([None, None], dtype=object))[0] is None


def test_code_names():
    assert _CODE.match("sq1").group("stem") == "sq"
    assert _CODE.match("x1_2").group("stem") == "x1"
    assert _CODE.match("tru5_r").group("rev") == "_r"
    assert _CODE.match("a" * 5000) is None  # no slow backtracking on long names


def test_generic_names_suggest_efa_and_ranking_and_numbers():
    rng = np.random.default_rng(3)
    n = 150
    f = rng.normal(size=n)
    frame = pd.DataFrame(
        {f"Q{i}": np.clip(np.round(3 + f + rng.normal(size=n)), 1, 5).astype(int) for i in range(1, 8)}
    )
    ranks = np.array([rng.permutation([1, 2, 3]) for _ in range(n)])
    for j, name in enumerate(["rank_a1", "rank_a2", "rank_a3"]):
        frame[name] = ranks[:, j]
    frame["income"] = rng.normal(5000, 900, n)
    frame["spending"] = frame["income"] * 0.3 + rng.normal(0, 100, n)
    frame["gender"] = rng.choice(["F", "M"], n)
    reading = pm.read_questionnaire(frame)
    assert reading.constructs == {}
    keys = [o.key for o in reading.options]
    assert "efa" in keys and "friedman" in keys and "regression_numbers" in keys and "ttest:gender" in keys
    assert set(reading.questions.loc[reading.questions["kind"] == "ranking", "column"]) == {
        "rank_a1",
        "rank_a2",
        "rank_a3",
    }
    with contextlib.redirect_stdout(io.StringIO()):
        exec(reading.code.split("data = reading.scores()", 1)[1], {"pm": pm, "data": reading.scores()})  # noqa: S102
    assert reading.which_method_code() == "pm.which_method(ask=True)"


def test_reverse_worded_items_are_found_and_flipped():
    plan = pm.questionnaire("regression", "trust, loyalty", reverse=True)
    data = plan.practice_data(200)
    marked = pm.read_questionnaire(data)
    assert not any("goes against" in m[0] for m in marked.missing)
    flipped = marked.scores()
    assert flipped["TRU5_R"].corr(flipped["TRU1"]) > 0.3
    assert marked.scores(flip=False)["TRU5_R"].corr(data["TRU1"]) < 0
    unmarked = pm.read_questionnaire(data.rename(columns={"TRU5_R": "TRU5"}))
    assert any("TRU5 goes against" in m[0] for m in unmarked.missing)
    # Flagged reverse-worded but already flipped: also flagged.
    already = data.copy()
    already["TRU5_R"] = 6 - already["TRU5_R"]
    assert any("still goes against" in m[0] for m in pm.read_questionnaire(already).missing)


def test_other_reading_notes():
    plan = pm.questionnaire("regression", "trust, loyalty")
    data = plan.practice_data(100).astype({"TRU1": float})
    data.loc[:20, "TRU1"] = np.nan
    data["one_item"] = data["LOY1"]
    data["single1"] = data["LOY2"]
    data["empty"] = np.nan
    reading = pm.read_questionnaire(data.drop(columns=["age_group", "gender", "frequency"]))
    notes = " ".join(m[0] for m in reading.missing)
    assert "More than 10%" in notes and "No question splits people" in notes
    assert "['single']" in notes  # one statement only
    assert reading.questions.set_index("column").loc["empty", "kind"] == "empty"
    assert "yes" not in reading.questions["kind"].tolist()
    zero_one = pm.read_questionnaire(pd.DataFrame({"bought": [0, 1] * 20, "score": np.arange(40) * 1.5}))
    assert zero_one.questions["kind"].tolist() == ["yes_no", "number"]


def test_reading_texts():
    reading = pm.read_questionnaire(pm.questionnaire("regression", "trust, loyalty").practice_data(80))
    assert "Methods that fit" in reading.explain() and "Metode yang cocok" in reading.explain(language="id")
    assert "Each question" not in reading.summary()
    assert reading.to_markdown().startswith("### Questionnaire reading")
    assert "<li>" in reading._repr_html_()
    assert str(reading) == reading.explain()
    nothing = pm.read_questionnaire(
        pd.DataFrame({"comment": [f"long free text answer number {i}" for i in range(30)]})
    )
    assert "No method fits yet" in nothing.explain()


# ---------------------------------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------------------------------


def test_reads_csv_and_excel_files(tmp_path):
    gf, _ = _google_forms_export(60)
    csv = tmp_path / "answers.csv"
    gf.to_csv(csv, index=False)
    assert sorted(pm.read_questionnaire(csv).constructs) == [
        "kewajaran_harga",
        "kualitas_layanan",
        "loyalitas",
    ]
    pytest.importorskip("openpyxl")
    xlsx = tmp_path / "answers.xlsx"
    gf.to_excel(xlsx, index=False)
    reading = pm.read_questionnaire(xlsx)
    assert reading.n == 60 and reading.source == "answers.xlsx"
    with pytest.raises(DataProblem, match="not found"):
        pm.read_questionnaire(tmp_path / "answer.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("a,b\n,\n", encoding="utf-8")
    with pytest.raises(DataProblem, match="no answers"):
        pm.read_questionnaire(empty)
    with pytest.raises(DataProblem, match="quotes"):
        pm.read_questionnaire(3)  # type: ignore[arg-type]


def test_reads_a_handmade_word_questionnaire(tmp_path):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_heading("Kuesioner penelitian", level=0)
    doc.add_paragraph("1. Jenis kelamin")
    doc.add_paragraph("a. Laki-laki")
    doc.add_paragraph("b. Perempuan")
    doc.add_paragraph("2. Apakah Anda pernah membeli secara online?")
    doc.add_paragraph("( ) Ya")
    doc.add_paragraph("( ) Tidak")
    doc.add_paragraph("3. Apa saran Anda untuk toko ini?")
    doc.add_heading("Bagian B: Kepuasan", level=1)
    table = doc.add_table(rows=1, cols=7)
    for cell, text in zip(
        table.rows[0].cells, ["No", "Pernyataan", "STS", "TS", "N", "S", "SS"], strict=True
    ):
        cell.text = text
    for i in range(1, 4):
        row = table.add_row().cells
        row[0].text = f"KP{i}"
        row[1].text = f"Saya puas dengan pelayanan toko ini nomor {i}."
    path = tmp_path / "kuesioner.docx"
    doc.save(str(path))
    reading = pm.read_questionnaire(path)
    assert reading.constructs == {"kepuasan": ["KP1", "KP2", "KP3"]}
    kinds = reading.questions["kind"].tolist()
    assert kinds[:3] == ["category", "yes_no", "open_text"]
    assert "reliability" in [o.key for o in reading.options]


def test_word_file_safety(tmp_path):
    pytest.importorskip("docx")
    fake = tmp_path / "fake.docx"
    fake.write_bytes(b"not a zip file at all")
    with pytest.raises(DataProblem, match="not a Word"):
        pm.read_questionnaire(fake)
    bomb = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "0" * (20 * 1024 * 1024))
    with pytest.raises(DataProblem, match="unpacks to far more"):
        pm.read_questionnaire(bomb)
    broken = tmp_path / "broken.docx"
    with zipfile.ZipFile(broken, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(DataProblem, match="could not be read"):
        pm.read_questionnaire(broken)
    import docx

    blank = tmp_path / "blank.docx"
    d = docx.Document()
    d.add_paragraph("Just a letter with no questions in it")
    d.save(str(blank))
    with pytest.raises(DataProblem, match="No questions were found"):
        pm.read_questionnaire(blank)


def test_entities_in_a_word_file_are_not_expanded(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "q.docx"
    d = docx.Document()
    d.add_paragraph("1. Question one?")
    d.save(str(path))
    # Add an XML entity to the document: it must not be resolved (no file read, no expansion).
    with zipfile.ZipFile(path) as z:
        parts = {i.filename: z.read(i.filename) for i in z.infolist()}
    xml = parts["word/document.xml"].decode("utf-8")
    xml = xml.replace('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', "", 1)
    xml = '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>' + xml
    xml = xml.replace("Question one?", "Question &x; one?")
    parts["word/document.xml"] = xml.encode("utf-8")
    evil = tmp_path / "evil.docx"
    with zipfile.ZipFile(evil, "w") as z:
        for name, data in parts.items():
            z.writestr(name, data)
    try:
        reading = pm.read_questionnaire(evil)
    except DataProblem:
        return  # refusing the file is fine too
    assert "root:" not in " ".join(reading.questions["question"])


def test_every_technique_has_a_name():
    assert set(TECHNIQUES) == {
        "pls_sem", "sem", "cfa", "efa", "regression", "mediation", "moderation",
        "ttest", "anova", "correlation", "logistic", "reliability",
    }  # fmt: skip


def test_coffee_shop_dataset():
    data = pm.datasets.load("coffee_shop")
    assert data.shape == (210, 21)
    kinds = pm.read_questionnaire(data).questions.set_index("column")["kind"]
    assert kinds["respondent"] == "id" and kinds["member"] == "yes_no"
    assert "SYNTHETIC" in pm.datasets.describe("coffee_shop")
    assert data[[f"SQ{i}" for i in range(1, 5)]].isin(range(1, 6)).all().all()
