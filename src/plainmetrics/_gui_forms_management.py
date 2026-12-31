"""Forms for the no-code app: Management & marketing research. Most used first."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_parts import (
    ALPHA,
    GROUPS,
    ITEMS,
    NUMBER,
    PREDICTORS,
    choice,
    column,
    columns,
    flag,
    integer,
    number,
    scales,
)
from ._gui_registry import Field, Form, call_form, register, text

M = "management"

_MODEL_HELP = text(
    "One line per construct: trust =~ t1 + t2 + t3. Paths: loyalty ~ trust + price.",
    "Satu baris per konstruk: percaya =~ p1 + p2 + p3. Jalur: loyal ~ percaya + harga.",
)
_SCALES_HELP = text(
    "One line per scale, a colon, then its items: trust: t1, t2, t3",
    "Satu baris per skala, titik dua, lalu itemnya: percaya: p1, p2, p3",
)


def _reliability(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from .scales import reliability

    reverse = values.get("reverse") or None
    low, high = values.get("lowest"), values.get("highest")
    scale_range = (low, high) if low is not None and high is not None else None
    return reliability(data, scales(values["scales"]), reverse=reverse, scale_range=scale_range)


def _reliability_code(values: dict[str, Any]) -> str:
    extra = ""
    if values.get("reverse"):
        extra += f", reverse={values['reverse']!r}"
    if values.get("lowest") is not None and values.get("highest") is not None:
        extra += f", scale_range=({values['lowest']:g}, {values['highest']:g})"
    return f"pm.reliability(data, scales={scales(values['scales'])!r}{extra})"


register(
    Form(
        key="management.reliability",
        module=M,
        title=text(
            "Questionnaire reliability and validity (alpha, CR, AVE, HTMT)",
            "Reliabilitas dan validitas kuesioner (alpha, CR, AVE, HTMT)",
        ),
        summary=text(
            "Are your scales consistent, and do they measure different things?",
            "Apakah skala Anda konsisten, dan apakah mengukur hal yang berbeda?",
        ),
        fields=(
            Field(
                "scales", "textarea", text("Scales and their items", "Skala dan itemnya"), help=_SCALES_HELP
            ),
            columns(
                "reverse",
                "Negatively worded items (reverse-coded)",
                "Item negatif (dibalik)",
                NUMBER,
                required=False,
            ),
            number(
                "lowest", "Lowest answer (for reversing, e.g. 1)", "Jawaban terendah (untuk membalik, mis. 1)"
            ),
            number("highest", "Highest answer (e.g. 5)", "Jawaban tertinggi (mis. 5)"),
        ),
        run=_reliability,
        code=_reliability_code,
        order=10,
        keywords=("cronbach", "alpha", "reliabilitas", "validitas", "ave", "htmt", "composite"),
    )
)

register(
    call_form(
        key="management.cronbach_alpha",
        module=M,
        function="cronbach_alpha",
        title=text("Cronbach's alpha of one scale", "Alpha Cronbach satu skala"),
        summary=text(
            "Do the items of one scale agree with each other?", "Apakah item satu skala saling konsisten?"
        ),
        fields=[columns("items", "Items of the scale", "Item skala", ITEMS, send_as="frame")],
        data_arg=None,
        order=11,
        keywords=("cronbach", "alpha", "reliabilitas"),
    )
)

_ITEMS = columns("data", "Questionnaire items", "Item kuesioner", ITEMS, send_as="frame")

register(
    call_form(
        key="management.efa",
        module=M,
        function="efa",
        title=text("Exploratory factor analysis (EFA)", "Analisis faktor eksploratori (EFA)"),
        summary=text(
            "Which items group together into factors?", "Item mana yang mengelompok menjadi faktor?"
        ),
        fields=[
            _ITEMS,
            integer(
                "n_factors",
                "Number of factors (empty: suggested for you)",
                "Jumlah faktor (kosong: disarankan)",
                minimum=1,
            ),
            choice(
                "rotation",
                "Rotation",
                "Rotasi",
                [
                    (
                        "oblimin",
                        "Oblimin (factors may correlate, usual)",
                        "Oblimin (faktor boleh berkorelasi, umum)",
                    ),
                    ("varimax", "Varimax (factors kept apart)", "Varimax (faktor dipisahkan)"),
                    ("promax", "Promax", "Promax"),
                ],
            ),
        ],
        data_arg=None,
        order=20,
        keywords=("factor", "faktor", "efa", "loading"),
    )
)

register(
    call_form(
        key="management.kmo",
        module=M,
        function="kmo",
        title=text(
            "KMO: are the items suited to factor analysis?", "KMO: apakah item cocok untuk analisis faktor?"
        ),
        summary=text("The check before an EFA.", "Pemeriksaan sebelum EFA."),
        fields=[_ITEMS],
        data_arg=None,
        order=21,
        keywords=("kmo", "bartlett", "factor"),
    )
)

register(
    call_form(
        key="management.parallel_analysis",
        module=M,
        function="parallel_analysis",
        title=text("How many factors? (parallel analysis)", "Berapa faktor? (analisis paralel)"),
        summary=text(
            "Compares your data with random data to pick the number of factors.",
            "Membandingkan data dengan data acak untuk memilih jumlah faktor.",
        ),
        fields=[_ITEMS],
        data_arg=None,
        order=22,
        keywords=("parallel", "paralel", "factors", "scree"),
    )
)

for _key, _fn, _en, _id, _sum_en, _sum_id, _order in [
    (
        "cfa",
        "cfa",
        "Confirmatory factor analysis (CFA)",
        "Analisis faktor konfirmatori (CFA)",
        "Does your measurement model fit the data?",
        "Apakah model pengukuran cocok dengan data?",
        30,
    ),
    (
        "sem",
        "sem",
        "Structural equation model (CB-SEM)",
        "Model persamaan struktural (CB-SEM)",
        "Constructs measured by items, and the paths between them.",
        "Konstruk diukur oleh item, dan jalur di antaranya.",
        31,
    ),
]:
    register(
        call_form(
            key=f"management.{_key}",
            module=M,
            function=_fn,
            title=text(_en, _id),
            summary=text(_sum_en, _sum_id),
            fields=[Field("model", "textarea", text("Model", "Model"), help=_MODEL_HELP)],
            order=_order,
            keywords=("sem", "cfa", "lavaan", "amos", "fit"),
        )
    )

register(
    call_form(
        key="management.pls_sem",
        module=M,
        function="pls_sem",
        title=text("PLS-SEM (SmartPLS-style)", "PLS-SEM (seperti SmartPLS)"),
        summary=text(
            "Paths between constructs with bootstrap tests; works with small samples.",
            "Jalur antarkonstruk dengan uji bootstrap; cocok untuk sampel kecil.",
        ),
        fields=[
            Field(
                "measurement",
                "textarea",
                text("Constructs and items", "Konstruk dan item"),
                help=text(
                    "Trust =~ t1 + t2 + t3 (one line each)",
                    "Percaya =~ p1 + p2 + p3 (satu baris per konstruk)",
                ),
            ),
            Field(
                "structural",
                "textarea",
                text("Paths", "Jalur"),
                help=text("Loyalty ~ Trust + Price", "Loyal ~ Percaya + Harga"),
            ),
            integer("bootstrap", "Bootstrap samples", "Sampel bootstrap", 5000, minimum=100, maximum=20000),
            integer("seed", "Random seed (same seed, same result)", "Benih acak (benih sama, hasil sama)", 1),
        ],
        order=32,
        keywords=("pls", "smartpls", "sem", "bootstrap"),
    )
)

register(
    call_form(
        key="management.measurement_invariance",
        module=M,
        function="measurement_invariance",
        title=text("Measurement invariance between groups", "Invariansi pengukuran antarkelompok"),
        summary=text(
            "Does the questionnaire mean the same in each group (men/women)?",
            "Apakah kuesioner bermakna sama di setiap kelompok?",
        ),
        fields=[
            Field("model", "textarea", text("Measurement model", "Model pengukuran"), help=_MODEL_HELP),
            column("group", "Groups", "Kelompok", GROUPS),
        ],
        order=33,
        keywords=("invariance", "invariansi", "multigroup"),
    )
)

_X = column("x", "X (cause)", "X (penyebab)", PREDICTORS)
_Yn = column("y", "Y (outcome)", "Y (hasil)", NUMBER)

register(
    call_form(
        key="management.mediation",
        module=M,
        function="mediation",
        title=text(
            "Mediation: does X work through M? (PROCESS model 4)",
            "Mediasi: apakah X bekerja lewat M? (PROCESS model 4)",
        ),
        summary=text(
            "The indirect effect with a bootstrap interval.", "Efek tidak langsung dengan interval bootstrap."
        ),
        fields=[
            _X,
            columns("m", "Mediator(s) M", "Mediator M", NUMBER),
            _Yn,
            flag("serial", "Mediators in a chain (model 6)", "Mediator berantai (model 6)"),
        ],
        order=40,
        keywords=("mediation", "mediasi", "indirect", "process", "hayes"),
    )
)

register(
    call_form(
        key="management.moderation",
        module=M,
        function="moderation",
        title=text(
            "Moderation: does the effect of X depend on W? (PROCESS model 1)",
            "Moderasi: apakah pengaruh X tergantung W? (PROCESS model 1)",
        ),
        summary=text("The interaction and the simple slopes.", "Interaksi dan simple slope."),
        fields=[_X, column("w", "Moderator W", "Moderator W", PREDICTORS), _Yn],
        order=41,
        keywords=("moderation", "moderasi", "interaction", "interaksi", "process"),
    )
)

register(
    call_form(
        key="management.moderated_mediation",
        module=M,
        function="moderated_mediation",
        title=text(
            "Moderated mediation (PROCESS model 7, 14 or 58)",
            "Mediasi termoderasi (PROCESS model 7, 14 atau 58)",
        ),
        summary=text("Does the indirect effect depend on W?", "Apakah efek tidak langsung tergantung W?"),
        fields=[
            _X,
            columns("m", "Mediator(s) M", "Mediator M", NUMBER),
            _Yn,
            column("w", "Moderator W", "Moderator W", PREDICTORS),
            choice(
                "stage",
                "W changes which path",
                "W mengubah jalur mana",
                [
                    ("a", "X to M (model 7)", "X ke M (model 7)"),
                    ("b", "M to Y (model 14)", "M ke Y (model 14)"),
                    ("both", "Both (model 58)", "Keduanya (model 58)"),
                ],
            ),
        ],
        order=42,
        keywords=("moderated mediation", "mediasi termoderasi", "process"),
    )
)

_CLUSTER_COLUMNS = columns("columns", "Columns to group by", "Kolom untuk pengelompokan", NUMBER)

register(
    call_form(
        key="management.kmeans",
        module=M,
        function="kmeans",
        title=text("Customer segments (k-means clusters)", "Segmen pelanggan (klaster k-means)"),
        summary=text(
            "Which respondents are alike? Groups them into k segments.",
            "Responden mana yang mirip? Kelompokkan menjadi k segmen.",
        ),
        fields=[
            _CLUSTER_COLUMNS,
            integer(
                "k", "Number of segments (empty: suggested)", "Jumlah segmen (kosong: disarankan)", minimum=2
            ),
            integer("seed", "Random seed", "Benih acak", 1),
        ],
        order=50,
        keywords=("cluster", "klaster", "segment", "segmen", "kmeans"),
    )
)

register(
    call_form(
        key="management.hierarchical",
        module=M,
        function="hierarchical",
        title=text("Hierarchical clusters (Ward, dendrogram)", "Klaster hierarki (Ward, dendrogram)"),
        summary=text(
            "Groups respondents step by step; shows how many groups fit.",
            "Mengelompokkan responden bertahap; menunjukkan jumlah kelompok.",
        ),
        fields=[
            _CLUSTER_COLUMNS,
            integer(
                "k", "Number of groups (empty: suggested)", "Jumlah kelompok (kosong: disarankan)", minimum=2
            ),
        ],
        order=51,
        keywords=("cluster", "klaster", "ward", "dendrogram"),
    )
)

register(
    call_form(
        key="management.pca",
        module=M,
        function="pca",
        title=text("Principal components (PCA)", "Komponen utama (PCA)"),
        summary=text(
            "Sum up many related columns in a few components.",
            "Ringkas banyak kolom yang berkaitan menjadi beberapa komponen.",
        ),
        fields=[
            columns("columns", "Columns", "Kolom", NUMBER),
            integer(
                "n_components", "Components (empty: suggested)", "Komponen (kosong: disarankan)", minimum=1
            ),
        ],
        order=52,
        keywords=("pca", "components", "komponen"),
    )
)

register(
    call_form(
        key="management.conjoint",
        module=M,
        function="conjoint",
        title=text("Conjoint analysis (ratings)", "Analisis conjoint (rating)"),
        summary=text(
            "Which product features matter most to customers?",
            "Fitur produk mana yang paling penting bagi pelanggan?",
        ),
        fields=[
            column("response", "Rating", "Rating", NUMBER),
            columns("attributes", "Attributes (features)", "Atribut (fitur)", PREDICTORS),
            column("respondent", "Respondent ID (optional)", "ID responden (opsional)", required=False),
        ],
        order=60,
        keywords=("conjoint", "preference", "preferensi", "utility"),
    )
)


def _multilevel(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from ._gui_parts import formula
    from .multilevel import multilevel

    assert data is not None  # noqa: S101 - run_form checks this first
    spec, frame = formula(data, values["y"], values.get("x", []))
    frame[values["groups"]] = data[values["groups"]].to_numpy()
    return multilevel(spec, frame.dropna(), groups=values["groups"])


def _multilevel_code(values: dict[str, Any]) -> str:
    from ._gui_parts import formula_code

    return f"pm.multilevel({formula_code(values['y'], values.get('x', []))!r}, data, groups={values['groups']!r})"


register(
    Form(
        key="management.multilevel",
        module=M,
        title=text("Multilevel model (people in groups)", "Model multilevel (orang dalam kelompok)"),
        summary=text(
            "Employees in branches, students in schools: effects at both levels.",
            "Karyawan di cabang, siswa di sekolah: efek di kedua tingkat.",
        ),
        fields=(
            column("y", "Outcome", "Hasil", NUMBER),
            columns("x", "Predictors", "Prediktor", PREDICTORS, required=False),
            column("groups", "Group (branch, school)", "Kelompok (cabang, sekolah)"),
        ),
        run=_multilevel,
        code=_multilevel_code,
        order=70,
        keywords=("multilevel", "hlm", "mixed", "nested", "bertingkat"),
    )
)

register(
    call_form(
        key="management.icc",
        module=M,
        function="icc",
        title=text("ICC: how much do groups differ?", "ICC: seberapa besar perbedaan antarkelompok?"),
        summary=text("The check before a multilevel model.", "Pemeriksaan sebelum model multilevel."),
        fields=[column("outcome", "Outcome", "Hasil", NUMBER), column("groups", "Group", "Kelompok")],
        order=71,
        keywords=("icc", "intraclass"),
    )
)

# --- validity (functions from part b, 0.5.0) ---------------------------------------------------------

_EXPERT_ITEMS = columns(
    "ratings",
    "Items (one row per expert)",
    "Item (satu baris per pakar)",
    (*ITEMS, "constant"),  # every expert may give an item the same rating
    send_as="frame",
)

register(
    call_form(
        key="management.content_validity",
        module=M,
        function="content_validity",
        title=text("Content validity index (I-CVI, S-CVI)", "Indeks validitas isi (I-CVI, S-CVI)"),
        summary=text(
            "Experts rate each item's relevance (1-4): which items to keep?",
            "Pakar menilai relevansi tiap item (1-4): item mana yang dipertahankan?",
        ),
        fields=[
            _EXPERT_ITEMS,
            integer("scale", "Rating scale points", "Jumlah titik skala penilaian", 4, minimum=3),
        ],
        data_arg=None,
        order=12,
        keywords=("cvi", "content validity", "validitas isi", "expert", "pakar"),
    )
)

register(
    call_form(
        key="management.lawshe_cvr",
        module=M,
        function="lawshe_cvr",
        title=text("Lawshe's content validity ratio (CVR)", "Rasio validitas isi Lawshe (CVR)"),
        summary=text(
            "Experts rate items 1 = not necessary, 2 = useful, 3 = essential.",
            "Pakar menilai item 1 = tidak perlu, 2 = berguna, 3 = esensial.",
        ),
        fields=[_EXPERT_ITEMS, ALPHA],
        data_arg=None,
        order=13,
        keywords=("cvr", "lawshe", "validitas isi"),
    )
)

register(
    call_form(
        key="management.aikens_v",
        module=M,
        function="aikens_v",
        title=text("Aiken's V (expert agreement per item)", "V Aiken (kesepakatan pakar per item)"),
        summary=text(
            "How strongly do experts endorse each item?", "Seberapa kuat pakar mendukung tiap item?"
        ),
        fields=[
            _EXPERT_ITEMS,
            integer("low", "Lowest rating", "Nilai terendah", 1),
            integer("high", "Highest rating", "Nilai tertinggi", 5),
        ],
        data_arg=None,
        order=14,
        keywords=("aiken", "validitas isi", "expert", "pakar"),
    )
)

register(
    call_form(
        key="management.criterion_validity",
        module=M,
        function="criterion_validity",
        title=text("Criterion validity", "Validitas kriteria"),
        summary=text(
            "Does the scale go with an outside criterion it should predict?",
            "Apakah skala sejalan dengan kriteria luar yang seharusnya diprediksi?",
        ),
        fields=[
            columns("measure", "Scale items or score", "Item atau skor skala", NUMBER),
            column("criterion", "Criterion", "Kriteria", NUMBER),
            choice(
                "kind",
                "When was the criterion measured?",
                "Kapan kriteria diukur?",
                [
                    ("concurrent", "At the same time (concurrent)", "Bersamaan (konkuren)"),
                    ("predictive", "Later (predictive)", "Sesudahnya (prediktif)"),
                ],
            ),
            ALPHA,
        ],
        order=15,
        keywords=("criterion", "kriteria", "predictive", "concurrent"),
    )
)

__all__ = ["ALPHA"]
