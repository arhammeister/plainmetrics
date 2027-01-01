"""Forms for the no-code app: the Core module (always on). Most used first."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_parts import (
    ALPHA,
    GROUPS,
    NUMBER,
    OUTCOME,
    PREDICTORS,
    choice,
    column,
    columns,
    flag,
    integer,
    number,
)
from ._gui_registry import Field, Form, call_form, register, text

M = "core"

# --- one call that picks the method -----------------------------------------------------------------

register(
    call_form(
        key="core.analyze",
        module=M,
        function="analyze",
        title=text("Analyse my data (picks the method for you)", "Analisis data saya (metode dipilihkan)"),
        summary=text(
            "Regression, group comparison, mediation or moderation: chosen from the columns you pick.",
            "Regresi, perbandingan kelompok, mediasi atau moderasi: dipilih dari kolom yang Anda pilih.",
        ),
        fields=[
            column("y", "Outcome (Y): what you want to explain", "Hasil (Y): yang ingin dijelaskan", OUTCOME),
            columns("x", "Predictors (X)", "Prediktor (X)", PREDICTORS, required=False),
            column(
                "group", "Or: groups to compare", "Atau: kelompok yang dibandingkan", GROUPS, required=False
            ),
            columns("mediator", "Mediator(s), with one X", "Mediator, dengan satu X", NUMBER, required=False),
            columns(
                "moderator",
                "Moderator(s), with one X",
                "Moderator, dengan satu X",
                PREDICTORS,
                required=False,
            ),
            ALPHA,
        ],
        order=1,
        keywords=("regression", "regresi", "auto", "otomatis", "suggest", "saran"),
    )
)

register(
    call_form(
        key="core.ask",
        module=M,
        function="ask",
        title=text("Ask a question in plain words", "Tanya dengan kalimat biasa"),
        summary=text(
            "Type your research question with your column names; plainmetrics picks and runs the method.",
            "Ketik pertanyaan penelitian dengan nama kolom Anda; plainmetrics memilih dan menjalankan metodenya.",
        ),
        fields=[
            Field(
                "question",
                "textarea",
                text("Your question", "Pertanyaan Anda"),
                help=text(
                    "For example: does price and trust affect loyalty?",
                    "Misalnya: apakah harga dan kepercayaan memengaruhi loyalitas?",
                ),
            ),
            ALPHA,
        ],
        order=2,
        keywords=("question", "pertanyaan", "natural"),
    )
)

register(
    call_form(
        key="core.which_method",
        module=M,
        function="which_method",
        title=text("Help me choose a method", "Bantu saya memilih metode"),
        summary=text(
            "Answer a few plain questions; get the fitting method, its checks and its code.",
            "Jawab beberapa pertanyaan sederhana; dapatkan metode yang cocok, pemeriksaannya dan kodenya.",
        ),
        fields=[
            choice(
                "outcome",
                "What does your outcome look like?",
                "Seperti apa variabel hasil Anda?",
                [
                    ("number", "A number (sales, score)", "Angka (penjualan, skor)"),
                    ("rating", "One rating (1-5)", "Satu rating (1-5)"),
                    ("yes_no", "Yes / no", "Ya / tidak"),
                    ("category", "Categories (brand)", "Kategori (merek)"),
                    ("count", "A count of events", "Jumlah kejadian"),
                    ("share", "A share from 0 to 1", "Proporsi 0 sampai 1"),
                    ("time_to_event", "Time until an event", "Waktu sampai kejadian"),
                ],
            ),
            choice(
                "goal",
                "What do you want to find out?",
                "Apa yang ingin Anda ketahui?",
                [
                    ("relationship", "What affects the outcome", "Apa yang memengaruhi hasil"),
                    ("compare", "Whether groups differ", "Apakah kelompok berbeda"),
                    ("effect", "The effect of a programme or change", "Dampak program atau perubahan"),
                    ("forecast", "A forecast", "Peramalan"),
                    ("reliability", "Whether a questionnaire is reliable", "Apakah kuesioner reliabel"),
                    ("sample_size", "How many respondents I need", "Berapa responden yang diperlukan"),
                ],
            ),
            choice(
                "data_type",
                "How was it measured?",
                "Bagaimana datanya diukur?",
                [
                    ("one_time", "Once (a survey)", "Sekali (survei)"),
                    ("panel", "Same units over several periods", "Unit sama di beberapa periode"),
                    ("time_series", "One series over time", "Satu runtun waktu"),
                    ("spatial", "Places with neighbours", "Wilayah bertetangga"),
                ],
            ),
            integer(
                "groups",
                "How many groups (if you compare)",
                "Berapa kelompok (jika membandingkan)",
                minimum=2,
            ),
            flag(
                "repeated",
                "The same people measured more than once",
                "Orang yang sama diukur lebih dari sekali",
            ),
            flag(
                "latent",
                "Constructs measured by several questionnaire items",
                "Konstruk diukur oleh beberapa item",
            ),
            flag("mediator", "There is a mediator (X works through M)", "Ada mediator (X bekerja lewat M)"),
            flag(
                "moderator",
                "There is a moderator (the effect depends on W)",
                "Ada moderator (pengaruh tergantung W)",
            ),
        ],
        data_arg=None,
        order=3,
        keywords=("choose", "pilih", "method", "metode", "picker"),
    )
)

# --- describing -------------------------------------------------------------------------------------

register(
    call_form(
        key="core.describe",
        module=M,
        function="describe",
        title=text(
            "Describe the columns (mean, SD, median ...)", "Deskripsi kolom (rata-rata, SD, median ...)"
        ),
        summary=text(
            "The usual first table of a thesis: descriptive statistics.",
            "Tabel pertama skripsi: statistik deskriptif.",
        ),
        fields=[columns("columns", "Columns (all if none)", "Kolom (semua jika kosong)", required=False)],
        order=10,
        keywords=("descriptive", "deskriptif", "mean", "rata-rata", "summary"),
    )
)

register(
    call_form(
        key="core.correlation",
        module=M,
        function="correlation",
        title=text("Correlation between columns", "Korelasi antarkolom"),
        summary=text(
            "Do two number columns move together? Pearson, Spearman or Kendall.",
            "Apakah dua kolom angka bergerak bersama?",
        ),
        fields=[
            columns(
                "columns",
                "Number columns (all if none)",
                "Kolom angka (semua jika kosong)",
                NUMBER,
                required=False,
            ),
            choice(
                "method",
                "Method",
                "Metode",
                [
                    (
                        "pearson",
                        "Pearson (numbers, straight-line link)",
                        "Pearson (angka, hubungan garis lurus)",
                    ),
                    (
                        "spearman",
                        "Spearman (ratings, ranks, outliers)",
                        "Spearman (rating, peringkat, pencilan)",
                    ),
                    (
                        "kendall",
                        "Kendall tau-b (small samples, many ties)",
                        "Kendall tau-b (sampel kecil, banyak seri)",
                    ),
                ],
            ),
            ALPHA,
        ],
        order=12,
        keywords=("pearson", "spearman", "kendall", "korelasi", "relationship", "hubungan"),
    )
)

# --- comparing groups -------------------------------------------------------------------------------

_Y = column("y", "Outcome (numbers)", "Hasil (angka)", NUMBER)
_GROUP = column("group", "Groups", "Kelompok", GROUPS)

register(
    call_form(
        key="core.compare",
        module=M,
        function="compare",
        title=text(
            "Compare groups (checks first, then the fitting test)",
            "Bandingkan kelompok (cek dulu, lalu uji yang cocok)",
        ),
        summary=text(
            "Checks normality and equal spread, then runs the t-test, ANOVA, Welch or a rank test that fits.",
            "Memeriksa normalitas dan kesamaan sebaran, lalu menjalankan uji t, ANOVA, Welch atau uji peringkat yang cocok.",
        ),
        fields=[_Y, _GROUP, ALPHA],
        order=20,
        keywords=("compare", "bandingkan", "difference", "beda", "groups"),
    )
)

register(
    call_form(
        key="core.independent_ttest",
        module=M,
        function="independent_ttest",
        title=text("t-test: two separate groups", "Uji t: dua kelompok terpisah"),
        summary=text(
            "Do two groups (men/women, A/B) have different means?",
            "Apakah dua kelompok punya rata-rata berbeda?",
        ),
        fields=[
            _Y,
            column("group", "Two groups", "Dua kelompok", GROUPS),
            flag(
                "equal_var",
                "Assume equal spread (Student instead of Welch)",
                "Anggap sebaran sama (Student, bukan Welch)",
            ),
            ALPHA,
        ],
        order=21,
        keywords=("t-test", "uji t", "welch", "two groups"),
    )
)

register(
    call_form(
        key="core.paired_ttest",
        module=M,
        function="paired_ttest",
        title=text("t-test: before and after (paired)", "Uji t: sebelum dan sesudah (berpasangan)"),
        summary=text(
            "Did the same people change between two measurements?",
            "Apakah orang yang sama berubah di antara dua pengukuran?",
        ),
        fields=[
            column("x", "Before", "Sebelum", NUMBER, send_as="series"),
            column("y", "After", "Sesudah", NUMBER, send_as="series"),
            ALPHA,
        ],
        data_arg=None,
        order=22,
        keywords=("paired", "berpasangan", "pre post", "pretest"),
    )
)

register(
    call_form(
        key="core.one_sample_ttest",
        module=M,
        function="one_sample_ttest",
        title=text("t-test: one group against a target value", "Uji t: satu kelompok terhadap nilai target"),
        summary=text(
            "Is the mean different from a target (for example 3 on a 1-5 scale)?",
            "Apakah rata-rata berbeda dari target?",
        ),
        fields=[
            column("x", "Values", "Nilai", NUMBER, send_as="series"),
            number("mu", "Target value", "Nilai target", 0.0, required=True),
            ALPHA,
        ],
        data_arg=None,
        order=23,
        keywords=("one sample", "satu sampel", "target"),
    )
)

register(
    call_form(
        key="core.anova_oneway",
        module=M,
        function="anova_oneway",
        title=text("One-way ANOVA: three or more groups", "ANOVA satu arah: tiga kelompok atau lebih"),
        summary=text(
            "Do several groups have different means?", "Apakah beberapa kelompok punya rata-rata berbeda?"
        ),
        fields=[
            _Y,
            _GROUP,
            choice(
                "method",
                "Kind",
                "Jenis",
                [
                    ("classic", "Classic (equal spread)", "Klasik (sebaran sama)"),
                    ("welch", "Welch (unequal spread)", "Welch (sebaran tidak sama)"),
                ],
            ),
            ALPHA,
        ],
        order=24,
        keywords=("anova", "f test", "uji f"),
    )
)

register(
    call_form(
        key="core.posthoc",
        module=M,
        function="posthoc",
        title=text(
            "Which pairs of groups differ? (post-hoc)", "Pasangan kelompok mana yang berbeda? (post-hoc)"
        ),
        summary=text(
            "After an ANOVA or Kruskal-Wallis: compare every pair.",
            "Setelah ANOVA atau Kruskal-Wallis: bandingkan setiap pasangan.",
        ),
        fields=[
            _Y,
            _GROUP,
            choice(
                "method",
                "Test",
                "Uji",
                [
                    ("tukey", "Tukey (after ANOVA)", "Tukey (setelah ANOVA)"),
                    (
                        "games-howell",
                        "Games-Howell (after Welch ANOVA)",
                        "Games-Howell (setelah ANOVA Welch)",
                    ),
                    ("dunn", "Dunn (after Kruskal-Wallis)", "Dunn (setelah Kruskal-Wallis)"),
                    ("bonferroni", "Bonferroni", "Bonferroni"),
                ],
            ),
            ALPHA,
        ],
        order=25,
        keywords=("tukey", "post hoc", "lanjut", "dunn"),
    )
)

for _key, _fn, _en, _id, _sum_en, _sum_id, _order in [
    (
        "mann_whitney",
        "mann_whitney",
        "Mann-Whitney U: two groups, without assuming normality",
        "Mann-Whitney U: dua kelompok, tanpa asumsi normal",
        "Like the t-test, for ratings or skewed numbers.",
        "Seperti uji t, untuk rating atau angka yang menceng.",
        26,
    ),
    (
        "kruskal_wallis",
        "kruskal_wallis",
        "Kruskal-Wallis: three or more groups, without assuming normality",
        "Kruskal-Wallis: tiga kelompok atau lebih, tanpa asumsi normal",
        "Like ANOVA, for ratings or skewed numbers.",
        "Seperti ANOVA, untuk rating atau angka yang menceng.",
        27,
    ),
    (
        "group_assumptions",
        "group_assumptions",
        "Check normality and equal spread per group",
        "Cek normalitas dan kesamaan sebaran per kelompok",
        "The checks before a t-test or ANOVA.",
        "Pemeriksaan sebelum uji t atau ANOVA.",
        28,
    ),
    (
        "levene",
        "levene",
        "Levene's test: equal spread in the groups?",
        "Uji Levene: sebaran kelompok sama?",
        "Do the groups vary by the same amount?",
        "Apakah variasi kelompok sama besar?",
        29,
    ),
]:
    register(
        call_form(
            key=f"core.{_key}",
            module=M,
            function=_fn,
            title=text(_en, _id),
            summary=text(_sum_en, _sum_id),
            fields=[_Y, _GROUP, ALPHA],
            order=_order,
            keywords=("nonparametric", "nonparametrik", "rank", "peringkat"),
        )
    )

register(
    call_form(
        key="core.wilcoxon_signed_rank",
        module=M,
        function="wilcoxon_signed_rank",
        title=text(
            "Wilcoxon signed-rank: before and after, without assuming normality",
            "Wilcoxon: sebelum dan sesudah, tanpa asumsi normal",
        ),
        summary=text(
            "Like the paired t-test, for ratings or skewed numbers.",
            "Seperti uji t berpasangan, untuk rating atau angka menceng.",
        ),
        fields=[
            column("x", "Before", "Sebelum", NUMBER, send_as="series"),
            column("y", "After", "Sesudah", NUMBER, send_as="series"),
            ALPHA,
        ],
        data_arg=None,
        order=30,
        keywords=("wilcoxon", "paired", "berpasangan"),
    )
)

register(
    call_form(
        key="core.friedman",
        module=M,
        function="friedman",
        title=text(
            "Friedman: the same people under three or more conditions",
            "Friedman: orang sama di tiga kondisi atau lebih",
        ),
        summary=text(
            "Long data: one row per person per condition.", "Data panjang: satu baris per orang per kondisi."
        ),
        fields=[
            _Y,
            column("within", "Condition", "Kondisi", GROUPS + NUMBER),
            column("subject", "Person (ID)", "Orang (ID)"),
            ALPHA,
        ],
        order=31,
        keywords=("friedman", "repeated", "berulang"),
    )
)

# --- tables of counts -------------------------------------------------------------------------------

for _key, _en, _id, _sum_en, _sum_id, _order in [
    (
        "chi_square",
        "Chi-square: are two category columns linked?",
        "Chi-square: apakah dua kolom kategori berhubungan?",
        "For example gender and preferred brand.",
        "Misalnya jenis kelamin dan merek pilihan.",
        40,
    ),
    (
        "fisher_exact",
        "Fisher's exact test (small 2x2 tables)",
        "Uji eksak Fisher (tabel 2x2 kecil)",
        "Like chi-square, when some cells are small.",
        "Seperti chi-square, saat sebagian sel kecil.",
        41,
    ),
    (
        "mcnemar",
        "McNemar: yes/no before and after",
        "McNemar: ya/tidak sebelum dan sesudah",
        "Did the same people switch answers?",
        "Apakah orang yang sama berganti jawaban?",
        42,
    ),
]:
    register(
        call_form(
            key=f"core.{_key}",
            module=M,
            function=_key,
            title=text(_en, _id),
            summary=text(_sum_en, _sum_id),
            fields=[
                column("x", "First category column", "Kolom kategori pertama", GROUPS),
                column("y", "Second category column", "Kolom kategori kedua", GROUPS),
                ALPHA,
            ],
            order=_order,
            keywords=("crosstab", "tabulasi silang", "categorical", "kategori"),
        )
    )

# --- normality --------------------------------------------------------------------------------------

register(
    call_form(
        key="core.normality_tests",
        module=M,
        function="normality_tests",
        title=text("Is a column normally distributed?", "Apakah kolom berdistribusi normal?"),
        summary=text(
            "Shapiro-Wilk and the other usual normality tests together.",
            "Shapiro-Wilk dan uji normalitas lainnya sekaligus.",
        ),
        fields=[column("model_or_series", "Column", "Kolom", NUMBER, send_as="series"), ALPHA],
        data_arg=None,
        order=50,
        keywords=("normal", "shapiro", "kolmogorov", "normalitas"),
    )
)

# --- sample size (no data needed) -------------------------------------------------------------------

_POWER = number(
    "power",
    "Power (leave empty to compute it)",
    "Power (kosongkan untuk dihitung)",
    0.8,
    minimum=0.01,
    maximum=0.999,
)
_N = number(
    "n",
    "Sample size per group (leave empty to compute it)",
    "Ukuran sampel per kelompok (kosongkan untuk dihitung)",
    minimum=2,
)

register(
    call_form(
        key="core.power_ttest",
        module=M,
        function="power_ttest",
        title=text("Sample size: t-test", "Ukuran sampel: uji t"),
        summary=text(
            "How many respondents do I need to find a difference?",
            "Berapa responden yang diperlukan untuk menemukan perbedaan?",
        ),
        fields=[
            number(
                "d",
                "Effect size d (0.2 small, 0.5 medium, 0.8 large)",
                "Ukuran efek d (0,2 kecil, 0,5 sedang, 0,8 besar)",
                0.5,
            ),
            _N,
            _POWER,
            choice(
                "kind",
                "Design",
                "Desain",
                [
                    ("two_sample", "Two separate groups", "Dua kelompok terpisah"),
                    ("paired", "Before and after", "Sebelum dan sesudah"),
                    ("one_sample", "One group against a target", "Satu kelompok terhadap target"),
                ],
            ),
            ALPHA,
        ],
        data_arg=None,
        order=60,
        keywords=("sample size", "ukuran sampel", "power", "responden"),
    )
)

register(
    call_form(
        key="core.power_anova",
        module=M,
        function="power_anova",
        title=text("Sample size: ANOVA", "Ukuran sampel: ANOVA"),
        summary=text(
            "How many per group to compare several groups?",
            "Berapa per kelompok untuk membandingkan beberapa kelompok?",
        ),
        fields=[
            number(
                "f",
                "Effect size f (0.1 small, 0.25 medium, 0.4 large)",
                "Ukuran efek f (0,1 kecil, 0,25 sedang, 0,4 besar)",
                0.25,
            ),
            _N,
            _POWER,
            integer("groups", "Number of groups", "Jumlah kelompok", 3, required=True, minimum=2),
            ALPHA,
        ],
        data_arg=None,
        order=61,
        keywords=("sample size", "ukuran sampel", "power"),
    )
)

register(
    call_form(
        key="core.power_regression",
        module=M,
        function="power_regression",
        title=text("Sample size: regression", "Ukuran sampel: regresi"),
        summary=text(
            "How many respondents for a regression with k predictors?",
            "Berapa responden untuk regresi dengan k prediktor?",
        ),
        fields=[
            number(
                "f2",
                "Effect size f² (0.02 small, 0.15 medium, 0.35 large)",
                "Ukuran efek f² (0,02 kecil, 0,15 sedang, 0,35 besar)",
                0.15,
            ),
            number(
                "n",
                "Total sample size (leave empty to compute it)",
                "Ukuran sampel total (kosongkan untuk dihitung)",
                minimum=3,
            ),
            _POWER,
            integer("predictors", "Number of predictors", "Jumlah prediktor", 3, required=True, minimum=1),
            ALPHA,
        ],
        data_arg=None,
        order=62,
        keywords=("sample size", "ukuran sampel", "power"),
    )
)

register(
    call_form(
        key="core.power_correlation",
        module=M,
        function="power_correlation",
        title=text("Sample size: correlation", "Ukuran sampel: korelasi"),
        summary=text(
            "How many respondents to find a correlation?", "Berapa responden untuk menemukan korelasi?"
        ),
        fields=[
            number(
                "r", "Expected correlation r", "Korelasi yang diharapkan r", 0.3, minimum=-0.99, maximum=0.99
            ),
            number(
                "n",
                "Sample size (leave empty to compute it)",
                "Ukuran sampel (kosongkan untuk dihitung)",
                minimum=4,
            ),
            _POWER,
            ALPHA,
        ],
        data_arg=None,
        order=63,
        keywords=("sample size", "ukuran sampel", "power"),
    )
)

# --- machine logs ------------------------------------------------------------------------------------


def _log_run(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from .logs import read_log

    stop = [s.strip() for s in str(values.get("stop", "")).split(",") if s.strip()]
    log = read_log(data if data is not None else pd.DataFrame(), show=False).confirm()
    return log.summary(stop=stop or None)


def _log_code(values: dict[str, Any]) -> str:
    stop = [s.strip() for s in str(values.get("stop", "")).split(",") if s.strip()]
    extra = f"stop={stop!r}" if stop else ""
    return f'log = pm.read_log("your_log.csv"); log.confirm(); print(log.summary({extra}))'


register(
    Form(
        key="core.log_report",
        module=M,
        title=text(
            "Machine log: downtime, event codes, trends", "Log mesin: waktu henti, kode kejadian, tren"
        ),
        summary=text(
            "After uploading a log and confirming what was read: the log-specific analyses in one go.",
            "Setelah mengunggah log dan mengonfirmasi yang terbaca: analisis khusus log sekaligus.",
        ),
        fields=(
            Field(
                "stop",
                "text",
                text(
                    "Status values that mean 'stopped' (optional, comma-separated)",
                    "Nilai status yang berarti 'berhenti' (opsional, pisahkan koma)",
                ),
                required=False,
                help=text(
                    "Leave empty to find them from words such as STOP, FAULT, ALARM, MATI.",
                    "Kosongkan untuk dicari dari kata seperti STOP, FAULT, ALARM, MATI.",
                ),
            ),
        ),
        run=_log_run,
        code=_log_code,
        order=70,
        keywords=("log", "machine", "mesin", "plc", "sensor", "downtime", "mtbf", "pareto"),
    )
)
