"""Which method fits my research question? :func:`which_method` answers it.

A student describes the research question with a few plain answers (what kind
of outcome, how the data were collected, groups, mediators, moderators,
questionnaire constructs, a causal design) and gets back a
:class:`~plainmetrics._advice_core.Decision`, the same object
:func:`plainmetrics.advise` and :func:`plainmetrics.which_test` return:

- the options (A, B, C, ...), when each fits, what it gains and what it costs,
- the suggested option and the reason, with textbook sources,
- the checks to run before trusting the result,
- the exact plainmetrics code to run, with the student's own column names.

``pm.which_method(ask=True)`` asks the same questions one at a time, for
Colab or Jupyter. Methods that are planned but not in plainmetrics yet are
named as planned, never pointed at missing code.

Security: answers are only compared with fixed lists and patterns. Nothing a
student types is run as code; column names must be plain identifiers.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from . import _advice_core as core
from . import _config
from ._advice_core import Decision, Msg, Option, option
from .context import Context

_NEW_SOURCES: dict[str, tuple[str, str]] = {
    "tabachnick": (
        "Tabachnick, B. G., & Fidell, L. S. (2019). Using Multivariate Statistics (7th ed.). Pearson.",
        "Tabachnick & Fidell, 2019",
    ),
    "field2018": (
        "Field, A. (2018). Discovering Statistics Using IBM SPSS Statistics (5th ed.). SAGE.",
        "Field, 2018",
    ),
    "cohen": (
        "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
        "Cohen, 1988",
    ),
    "agresti": ("Agresti, A. (2013). Categorical Data Analysis (3rd ed.). Wiley.", "Agresti, 2013"),
    "kline": (
        "Kline, R. B. (2016). Principles and Practice of Structural Equation Modeling (4th ed.). Guilford.",
        "Kline, 2016",
    ),
    "raudenbush": (
        "Raudenbush, S. W., & Bryk, A. S. (2002). Hierarchical Linear Models (2nd ed.). Sage.",
        "Raudenbush & Bryk, 2002",
    ),
    "lee_lemieux": (
        "Lee, D. S., & Lemieux, T. (2010). Regression discontinuity designs in economics. Journal of "
        "Economic Literature, 48(2), 281-355.",
        "Lee & Lemieux, 2010",
    ),
    "abadie": (
        "Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic control methods for comparative case "
        "studies. Journal of the American Statistical Association, 105(490), 493-505.",
        "Abadie et al., 2010",
    ),
    "cooper_dea": (
        "Cooper, W. W., Seiford, L. M., & Tone, K. (2007). Data Envelopment Analysis (2nd ed.). Springer.",
        "Cooper et al., 2007",
    ),
    "kleinbaum": (
        "Kleinbaum, D. G., & Klein, M. (2012). Survival Analysis: A Self-Learning Text (3rd ed.). Springer.",
        "Kleinbaum & Klein, 2012",
    ),
    "maxwell2018": (
        "Maxwell, S. E., Delaney, H. D., & Kelley, K. (2018). Designing Experiments and Analyzing Data "
        "(3rd ed.). Routledge.",
        "Maxwell et al., 2018",
    ),
}
for _key, (_full, _short) in _NEW_SOURCES.items():
    core.SOURCES.setdefault(_key, _full)
    core.CITE.setdefault(_key, _short)
core.ISSUES.setdefault(
    "method_choice",
    ("Which method fits your research question", "Metode mana yang cocok untuk pertanyaan penelitian Anda"),
)

GOALS = ("relationship", "compare", "effect", "forecast", "efficiency", "reliability", "sample_size")
OUTCOMES = ("number", "rating", "yes_no", "category", "count", "share", "time_to_event")
DATA_TYPES = ("one_time", "panel", "time_series", "spatial")
DESIGNS = (
    "before_after",
    "staggered",
    "treated_untreated",
    "cutoff",
    "one_treated_unit",
    "instrument",
    "experiment",
)

_ALIASES: dict[str, dict[str, str]] = {
    "goal": {
        "predict": "relationship",
        "affect": "relationship",
        "hubungan": "relationship",
        "pengaruh": "relationship",
        "differ": "compare",
        "difference": "compare",
        "bandingkan": "compare",
        "beda": "compare",
        "causal": "effect",
        "treatment": "effect",
        "policy": "effect",
        "dampak": "effect",
        "forecasting": "forecast",
        "peramalan": "forecast",
        "efisiensi": "efficiency",
        "reliabilitas": "reliability",
        "power": "sample_size",
        "ukuran_sampel": "sample_size",
    },
    "outcome": {
        "numeric": "number",
        "continuous": "number",
        "scale": "number",
        "angka": "number",
        "ordinal": "rating",
        "likert": "rating",
        "peringkat": "rating",
        "binary": "yes_no",
        "yes/no": "yes_no",
        "yesno": "yes_no",
        "ya_tidak": "yes_no",
        "biner": "yes_no",
        "categorical": "category",
        "nominal": "category",
        "kategori": "category",
        "cacah": "count",
        "proportion": "share",
        "percentage": "share",
        "proporsi": "share",
        "persentase": "share",
        "survival": "time_to_event",
        "duration": "time_to_event",
        "waktu_kejadian": "time_to_event",
    },
    "data_type": {
        "cross_section": "one_time",
        "survey": "one_time",
        "experiment": "one_time",
        "sekali": "one_time",
        "deret_waktu": "time_series",
        "map": "spatial",
        "spasial": "spatial",
    },
    "design": {
        "did": "before_after",
        "event_study": "staggered",
        "matching": "treated_untreated",
        "rdd": "cutoff",
        "synthetic_control": "one_treated_unit",
        "iv": "instrument",
        "randomised": "experiment",
        "randomized": "experiment",
        "eksperimen": "experiment",
    },
}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_MAX_ANSWER = 100

#: Methods that are planned but not in plainmetrics yet: key -> (English name, Indonesian name, version).
PLANNED: dict[str, tuple[str, str, str]] = {
    "rdd": (
        "Regression discontinuity with automatic bandwidth",
        "Regresi diskontinuitas dengan bandwidth otomatis",
        "0.5.0 or later",
    ),
    "synth": ("Synthetic control", "Kontrol sintetis", "0.5.0 or later"),
    "staggered_did": (
        "Callaway-Sant'Anna staggered DiD",
        "DiD bertahap Callaway-Sant'Anna",
        "0.5.0 or later",
    ),
    "spatial_more": ("SARAR and spatial Durbin models", "Model SARAR dan Durbin spasial", "0.5.0 or later"),
}

_INTRO = Msg(
    "Code assumes import plainmetrics as pm, import statsmodels.formula.api as smf and your data in df; "
    "replace names in quotes that are not your columns.",
    "Kode mengasumsikan import plainmetrics as pm, import statsmodels.formula.api as smf dan data Anda "
    "di df; ganti nama dalam tanda kutip yang bukan kolom Anda.",
)


def _planned(key: str) -> Msg:
    en, id_, version = PLANNED[key]
    vid = version.replace("or later", "atau sesudahnya")
    return Msg(
        "{n} is not in plainmetrics yet; it is planned for version {v}.",
        "{n_id} belum ada di plainmetrics; direncanakan untuk versi {v_id}.",
        n=en,
        n_id=id_,
        v=version,
        v_id=vid,
    )


def _planned_option(letter: str, key: str, when: tuple[str, str]) -> Option:
    en, id_, version = PLANNED[key]
    vid = version.replace("or later", "atau sesudahnya")
    return option(
        letter,
        (f"{en} (planned for {version})", f"{id_} (direncanakan untuk {vid})"),
        when,
        ("The standard tool for this design.", "Alat standar untuk desain ini."),
        (
            "Not in plainmetrics yet, so there is no code to run today.",
            "Belum ada di plainmetrics, jadi belum ada kode untuk dijalankan hari ini.",
        ),
    )


# -- answers ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Answers:
    goal: str
    outcome: str | None
    data_type: str
    groups: int | None
    repeated: bool
    predictors: int
    mediators: tuple[str, ...]
    moderators: tuple[str, ...]
    latent: bool
    clustered: bool
    design: str | None
    outcomes: int
    n: int | None
    y: str
    x: tuple[str, ...]

    @property
    def formula(self) -> str:
        return f"{self.y} ~ {' + '.join(self.x)}"


def _choice(value: object, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or len(value) > _MAX_ANSWER:
        raise TypeError(f"{name} must be short text, one of {choices}.")
    key = re.sub(r"[\s\-]+", "_", value.strip().lower())
    key = _ALIASES.get(name, {}).get(key, key)
    if key not in choices:
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")
    return key


def _count(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a whole number.")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}; got {value}.")
    return value


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False.")
    return value


def _name(value: object, role: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(
            f"{role} must be a plain column name (letters, digits and _, starting with a letter), "
            f"got {value!r}. Rename the column first, for example "
            "df = df.rename(columns={'Total Sales': 'total_sales'})."
        )
    return value


def _names(value: object, role: str, placeholder: str, most: int) -> tuple[str, ...]:
    if value is False or value is None:
        return ()
    if value is True:
        return (placeholder,)
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)) or not items:
        raise TypeError(f"{role} must be True, a column name or a list of column names.")
    if len(items) > most:
        raise ValueError(f"{role}: at most {most} names; got {len(items)}.")
    return tuple(_name(v, role) for v in items)


# -- the plans -------------------------------------------------------------------------------------


@dataclass
class _Plan:
    options: list[Option]
    rec: str | None
    why: Msg
    checks: list[tuple[Msg, str]]
    sources: list[str]
    notes: list[Msg] = field(default_factory=list)


def _ols_code(a: _Answers, fit: str = "") -> str:
    return f'model = smf.ols("{a.formula}", data=df).fit({fit}); print(pm.explain(model))'


def _relationship(a: _Answers) -> _Plan:
    f, y, x0 = a.formula, a.y, a.x[0]
    if a.outcome == "number":
        opts = [
            option(
                "A",
                ("Linear regression (OLS)", "Regresi linear (OLS)"),
                (
                    "The outcome is a number and you want the effect of each predictor.",
                    "Variabel hasil berupa angka dan Anda ingin efek tiap prediktor.",
                ),
                (
                    "Easy to read: each coefficient is the change in Y for one unit more of X.",
                    "Mudah dibaca: tiap koefisien adalah perubahan Y untuk satu unit tambahan X.",
                ),
                (
                    "Its p-values lean on assumptions that the checks below test.",
                    "P-value-nya bergantung pada asumsi yang diuji pemeriksaan di bawah.",
                ),
                _ols_code(a),
            ),
            option(
                "B",
                ("OLS with robust (HC3) standard errors", "OLS dengan galat baku robust (HC3)"),
                (
                    "The spread of the errors is uneven (heteroskedasticity).",
                    "Sebaran galat tidak rata (heteroskedastisitas).",
                ),
                (
                    "Same coefficients, trustworthy p-values even with uneven spread.",
                    "Koefisien sama, p-value tetap dapat dipercaya walau sebaran tidak rata.",
                ),
                ("Slightly wider intervals.", "Selang sedikit lebih lebar."),
                _ols_code(a, 'cov_type="HC3"'),
            ),
            option(
                "C",
                ("Tobit (censored) regression", "Regresi Tobit (tersensor)"),
                (
                    "Many values sit exactly at a limit such as 0 (hours worked, spending).",
                    "Banyak nilai tepat di satu batas seperti 0 (jam kerja, pengeluaran).",
                ),
                ("Treats the pile at the limit correctly.", "Menangani tumpukan di batas dengan benar."),
                (
                    "Needs a bell-shaped, even-spread error; harder to explain.",
                    "Perlu galat berbentuk lonceng dan sebaran rata; lebih sulit dijelaskan.",
                ),
                f'model = pm.tobit("{f}", df, left=0); print(pm.explain(model))',
            ),
            option(
                "D",
                ("Heckman selection model", "Model seleksi Heckman"),
                (
                    "The outcome is seen only for people who chose to be seen (wages only for workers).",
                    "Variabel hasil hanya terlihat pada orang yang memilih terlihat (upah hanya untuk pekerja).",
                ),
                (
                    "Corrects the bias from who is in the sample.",
                    "Mengoreksi bias dari siapa yang masuk sampel.",
                ),
                (
                    "Needs a variable that drives the choice but not the outcome.",
                    "Perlu variabel yang memengaruhi pilihan tetapi tidak memengaruhi hasil.",
                ),
                f'model = pm.heckman("works ~ {" + ".join(a.x)} + z", "{f}", df); print(pm.explain(model))',
            ),
        ]
        if a.predictors == 1:
            opts.append(
                option(
                    "E",
                    ("Spearman correlation", "Korelasi Spearman"),
                    (
                        "You only want the strength of the link, not a prediction.",
                        "Anda hanya ingin kekuatan hubungan, bukan prediksi.",
                    ),
                    (
                        "No bell shape needed; outliers have little pull.",
                        "Tidak perlu bentuk lonceng; pencilan berpengaruh kecil.",
                    ),
                    ("Cannot add control variables.", "Tidak bisa menambah variabel kontrol."),
                    f'print(pm.spearman(df["{x0}"], df["{y}"]))',
                )
            )
        checks = [
            (
                Msg(
                    "spread, bell shape, model shape and outliers",
                    "sebaran, bentuk lonceng, bentuk model dan pencilan",
                ),
                "print(pm.diagnose(model))",
            ),
            (
                Msg("what to do when checks disagree", "apa yang dilakukan bila pemeriksaan tidak sepakat"),
                "print(pm.advise(model))",
            ),
        ]
        why = Msg(
            "A number outcome explained by predictors is the textbook case for linear regression; the checks "
            "say whether you need B (uneven spread), C (a pile at a limit) or D (a selected sample).",
            "Variabel hasil berupa angka yang dijelaskan prediktor adalah kasus baku regresi linear; pemeriksaan "
            "menunjukkan apakah Anda perlu B (sebaran tidak rata), C (tumpukan di batas) atau D (sampel terseleksi).",
        )
        return _Plan(opts, "A", why, checks, ["wooldridge", "long_ervin", "tabachnick"])
    if a.outcome == "rating":
        opts = [
            option(
                "A",
                ("Ordered logit", "Logit berurutan (ordered logit)"),
                (
                    "The outcome is one ordered rating, such as a single 1-5 answer.",
                    "Variabel hasil satu rating berurutan, misalnya satu jawaban 1-5.",
                ),
                (
                    "Respects the order without pretending the steps are equal.",
                    "Menghormati urutan tanpa menganggap jarak antartingkat sama.",
                ),
                (
                    "Results are odds, harder to explain than averages.",
                    "Hasilnya berupa odds, lebih sulit dijelaskan daripada rata-rata.",
                ),
                f'model = pm.ordered("{f}", df); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Linear regression on the rating", "Regresi linear pada rating"),
                (
                    "The rating has 7+ points, or it is the average of several questionnaire items.",
                    "Rating memiliki 7+ titik, atau rata-rata beberapa butir kuesioner.",
                ),
                ("Simple to read and report.", "Mudah dibaca dan dilaporkan."),
                (
                    "Treats the steps as equal; can predict values outside the scale.",
                    "Menganggap jarak antartingkat sama; bisa memprediksi nilai di luar skala.",
                ),
                _ols_code(a),
            ),
            option(
                "C",
                ("Multinomial logit", "Logit multinomial"),
                (
                    "The order does not hold for your predictors (the Brant test fails).",
                    "Urutan tidak berlaku untuk prediktor Anda (uji Brant gagal).",
                ),
                ("No equal-effect assumption across levels.", "Tidak perlu asumsi efek sama antartingkat."),
                ("Many more numbers to report.", "Jauh lebih banyak angka untuk dilaporkan."),
                f'model = pm.multinomial("{f}", df); print(pm.explain(model))',
            ),
        ]
        checks = [
            (
                Msg(
                    "each predictor works the same at every level (Brant test)",
                    "tiap prediktor bekerja sama di setiap tingkat (uji Brant)",
                ),
                "print(pm.brant(model))",
            )
        ]
        why = Msg(
            "A single rating is ordered but its steps need not be equal, which is what the ordered logit assumes.",
            "Satu rating itu berurutan tetapi jarak antartingkatnya belum tentu sama, sesuai asumsi logit berurutan.",
        )
        return _Plan(opts, "A", why, checks, ["agresti", "long_freese", "brant"])
    if a.outcome == "yes_no":
        opts = [
            option(
                "A",
                ("Logistic regression (logit)", "Regresi logistik (logit)"),
                (
                    "The outcome is yes/no (bought or not, passed or failed).",
                    "Variabel hasil ya/tidak (membeli atau tidak, lulus atau gagal).",
                ),
                (
                    "Predicted chances stay between 0 and 1; odds ratios are widely known.",
                    "Peluang prediksi tetap antara 0 dan 1; rasio odds dikenal luas.",
                ),
                (
                    "Odds are harder to explain than percentages.",
                    "Odds lebih sulit dijelaskan daripada persentase.",
                ),
                f'model = smf.logit("{f}", data=df).fit(); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Probit", "Probit"),
                (
                    "Your field reports probit (common in economics).",
                    "Bidang Anda melaporkan probit (umum di ekonomi).",
                ),
                (
                    "Same conclusions as logit in almost every case.",
                    "Kesimpulan sama dengan logit hampir selalu.",
                ),
                (
                    "Coefficients have no odds-ratio reading.",
                    "Koefisien tidak bisa dibaca sebagai rasio odds.",
                ),
                f'model = smf.probit("{f}", data=df).fit(); print(pm.explain(model))',
            ),
            option(
                "C",
                ("Linear probability model (OLS, HC3)", "Model peluang linear (OLS, HC3)"),
                (
                    "You want effects in percentage points and most chances are between 0.2 and 0.8.",
                    "Anda ingin efek dalam poin persentase dan sebagian besar peluang antara 0,2 dan 0,8.",
                ),
                ("Very easy to read.", "Sangat mudah dibaca."),
                (
                    "Can predict chances below 0 or above 1.",
                    "Bisa memprediksi peluang di bawah 0 atau di atas 1.",
                ),
                _ols_code(a, 'cov_type="HC3"'),
            ),
        ]
        checks = [
            (
                Msg(
                    "fit, calibration and perfect prediction (Hosmer-Lemeshow, link test, AUC and separation are in "
                    "the explain report); then weigh them",
                    "kecocokan, kalibrasi dan prediksi sempurna (Hosmer-Lemeshow, uji link, AUC dan separasi ada di "
                    "laporan explain); lalu timbang hasilnya",
                ),
                "print(pm.advise(model))",
            ),
        ]
        why = Msg(
            "A yes/no outcome needs a model that keeps predicted chances between 0 and 1; logit is the usual choice.",
            "Variabel hasil ya/tidak perlu model yang menjaga peluang prediksi antara 0 dan 1; logit adalah pilihan umum.",
        )
        return _Plan(opts, "A", why, checks, ["hosmer", "wooldridge"])
    if a.outcome == "category":
        opts = [
            option(
                "A",
                ("Multinomial logit", "Logit multinomial"),
                (
                    "The outcome is one of 3+ options with no order (brand, transport mode).",
                    "Variabel hasil salah satu dari 3+ pilihan tanpa urutan (merek, moda transportasi).",
                ),
                ("Standard and well known.", "Standar dan dikenal luas."),
                (
                    "Assumes adding or removing an option does not change the others' odds (IIA).",
                    "Mengasumsikan menambah atau menghapus pilihan tidak mengubah odds pilihan lain (IIA).",
                ),
                f'model = pm.multinomial("{f}", df); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Conditional logit", "Logit kondisional"),
                (
                    "Each person chose from a set of options with their own features (price of each option).",
                    "Tiap orang memilih dari sekumpulan pilihan dengan cirinya sendiri (harga tiap pilihan).",
                ),
                ("Uses the features of each option.", "Memakai ciri tiap pilihan."),
                (
                    "Needs the data in long form, one row per option.",
                    "Perlu data bentuk panjang, satu baris per pilihan.",
                ),
                'model = pm.conditional_logit("chosen ~ price + quality", df, group="choice_set"); print(pm.explain(model))',
            ),
            option(
                "C",
                ("Separate yes/no logits", "Logit ya/tidak terpisah"),
                (
                    "You care about one option against the rest.",
                    "Anda peduli satu pilihan dibanding sisanya.",
                ),
                ("Simple to read.", "Mudah dibaca."),
                ("Ignores that the choices compete.", "Mengabaikan bahwa pilihan saling bersaing."),
                f'df["picked_a"] = (df["{y}"] == "A").astype(int); model = smf.logit("picked_a ~ {" + ".join(a.x)}", data=df).fit()',
            ),
        ]
        checks = [
            (
                Msg(
                    "independence of irrelevant alternatives (IIA)",
                    "independensi pilihan yang tidak relevan (IIA)",
                ),
                "print(pm.iia(model))",
            )
        ]
        why = Msg(
            "Unordered categories need a model that gives each category its own effects; the multinomial logit does.",
            "Kategori tanpa urutan perlu model yang memberi tiap kategori efeknya sendiri; logit multinomial melakukannya.",
        )
        return _Plan(opts, "A", why, checks, ["long_freese", "hausman_mcfadden", "train"])
    if a.outcome == "count":
        opts = [
            option(
                "A",
                ("Poisson regression", "Regresi Poisson"),
                (
                    "The outcome counts events (visits, complaints, patents).",
                    "Variabel hasil menghitung kejadian (kunjungan, keluhan, paten).",
                ),
                (
                    "Never predicts negative counts; effects read as percentage changes.",
                    "Tidak pernah memprediksi cacah negatif; efek dibaca sebagai perubahan persen.",
                ),
                (
                    "Assumes the variance equals the mean, which the check below tests.",
                    "Mengasumsikan varians sama dengan rata-rata, yang diuji pemeriksaan di bawah.",
                ),
                f'model = smf.poisson("{f}", data=df).fit(); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Negative binomial regression", "Regresi binomial negatif"),
                (
                    "The counts vary more than their mean (overdispersion).",
                    "Cacah lebih bervariasi daripada rata-ratanya (overdispersi).",
                ),
                ("Honest p-values when counts are spread out.", "P-value jujur saat cacah menyebar."),
                ("One more parameter to explain.", "Satu parameter tambahan untuk dijelaskan."),
                f'model = smf.negativebinomial("{f}", data=df).fit(); print(pm.explain(model))',
            ),
            option(
                "C",
                ("Zero-inflated or hurdle model", "Model zero-inflated atau hurdle"),
                (
                    "There are far more zeros than the model expects.",
                    "Nol jauh lebih banyak daripada yang diharapkan model.",
                ),
                (
                    "Separates 'never' from 'not this time'.",
                    "Memisahkan 'tidak pernah' dari 'kali ini tidak'.",
                ),
                ("Two parts to explain.", "Dua bagian untuk dijelaskan."),
                f'model = pm.zero_inflated("{f}", df, dist="negbin"); print(pm.explain(model))',
            ),
            option(
                "D",
                ("PPML (gravity model)", "PPML (model gravitasi)"),
                (
                    "The outcome is a flow between places, such as trade, with many zeros.",
                    "Variabel hasil berupa aliran antartempat, seperti perdagangan, dengan banyak nol.",
                ),
                ("The standard estimator for trade flows.", "Estimator standar untuk aliran perdagangan."),
                (
                    "Needs pair and time fixed effects to be credible.",
                    "Perlu fixed effects pasangan dan waktu agar kredibel.",
                ),
                f'print(pm.ppml("{f}", df))',
            ),
        ]
        checks = [
            (
                Msg(
                    "variance larger than the mean (overdispersion)",
                    "varians lebih besar dari rata-rata (overdispersi)",
                ),
                "print(pm.overdispersion(model))",
            ),
            (Msg("too many zeros", "terlalu banyak nol"), "print(pm.excess_zeros(model))"),
        ]
        why = Msg(
            "Start with Poisson for counts; the two checks tell you whether to move to B or C.",
            "Mulai dengan Poisson untuk data cacah; dua pemeriksaan menunjukkan apakah perlu pindah ke B atau C.",
        )
        return _Plan(opts, "A", why, checks, ["cameron_trivedi", "zeileis_pscl", "santos_silva"])
    if a.outcome == "share":
        opts = [
            option(
                "A",
                ("Fractional logit", "Logit fraksional"),
                (
                    "The outcome is a share from 0 to 1 and can be exactly 0 or 1.",
                    "Variabel hasil berupa proporsi 0 sampai 1 dan bisa tepat 0 atau 1.",
                ),
                (
                    "Keeps predictions between 0 and 1; needs no shape assumption.",
                    "Menjaga prediksi antara 0 dan 1; tidak perlu asumsi bentuk.",
                ),
                ("Says little about the spread of the shares.", "Kurang menjelaskan sebaran proporsi."),
                f'model = pm.fractional("{f}", df); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Beta regression", "Regresi beta"),
                (
                    "Every share is strictly between 0 and 1.",
                    "Setiap proporsi berada tepat di antara 0 dan 1.",
                ),
                (
                    "Also models how spread out the shares are.",
                    "Juga memodelkan seberapa menyebar proporsinya.",
                ),
                ("Cannot use exact 0s or 1s.", "Tidak bisa memakai nilai tepat 0 atau 1."),
                f'model = pm.beta_regression("{f}", df); print(pm.explain(model))',
            ),
            option(
                "C",
                ("Linear regression on the share", "Regresi linear pada proporsi"),
                (
                    "A quick first look when most shares are in the middle.",
                    "Pandangan awal cepat bila sebagian besar proporsi di tengah.",
                ),
                ("Simple.", "Sederhana."),
                (
                    "Can predict shares below 0 or above 1.",
                    "Bisa memprediksi proporsi di bawah 0 atau di atas 1.",
                ),
                _ols_code(a, 'cov_type="HC3"'),
            ),
        ]
        checks = [
            (
                Msg(
                    "the model shape (RESET for fractional models)",
                    "bentuk model (RESET untuk model fraksional)",
                ),
                "print(pm.fractional_reset(model))",
            )
        ]
        why = Msg(
            "A share is bounded by 0 and 1; the fractional logit respects that and also accepts exact 0s and 1s.",
            "Proporsi dibatasi 0 dan 1; logit fraksional menghormati batas itu dan juga menerima nilai tepat 0 dan 1.",
        )
        return _Plan(opts, "A", why, checks, ["papke_wooldridge", "ferrari", "smithson"])
    return _survival(a)


def _survival(a: _Answers) -> _Plan:
    rhs = " + ".join(a.x)
    opts = [
        option(
            "A",
            ("Cox proportional hazards model", "Model proportional hazards Cox"),
            (
                "You want the effect of predictors on how fast the event happens.",
                "Anda ingin efek prediktor pada seberapa cepat kejadian terjadi.",
            ),
            (
                "Uses people who have not had the event yet; no shape assumed for time.",
                "Memakai orang yang belum mengalami kejadian; tidak mengasumsikan bentuk waktu.",
            ),
            (
                "Assumes each effect stays the same over time (checked in the report).",
                "Mengasumsikan tiap efek tetap sama sepanjang waktu (diperiksa dalam laporan).",
            ),
            f'print(pm.cox("{rhs}", df, time="time", event="event"))',
        ),
        option(
            "B",
            ("Kaplan-Meier curves and log-rank test", "Kurva Kaplan-Meier dan uji log-rank"),
            (
                "You compare survival between groups without other predictors.",
                "Anda membandingkan kelangsungan antarkelompok tanpa prediktor lain.",
            ),
            ("Clear pictures; no model assumptions.", "Gambar jelas; tanpa asumsi model."),
            ("Cannot adjust for other variables.", "Tidak bisa menyesuaikan variabel lain."),
            'print(pm.kaplan_meier(df, time="time", event="event", group="group")); '
            'print(pm.logrank(df, time="time", event="event", group="group"))',
        ),
        option(
            "C",
            ("Parametric survival model (Weibull)", "Model survival parametrik (Weibull)"),
            (
                "You need to predict times beyond the data or the effects change over time.",
                "Anda perlu memprediksi waktu di luar data atau efek berubah sepanjang waktu.",
            ),
            ("Gives predicted times directly.", "Memberi prediksi waktu secara langsung."),
            ("Wrong if the chosen shape does not fit.", "Keliru bila bentuk yang dipilih tidak cocok."),
            f'print(pm.survival_regression("{rhs}", df, time="time", event="event", dist="weibull"))',
        ),
    ]
    checks = [
        (
            Msg(
                "each effect stays the same over time (proportional hazards, in the Cox report)",
                "tiap efek tetap sama sepanjang waktu (proportional hazards, dalam laporan Cox)",
            ),
            'print(pm.cox("' + rhs + '", df, time="time", event="event"))',
        )
    ]
    rec = "B" if a.groups and a.predictors <= 1 and a.goal == "compare" else "A"
    why = Msg(
        "Time until an event needs survival methods, because people who have not had the event yet still count.",
        "Waktu sampai kejadian memerlukan metode survival, karena orang yang belum mengalami kejadian tetap dihitung.",
    )
    return _Plan(opts, rec, why, checks, ["kleinbaum", "therneau_grambsch", "grambsch_therneau"])


def _several_outcomes(a: _Answers) -> _Plan:
    rhs = " + ".join(a.x)
    opts = [
        option(
            "A",
            ("Seemingly unrelated regressions (SUR)", "Seemingly unrelated regressions (SUR)"),
            (
                "Several number outcomes explained at once, whose errors may be linked.",
                "Beberapa variabel hasil angka dijelaskan bersama, dengan galat yang mungkin terkait.",
            ),
            (
                "More precise estimates when the errors are linked.",
                "Estimasi lebih presisi bila galat terkait.",
            ),
            (
                "No gain when each equation has the same predictors.",
                "Tidak ada keuntungan bila tiap persamaan memakai prediktor yang sama.",
            ),
            "from linearmodels.system import SUR; "
            f'model = SUR.from_formula({{"eq1": "y1 ~ 1 + {rhs}", "eq2": "y2 ~ 1 + {rhs}"}}, df).fit(); '
            "print(pm.explain(model))",
        ),
        option(
            "B",
            ("One OLS regression per outcome", "Satu regresi OLS per variabel hasil"),
            ("The errors of the outcomes are not related.", "Galat antarvariabel hasil tidak terkait."),
            ("Simplest to report.", "Paling mudah dilaporkan."),
            ("Less precise when the errors are related.", "Kurang presisi bila galat terkait."),
            f'model = smf.ols("y1 ~ {rhs}", data=df).fit(); print(pm.explain(model))',
        ),
    ]
    checks = [
        (
            Msg(
                "are the equations' errors related (Breusch-Pagan LM)",
                "apakah galat antarpersamaan terkait (LM Breusch-Pagan)",
            ),
            "print(pm.equation_independence(model))",
        )
    ]
    why = Msg(
        "Several outcomes measured on the same cases often share unseen causes; SUR uses that link.",
        "Beberapa variabel hasil pada kasus yang sama sering berbagi penyebab tak terlihat; SUR memakai keterkaitan itu.",
    )
    return _Plan(opts, "A", why, checks, ["zellner", "breusch_pagan_1980"])


def _process(a: _Answers) -> _Plan:
    x, y = a.x[0], a.y
    m = a.mediators[0] if len(a.mediators) == 1 else list(a.mediators)
    ms = repr(m).replace("'", '"')
    chain = ms if len(a.mediators) > 1 else '["m1", "m2"]'
    notes: list[Msg] = []
    if a.outcome not in ("number", "rating"):
        notes.append(
            Msg(
                "plainmetrics' mediation and moderation treat the outcome as a number; a yes/no or count outcome is "
                "not supported there yet.",
                "Mediasi dan moderasi plainmetrics memperlakukan variabel hasil sebagai angka; variabel hasil ya/tidak "
                "atau cacah belum didukung di sana.",
            )
        )
    checks = [
        (
            Msg(
                "X comes before M and M before Y, in time or by theory",
                "X terjadi sebelum M dan M sebelum Y, dari waktu atau teori",
            ),
            "",
        ),
        (Msg("the weighing of the evidence", "penimbangan bukti"), "print(pm.advise(report))"),
    ]
    if a.mediators and a.moderators:
        w = a.moderators[0]
        opts = [
            option(
                "A",
                (
                    "Moderated mediation, first stage (PROCESS model 7)",
                    "Mediasi termoderasi tahap pertama (PROCESS model 7)",
                ),
                ("W changes how strongly X moves M.", "W mengubah seberapa kuat X menggerakkan M."),
                (
                    "Gives the indirect effect at low, middle and high W and the index of moderated mediation.",
                    "Memberi efek tidak langsung pada W rendah, sedang dan tinggi serta indeks mediasi termoderasi.",
                ),
                (
                    "Needs a larger sample than plain mediation.",
                    "Perlu sampel lebih besar daripada mediasi biasa.",
                ),
                f'report = pm.moderated_mediation(df, x="{x}", m={ms}, y="{y}", w="{w}", stage="a"); print(report)',
            ),
            option(
                "B",
                (
                    "Moderated mediation, second stage (PROCESS model 14)",
                    "Mediasi termoderasi tahap kedua (PROCESS model 14)",
                ),
                ("W changes how strongly M moves Y.", "W mengubah seberapa kuat M menggerakkan Y."),
                ("Same reports as A for the second path.", "Laporan sama dengan A untuk jalur kedua."),
                ("Same sample needs as A.", "Kebutuhan sampel sama dengan A."),
                f'report = pm.moderated_mediation(df, x="{x}", m={ms}, y="{y}", w="{w}", stage="b"); print(report)',
            ),
            option(
                "C",
                ("Mediated moderation (PROCESS model 8)", "Moderasi termediasi (PROCESS model 8)"),
                (
                    "Your question is whether the X-by-W interaction works through M.",
                    "Pertanyaan Anda adalah apakah interaksi X dan W bekerja melalui M.",
                ),
                (
                    "Answers the interaction-through-M question directly.",
                    "Menjawab pertanyaan interaksi-melalui-M secara langsung.",
                ),
                ("Less common; explain it carefully.", "Kurang umum; jelaskan dengan hati-hati."),
                f'report = pm.mediated_moderation(df, x="{x}", w="{w}", m={ms}, y="{y}"); print(report)',
            ),
        ]
        why = Msg(
            "With both a mediator and a moderator the question is whether the indirect effect depends on W; "
            "pick A or B by which path your theory says W changes.",
            "Dengan mediator dan moderator sekaligus, pertanyaannya apakah efek tidak langsung bergantung pada W; "
            "pilih A atau B sesuai jalur yang menurut teori Anda diubah oleh W.",
        )
        rec = "A"
        sources = ["hayes", "hayes_2015", "preacher_hayes"]
    elif a.mediators:
        opts = [
            option(
                "A",
                ("Simple mediation (PROCESS model 4)", "Mediasi sederhana (PROCESS model 4)"),
                ("One mediator carries the effect of X to Y.", "Satu mediator membawa efek X ke Y."),
                (
                    "Bootstrap interval for the indirect effect, the modern standard.",
                    "Selang bootstrap untuk efek tidak langsung, standar modern.",
                ),
                (
                    "Cannot prove cause by itself; needs a sound order of X, M and Y.",
                    "Tidak bisa membuktikan sebab dengan sendirinya; perlu urutan X, M dan Y yang masuk akal.",
                ),
                f'report = pm.mediation(df, x="{x}", m="{a.mediators[0]}", y="{y}"); print(report)',
            ),
            option(
                "B",
                (
                    "Parallel mediation (PROCESS model 4, several mediators)",
                    "Mediasi paralel (PROCESS model 4, beberapa mediator)",
                ),
                ("Several mediators work side by side.", "Beberapa mediator bekerja berdampingan."),
                (
                    "Compares the mediators fairly in one model.",
                    "Membandingkan mediator secara adil dalam satu model.",
                ),
                ("Needs more cases.", "Perlu lebih banyak kasus."),
                f'report = pm.mediation(df, x="{x}", m={chain}, y="{y}"); print(report)',
            ),
            option(
                "C",
                ("Serial mediation (PROCESS model 6)", "Mediasi serial (PROCESS model 6)"),
                (
                    "The mediators form a chain: X -> M1 -> M2 -> Y.",
                    "Mediator membentuk rantai: X -> M1 -> M2 -> Y.",
                ),
                ("Tests the chain itself.", "Menguji rantai itu sendiri."),
                (
                    "At most 4 mediators; the order must come from theory.",
                    "Paling banyak 4 mediator; urutan harus dari teori.",
                ),
                f'report = pm.mediation(df, x="{x}", m={chain}, y="{y}", serial=True); print(report)',
            ),
        ]
        rec = "A" if len(a.mediators) == 1 else "B"
        why = Msg(
            "A mediator question asks whether X affects Y through M; the bootstrap test of the indirect effect "
            "is the recommended method (Hayes, 2022).",
            "Pertanyaan mediator menanyakan apakah X memengaruhi Y melalui M; uji bootstrap efek tidak langsung "
            "adalah metode yang disarankan (Hayes, 2022).",
        )
        sources = ["hayes", "preacher_hayes", "zhao"]
    else:
        w = a.moderators[0]
        z = a.moderators[1] if len(a.moderators) > 1 else "z"
        opts = [
            option(
                "A",
                ("Simple moderation (PROCESS model 1)", "Moderasi sederhana (PROCESS model 1)"),
                ("One moderator W changes the effect of X on Y.", "Satu moderator W mengubah efek X pada Y."),
                (
                    "Simple slopes and the Johnson-Neyman range show where the effect holds.",
                    "Simple slope dan rentang Johnson-Neyman menunjukkan di mana efek berlaku.",
                ),
                (
                    "Interactions need larger samples to detect.",
                    "Interaksi perlu sampel lebih besar untuk terdeteksi.",
                ),
                f'report = pm.moderation(df, x="{x}", w="{w}", y="{y}"); print(report)',
            ),
            option(
                "B",
                ("Two moderators (PROCESS model 2)", "Dua moderator (PROCESS model 2)"),
                (
                    "Two moderators each change the effect of X.",
                    "Dua moderator masing-masing mengubah efek X.",
                ),
                ("Both moderators in one model.", "Kedua moderator dalam satu model."),
                ("More to explain.", "Lebih banyak yang perlu dijelaskan."),
                f'report = pm.moderation(df, x="{x}", w="{w}", z="{z}", y="{y}"); print(report)',
            ),
            option(
                "C",
                ("Three-way interaction (PROCESS model 3)", "Interaksi tiga arah (PROCESS model 3)"),
                ("The moderation by W itself depends on Z.", "Moderasi oleh W sendiri bergantung pada Z."),
                ("Answers the most detailed question.", "Menjawab pertanyaan paling rinci."),
                ("Needs a large sample; hard to explain.", "Perlu sampel besar; sulit dijelaskan."),
                f'report = pm.moderation(df, x="{x}", w="{w}", z="{z}", y="{y}", three_way=True); print(report)',
            ),
        ]
        rec = "B" if len(a.moderators) > 1 else "A"
        why = Msg(
            "A moderator question asks whether the effect of X depends on W; an interaction model with simple "
            "slopes answers it.",
            "Pertanyaan moderator menanyakan apakah efek X bergantung pada W; model interaksi dengan simple slope "
            "menjawabnya.",
        )
        sources = ["hayes", "aguinis"]
    if a.latent:
        opts.append(
            option(
                chr(ord("A") + len(opts)),
                ("PLS-SEM with the constructs themselves", "PLS-SEM dengan konstruknya langsung"),
                (
                    "Your variables are questionnaire constructs measured by several items.",
                    "Variabel Anda berupa konstruk kuesioner yang diukur dengan beberapa butir.",
                ),
                (
                    "Models measurement and paths together, with bootstrapped indirect effects.",
                    "Memodelkan pengukuran dan jalur sekaligus, dengan efek tidak langsung hasil bootstrap.",
                ),
                (
                    "Needs every item named in the model; results depend on the model you specify.",
                    "Semua butir harus ditulis dalam model; hasilnya bergantung pada model yang Anda tetapkan.",
                ),
                'fit = pm.pls_sem(df, "X =~ x1 + x2 + x3; M =~ m1 + m2 + m3; Y =~ y1 + y2 + y3; M ~ X; Y ~ X + M", seed=1); print(fit); print(pm.advise(fit))',
            )
        )
        checks.insert(
            0,
            (
                Msg(
                    "each construct's items hang together (reliability and validity)",
                    "butir tiap konstruk saling konsisten (reliabilitas dan validitas)",
                ),
                'print(pm.reliability(df, {"construct": ["item1", "item2", "item3"]}))',
            ),
        )
        notes.append(
            Msg(
                "With construct scores, check reliability first and average each construct's items; with PLS-SEM "
                "(pm.pls_sem), the items enter the model directly.",
                "Dengan skor konstruk, periksa reliabilitas dulu lalu rata-ratakan butir tiap konstruk; dengan "
                "PLS-SEM (pm.pls_sem), butir masuk langsung ke dalam model.",
            )
        )
        sources = sources + ["hair_pls"]
    return _Plan(opts, rec, why, checks, sources, notes)


def _latent(a: _Answers) -> _Plan:
    opts = [
        option(
            "A",
            ("Reliability check, then scores and regression", "Cek reliabilitas, lalu skor dan regresi"),
            (
                "Each construct is measured by several questionnaire items.",
                "Tiap konstruk diukur dengan beberapa butir kuesioner.",
            ),
            (
                "Available today; easy to report (alpha, omega, AVE, HTMT).",
                "Tersedia hari ini; mudah dilaporkan (alpha, omega, AVE, HTMT).",
            ),
            (
                "Averaging items ignores measurement error.",
                "Merata-ratakan butir mengabaikan galat pengukuran.",
            ),
            'print(pm.reliability(df, {"construct": ["item1", "item2", "item3"]})); '
            'df["construct"] = df[["item1", "item2", "item3"]].mean(axis=1)',
        ),
        option(
            "B",
            (
                "CB-SEM and confirmatory factor analysis (CFA)",
                "CB-SEM dan analisis faktor konfirmatori (CFA)",
            ),
            (
                "You test a theory-driven measurement model with fit indices.",
                "Anda menguji model pengukuran berbasis teori dengan indeks kecocokan.",
            ),
            (
                "Tests the whole model (CFI, TLI, RMSEA, SRMR) and corrects for measurement error.",
                "Menguji seluruh model (CFI, TLI, RMSEA, SRMR) dan mengoreksi galat pengukuran.",
            ),
            (
                "Needs about 200 or more respondents and a model that fits.",
                "Perlu sekitar 200 responden atau lebih dan model yang cocok.",
            ),
            'fit = pm.cfa("A =~ a1 + a2 + a3; B =~ b1 + b2 + b3", df); print(fit); print(pm.advise(fit))',
        ),
        option(
            "C",
            ("PLS-SEM", "PLS-SEM"),
            (
                "You predict constructs in a complex model with a small sample.",
                "Anda memprediksi konstruk dalam model kompleks dengan sampel kecil.",
            ),
            (
                "Works with smaller samples and formative constructs; reports prediction (PLSpredict).",
                "Bisa dengan sampel lebih kecil dan konstruk formatif; melaporkan prediksi (PLSpredict).",
            ),
            (
                "No overall fit test like CB-SEM.",
                "Tidak ada uji kecocokan model keseluruhan seperti CB-SEM.",
            ),
            'fit = pm.pls_sem(df, "X =~ x1 + x2 + x3; M =~ m1 + m2 + m3; Y =~ y1 + y2 + y3; M ~ X; Y ~ X + M", seed=1); print(fit); print(pm.advise(fit))',
        ),
    ]
    checks = [
        (
            Msg("reliability and validity of each construct", "reliabilitas dan validitas tiap konstruk"),
            'print(pm.reliability(df, {"construct": ["item1", "item2", "item3"]}))',
        )
    ]
    why = Msg(
        "Questionnaire constructs must first be shown to be reliable and valid; option A does that with item "
        "averages, while B (theory testing) and C (prediction) model the constructs directly.",
        "Konstruk kuesioner harus terbukti reliabel dan valid lebih dulu; opsi A melakukannya dengan rata-rata "
        "butir, sedangkan B (menguji teori) dan C (prediksi) memodelkan konstruknya langsung.",
    )
    checks.append(
        (
            Msg("a path diagram of the model, for the thesis", "diagram jalur model, untuk skripsi"),
            'fit = pm.sem("A =~ a1 + a2 + a3; B =~ b1 + b2 + b3; B ~ A", df); print(fit); fig = pm.path_diagram(fit)',
        )
    )
    return _Plan(opts, "A", why, checks, ["nunnally", "hair", "kline", "hair_pls"], [])


def _clustered(a: _Answers) -> _Plan:
    fam = {"yes_no": "binomial", "count": "poisson"}.get(a.outcome or "", "gaussian")
    fit = 'cov_type="cluster", cov_kwds={"groups": df["cluster"]}'
    first = (
        f'model = smf.logit("{a.formula}", data=df).fit({fit}); print(pm.explain(model))'
        if a.outcome == "yes_no"
        else _ols_code(a, fit)
    )
    opts = [
        option(
            "A",
            ("Regression with cluster-robust standard errors", "Regresi dengan galat baku cluster-robust"),
            (
                "People are nested in groups (students in classes, staff in branches) and you care about individual effects.",
                "Orang bersarang dalam kelompok (siswa dalam kelas, staf dalam cabang) dan Anda peduli efek individu.",
            ),
            ("Honest p-values with a familiar model.", "P-value jujur dengan model yang sudah dikenal."),
            ("Needs about 30+ groups.", "Perlu sekitar 30+ kelompok."),
            first,
        ),
        option(
            "B",
            ("Generalized estimating equations (GEE)", "Generalized estimating equations (GEE)"),
            (
                "You want the average effect across groups for any kind of outcome.",
                "Anda ingin efek rata-rata antarkelompok untuk jenis variabel hasil apa pun.",
            ),
            (
                "Handles yes/no and counts; robust to the wrong correlation guess.",
                "Menangani ya/tidak dan cacah; tahan terhadap tebakan korelasi yang keliru.",
            ),
            ("Needs many groups.", "Perlu banyak kelompok."),
            f'model = pm.gee("{a.formula}", df, group="cluster", family="{fam}"); print(pm.explain(model))',
        ),
        option(
            "C",
            ("Multilevel (mixed) model", "Model multilevel (campuran)"),
            (
                "You want to explain differences between the groups themselves.",
                "Anda ingin menjelaskan perbedaan antarkelompok itu sendiri.",
            ),
            (
                "Splits the variance between and within groups (ICC) and allows group-level predictors.",
                "Memisahkan varians antar dan dalam kelompok (ICC) dan mengizinkan prediktor tingkat kelompok.",
            ),
            (
                "Linear outcomes only here; needs enough groups (about 30) for group-level effects.",
                "Di sini hanya untuk variabel hasil linear; perlu cukup kelompok (sekitar 30) untuk efek tingkat kelompok.",
            ),
            f'fit = pm.multilevel("{a.formula}", df, groups="cluster"); print(fit); print(pm.advise(fit))'
            if a.outcome in ("number", "rating")
            else "",
        ),
    ]
    why = Msg(
        "People in the same group are alike, so plain standard errors are too small; clustering fixes that.",
        "Orang dalam kelompok yang sama cenderung mirip, jadi galat baku biasa terlalu kecil; clustering memperbaikinya.",
    )
    checks = [
        (
            Msg(
                "you have enough groups (30+) for cluster-robust errors",
                "jumlah kelompok cukup (30+) untuk galat cluster-robust",
            ),
            'df["cluster"].nunique()',
        )
    ]
    rec = "B" if a.outcome == "count" else "A"
    return _Plan(opts, rec, why, checks, ["cameron_miller", "liang_zeger", "raudenbush"], [])


def _panel(a: _Answers) -> _Plan:
    rhs = " + ".join(a.x)
    if a.outcome == "yes_no":
        opts = [
            option(
                "A",
                ("Random effects logit", "Logit random effects"),
                (
                    "Yes/no outcome seen several times for the same units.",
                    "Variabel hasil ya/tidak terlihat beberapa kali pada unit yang sama.",
                ),
                (
                    "Keeps every unit and estimates time-constant predictors.",
                    "Mempertahankan semua unit dan mengestimasi prediktor yang tetap.",
                ),
                (
                    "Assumes unit effects are unrelated to the predictors.",
                    "Mengasumsikan efek unit tidak terkait dengan prediktor.",
                ),
                f'model = pm.re_logit("{a.formula}", df, group="id"); print(pm.explain(model))',
            ),
            option(
                "B",
                ("Fixed effects (conditional) logit", "Logit fixed effects (kondisional)"),
                (
                    "Unseen unit traits may drive both the predictors and the outcome.",
                    "Ciri unit yang tak terlihat bisa memengaruhi prediktor dan hasil sekaligus.",
                ),
                ("Removes every time-constant trait of a unit.", "Menghapus semua ciri unit yang tetap."),
                (
                    "Drops units whose outcome never changes.",
                    "Membuang unit yang hasilnya tidak pernah berubah.",
                ),
                f'model = pm.fe_logit("{a.formula}", df, group="id"); print(pm.explain(model))',
            ),
            option(
                "C",
                ("GEE (population average)", "GEE (rata-rata populasi)"),
                (
                    "You want the average effect for the whole population.",
                    "Anda ingin efek rata-rata untuk seluruh populasi.",
                ),
                ("Robust and simple to read.", "Robust dan mudah dibaca."),
                ("Not a within-unit effect.", "Bukan efek di dalam unit."),
                f'model = pm.gee("{a.formula}", df, group="id", family="binomial"); print(pm.explain(model))',
            ),
        ]
        checks = [
            (
                Msg(
                    "do the units really differ (random effect test)",
                    "apakah unit benar-benar berbeda (uji efek acak)",
                ),
                "print(pm.random_effect_test(model))",
            )
        ]
        why = Msg(
            "Repeated yes/no answers from the same units are linked; a random effects logit models that link.",
            "Jawaban ya/tidak berulang dari unit yang sama saling terkait; logit random effects memodelkan keterkaitan itu.",
        )
        return _Plan(opts, "A", why, checks, ["rabe_hesketh", "wooldridge2010", "liang_zeger"])
    if a.outcome in ("count", "share"):
        first = (
            f'model = pm.gee("{a.formula}", df, group="id", family="poisson"); print(pm.explain(model))'
            if a.outcome == "count"
            else "import statsmodels.api as sm; "
            f'model = smf.glm("{a.formula}", data=df, family=sm.families.Binomial()).fit('
            'cov_type="cluster", cov_kwds={"groups": df["id"]}); print(pm.explain(model))'
        )
        opts = [
            option(
                "A",
                ("GEE (Poisson)", "GEE (Poisson)")
                if a.outcome == "count"
                else (
                    "Fractional logit with cluster-robust errors",
                    "Logit fraksional dengan galat cluster-robust",
                ),
                (
                    "Counts or shares seen several times for the same units.",
                    "Cacah atau proporsi terlihat beberapa kali pada unit yang sama.",
                ),
                (
                    "Fits the outcome type and the repeated measures.",
                    "Sesuai jenis hasil dan pengukuran berulang.",
                ),
                (
                    "Gives population-average, not within-unit, effects.",
                    "Memberi efek rata-rata populasi, bukan di dalam unit.",
                ),
                first,
            ),
            option(
                "B",
                ("Fixed effects regression on the outcome", "Regresi fixed effects pada variabel hasil"),
                (
                    "You need within-unit effects and the values are far from the limits.",
                    "Anda perlu efek di dalam unit dan nilainya jauh dari batas.",
                ),
                ("Removes unit traits.", "Menghapus ciri unit."),
                ("Ignores the outcome's limits.", "Mengabaikan batas variabel hasil."),
                "from linearmodels import PanelOLS; "
                f'fe = PanelOLS.from_formula("{a.y} ~ 1 + {rhs} + EntityEffects", df.set_index(["id", "year"])).fit(); print(pm.explain(fe))',
            ),
        ]
        checks = (
            [
                (
                    Msg("the working correlation fits (QIC)", "korelasi kerja cocok (QIC)"),
                    "print(pm.qic(model))",
                )
            ]
            if a.outcome == "count"
            else []
        )
        why = Msg(
            "Repeated counts and shares need a model for their type that also allows for the repeated measures.",
            "Cacah dan proporsi berulang perlu model sesuai jenisnya yang juga memperhitungkan pengukuran berulang.",
        )
        return _Plan(opts, "A", why, checks, ["liang_zeger", "papke_wooldridge", "wooldridge2010"])
    notes: list[Msg] = []
    if a.outcome == "category":
        notes.append(
            Msg(
                "A panel model for unordered categories is not in plainmetrics; fit a multinomial logit per period "
                "(pm.multinomial) or turn the outcome into yes/no.",
                "Model panel untuk kategori tanpa urutan belum ada di plainmetrics; jalankan logit multinomial per "
                "periode (pm.multinomial) atau ubah hasil menjadi ya/tidak.",
            )
        )
    elif a.outcome == "rating":
        notes.append(
            Msg(
                "The rating is treated as a number here; that is fine for 7+ points or averaged items.",
                "Rating diperlakukan sebagai angka di sini; itu wajar untuk 7+ titik atau rata-rata butir.",
            )
        )
    panel = 'df.set_index(["id", "year"])'
    opts = [
        option(
            "A",
            ("Fixed effects", "Fixed effects"),
            (
                "Unseen, unchanging traits of each unit may drive both X and Y.",
                "Ciri tiap unit yang tak terlihat dan tetap bisa memengaruhi X dan Y sekaligus.",
            ),
            (
                "Removes all time-constant traits, the safest causal reading.",
                "Menghapus semua ciri yang tetap, pembacaan kausal paling aman.",
            ),
            (
                "Cannot estimate predictors that never change.",
                "Tidak bisa mengestimasi prediktor yang tidak pernah berubah.",
            ),
            "from linearmodels import PanelOLS; "
            f'fe = PanelOLS.from_formula("{a.y} ~ 1 + {rhs} + EntityEffects", {panel}).fit(cov_type="clustered", cluster_entity=True); print(pm.explain(fe))',
        ),
        option(
            "B",
            ("Random effects", "Random effects"),
            (
                "Unit traits are unrelated to X (the Hausman test does not reject).",
                "Ciri unit tidak terkait dengan X (uji Hausman tidak menolak).",
            ),
            (
                "More precise; keeps time-constant predictors.",
                "Lebih presisi; mempertahankan prediktor yang tetap.",
            ),
            ("Biased if unit traits are related to X.", "Bias bila ciri unit terkait dengan X."),
            "from linearmodels import RandomEffects; "
            f're = RandomEffects.from_formula("{a.y} ~ 1 + {rhs}", {panel}).fit(); print(pm.explain(re))',
        ),
        option(
            "C",
            ("Dynamic panel GMM (Arellano-Bond)", "GMM panel dinamis (Arellano-Bond)"),
            (
                "Last period's Y drives this period's Y, with many units and few periods.",
                "Y periode lalu memengaruhi Y periode ini, dengan banyak unit dan sedikit periode.",
            ),
            ("Handles the lagged outcome correctly.", "Menangani hasil periode lalu dengan benar."),
            (
                "Sensitive to instrument choices; needs many units.",
                "Peka terhadap pilihan instrumen; perlu banyak unit.",
            ),
            f'ab = pm.arellano_bond(df, "{a.y}", {{"{a.x[0]}": [0]}}, entity="id", time="year"); print(pm.explain(ab))',
        ),
    ]
    checks = [
        (
            Msg("fixed or random effects (Hausman test)", "fixed atau random effects (uji Hausman)"),
            "print(pm.hausman(fe, re))",
        ),
        (
            Msg("do units differ at all (poolability)", "apakah unit memang berbeda (poolability)"),
            "print(pm.poolability(fe))",
        ),
    ]
    why = Msg(
        "With the same units over several periods, fixed effects remove every unchanging unit trait; the Hausman "
        "test says whether random effects are safe instead.",
        "Dengan unit yang sama pada beberapa periode, fixed effects menghapus semua ciri unit yang tetap; uji "
        "Hausman menunjukkan apakah random effects aman dipakai.",
    )
    return _Plan(opts, "A", why, checks, ["wooldridge2010", "arellano_bond", "roodman"], notes)


def _time_series(a: _Answers) -> _Plan:
    y, x0 = a.y, a.x[0]
    opts = [
        option(
            "A",
            ("ARIMA", "ARIMA"),
            (
                "You forecast one series from its own past.",
                "Anda meramal satu deret dari masa lalunya sendiri.",
            ),
            (
                "The standard forecasting model with clear checks.",
                "Model peramalan standar dengan pemeriksaan yang jelas.",
            ),
            (
                "Needs a steady (stationary) series or differencing.",
                "Perlu deret yang stabil (stasioner) atau differencing.",
            ),
            "from statsmodels.tsa.arima.model import ARIMA; "
            f'model = ARIMA(df["{y}"], order=(1, 1, 1)).fit(); print(pm.explain(model))',
        ),
        option(
            "B",
            ("Exponential smoothing (ETS)", "Exponential smoothing (ETS)"),
            (
                "The series has a trend or season and you mainly want forecasts.",
                "Deret memiliki tren atau musim dan Anda terutama ingin ramalan.",
            ),
            ("Simple and often accurate.", "Sederhana dan sering akurat."),
            ("Says little about causes.", "Kurang menjelaskan penyebab."),
            f'print(pm.ets(df["{y}"], trend="add"))',
        ),
        option(
            "C",
            ("ARDL with the bounds test", "ARDL dengan uji bounds"),
            (
                "You study how X affects Y over time, and some series may wander.",
                "Anda meneliti bagaimana X memengaruhi Y sepanjang waktu, dan sebagian deret mungkin mengembara.",
            ),
            (
                "Works whether the series are steady or wandering; gives short- and long-run effects.",
                "Berlaku baik deret stabil maupun mengembara; memberi efek jangka pendek dan panjang.",
            ),
            (
                "Not for series that need differencing twice.",
                "Tidak untuk deret yang perlu differencing dua kali.",
            ),
            "from statsmodels.tsa.ardl import ARDL; "
            f'model = ARDL(df["{y}"], 2, df[["{x0}"]], 2).fit(); print(pm.explain(model)); print(pm.bounds_test(model, case=3))',
        ),
        option(
            "D",
            ("VAR with Granger causality", "VAR dengan kausalitas Granger"),
            ("Several series all affect each other.", "Beberapa deret saling memengaruhi."),
            ("No need to say which is the cause first.", "Tidak perlu menentukan penyebab lebih dulu."),
            ("Many parameters; needs long series.", "Banyak parameter; perlu deret panjang."),
            "from statsmodels.tsa.api import VAR; "
            f'model = VAR(df[["{y}", "{x0}"]]).fit(2); print(pm.explain(model))',
        ),
        option(
            "E",
            ("GARCH (volatility)", "GARCH (volatilitas)"),
            (
                "You study risk: how much returns jump around and how long calm or storms last.",
                "Anda meneliti risiko: seberapa besar imbal hasil bergejolak dan berapa lama tenang atau badai bertahan.",
            ),
            ("The standard volatility model.", "Model volatilitas standar."),
            (
                "Needs long, frequent data such as daily returns.",
                "Perlu data panjang dan sering seperti imbal hasil harian.",
            ),
            "from arch import arch_model; "
            f'model = arch_model(df["{y}"]).fit(disp="off"); print(pm.explain(model))',
        ),
    ]
    checks = [
        (
            Msg(
                "does each series wander (ADF and KPSS together)",
                "apakah tiap deret mengembara (ADF dan KPSS bersama)",
            ),
            f'print(pm.stationarity(df["{y}"]))',
        )
    ]
    if a.predictors == 0:
        rec = "A"
        why = Msg(
            "Forecasting one series from its past is the job ARIMA was built for; ETS is a strong simple rival.",
            "Meramal satu deret dari masa lalunya adalah tugas yang dirancang untuk ARIMA; ETS pesaing sederhana yang kuat.",
        )
    elif a.goal == "forecast":
        rec = "D"
        why = Msg(
            "When other series help forecast yours, a VAR uses all their pasts together.",
            "Bila deret lain membantu meramal deret Anda, VAR memakai masa lalu semua deret itu bersama.",
        )
    else:
        rec = "C"
        why = Msg(
            "To see how X affects Y over time without first knowing whether each series wanders, ARDL with the "
            "bounds test is the safest start.",
            "Untuk melihat bagaimana X memengaruhi Y sepanjang waktu tanpa harus tahu dulu apakah tiap deret "
            "mengembara, ARDL dengan uji bounds adalah awal paling aman.",
        )
    return _Plan(
        opts, rec, why, checks, ["box_jenkins", "hyndman", "pss", "lutkepohl", "bollerslev_1986", "enders"]
    )


def _spatial(a: _Answers) -> _Plan:
    f, y = a.formula, a.y
    opts = [
        option(
            "A",
            (
                "OLS, then spatial diagnostics, then a spatial model",
                "OLS, lalu diagnostik spasial, lalu model spasial",
            ),
            (
                "Your rows are places (districts, cities) and neighbours may affect each other.",
                "Baris Anda berupa tempat (kabupaten, kota) dan tetangga bisa saling memengaruhi.",
            ),
            (
                "The diagnostics say whether you need a lag or an error model.",
                "Diagnostik menunjukkan apakah Anda perlu model lag atau model error.",
            ),
            ("Needs a neighbour (weights) matrix w.", "Perlu matriks tetangga (bobot) w."),
            f'ols = smf.ols("{f}", data=df).fit(); print(pm.spatial_diagnostics(ols, w)); '
            f'print(pm.spatial_regression("{f}", df, w, model="lag"))',
        ),
        option(
            "B",
            ("Moran's I on the outcome", "Moran's I pada variabel hasil"),
            (
                "You first want to know if nearby places are alike.",
                "Anda ingin tahu dulu apakah tempat berdekatan mirip.",
            ),
            ("One clear number.", "Satu angka yang jelas."),
            ("Does not explain why.", "Tidak menjelaskan alasannya."),
            f'print(pm.morans_i(df["{y}"], w))',
        ),
        _planned_option(
            "C",
            "spatial_more",
            (
                "Both a spatial lag and a spatial error, or neighbours' X too.",
                "Lag spasial dan error spasial sekaligus, atau X tetangga juga.",
            ),
        ),
    ]
    checks = [
        (
            Msg("spatial links left in the OLS errors", "keterkaitan spasial yang tersisa di galat OLS"),
            "print(pm.spatial_diagnostics(ols, w))",
        )
    ]
    why = Msg(
        "Neighbouring places share shocks; start with OLS and let the spatial diagnostics pick the model.",
        "Tempat yang bertetangga berbagi guncangan; mulai dengan OLS dan biarkan diagnostik spasial memilih model.",
    )
    return _Plan(
        opts, "A", why, checks, ["anselin", "anselin_1996", "lesage_pace"], [_planned("spatial_more")]
    )


def _effect(a: _Answers) -> _Plan:
    y, xs = a.y, list(a.x)
    xs_code = repr(xs).replace("'", '"')
    d = a.design
    if d in ("before_after", "staggered"):
        did = option(
            "A" if d == "before_after" else "B",
            ("Difference-in-differences (DiD)", "Difference-in-differences (DiD)"),
            (
                "A treated and a control group, each seen before and after the treatment.",
                "Kelompok perlakuan dan kontrol, masing-masing diamati sebelum dan sesudah perlakuan.",
            ),
            (
                "Removes fixed differences between the groups and common shocks over time.",
                "Menghapus perbedaan tetap antarkelompok dan guncangan bersama sepanjang waktu.",
            ),
            (
                "Needs the groups to move in parallel before the treatment.",
                "Perlu kedua kelompok bergerak sejajar sebelum perlakuan.",
            ),
            f'print(pm.did(df, outcome="{y}", treated="treated", post="post", unit="id", time="year"))',
        )
        es = option(
            "B" if d == "before_after" else "A",
            ("Event study", "Studi peristiwa (event study)"),
            (
                "Several periods before and after, or units treated at different times.",
                "Beberapa periode sebelum dan sesudah, atau unit diperlakukan pada waktu berbeda.",
            ),
            (
                "Shows the effect period by period and lets you see the pre-trends.",
                "Menunjukkan efek per periode dan memperlihatkan tren sebelum perlakuan.",
            ),
            ("Needs more periods.", "Perlu lebih banyak periode."),
            f'print(pm.event_study(df, outcome="{y}", unit="id", time="year", treat_time="treat_year"))',
        )
        opts = sorted([did, es], key=lambda o: o.letter)
        if d == "before_after":
            opts.append(
                option(
                    "C",
                    ("Matching, then DiD", "Matching, lalu DiD"),
                    (
                        "The groups differed a lot before the treatment.",
                        "Kelompok sangat berbeda sebelum perlakuan.",
                    ),
                    ("Compares like with like.", "Membandingkan yang sebanding."),
                    ("Only balances what you measured.", "Hanya menyeimbangkan yang Anda ukur."),
                    f'print(pm.match(df, treatment="treated", covariates={xs_code}))',
                )
            )
            notes: list[Msg] = []
        else:
            opts.append(
                _planned_option(
                    "C",
                    "staggered_did",
                    (
                        "Units start treatment at different times and effects change over time.",
                        "Unit mulai diperlakukan pada waktu berbeda dan efek berubah sepanjang waktu.",
                    ),
                )
            )
            notes = [_planned("staggered_did")]
        checks = [
            (
                Msg(
                    "parallel trends before the treatment (the leads in the event study)",
                    "tren sejajar sebelum perlakuan (lead pada event study)",
                ),
                f'print(pm.event_study(df, outcome="{y}", unit="id", time="year", treat_time="treat_year"))',
            )
        ]
        why = Msg(
            "A before/after comparison with a control group is what difference-in-differences is built for; "
            "with treatment starting at different times, the event study is safer.",
            "Perbandingan sebelum/sesudah dengan kelompok kontrol adalah tujuan difference-in-differences; "
            "bila perlakuan dimulai pada waktu berbeda, event study lebih aman.",
        )
        return _Plan(
            opts, "A", why, checks, ["angrist_pischke", "roth", "goodman_bacon", "callaway_santanna"], notes
        )
    if d == "treated_untreated":
        opts = [
            option(
                "A",
                ("Propensity score matching", "Propensity score matching"),
                (
                    "Some cases chose (or got) the treatment and you only see them after.",
                    "Sebagian kasus memilih (atau mendapat) perlakuan dan Anda hanya melihat sesudahnya.",
                ),
                (
                    "Compares treated cases with similar untreated ones.",
                    "Membandingkan kasus perlakuan dengan kasus serupa tanpa perlakuan.",
                ),
                ("Only balances what you measured.", "Hanya menyeimbangkan yang Anda ukur."),
                f'print(pm.match(df, treatment="treated", covariates={xs_code}, outcome="{y}"))',
            ),
            option(
                "B",
                ("Inverse probability weighting", "Inverse probability weighting"),
                (
                    "You want to keep every case instead of matched pairs.",
                    "Anda ingin mempertahankan semua kasus, bukan pasangan.",
                ),
                ("Uses all the data.", "Memakai semua data."),
                ("Extreme weights can make it unstable.", "Bobot ekstrem bisa membuatnya tidak stabil."),
                f'print(pm.match(df, treatment="treated", covariates={xs_code}, outcome="{y}", method="weighting"))',
            ),
            option(
                "C",
                ("Regression with control variables", "Regresi dengan variabel kontrol"),
                (
                    "Treated and untreated cases overlap well.",
                    "Kasus perlakuan dan tanpa perlakuan tumpang tindih dengan baik.",
                ),
                ("Simple and familiar.", "Sederhana dan sudah dikenal."),
                (
                    "Relies on the straight-line form being right.",
                    "Bergantung pada bentuk garis lurus yang benar.",
                ),
                f'model = smf.ols("{y} ~ treated + {" + ".join(xs)}", data=df).fit(cov_type="HC3"); print(pm.explain(model))',
            ),
        ]
        checks = [
            (
                Msg(
                    "balance and overlap of the groups (in the matching report)",
                    "keseimbangan dan tumpang tindih kelompok (dalam laporan matching)",
                ),
                "",
            )
        ]
        why = Msg(
            "Without a before measure, matching builds a fair comparison group from what you measured.",
            "Tanpa pengukuran sebelum, matching membangun kelompok pembanding yang adil dari yang Anda ukur.",
        )
        return _Plan(opts, "A", why, checks, ["stuart", "austin", "crump"])
    if d == "cutoff":
        opts = [
            option(
                "A",
                ("Local linear regression near the cutoff", "Regresi linear lokal di sekitar batas"),
                (
                    "A score decides treatment at a cutoff (scholarship at 80 points).",
                    "Sebuah skor menentukan perlakuan pada batas tertentu (beasiswa pada 80 poin).",
                ),
                (
                    "Compares cases just above and just below the cutoff, which are nearly alike.",
                    "Membandingkan kasus tepat di atas dan di bawah batas, yang hampir sama.",
                ),
                (
                    "You choose the window (bandwidth) yourself; try a few.",
                    "Anda memilih jendela (bandwidth) sendiri; coba beberapa.",
                ),
                'near = df[(df["score"] - 80).abs() <= 10].assign(c=lambda d: d["score"] - 80); '
                f'model = smf.ols("{y} ~ treated * c", data=near).fit(cov_type="HC3"); print(pm.explain(model))',
            ),
            _planned_option(
                "B",
                "rdd",
                (
                    "You want the bandwidth chosen for you, with robust intervals.",
                    "Anda ingin bandwidth dipilih otomatis, dengan selang robust.",
                ),
            ),
        ]
        checks = [
            (
                Msg(
                    "the result holds for several window widths",
                    "hasil bertahan untuk beberapa lebar jendela",
                ),
                "",
            )
        ]
        why = Msg(
            "Cases just either side of a cutoff are nearly alike, so the jump at the cutoff is the effect.",
            "Kasus tepat di kedua sisi batas hampir sama, jadi lonjakan di batas adalah efeknya.",
        )
        return _Plan(opts, "A", why, checks, ["lee_lemieux", "angrist_pischke"], [_planned("rdd")])
    if d == "one_treated_unit":
        opts = [
            _planned_option(
                "A",
                "synth",
                (
                    "One country, region or firm was treated and you have many untreated ones.",
                    "Satu negara, daerah atau perusahaan diperlakukan dan Anda punya banyak yang tidak.",
                ),
            ),
            option(
                "B",
                ("DiD against all untreated units", "DiD terhadap semua unit tanpa perlakuan"),
                (
                    "The untreated units moved in parallel with the treated one before.",
                    "Unit tanpa perlakuan bergerak sejajar dengan unit perlakuan sebelumnya.",
                ),
                ("Available today.", "Tersedia hari ini."),
                (
                    "With one treated unit the p-values are weak.",
                    "Dengan satu unit perlakuan, p-value lemah.",
                ),
                f'print(pm.did(df, outcome="{y}", treated="treated", post="post", unit="id", time="year"))',
            ),
        ]
        why = Msg(
            "One treated unit is the case for synthetic control, which is planned; DiD works only if the others "
            "moved in parallel before.",
            "Satu unit perlakuan adalah kasus untuk kontrol sintetis, yang masih direncanakan; DiD hanya berlaku "
            "bila unit lain bergerak sejajar sebelumnya.",
        )
        return _Plan(opts, None, why, [], ["abadie", "angrist_pischke"], [_planned("synth")])
    if d == "instrument":
        x0 = a.x[0]
        opts = [
            option(
                "A",
                ("Two-stage least squares (2SLS)", "Two-stage least squares (2SLS)"),
                (
                    "X may be driven by Y or by unseen causes, and you have an instrument Z that moves X only.",
                    "X mungkin dipengaruhi Y atau penyebab tak terlihat, dan Anda punya instrumen Z yang hanya menggerakkan X.",
                ),
                (
                    "Removes the bias when the instrument is strong and valid.",
                    "Menghapus bias bila instrumen kuat dan valid.",
                ),
                (
                    "Weak instruments make it worse than OLS.",
                    "Instrumen lemah membuatnya lebih buruk daripada OLS.",
                ),
                "from linearmodels.iv import IV2SLS; "
                f'iv = IV2SLS.from_formula("{y} ~ 1 + [{x0} ~ z]", df).fit(); print(pm.explain(iv))',
            ),
            option(
                "B",
                ("LIML", "LIML"),
                ("The instruments are only moderately strong.", "Instrumen hanya cukup kuat."),
                (
                    "Less biased than 2SLS with weak instruments.",
                    "Lebih sedikit bias daripada 2SLS dengan instrumen lemah.",
                ),
                ("Wider intervals.", "Selang lebih lebar."),
                "from linearmodels.iv import IVLIML; "
                f'iv = IVLIML.from_formula("{y} ~ 1 + [{x0} ~ z]", df).fit(); print(pm.explain(iv))',
            ),
            option(
                "C",
                ("OLS", "OLS"),
                ("The endogeneity test finds no problem.", "Uji endogenitas tidak menemukan masalah."),
                ("More precise.", "Lebih presisi."),
                ("Biased if X really is endogenous.", "Bias bila X memang endogen."),
                _ols_code(a),
            ),
        ]
        checks = [
            (
                Msg(
                    "instrument strength, overidentification and endogeneity",
                    "kekuatan instrumen, overidentifikasi dan endogenitas",
                ),
                "print(pm.diagnose_iv(iv))",
            )
        ]
        why = Msg(
            "With a valid instrument, 2SLS separates the part of X that is not tangled with Y.",
            "Dengan instrumen yang valid, 2SLS memisahkan bagian X yang tidak terkait dengan Y.",
        )
        return _Plan(opts, "A", why, checks, ["angrist_pischke", "staiger_stock", "stock_yogo"])
    raise AssertionError(d)  # pragma: no cover - "experiment" is routed to the group comparison


def _efficiency(a: _Answers) -> _Plan:
    opts = [
        option(
            "A",
            ("Data envelopment analysis (DEA)", "Data envelopment analysis (DEA)"),
            (
                "Several inputs and outputs, or a small number of units.",
                "Beberapa input dan output, atau jumlah unit sedikit.",
            ),
            ("No formula or error shape needed.", "Tidak perlu rumus atau bentuk galat."),
            (
                "Treats all luck and noise as inefficiency.",
                "Menganggap semua keberuntungan dan gangguan sebagai inefisiensi.",
            ),
            'print(pm.dea(df[["labour", "capital"]], df[["output"]], rts="vrs"))',
        ),
        option(
            "B",
            ("Stochastic frontier analysis (SFA)", "Stochastic frontier analysis (SFA)"),
            ("One output and enough units (about 50+).", "Satu output dan unit yang cukup (sekitar 50+)."),
            (
                "Separates inefficiency from random luck; gives p-values.",
                "Memisahkan inefisiensi dari keberuntungan acak; memberi p-value.",
            ),
            (
                "Needs a production formula and an assumed shape for inefficiency.",
                "Perlu rumus produksi dan bentuk inefisiensi yang diasumsikan.",
            ),
            'model = pm.sfa(np.log(df["output"]), np.log(df[["labour", "capital"]])); print(pm.explain(model))',
        ),
    ]
    small = a.n is not None and a.n < 50
    rec = "A" if a.outcomes > 1 or small else "B"
    checks = (
        [
            (
                Msg(
                    "the residuals lean the right way for a frontier",
                    "residual condong ke arah yang benar untuk frontier",
                ),
                "print(pm.skewness_check(model))",
            )
        ]
        if rec == "B"
        else []
    )
    why = (
        Msg(
            "Several outputs or few units suit DEA, which needs no formula.",
            "Beberapa output atau sedikit unit cocok untuk DEA, yang tidak memerlukan rumus.",
        )
        if rec == "A"
        else Msg(
            "With one output and enough units, SFA can tell inefficiency apart from luck.",
            "Dengan satu output dan unit yang cukup, SFA dapat membedakan inefisiensi dari keberuntungan.",
        )
    )
    return _Plan(opts, rec, why, checks, ["cooper_dea", "kumbhakar_lovell"])


def _reliability(a: _Answers) -> _Plan:
    opts = [
        option(
            "A",
            ("Full reliability and validity report", "Laporan reliabilitas dan validitas lengkap"),
            (
                "You built a questionnaire with several items per construct.",
                "Anda menyusun kuesioner dengan beberapa butir per konstruk.",
            ),
            (
                "Alpha, omega, composite reliability, AVE and HTMT in one call.",
                "Alpha, omega, reliabilitas komposit, AVE dan HTMT dalam satu panggilan.",
            ),
            ("Needs the items of every construct listed.", "Perlu daftar butir setiap konstruk."),
            'print(pm.reliability(df, {"trust": ["t1", "t2", "t3"], "loyalty": ["l1", "l2", "l3"]}))',
        ),
        option(
            "B",
            ("Cronbach's alpha only", "Hanya alpha Cronbach"),
            (
                "Your supervisor asks only for alpha for one scale.",
                "Pembimbing Anda hanya meminta alpha untuk satu skala.",
            ),
            ("One familiar number.", "Satu angka yang dikenal."),
            (
                "Alpha can mislead when items differ in strength; omega is safer.",
                "Alpha bisa menyesatkan bila kekuatan butir berbeda; omega lebih aman.",
            ),
            'print(pm.cronbach_alpha(df[["t1", "t2", "t3"]]))',
        ),
        option(
            "C",
            ("Confirmatory factor analysis (CFA)", "Analisis faktor konfirmatori (CFA)"),
            (
                "You must show the measurement model fits (CFA fit indices).",
                "Anda harus menunjukkan model pengukuran cocok (indeks kecocokan CFA).",
            ),
            (
                "Fit indices, standardized loadings, omega, AVE and HTMT in one model.",
                "Indeks kecocokan, loading terstandar, omega, AVE dan HTMT dalam satu model.",
            ),
            (
                "Needs about 200 or more respondents.",
                "Perlu sekitar 200 responden atau lebih.",
            ),
            'fit = pm.cfa("trust =~ t1 + t2 + t3; loyalty =~ l1 + l2 + l3", df); print(fit)',
        ),
    ]
    why = Msg(
        "Reporting omega, composite reliability, AVE and HTMT together is the current standard, not alpha alone.",
        "Melaporkan omega, reliabilitas komposit, AVE dan HTMT bersama adalah standar saat ini, bukan alpha saja.",
    )
    return _Plan(opts, "A", why, [], ["nunnally", "mcdonald", "hayes_coutts", "henseler_htmt"], [])


def _sample_size(a: _Answers) -> _Plan:
    k = a.groups or 3
    p = max(a.predictors, 1)
    opts = [
        option(
            "A",
            ("Two groups (t-test)", "Dua kelompok (uji t)"),
            ("You compare two groups on a number.", "Anda membandingkan dua kelompok pada angka."),
            (
                "Medium effect d = 0.5 is a common starting guess.",
                "Efek sedang d = 0,5 adalah tebakan awal umum.",
            ),
            (
                "The answer is only as good as the effect size you assume.",
                "Jawabannya hanya sebaik ukuran efek yang Anda asumsikan.",
            ),
            "print(pm.power_ttest(d=0.5, power=0.8))",
        ),
        option(
            "B",
            ("Three or more groups (ANOVA)", "Tiga kelompok atau lebih (ANOVA)"),
            ("You compare 3+ groups on a number.", "Anda membandingkan 3+ kelompok pada angka."),
            ("Medium effect f = 0.25.", "Efek sedang f = 0,25."),
            ("Same caution about the assumed effect.", "Kehati-hatian yang sama soal efek yang diasumsikan."),
            f"print(pm.power_anova(f=0.25, power=0.8, groups={k}))",
        ),
        option(
            "C",
            ("Regression", "Regresi"),
            ("You test predictors in a regression.", "Anda menguji prediktor dalam regresi."),
            ("Medium effect f2 = 0.15.", "Efek sedang f2 = 0,15."),
            ("Same caution about the assumed effect.", "Kehati-hatian yang sama soal efek yang diasumsikan."),
            f"print(pm.power_regression(f2=0.15, power=0.8, predictors={p}))",
        ),
        option(
            "D",
            ("Correlation", "Korelasi"),
            ("You test one correlation.", "Anda menguji satu korelasi."),
            ("Medium effect r = 0.3.", "Efek sedang r = 0,3."),
            ("Same caution about the assumed effect.", "Kehati-hatian yang sama soal efek yang diasumsikan."),
            "print(pm.power_correlation(r=0.3, power=0.8))",
        ),
        option(
            "E",
            ("Chi-square (categories)", "Chi-kuadrat (kategori)"),
            (
                "You compare yes/no or category outcomes between groups.",
                "Anda membandingkan hasil ya/tidak atau kategori antarkelompok.",
            ),
            ("Medium effect w = 0.3.", "Efek sedang w = 0,3."),
            ("Same caution about the assumed effect.", "Kehati-hatian yang sama soal efek yang diasumsikan."),
            f"print(pm.power_chisq(w=0.3, power=0.8, df={max(k - 1, 1)}))",
        ),
    ]
    if a.groups and a.outcome in ("yes_no", "category"):
        rec = "E"
    elif a.groups:
        rec = "A" if a.groups == 2 else "B"
    else:
        rec = "C" if a.predictors else "D"
    why = Msg(
        "Sample size follows from the analysis you plan, the effect you expect, 5% significance and 80% power.",
        "Ukuran sampel mengikuti analisis yang Anda rencanakan, efek yang Anda harapkan, signifikansi 5% dan daya 80%.",
    )
    checks = [
        (
            Msg(
                "the effect size you assume, from past studies or your field's benchmarks",
                "ukuran efek yang Anda asumsikan, dari studi terdahulu atau patokan bidang Anda",
            ),
            'pm.context(field="management").benchmark("d")',
        )
    ]
    notes = [
        Msg(
            "Power for mediation and for proportions is not in plainmetrics yet.",
            "Daya uji untuk mediasi dan proporsi belum ada di plainmetrics.",
        )
    ]
    return _Plan(opts, rec, why, checks, ["cohen"], notes)


# -- putting it together ---------------------------------------------------------------------------


def _situation(a: _Answers) -> Msg:
    goal = {
        "relationship": (
            "how predictors affect an outcome",
            "bagaimana prediktor memengaruhi variabel hasil",
        ),
        "compare": ("whether groups differ", "apakah kelompok berbeda"),
        "effect": ("the effect of a treatment or policy", "efek suatu perlakuan atau kebijakan"),
        "forecast": ("forecasting a series", "meramal suatu deret"),
        "efficiency": ("how efficient each unit is", "seberapa efisien tiap unit"),
        "reliability": ("whether a questionnaire is reliable", "apakah kuesioner reliabel"),
        "sample_size": ("how many cases you need", "berapa banyak kasus yang Anda perlukan"),
    }[a.goal]
    outcome = {
        None: ("", ""),
        "number": ("a number", "angka"),
        "rating": ("a rating", "rating"),
        "yes_no": ("yes/no", "ya/tidak"),
        "category": ("categories", "kategori"),
        "count": ("a count", "cacah"),
        "share": ("a share (0 to 1)", "proporsi (0 sampai 1)"),
        "time_to_event": ("time until an event", "waktu sampai kejadian"),
    }[a.outcome]
    data = {
        "one_time": ("measured once", "diukur sekali"),
        "panel": ("the same units over several periods", "unit yang sama pada beberapa periode"),
        "time_series": ("one series over time", "satu deret sepanjang waktu"),
        "spatial": ("places with neighbours", "tempat dengan tetangga"),
    }[a.data_type]
    text = Msg(
        "Your question: {g}. Data: {d}.",
        "Pertanyaan Anda: {g_id}. Data: {d_id}.",
        g=goal[0],
        g_id=goal[1],
        d=data[0],
        d_id=data[1],
    )
    if a.outcome:
        text = text + Msg(
            "Outcome {y}: {o}.", "Variabel hasil {y}: {o_id}.", y=a.y, o=outcome[0], o_id=outcome[1]
        )
    return text + _INTRO


def _next(plan: _Plan) -> Msg:
    first = (
        Msg("Run option {r} with the code above.", "Jalankan opsi {r} dengan kode di atas.", r=plan.rec)
        if plan.rec
        else Msg("Choose the option that fits your study.", "Pilih opsi yang sesuai dengan penelitian Anda.")
    )
    if not plan.checks:
        return first
    items = [Msg("{w} ({c})", "{w} ({c})", w=w, c=c) if c else w for w, c in plan.checks]
    listed = items[0]
    for m in items[1:]:
        listed = Msg("{a}; {b}", "{a}; {b}", a=listed, b=m)
    return first + Msg("Before you trust it, check: {c}.", "Sebelum mempercayainya, periksa: {c}.", c=listed)


def _compare(a: _Answers, experiment: bool) -> Decision:
    from .choose import which_test

    if a.outcome == "time_to_event":
        return _decision(a, _survival(a))
    outcome = {"number": "numeric", "rating": "ordinal", "yes_no": "binary", "category": "category"}.get(
        a.outcome or "number", "numeric"
    )
    k = a.groups or 2
    smallest = a.n // k if a.n else None
    dec = which_test(outcome=outcome, groups=k, paired=a.repeated, min_group_size=smallest)
    dec.links.append(
        Msg(
            'pm.compare(df, y="{y}", group="group") checks the assumptions, runs the test and the post-hoc test in one call.',
            'pm.compare(df, y="{y}", group="group") memeriksa asumsi, menjalankan uji dan uji post-hoc dalam satu panggilan.',
            y=a.y,
        )
    )
    if experiment:
        dec.links.append(
            Msg(
                "If you also measured the outcome before the experiment, ANCOVA with that baseline gives more power: "
                'pm.ancova(df, y="{y}", group="group", covariates=["baseline"]).',
                "Bila Anda juga mengukur hasil sebelum eksperimen, ANCOVA dengan nilai awal itu memberi daya lebih besar: "
                'pm.ancova(df, y="{y}", group="group", covariates=["baseline"]).',
                y=a.y,
            )
        )
        dec.sources.append("maxwell2018")
    if a.outcomes > 1:
        dec.links.append(
            Msg(
                'With several outcomes at once, MANOVA tests them together: pm.manova(df, outcomes=["y1", "y2"], between="group").',
                'Dengan beberapa variabel hasil sekaligus, MANOVA mengujinya bersama: pm.manova(df, outcomes=["y1", "y2"], between="group").',
            )
        )
    dec.details["answers"] = _answers_dict(a)
    return dec


def _answers_dict(a: _Answers) -> dict[str, object]:
    return {k: getattr(a, k) for k in a.__dataclass_fields__}


def _decision(a: _Answers, plan: _Plan) -> Decision:
    return Decision(
        issue="method_choice",
        status="choice",
        results=[],
        options=plan.options,
        recommended=plan.rec,
        situation_msg=_situation(a),
        why_msg=plan.why,
        next_msg=_next(plan),
        sources=["tabachnick", *[s for s in plan.sources if s != "tabachnick"]],
        links=plan.notes,
        details={"answers": _answers_dict(a), "checks": [c for _, c in plan.checks if c]},
    )


def _route(a: _Answers) -> Decision:
    if a.goal == "sample_size":
        return _decision(a, _sample_size(a))
    if a.goal == "reliability":
        return _decision(a, _reliability(a))
    if a.goal == "efficiency":
        return _decision(a, _efficiency(a))
    if a.goal == "forecast" or a.data_type == "time_series":
        return _decision(a, _time_series(a))
    if a.goal == "compare" or a.design == "experiment":
        return _compare(a, a.design == "experiment")
    if a.goal == "effect":
        return _decision(a, _effect(a))
    if a.mediators or a.moderators:
        return _decision(a, _process(a))
    if a.latent:
        return _decision(a, _latent(a))
    if a.data_type == "spatial":
        return _decision(a, _spatial(a))
    if a.outcome == "time_to_event":
        return _decision(a, _survival(a))
    if a.data_type == "panel" or a.repeated:
        return _decision(a, _panel(a))
    if a.clustered and a.outcome in ("number", "rating", "yes_no", "count"):
        return _decision(a, _clustered(a))
    if a.outcomes > 1 and a.outcome == "number":
        return _decision(a, _several_outcomes(a))
    return _decision(a, _relationship(a))


def which_method(
    outcome: str | None = None,
    *,
    goal: str | None = None,
    data_type: str | None = None,
    groups: int | None = None,
    repeated: bool = False,
    predictors: int | None = None,
    mediator: bool | str | Sequence[str] = False,
    moderator: bool | str | Sequence[str] = False,
    latent: bool = False,
    clustered: bool = False,
    design: str | None = None,
    outcomes: int = 1,
    n: int | None = None,
    y: str | None = None,
    x: str | Sequence[str] | None = None,
    context: Context | None = None,
    ask: bool = False,
) -> Decision:
    """Which method fits my research question? Options, a suggestion, the checks and the code.

    Describe the question with a few plain answers, or run
    ``pm.which_method(ask=True)`` to be asked one question at a time.

    Parameters
    ----------
    outcome : {"number", "rating", "yes_no", "category", "count", "share", "time_to_event"}
        What the outcome (Y) looks like: a number (sales, score), one ordered rating (1-5), yes/no,
        unordered categories (brand), a count of events, a share from 0 to 1, or the time until an event.
        Indonesian words work too ("angka", "ya_tidak", "kategori", "cacah", "proporsi").
    goal : {"relationship", "compare", "effect", "forecast", "efficiency", "reliability", "sample_size"}, optional
        What you want to find out. By default "compare" when ``groups`` is given, "effect" when
        ``design`` is given, otherwise "relationship".
    data_type : {"one_time", "panel", "time_series", "spatial"}, optional
        Measured once (a survey), the same units over several periods, one series over time, or places
        with neighbours. Default "one_time" (or the context's data type).
    groups : int, optional
        How many groups you compare (or, with ``goal="sample_size"``, plan to compare).
    repeated : bool
        True when the same people are measured more than once.
    predictors : int, optional
        How many predictors (X). Default: the number of names in ``x``, or 1.
    mediator, moderator : bool, str or list of str
        True, or the column name(s) of the variables that carry (mediator) or change (moderator) the
        effect of X.
    latent : bool
        True when your variables are questionnaire constructs measured by several items.
    clustered : bool
        True when people are nested in groups (students in classes, staff in branches).
    design : {"before_after", "staggered", "treated_untreated", "cutoff", "one_treated_unit", "instrument", "experiment"}, optional
        How you study a causal effect: before/after with a control group, treatment starting at different
        times, treated against untreated with no before data, a cutoff score, one treated unit, an
        instrument, or a randomised experiment.
    outcomes : int
        How many outcomes you study together (or outputs, for efficiency). Default 1.
    n : int, optional
        How many cases you have, if known.
    y, x : str or list of str, optional
        Your column names, used in the code. Default "y" and "x".
    context : Context, optional
        A :func:`plainmetrics.context`; its outcome, predictors, mediators, moderators and data type fill
        in what you leave out.
    ask : bool
        True to answer the questions one at a time (uses ``input()``; for Colab and Jupyter).

    Returns
    -------
    Decision
        ``print()`` it to read the options, the suggestion, the reason, the checks and the code.
        ``.recommended`` is the letter and ``.option().code`` its code.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> pm.which_method("number", x="price", y="loyalty", mediator="trust").recommended
    'A'
    """
    if ask:
        return _interview(lambda prompt: input(prompt), print)
    a = _answers(
        outcome,
        goal,
        data_type,
        groups,
        repeated,
        predictors,
        mediator,
        moderator,
        latent,
        clustered,
        design,
        outcomes,
        n,
        y,
        x,
        context,
    )
    return _route(a)


def _answers(
    outcome: object,
    goal: object,
    data_type: object,
    groups: object,
    repeated: object,
    predictors: object,
    mediator: object,
    moderator: object,
    latent: object,
    clustered: object,
    design: object,
    outcomes: object,
    n: object,
    y: object,
    x: object,
    context: object,
) -> _Answers:
    if context is not None and not isinstance(context, Context):
        raise TypeError("context must come from pm.context(...).")
    ctx = context
    if ctx is not None:
        y = y if y is not None else ctx.outcome
        x = x if x is not None else (list(ctx.predictors) or None)
        mediator = mediator if mediator is not False else (list(ctx.mediators) or False)
        moderator = moderator if moderator is not False else (list(ctx.moderators) or False)
        if data_type is None and ctx.data_type:
            data_type = {"panel": "panel", "time_series": "time_series"}.get(ctx.data_type, "one_time")
            if ctx.data_type == "experiment" and design is None and goal is None:
                design = "experiment"
    d = _choice(design, "design", DESIGNS) if design is not None else None
    g_count = _count(groups, "groups", 2, 1000) if groups is not None else None
    if goal is None:
        g = "effect" if d else ("compare" if g_count else "relationship")
    else:
        g = _choice(goal, "goal", GOALS)
    o = _choice(outcome, "outcome", OUTCOMES) if outcome is not None else None
    if (
        o is None
        and g in ("relationship", "compare")
        or (g == "effect" and d != "one_treated_unit" and o is None)
    ):
        raise ValueError(
            "Say what kind of outcome you have, for example pm.which_method('number'), or run "
            "pm.which_method(ask=True) to answer the questions one at a time."
        )
    x_names = _names(x, "x", "x", 50) if x is not None else ()
    # Before/after designs follow the same units over time.
    default_data = "panel" if d in ("before_after", "staggered", "one_treated_unit") else "one_time"
    default_p = len(x_names) or (0 if g == "forecast" else 1)
    p = _count(predictors, "predictors", 0, 1000) if predictors is not None else default_p
    if not x_names:
        x_names = ("x",) if p <= 1 else tuple(f"x{i}" for i in range(1, min(p, 3) + 1))
    return _Answers(
        goal=g,
        outcome=o,
        data_type=_choice(data_type, "data_type", DATA_TYPES) if data_type is not None else default_data,
        groups=g_count,
        repeated=_flag(repeated, "repeated"),
        predictors=p,
        mediators=_names(mediator, "mediator", "m", 4),
        moderators=_names(moderator, "moderator", "w", 2),
        latent=_flag(latent, "latent"),
        clustered=_flag(clustered, "clustered"),
        design=d,
        outcomes=_count(outcomes, "outcomes", 1, 50),
        n=_count(n, "n", 1, 10**9) if n is not None else None,
        y=_name(y, "y") if y is not None else "y",
        x=x_names,
    )


# -- questions one at a time -----------------------------------------------------------------------

_Choices = list[tuple[str, str, str]]

_GOAL_Q: _Choices = [
    (
        "relationship",
        "How one or more things affect or predict an outcome",
        "Bagaimana satu atau beberapa hal memengaruhi atau memprediksi hasil",
    ),
    ("compare", "Whether groups differ", "Apakah kelompok berbeda"),
    (
        "effect",
        "The effect of a treatment, programme or policy",
        "Efek suatu perlakuan, program atau kebijakan",
    ),
    ("forecast", "Forecast a series into the future", "Meramal suatu deret ke masa depan"),
    (
        "efficiency",
        "Which units turn inputs into outputs best",
        "Unit mana yang paling baik mengubah input menjadi output",
    ),
    (
        "reliability",
        "Whether my questionnaire is reliable and valid",
        "Apakah kuesioner saya reliabel dan valid",
    ),
    ("sample_size", "How many people I need", "Berapa banyak responden yang saya perlukan"),
]
_OUTCOME_Q: _Choices = [
    ("number", "A number (sales, score, income)", "Angka (penjualan, skor, pendapatan)"),
    ("rating", "One ordered rating (a single 1-5 answer)", "Satu rating berurutan (satu jawaban 1-5)"),
    ("yes_no", "Yes or no (bought or not)", "Ya atau tidak (membeli atau tidak)"),
    (
        "category",
        "One of several categories with no order (brand)",
        "Salah satu dari beberapa kategori tanpa urutan (merek)",
    ),
    ("count", "A count of events (number of visits)", "Cacah kejadian (jumlah kunjungan)"),
    ("share", "A share or percentage (0 to 1)", "Proporsi atau persentase (0 sampai 1)"),
    ("time_to_event", "Time until something happens", "Waktu sampai sesuatu terjadi"),
]
_DATA_Q: _Choices = [
    ("one_time", "Measured once (one survey)", "Diukur sekali (satu survei)"),
    (
        "panel",
        "The same people, firms or regions over several periods",
        "Orang, perusahaan atau daerah yang sama pada beberapa periode",
    ),
    ("time_series", "One series over many periods", "Satu deret pada banyak periode"),
    ("spatial", "Places on a map that neighbour each other", "Tempat di peta yang saling bertetangga"),
]
_DESIGN_Q: _Choices = [
    (
        "before_after",
        "Before and after, with a control group",
        "Sebelum dan sesudah, dengan kelompok kontrol",
    ),
    ("staggered", "Treatment starts at different times", "Perlakuan dimulai pada waktu berbeda"),
    (
        "treated_untreated",
        "Treated against untreated, no before data",
        "Diperlakukan dibanding tidak, tanpa data sebelum",
    ),
    ("cutoff", "A cutoff score decides who is treated", "Skor batas menentukan siapa yang diperlakukan"),
    (
        "one_treated_unit",
        "One country, region or firm was treated",
        "Satu negara, daerah atau perusahaan yang diperlakukan",
    ),
    (
        "instrument",
        "I have an instrument that moves X only",
        "Saya punya instrumen yang hanya menggerakkan X",
    ),
    ("experiment", "A randomised experiment", "Eksperimen teracak"),
]
_YES = {"y", "yes", "ya", "1", "true"}
_NO = {"n", "no", "t", "tidak", "0", "false", ""}


class _Asker:
    """Asks one question at a time and checks every answer strictly."""

    def __init__(self, read: Callable[[str], str], write: Callable[[str], None]) -> None:
        self.read = read
        self.write = write
        self.id = _config.language == "id"

    def _text(self, en: str, id_: str) -> str:
        return id_ if self.id else en

    def _answer(self, prompt: str) -> str:
        try:
            raw = self.read(prompt)
        except EOFError:
            raise ValueError(
                self._text(
                    "No answer could be read. Pass the answers as keywords instead, for example pm.which_method('number').",
                    "Jawaban tidak dapat dibaca. Berikan jawaban sebagai kata kunci, misalnya pm.which_method('number').",
                )
            ) from None
        if not isinstance(raw, str):
            raise TypeError("input() must return text.")
        return raw.strip()[:_MAX_ANSWER]

    def _retry(self, ask: Callable[[], object | None]) -> object:
        for _ in range(3):
            value = ask()
            if value is not None:
                return value
            self.write(
                self._text(
                    "Sorry, I did not understand that. Please try again.",
                    "Maaf, saya tidak memahaminya. Silakan coba lagi.",
                )
            )
        raise ValueError(
            self._text(
                "Three unclear answers; please start again.", "Tiga jawaban tidak jelas; silakan mulai lagi."
            )
        )

    def choose(self, en: str, id_: str, choices: _Choices) -> str:
        self.write(self._text(en, id_))
        for i, (_, c_en, c_id) in enumerate(choices, 1):
            self.write(f"  {i}. {self._text(c_en, c_id)}")
        keys = [k for k, _, _ in choices]

        def one() -> str | None:
            ans = self._answer(self._text("Your answer (number): ", "Jawaban Anda (nomor): ")).lower()
            if ans.isdigit() and 1 <= int(ans) <= len(keys):
                return keys[int(ans) - 1]
            return ans if ans in keys else None

        return str(self._retry(one))

    def yes_no(self, en: str, id_: str) -> bool:
        def one() -> bool | None:
            ans = self._answer(self._text(f"{en} (y/n): ", f"{id_} (y/t): ")).lower()
            return True if ans in _YES else (False if ans in _NO else None)

        return bool(self._retry(one))

    def number(self, en: str, id_: str, low: int, high: int) -> int:
        def one() -> int | None:
            ans = self._answer(self._text(f"{en} ({low}-{high}): ", f"{id_} ({low}-{high}): "))
            return int(ans) if ans.isdigit() and low <= int(ans) <= high else None

        return int(str(self._retry(one)))

    def names(self, en: str, id_: str, most: int) -> list[str] | None:
        def one() -> list[str] | bool | None:
            ans = self._answer(self._text(f"{en} (Enter to skip): ", f"{id_} (Enter untuk lewati): "))
            if not ans:
                return False
            items = [s.strip() for s in ans.split(",") if s.strip()]
            ok = 0 < len(items) <= most and all(_NAME.fullmatch(s) for s in items)
            return items if ok else None

        value = self._retry(one)
        return value if isinstance(value, list) else None


def _interview(read: Callable[[str], str], write: Callable[[str], None]) -> Decision:
    q = _Asker(read, write)
    kw: dict[str, object] = {}
    goal = q.choose("What do you want to find out?", "Apa yang ingin Anda ketahui?", _GOAL_Q)
    kw["goal"] = goal
    if goal == "sample_size":
        if q.yes_no("Will you compare groups?", "Apakah Anda akan membandingkan kelompok?"):
            kw["groups"] = q.number("How many groups?", "Berapa kelompok?", 2, 50)
            kw["outcome"] = q.choose("What is the outcome?", "Apa variabel hasilnya?", _OUTCOME_Q[:4])
        else:
            kw["predictors"] = q.number("How many predictors?", "Berapa prediktor?", 0, 100)
        return which_method(**kw)  # type: ignore[arg-type]
    if goal == "efficiency":
        kw["outcomes"] = q.number("How many outputs?", "Berapa output?", 1, 20)
        return which_method(**kw)  # type: ignore[arg-type]
    if goal == "reliability":
        return which_method(**kw)  # type: ignore[arg-type]
    if goal == "forecast":
        kw["data_type"] = "time_series"
        kw["predictors"] = (
            1
            if q.yes_no("Do other series help explain it?", "Apakah deret lain membantu menjelaskannya?")
            else 0
        )
        return which_method(**kw)  # type: ignore[arg-type]
    kw["outcome"] = q.choose(
        "What does the outcome (Y) look like?", "Seperti apa variabel hasil (Y)?", _OUTCOME_Q
    )
    kw["data_type"] = q.choose("How were the data collected?", "Bagaimana data dikumpulkan?", _DATA_Q)
    if goal == "effect":
        kw["design"] = q.choose("How do you study the effect?", "Bagaimana Anda meneliti efeknya?", _DESIGN_Q)
        if kw["design"] == "experiment":
            kw["groups"] = q.number(
                "How many groups (including control)?", "Berapa kelompok (termasuk kontrol)?", 2, 50
            )
    elif goal == "compare":
        kw["groups"] = q.number("How many groups?", "Berapa kelompok?", 2, 50)
        kw["repeated"] = q.yes_no(
            "Are the same people in every group?", "Apakah orang yang sama ada di setiap kelompok?"
        )
    else:
        kw["predictors"] = q.number("How many predictors (X)?", "Berapa prediktor (X)?", 1, 100)
        kw["mediator"] = q.yes_no(
            "Does a mediator carry the effect (X -> M -> Y)?",
            "Apakah ada mediator yang membawa efek (X -> M -> Y)?",
        )
        kw["moderator"] = q.yes_no(
            "Does a moderator change the effect?", "Apakah ada moderator yang mengubah efek?"
        )
        kw["latent"] = q.yes_no(
            "Are your variables questionnaire constructs with several items each?",
            "Apakah variabel Anda konstruk kuesioner dengan beberapa butir?",
        )
        if kw["data_type"] == "one_time":
            kw["clustered"] = q.yes_no(
                "Are people nested in groups (students in classes)?",
                "Apakah orang bersarang dalam kelompok (siswa dalam kelas)?",
            )
    y = q.names("Name of your outcome column", "Nama kolom variabel hasil", 1)
    if y:
        kw["y"] = y[0]
    x = q.names(
        "Names of your predictor columns, separated by commas", "Nama kolom prediktor, dipisah koma", 50
    )
    if x:
        kw["x"] = x
        kw["predictors"] = len(x)
    for role, en, id_, most in (
        ("mediator", "mediator", "mediator", 4),
        ("moderator", "moderator", "moderator", 2),
    ):
        if kw.get(role):
            names = q.names(f"Name of the {en} column(s)", f"Nama kolom {id_}", most)
            if names:
                kw[role] = names
    return which_method(**kw)  # type: ignore[arg-type]
