"""Decision advice for the 0.4.0 model families: ordered and multinomial outcomes,
censored and selected samples, proportions, counts with many zeros, GEE and
random effects models.

:func:`register` adds these families to :func:`plainmetrics.advise`. Each
handler weighs the checks of one family and returns a :class:`Decision` with
options A, B, C, a pick for the data at hand and the sources behind it, in
English and Bahasa Indonesia.
"""

from __future__ import annotations

from typing import Any

from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg, Option, join
from ._result import Result, format_number

M = Msg

KEY_FAMILY = {
    "brant": "ordinal",
    "iia": "multinomial",
    "tobit_normality": "censored",
    "tobit_heteroskedasticity": "censored",
    "tobit_reset": "censored",
    "selection_bias": "selection",
    "heckman_identification": "selection",
    "beta_precision": "proportion",
    "fractional_reset": "proportion",
    "vuong": "zeros",
    "zero_overdispersion": "zeros",
    "working_correlation": "gee",
    "gee_clusters": "gee",
    "random_effect": "random_effects",
}

FAMILIES = ["ordinal", "multinomial", "censored", "selection", "proportion", "zeros", "gee", "random_effects"]

_ISSUES = {
    "ordinal": ("Ordered outcome (parallel lines)", "Hasil berurutan (garis sejajar)"),
    "multinomial": (
        "Choice among options (independence of alternatives)",
        "Pilihan di antara opsi (independensi alternatif)",
    ),
    "censored": ("Censored outcome (Tobit assumptions)", "Hasil tersensor (asumsi Tobit)"),
    "selection": ("Sample selection (Heckman)", "Seleksi sampel (Heckman)"),
    "proportion": (
        "Proportion outcome (beta or fractional model)",
        "Hasil berupa proporsi (model beta atau pecahan)",
    ),
    "zeros": ("Counts with many zeros", "Data cacah dengan banyak nol"),
    "gee": ("Repeated outcomes (GEE)", "Hasil berulang (GEE)"),
    "random_effects": (
        "Clustered yes/no outcome (random effects)",
        "Hasil ya/tidak berkelompok (random effects)",
    ),
}

_SOURCES = {
    "brant": (
        "Brant, R. (1990). Assessing proportionality in the proportional odds model for ordinal logistic "
        "regression. Biometrics, 46(4), 1171-1178.",
        "Brant, 1990",
    ),
    "long_freese": (
        "Long, J. S., & Freese, J. (2014). Regression Models for Categorical Dependent Variables Using Stata "
        "(3rd ed.). Stata Press.",
        "Long & Freese, 2014",
    ),
    "williams": (
        "Williams, R. (2006). Generalized ordered logit/partial proportional odds models for ordinal dependent "
        "variables. The Stata Journal, 6(1), 58-82.",
        "Williams, 2006",
    ),
    "hausman_mcfadden": (
        "Hausman, J., & McFadden, D. (1984). Specification tests for the multinomial logit model. Econometrica, "
        "52(5), 1219-1240.",
        "Hausman & McFadden, 1984",
    ),
    "cheng_long": (
        "Cheng, S., & Long, J. S. (2007). Testing for IIA in the multinomial logit model. Sociological Methods & "
        "Research, 35(4), 583-600.",
        "Cheng & Long, 2007",
    ),
    "train": (
        "Train, K. E. (2009). Discrete Choice Methods with Simulation (2nd ed.). Cambridge University Press.",
        "Train, 2009",
    ),
    "pagan_vella": (
        "Pagan, A., & Vella, F. (1989). Diagnostic tests for models based on individual data: A survey. Journal of "
        "Applied Econometrics, 4(S1), S29-S59.",
        "Pagan & Vella, 1989",
    ),
    "powell": (
        "Powell, J. L. (1984). Least absolute deviations estimation for the censored regression model. Journal "
        "of Econometrics, 25(3), 303-325.",
        "Powell, 1984",
    ),
    "cragg": (
        "Cragg, J. G. (1971). Some statistical models for limited dependent variables with application to the "
        "demand for durable goods. Econometrica, 39(5), 829-844.",
        "Cragg, 1971",
    ),
    "heckman": (
        "Heckman, J. J. (1979). Sample selection bias as a specification error. Econometrica, 47(1), 153-161.",
        "Heckman, 1979",
    ),
    "puhani": (
        "Puhani, P. A. (2000). The Heckman correction for sample selection and its critique. Journal of Economic "
        "Surveys, 14(1), 53-68.",
        "Puhani, 2000",
    ),
    "ferrari": (
        "Ferrari, S., & Cribari-Neto, F. (2004). Beta regression for modelling rates and proportions. Journal of "
        "Applied Statistics, 31(7), 799-815.",
        "Ferrari & Cribari-Neto, 2004",
    ),
    "papke_wooldridge": (
        "Papke, L. E., & Wooldridge, J. M. (1996). Econometric methods for fractional response variables with an "
        "application to 401(k) plan participation rates. Journal of Applied Econometrics, 11(6), 619-632.",
        "Papke & Wooldridge, 1996",
    ),
    "smithson": (
        "Smithson, M., & Verkuilen, J. (2006). A better lemon squeezer? Maximum-likelihood regression with "
        "beta-distributed dependent variables. Psychological Methods, 11(1), 54-71.",
        "Smithson & Verkuilen, 2006",
    ),
    "wilson": (
        "Wilson, P. (2015). The misuse of the Vuong test for non-nested models to test for zero-inflation. "
        "Economics Letters, 127, 51-53.",
        "Wilson, 2015",
    ),
    "zeileis_pscl": (
        "Zeileis, A., Kleiber, C., & Jackman, S. (2008). Regression models for count data in R. Journal of "
        "Statistical Software, 27(8), 1-25.",
        "Zeileis et al., 2008",
    ),
    "liang_zeger": (
        "Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. "
        "Biometrika, 73(1), 13-22.",
        "Liang & Zeger, 1986",
    ),
    "pan": (
        "Pan, W. (2001). Akaike's information criterion in generalized estimating equations. Biometrics, 57(1), 120-125.",
        "Pan, 2001",
    ),
    "mancl_derouen": (
        "Mancl, L. A., & DeRouen, T. A. (2001). A covariance estimator for GEE with improved small-sample "
        "properties. Biometrics, 57(1), 126-134.",
        "Mancl & DeRouen, 2001",
    ),
    "rabe_hesketh": (
        "Rabe-Hesketh, S., & Skrondal, A. (2022). Multilevel and Longitudinal Modeling Using Stata (4th ed.). "
        "Stata Press.",
        "Rabe-Hesketh & Skrondal, 2022",
    ),
}


def register(key_family: dict[str, str], order: list[str], handlers: dict[str, Any]) -> None:
    """Add the 0.4.0 families to the advisor's tables (safe to call twice)."""
    key_family.update(KEY_FAMILY)
    for fam in FAMILIES:
        if fam not in order:
            order.append(fam)
    handlers.update(HANDLERS)
    for fam, pair in _ISSUES.items():
        ISSUES.setdefault(fam, pair)
    for key, (full, short) in _SOURCES.items():
        SOURCES.setdefault(key, full)
        CITE.setdefault(key, short)


def _opt(letter, label, when, gains, costs, code="", writeup=None) -> Option:
    return Option(
        letter=letter,
        label_msg=M(*label),
        when_msg=M(*when),
        gains_msg=M(*gains),
        costs_msg=M(*costs),
        code=code,
        writeup_msg=M(*writeup) if writeup else None,
    )


def _status(results: list[Result]) -> str | None:
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    if flagged and fine:
        return "mixed"
    if flagged:
        return "problem"
    if any(r.problem is None for r in results):
        return "unclear"
    return None


def _by(results: list[Result]) -> dict[str, Result]:
    return {r.key: r for r in results}


# ---------------------------------------------------------------------------------------------


def _ordinal(results: list[Result], ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    r = _by(results)["brant"]
    flagged = r.details.get("flagged", [])
    names = ", ".join(flagged) if flagged else str(r.params.get("worst", ""))
    n = ctx.n or 0
    large = n >= 1000
    situation = join(
        [
            M(
                "The Brant test says at least one predictor ({names}) does not have the same effect at every cut point.",
                "Uji Brant menyatakan setidaknya satu prediktor ({names}) tidak punya efek yang sama di setiap titik "
                "potong.",
                names=names,
            ),
            M(
                "With {n} cases the test also flags small, harmless differences, so look at how far apart the "
                "cut-point effects really are (Long & Freese, 2014).",
                "Dengan {n} kasus, uji ini juga menandai perbedaan kecil yang tidak berbahaya, jadi lihat seberapa "
                "jauh efek tiap titik potong benar-benar berbeda (Long & Freese, 2014).",
                n=str(n),
            )
            if large
            else M(
                "The ordered model's single coefficient for those predictors averages over effects that differ "
                "between the lower and upper steps of the outcome.",
                "Koefisien tunggal model berurutan untuk prediktor itu merata-ratakan efek yang berbeda antara tingkat "
                "bawah dan atas hasil.",
            ),
        ]
    )
    options = [
        _opt(
            "A",
            ("Keep the ordered model", "Pertahankan model berurutan"),
            (
                "the cut-point effects differ only a little, or the sample is very large.",
                "efek tiap titik potong hanya sedikit berbeda, atau sampel sangat besar.",
            ),
            ("One easy coefficient per predictor.", "Satu koefisien yang mudah dibaca per prediktor."),
            (
                "Hides how the effect changes along the scale.",
                "Menyembunyikan bagaimana efek berubah sepanjang skala.",
            ),
            writeup=(
                "The Brant test flagged a departure from parallel lines, but the separate cut-point estimates were close, so the ordered logit was kept.",
                "Uji Brant menandai penyimpangan dari garis sejajar, tetapi estimasi tiap titik potong berdekatan, sehingga logit berurutan dipertahankan.",
            ),
        ),
        _opt(
            "B",
            (
                "Let the flagged predictors vary by cut point",
                "Biarkan prediktor yang ditandai berbeda per titik potong",
            ),
            (
                "one or two predictors break the assumption and the rest do not.",
                "satu atau dua prediktor melanggar asumsi dan sisanya tidak.",
            ),
            (
                "Keeps the ordered reading for most predictors and shows where the effect changes.",
                "Mempertahankan tafsiran berurutan untuk sebagian besar prediktor dan menunjukkan di mana efeknya berubah.",
            ),
            (
                "Needs a partial proportional odds (generalized ordered logit) model, which plainmetrics does not fit yet.",
                "Membutuhkan model partial proportional odds (generalized ordered logit), yang belum diestimasi plainmetrics.",
            ),
            writeup=(
                "Because some predictors violated the parallel lines assumption, a partial proportional odds model was used.",
                "Karena sebagian prediktor melanggar asumsi garis sejajar, digunakan model partial proportional odds.",
            ),
        ),
        _opt(
            "C",
            ("Use a multinomial logit", "Gunakan logit multinomial"),
            (
                "many predictors break the assumption, or the order of the categories is doubtful.",
                "banyak prediktor melanggar asumsi, atau urutan kategori diragukan.",
            ),
            ("No parallel lines assumption at all.", "Tidak ada asumsi garis sejajar sama sekali."),
            (
                "Ignores the order and uses many more coefficients.",
                "Mengabaikan urutan dan memakai jauh lebih banyak koefisien.",
            ),
            code="pm.multinomial(formula, data=df)",
            writeup=(
                "Because the parallel lines assumption failed for several predictors, a multinomial logit was used.",
                "Karena asumsi garis sejajar gagal untuk beberapa prediktor, digunakan logit multinomial.",
            ),
        ),
    ]
    many = len(flagged) > max(1, len(r.details.get("variables", [])) // 2)
    rec = "A" if large and not many else ("C" if many else "B")
    why = {
        "A": M(
            "In a sample this large the test reacts to small differences; if the separate cut-point effects in "
            "details['binary_coefficients'] point the same way with similar sizes, the single coefficient is a fair "
            "summary (Long & Freese, 2014).",
            "Pada sampel sebesar ini uji bereaksi terhadap perbedaan kecil; jika efek tiap titik potong di "
            "details['binary_coefficients'] searah dan besarnya mirip, koefisien tunggal sudah ringkasan yang wajar "
            "(Long & Freese, 2014).",
        ),
        "B": M(
            "Only some predictors break the assumption, so letting just those vary keeps the model simple where it "
            "works (Williams, 2006).",
            "Hanya sebagian prediktor yang melanggar asumsi, jadi membiarkan prediktor itu saja berbeda menjaga model "
            "tetap sederhana di bagian yang berfungsi (Williams, 2006).",
        ),
        "C": M(
            "Most predictors break the assumption, so the ordered model's main simplification does not hold (Long & "
            "Freese, 2014).",
            "Sebagian besar prediktor melanggar asumsi, jadi penyederhanaan utama model berurutan tidak berlaku "
            "(Long & Freese, 2014).",
        ),
    }[rec]
    return Decision(
        issue="ordinal",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Compare the separate cut-point coefficients, then refit and report the choice with the Brant test.",
            "Bandingkan koefisien tiap titik potong, lalu estimasi ulang dan laporkan pilihan beserta uji Brant.",
        ),
        sources=["brant", "long_freese", "williams"],
        details={"flagged": flagged},
    )


def _multinomial(results: list[Result], ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    r = _by(results)["iia"]
    dropped = str(r.details.get("dropped", ""))
    situation = join(
        [
            M(
                "The Hausman-McFadden test changes when {d} is dropped, which points to options that are close "
                "substitutes."
                if r.problem
                else "The Hausman-McFadden test gave no usable answer (a negative statistic).",
                "Uji Hausman-McFadden berubah ketika {d} dihilangkan, yang menunjukkan ada pilihan yang merupakan "
                "pengganti dekat."
                if r.problem
                else "Uji Hausman-McFadden tidak memberi jawaban yang bisa dipakai (statistik negatif).",
                d=dropped,
            ),
            M(
                "This test is known to reject too often and to come out negative in ordinary samples (Cheng & Long, "
                "2007), so the question is mainly one of theory: are some options really alike?",
                "Uji ini dikenal terlalu sering menolak dan bisa bernilai negatif pada sampel biasa (Cheng & Long, "
                "2007), jadi pertanyaannya terutama soal teori: apakah ada pilihan yang memang mirip?",
            ),
        ]
    )
    options = [
        _opt(
            "A",
            ("Keep the multinomial logit", "Pertahankan logit multinomial"),
            (
                "the options are distinct in the eyes of the people choosing.",
                "pilihan-pilihan itu berbeda jelas di mata orang yang memilih.",
            ),
            (
                "Simple, standard and easy to explain; average marginal effects stay a fair summary.",
                "Sederhana, standar dan mudah dijelaskan; efek marginal rata-rata tetap ringkasan yang wajar.",
            ),
            (
                "Wrong substitution patterns if some options are close substitutes.",
                "Pola perpindahan keliru jika ada pilihan yang merupakan pengganti dekat.",
            ),
        ),
        _opt(
            "B",
            ("Use a nested logit", "Gunakan logit bersarang (nested logit)"),
            (
                "you can group the options into nests of similar ones (for example public and private transport).",
                "Anda bisa mengelompokkan pilihan ke dalam sarang yang mirip (misalnya transportasi umum dan pribadi).",
            ),
            (
                "Allows options in the same nest to be substitutes.",
                "Membolehkan pilihan dalam sarang yang sama saling menggantikan.",
            ),
            (
                "You must choose the nests; plainmetrics does not fit it yet.",
                "Anda harus menentukan sarangnya; plainmetrics belum mengestimasinya.",
            ),
        ),
        _opt(
            "C",
            ("Use a mixed logit or multinomial probit", "Gunakan mixed logit atau probit multinomial"),
            (
                "you have choice-specific variables or repeated choices and want flexible substitution.",
                "Anda punya variabel spesifik pilihan atau pilihan berulang dan ingin pola perpindahan yang fleksibel.",
            ),
            ("Removes the IIA assumption entirely.", "Menghilangkan asumsi IIA sepenuhnya."),
            (
                "Harder to fit and explain; needs specialised software (for example R's mlogit).",
                "Lebih sulit diestimasi dan dijelaskan; butuh perangkat lunak khusus (misalnya mlogit di R).",
            ),
        ),
    ]
    rec = None if r.problem is None else "A"
    why = (
        M(
            "Because the test over-rejects, a single significant result is weak evidence on its own. Keep the "
            "multinomial logit unless you can name options that are close substitutes; if you can, B fits better "
            "(Train, 2009; Cheng & Long, 2007).",
            "Karena uji ini terlalu sering menolak, satu hasil signifikan saja merupakan bukti yang lemah. "
            "Pertahankan logit multinomial kecuali Anda bisa menyebut pilihan yang merupakan pengganti dekat; jika "
            "bisa, B lebih cocok (Train, 2009; Cheng & Long, 2007).",
        )
        if rec
        else M(
            "The test cannot decide; theory has to.",
            "Uji tidak bisa memutuskan; teorilah yang harus memutuskan.",
        )
    )
    return Decision(
        issue="multinomial",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Write down which options people see as alike; if any, try a nested logit as a robustness check.",
            "Tuliskan pilihan mana yang dianggap mirip; jika ada, coba logit bersarang sebagai uji ketahanan.",
        ),
        sources=["hausman_mcfadden", "cheng_long", "train"],
    )


def _censored(results: list[Result], ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = _by(results)
    bad = [r for r in results if r.problem]
    which = ", ".join(r.test.split("(")[-1].rstrip(")") for r in bad)
    situation = join(
        [
            M("The Tobit checks flag: {w}.", "Pemeriksaan Tobit menandai: {w}.", w=which),
            M(
                "Unlike ordinary regression, a Tobit model's coefficients, not just its p-values, depend on a "
                "bell-shaped hidden outcome with equal spread (Pagan & Vella, 1989).",
                "Berbeda dengan regresi biasa, koefisien model Tobit, bukan hanya p-value, bergantung pada hasil "
                "tersembunyi yang berbentuk lonceng dengan sebaran sama (Pagan & Vella, 1989).",
            ),
        ]
    )
    options = [
        _opt(
            "A",
            ("Transform the outcome and refit the Tobit", "Transformasikan hasil dan estimasi ulang Tobit"),
            (
                "the outcome is positive and skewed, such as spending or hours.",
                "hasilnya positif dan menceng, seperti pengeluaran atau jam kerja.",
            ),
            (
                "Often fixes both the shape and the spread at once.",
                "Sering memperbaiki bentuk dan sebaran sekaligus.",
            ),
            ("Effects are then on the transformed scale.", "Efeknya lalu berada pada skala transformasi."),
        ),
        _opt(
            "B",
            ("Use a two-part (hurdle) model", "Gunakan model dua bagian (hurdle)"),
            (
                "the decision to take part and the amount are driven by different things.",
                "keputusan untuk ikut dan besarnya didorong oleh hal yang berbeda.",
            ),
            (
                "Separates 'whether' from 'how much', and drops the single-equation assumptions.",
                "Memisahkan 'apakah' dari 'berapa banyak', dan tidak memakai asumsi satu persamaan.",
            ),
            ("Two sets of coefficients to report.", "Ada dua set koefisien yang harus dilaporkan."),
            code="smf.logit('any_y ~ x', data=df); smf.ols('np.log(y) ~ x', data=df[df.y > 0])",
        ),
        _opt(
            "C",
            (
                "Use censored least absolute deviations (CLAD)",
                "Gunakan censored least absolute deviations (CLAD)",
            ),
            (
                "you want to keep a single censored model but drop the bell-shape and equal-spread assumptions.",
                "Anda ingin tetap memakai satu model tersensor tetapi tanpa asumsi bentuk lonceng dan sebaran sama.",
            ),
            (
                "Consistent without normality or equal spread (Powell, 1984).",
                "Konsisten tanpa normalitas atau sebaran sama (Powell, 1984).",
            ),
            (
                "Less precise, and not in plainmetrics yet (Stata's clad, R's ctqr or quantreg).",
                "Kurang presisi, dan belum ada di plainmetrics (clad di Stata, ctqr atau quantreg di R).",
            ),
        ),
    ]
    het = by.get("tobit_heteroskedasticity")
    norm = by.get("tobit_normality")
    reset = by.get("tobit_reset")
    if reset is not None and reset.problem and not (het and het.problem) and not (norm and norm.problem):
        rec = None
        why = M(
            "Only the model's form is flagged: add squared terms or interactions first and test again; the options "
            "above matter if the shape or spread checks then fail.",
            "Hanya bentuk model yang ditandai: tambahkan suku kuadrat atau interaksi terlebih dahulu lalu uji lagi; "
            "pilihan di atas penting jika pemeriksaan bentuk atau sebaran kemudian gagal.",
        )
    elif ctx.y_positive or (ctx.y_skew is not None and ctx.y_skew > 1):
        rec = "A"
        why = M(
            "The outcome is skewed, and a log often makes the hidden outcome bell-shaped with even spread.",
            "Hasilnya menceng, dan log sering membuat hasil tersembunyi berbentuk lonceng dengan sebaran merata.",
        )
    else:
        rec = "B"
        why = M(
            "When the Tobit assumptions fail, a two-part model is the most common robust choice (Cragg, 1971).",
            "Ketika asumsi Tobit gagal, model dua bagian adalah pilihan kokoh yang paling umum (Cragg, 1971).",
        )
    return Decision(
        issue="censored",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Refit with your choice and run pm.explain() again.",
            "Estimasi ulang dengan pilihan Anda dan jalankan pm.explain() lagi.",
        ),
        sources=["pagan_vella", "cragg", "powell"],
    )


def _selection(results: list[Result], ctx) -> Decision | None:
    by = _by(results)
    sel = by.get("selection_bias")
    ident = by.get("heckman_identification")
    if ident is not None and ident.problem:
        status = "problem"
    elif sel is not None and sel.problem:
        status = "choice"
    else:
        return None
    parts = []
    if sel is not None:
        parts.append(
            M(
                "The selection test says rho = {rho} is {clear} zero.",
                "Uji seleksi menyatakan rho = {rho} {clear_id} nol.",
                rho=format_number(sel.details.get("rho")),
                clear="clearly not" if sel.problem else "possibly",
                clear_id="jelas tidak" if sel.problem else "mungkin saja",
            )
        )
    if ident is not None and ident.problem:
        parts.append(
            M(
                "But the model is weakly identified: {issue}",
                "Tetapi model ini lemah teridentifikasi: {issue_id}",
                issue=ident.verdict,
                issue_id=ident.text("verdict", "id"),
            )
        )
    options = [
        _opt(
            "A",
            ("Keep the Heckman model", "Pertahankan model Heckman"),
            (
                "there is a credible exclusion restriction and rho is clearly not zero.",
                "ada restriksi eksklusi yang kredibel dan rho jelas tidak nol.",
            ),
            ("Corrects the selection bias.", "Mengoreksi bias seleksi."),
            ("Rests on the joint bell-shape assumption.", "Bergantung pada asumsi bentuk lonceng gabungan."),
            writeup=(
                "A Heckman selection model was estimated because the test of the selection correlation was significant.",
                "Model seleksi Heckman diestimasi karena uji korelasi seleksi signifikan.",
            ),
        ),
        _opt(
            "B",
            ("Find an exclusion restriction", "Cari restriksi eksklusi"),
            (
                "no variable in the selection equation is left out of the outcome equation.",
                "tidak ada variabel di persamaan seleksi yang dikecualikan dari persamaan hasil.",
            ),
            (
                "Identifies the correction by data, not by an assumed shape.",
                "Mengidentifikasi koreksi lewat data, bukan lewat bentuk yang diasumsikan.",
            ),
            (
                "Needs a variable that affects selection but not the outcome, and an argument for it.",
                "Membutuhkan variabel yang memengaruhi seleksi tetapi tidak memengaruhi hasil, beserta argumennya.",
            ),
        ),
        _opt(
            "C",
            (
                "Report OLS on the selected rows with the Heckman model as a check",
                "Laporkan OLS pada baris terpilih dengan model Heckman sebagai pembanding",
            ),
            (
                "rho could be zero, or the selection model is weakly identified.",
                "rho bisa saja nol, atau model seleksi lemah teridentifikasi.",
            ),
            ("Simple and transparent.", "Sederhana dan transparan."),
            ("Biased if selection really matters.", "Bias jika seleksi benar-benar berpengaruh."),
        ),
    ]
    if ident is not None and ident.problem:
        rec = "B"
        why = M(
            "Without an exclusion restriction the correction rests on the normal curve alone, which makes it fragile "
            "(Puhani, 2000).",
            "Tanpa restriksi eksklusi, koreksi hanya bertumpu pada kurva normal, sehingga rapuh (Puhani, 2000).",
        )
    else:
        rec = "A"
        why = M(
            "Selection is clearly present and the model is identified, so the correction is worth keeping "
            "(Heckman, 1979).",
            "Seleksi jelas ada dan model teridentifikasi, jadi koreksi layak dipertahankan (Heckman, 1979).",
        )
    return Decision(
        issue="selection",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Report rho, its test and the excluded variables.",
            "Laporkan rho, ujinya dan variabel yang dikecualikan.",
        ),
        sources=["heckman", "puhani"],
    )


def _proportion(results: list[Result], ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = _by(results)
    if "beta_precision" in by:
        r = by["beta_precision"]
        formula = r.params.get("formula", "~ x")
        situation = M(
            "The spread of the proportions changes with {w}.",
            "Sebaran proporsi berubah seiring {w}.",
            w=r.params.get("what", ""),
        )
        options = [
            _opt(
                "A",
                ("Add a precision model", "Tambahkan model presisi"),
                ("the spread differs between groups.", "sebarannya berbeda antar kelompok."),
                (
                    "Right standard errors, and shows who is more or less predictable.",
                    "Standard error yang benar, dan menunjukkan siapa yang lebih atau kurang dapat diprediksi.",
                ),
                ("More coefficients to report.", "Lebih banyak koefisien yang harus dilaporkan."),
                code=f"pm.beta_regression(formula, data=df, precision={formula!r})",
                writeup=(
                    "Because the precision varied, a beta regression with a precision submodel was used.",
                    "Karena presisinya bervariasi, digunakan regresi beta dengan submodel presisi.",
                ),
            ),
            _opt(
                "B",
                ("Use a fractional logit", "Gunakan logit pecahan"),
                ("you only care about the average proportion.", "Anda hanya peduli pada rata-rata proporsi."),
                (
                    "Robust standard errors with no assumption about the spread.",
                    "Standard error robust tanpa asumsi tentang sebaran.",
                ),
                ("Says nothing about the spread.", "Tidak mengatakan apa pun tentang sebaran."),
                code="pm.fractional(formula, data=df)",
            ),
        ]
        rec = "A"
        why = M(
            "A precision model is the standard fix in beta regression (Smithson & Verkuilen, 2006).",
            "Model presisi adalah perbaikan standar dalam regresi beta (Smithson & Verkuilen, 2006).",
        )
        sources = ["ferrari", "smithson", "papke_wooldridge"]
    else:
        situation = M(
            "The RESET test says the fractional model's S-shaped mean misses something.",
            "Uji RESET menyatakan rata-rata berbentuk S dari model pecahan melewatkan sesuatu.",
        )
        options = [
            _opt(
                "A",
                ("Add curves or interactions", "Tambahkan lengkungan atau interaksi"),
                (
                    "theory suggests an effect that bends or depends on another variable.",
                    "teori menunjukkan efek yang melengkung atau bergantung pada variabel lain.",
                ),
                ("Keeps the robust fractional model.", "Mempertahankan model pecahan yang kokoh."),
                ("More terms to explain.", "Lebih banyak suku yang harus dijelaskan."),
            ),
            _opt(
                "B",
                ("Try the other link", "Coba link yang lain"),
                ("the shape near 0 or 1 is off.", "bentuk di dekat 0 atau 1 meleset."),
                ("A small change that can fix the tails.", "Perubahan kecil yang bisa memperbaiki ekor."),
                ("Rarely changes much.", "Jarang mengubah banyak."),
                code="pm.fractional(formula, data=df, link='probit')",
            ),
        ]
        rec = "A"
        why = M(
            "Missing curves and interactions are the usual reason a RESET test fails (Papke & Wooldridge, 1996).",
            "Lengkungan dan interaksi yang terlewat adalah alasan umum uji RESET gagal (Papke & Wooldridge, 1996).",
        )
        sources = ["papke_wooldridge"]
    return Decision(
        issue="proportion",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Refit with your choice and run pm.explain() again.",
            "Estimasi ulang dengan pilihan Anda dan jalankan pm.explain() lagi.",
        ),
        sources=sources,
    )


def _zeros(results: list[Result], ctx) -> Decision | None:
    by = _by(results)
    vu = by.get("vuong")
    od = by.get("zero_overdispersion")
    status = _status(results)
    if status is None:
        return None
    parts = []
    if vu is not None:
        parts.append(M("Vuong test: {v}", "Uji Vuong: {v_id}", v=vu.verdict, v_id=vu.text("verdict", "id")))
    if od is not None and od.problem:
        parts.append(
            M(
                "The counts still vary more than Poisson allows after the zeros are modelled.",
                "Data cacah masih lebih bervariasi daripada yang diizinkan Poisson setelah nol dimodelkan.",
            )
        )
    parts.append(
        M(
            "The Vuong test is only a guide for zero models (Wilson, 2015); compare AIC and think about where the "
            "zeros come from.",
            "Uji Vuong hanya panduan untuk model nol (Wilson, 2015); bandingkan AIC dan pikirkan dari mana nol berasal.",
        )
    )
    options = [
        _opt(
            "A",
            ("Switch the count part to negative binomial", "Ganti bagian cacah menjadi binomial negatif"),
            (
                "the counts still vary more than Poisson allows.",
                "data cacah masih lebih bervariasi daripada yang diizinkan Poisson.",
            ),
            ("Right standard errors for the count part.", "Standard error yang benar untuk bagian cacah."),
            ("One more parameter.", "Satu parameter tambahan."),
            code="pm.zero_inflated(formula, data=df, inflate='~ z', dist='negbin')",
        ),
        _opt(
            "B",
            ("Keep the zero model", "Pertahankan model nol"),
            (
                "the zero model clearly beats the plain one and the spread is fine.",
                "model nol jelas mengalahkan model biasa dan sebarannya wajar.",
            ),
            ("Separates the two sources of zeros.", "Memisahkan dua sumber nol."),
            ("Two parts to explain.", "Dua bagian yang harus dijelaskan."),
        ),
        _opt(
            "C",
            ("Use the plain count model", "Gunakan model cacah biasa"),
            ("the plain model fits as well or better.", "model biasa sama cocoknya atau lebih cocok."),
            ("Simpler to report.", "Lebih sederhana untuk dilaporkan."),
            ("Misses a 'never' group if there is one.", "Melewatkan kelompok 'tidak pernah' jika ada."),
        ),
    ]
    if od is not None and od.problem:
        rec = "A"
        why = M(
            "Extra spread remains after the zeros are modelled, which a negative binomial count part handles "
            "(Zeileis et al., 2008).",
            "Sebaran berlebih masih ada setelah nol dimodelkan, yang ditangani bagian cacah binomial negatif "
            "(Zeileis et al., 2008).",
        )
    elif vu is not None and vu.problem:
        rec = "C"
        why = M("The plain model fits better.", "Model biasa lebih cocok.")
    else:
        rec = "B"
        why = M(
            "The zero model fits better and no extra spread remains.",
            "Model nol lebih cocok dan tidak ada sebaran berlebih yang tersisa.",
        )
    return Decision(
        issue="zeros",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=join(parts),
        why_msg=why,
        next_msg=M(
            "Refit with your choice and compare AIC.",
            "Estimasi ulang dengan pilihan Anda dan bandingkan AIC.",
        ),
        sources=["zeileis_pscl", "wilson"],
    )


def _gee(results: list[Result], ctx) -> Decision | None:
    status = _status(results)
    if status is None:
        return None
    by = _by(results)
    wc = by.get("working_correlation")
    cl = by.get("gee_clusters")
    parts = [r.verdict for r in results if r.problem]
    options = []
    if cl is not None and cl.problem:
        options.append(
            _opt(
                "A",
                ("Use bias-reduced standard errors", "Gunakan standard error yang dikurangi biasnya"),
                ("there are fewer than about 40 clusters.", "jumlah klaster kurang dari sekitar 40."),
                (
                    "Standard errors closer to right in small samples (Mancl & DeRouen, 2001).",
                    "Standard error lebih mendekati benar pada sampel kecil (Mancl & DeRouen, 2001).",
                ),
                ("Slightly wider intervals.", "Selang sedikit lebih lebar."),
                code="model.model.fit(cov_type='bias_reduced')",
            )
        )
    if wc is not None and wc.problem:
        best = wc.details.get("best", "exchangeable")
        options.append(
            _opt(
                "B" if options else "A",
                ("Switch the working correlation", "Ganti korelasi kerja"),
                ("QIC clearly prefers another structure.", "QIC jelas memilih struktur lain."),
                ("More precise estimates.", "Estimasi lebih presisi."),
                (
                    "None for validity: robust standard errors are valid either way.",
                    "Tidak ada dari sisi kesahihan: standard error robust tetap sahih.",
                ),
                code=f"pm.gee(formula, data=df, group=..., cov_struct={best!r})",
            )
        )
    options.append(
        _opt(
            chr(ord("A") + len(options)),
            ("Keep the model as it is", "Pertahankan model apa adanya"),
            ("the flagged issue is small.", "masalah yang ditandai kecil."),
            ("Nothing to change.", "Tidak ada yang perlu diubah."),
            (
                "May understate uncertainty (few clusters) or lose precision.",
                "Bisa meremehkan ketidakpastian (sedikit klaster) atau kehilangan presisi.",
            ),
        )
    )
    rec = "A"
    why = M(
        "This fixes the flagged issue at little cost (Liang & Zeger, 1986; Pan, 2001; Mancl & DeRouen, 2001).",
        "Ini memperbaiki masalah yang ditandai dengan biaya kecil (Liang & Zeger, 1986; Pan, 2001; Mancl & DeRouen, 2001).",
    )
    return Decision(
        issue="gee",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=M(
            "{v}",
            "{v_id}",
            v=" ".join(parts),
            v_id=" ".join(r.text("verdict", "id") for r in results if r.problem),
        ),
        why_msg=why,
        next_msg=M(
            "Refit and report the working correlation and the type of standard errors.",
            "Estimasi ulang dan laporkan korelasi kerja serta jenis standard error.",
        ),
        sources=["liang_zeger", "pan", "mancl_derouen"],
    )


def _random_effects(results: list[Result], ctx) -> Decision | None:
    r = _by(results).get("random_effect")
    if r is None or not r.problem:
        return None
    icc = r.details.get("icc", 0.0)
    options = [
        _opt(
            "A",
            ("Keep the random effects model", "Pertahankan model random effects"),
            (
                "the cluster level can be treated as unrelated to the predictors.",
                "tingkat klaster bisa dianggap tidak terkait dengan prediktor.",
            ),
            (
                "Uses all clusters and can estimate predictors that never change.",
                "Memakai semua klaster dan bisa mengestimasi prediktor yang tidak pernah berubah.",
            ),
            (
                "Biased if the cluster level is related to the predictors.",
                "Bias jika tingkat klaster terkait dengan prediktor.",
            ),
        ),
        _opt(
            "B",
            ("Use a fixed effects logit", "Gunakan logit fixed effects"),
            (
                "the cluster level may be related to the predictors (for example ability and education).",
                "tingkat klaster mungkin terkait dengan prediktor (misalnya kemampuan dan pendidikan).",
            ),
            (
                "Removes anything constant about a cluster, measured or not.",
                "Menghilangkan apa pun yang tetap pada klaster, terukur atau tidak.",
            ),
            (
                "Drops clusters whose outcome never changes and predictors that never change.",
                "Membuang klaster yang hasilnya tidak pernah berubah dan prediktor yang tidak pernah berubah.",
            ),
            code="pm.fe_logit(formula, data=df, group=...)",
        ),
        _opt(
            "C",
            ("Use GEE for population-average effects", "Gunakan GEE untuk efek rata-rata populasi"),
            (
                "your question is about the average across the population, not a typical cluster.",
                "pertanyaan Anda tentang rata-rata populasi, bukan klaster tipikal.",
            ),
            (
                "Robust standard errors; fewer assumptions about the random effect.",
                "Standard error robust; lebih sedikit asumsi tentang random effect.",
            ),
            (
                "Different (smaller) effects that answer a different question.",
                "Efek yang berbeda (lebih kecil) yang menjawab pertanyaan berbeda.",
            ),
            code="pm.gee(formula, data=df, group=...)",
        ),
    ]
    return Decision(
        issue="random_effects",
        status="choice",
        results=results,
        options=options,
        recommended=None,
        situation_msg=M(
            "Clusters clearly differ (ICC = {icc}), so a model that allows for clustering is needed. Which one "
            "depends on your question and on whether the cluster level is linked to the predictors.",
            "Klaster jelas berbeda (ICC = {icc}), jadi dibutuhkan model yang memperhitungkan pengelompokan. Model "
            "mana yang dipakai bergantung pada pertanyaan Anda dan apakah tingkat klaster terkait dengan prediktor.",
            icc=format_number(icc),
        ),
        why_msg=M(
            "The data cannot settle whether the cluster level is linked to the predictors; fitting both A and B and "
            "comparing them is the usual check (Rabe-Hesketh & Skrondal, 2022).",
            "Data tidak bisa memastikan apakah tingkat klaster terkait dengan prediktor; mengestimasi A dan B lalu "
            "membandingkannya adalah pemeriksaan yang umum (Rabe-Hesketh & Skrondal, 2022).",
        ),
        next_msg=M(
            "Fit both and compare the coefficients of the predictors that change over time.",
            "Estimasi keduanya dan bandingkan koefisien prediktor yang berubah dari waktu ke waktu.",
        ),
        sources=["rabe_hesketh", "liang_zeger"],
    )


HANDLERS = {
    "ordinal": _ordinal,
    "multinomial": _multinomial,
    "censored": _censored,
    "selection": _selection,
    "proportion": _proportion,
    "zeros": _zeros,
    "gee": _gee,
    "random_effects": _random_effects,
}
