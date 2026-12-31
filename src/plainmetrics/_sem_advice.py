"""The decision advisor for CFA/SEM checks (family ``"sem"``).

It weighs the checks of :mod:`plainmetrics.sem` and sets out the real choices a student
faces: what to do about poor fit, weak items, an impossible estimate (Heywood case),
non-normal data or two constructs that are too alike.
"""

from __future__ import annotations

from typing import Any

from ._advice_core import Decision, Msg, join
from ._result import Result, format_number


def _m(en: str, id_: str) -> Msg:
    return Msg(en.replace("{", "{{").replace("}", "}}"), id_.replace("{", "{{").replace("}", "}}"))


def _status_of(results: list[Result]) -> str:
    flagged = [r for r in results if r.problem is True]
    fine = [r for r in results if r.problem is False]
    if flagged and fine:
        return "mixed"
    if flagged:
        return "problem"
    return "watch"


def advise_sem(results: list[Result], ctx: Any) -> Decision | None:
    from .advisor import _opt

    by = {r.key: r for r in results}

    def bad(key: str) -> bool:
        r = by.get(key)
        return r is not None and r.problem is True

    def unclear(key: str) -> bool:
        r = by.get(key)
        return r is not None and r.problem is None

    any_r = results[0] if results else None
    kind = str(any_r.details.get("kind", "cfa")) if any_r is not None else "cfa"
    call = "pm.sem" if kind == "sem" else "pm.cfa"
    fit_keys = ["sem_cfi", "sem_tli", "sem_rmsea", "sem_srmr"]
    fit_bad = any(bad(k) for k in fit_keys)
    fit_mixed = not fit_bad and any(unclear(k) for k in fit_keys)
    links: list[Msg] = []

    # secondary notes (shown under "Also note")
    if bad("sem_sample_size") or unclear("sem_sample_size"):
        n = by["sem_sample_size"].details.get("nobs")
        links.append(
            Msg(
                "The sample (N = {n}) is on the small side for SEM, so every estimate is less certain (Kline, 2016).",
                "Sampel (N = {n}) tergolong kecil untuk SEM, sehingga setiap estimasi kurang pasti (Kline, 2016).",
                n=n,
            )
        )
    if bad("sem_normality"):
        links.append(
            _m(
                "The items are not multivariate normal (Mardia): refit with estimator='MLR' for robust standard errors "
                "and fit indices (Curran et al., 1996; Yuan & Bentler, 2000).",
                "Butir-butir tidak normal multivariat (Mardia): estimasi ulang dengan estimator='MLR' untuk standard "
                "error dan indeks kecocokan yang robust (Curran dkk., 1996; Yuan & Bentler, 2000).",
            )
        )
    if bad("sem_discriminant"):
        links.append(
            _m(
                "Two constructs are hard to tell apart (HTMT or correlation above 0.85); see the discriminant validity "
                "check.",
                "Dua konstruk sulit dibedakan (HTMT atau korelasi di atas 0,85); lihat pemeriksaan validitas diskriminan.",
            )
        )

    inv = [r for r in results if r.key.startswith("sem_inv_")]
    if inv:
        return _advise_invariance(inv, bad, unclear)
    weak_items = list(by["sem_loadings"].details.get("weak", [])) if bad("sem_loadings") else []

    def measurement_link() -> None:
        if weak_items:
            links.append(
                Msg(
                    "Weak items (loading below 0.50): {items}. After the main decision, weigh dropping them against "
                    "keeping them for content (Hair et al., 2019).",
                    "Butir lemah (loading di bawah 0,50): {items}. Setelah keputusan utama, timbang antara membuangnya "
                    "atau mempertahankannya demi cakupan isi (Hair dkk., 2019).",
                    items=", ".join(weak_items),
                )
            )
        elif bad("sem_reliability") or bad("sem_ave"):
            links.append(
                _m(
                    "Reliability (omega) or AVE is low for some constructs; see those checks.",
                    "Reliabilitas (omega) atau AVE rendah pada sebagian konstruk; lihat pemeriksaan tersebut.",
                )
            )

    # 1. the model cannot be estimated
    if bad("sem_convergence") or bad("sem_identification"):
        used = [r for r in results if r.key in ("sem_convergence", "sem_identification")]
        options = [
            _opt(
                "A",
                ("Simplify the model", "Sederhanakan model"),
                (
                    "a factor has one or two items, or the model has more parameters than the data can carry.",
                    "ada faktor dengan satu atau dua butir, atau model punya lebih banyak parameter daripada yang "
                    "dapat ditanggung data.",
                ),
                ("A model that can be estimated and tested.", "Model yang dapat diestimasi dan diuji."),
                (
                    "You may have to merge constructs or drop parts of your theory.",
                    "Anda mungkin harus menggabungkan konstruk atau membuang sebagian teori.",
                ),
                code=f"fit = {call}(simpler_model, df)",
                writeup=(
                    "Because the original model was not identified, a simpler model was estimated.",
                    "Karena model awal tidak teridentifikasi, model yang lebih sederhana diestimasi.",
                ),
            ),
            _opt(
                "B",
                ("Fix the scale of single items", "Tetapkan skala butir tunggal"),
                (
                    "a construct really has only one item, such as age or a single global rating.",
                    "suatu konstruk memang hanya punya satu butir, seperti usia atau satu penilaian global.",
                ),
                (
                    "Keeps the construct in the model; its error variance is set from an assumed reliability.",
                    "Konstruk tetap ada dalam model; varians galatnya ditetapkan dari reliabilitas yang diasumsikan.",
                ),
                (
                    "The result depends on the reliability you assume; say which value you used and why.",
                    "Hasilnya bergantung pada reliabilitas yang diasumsikan; sebutkan nilai yang dipakai dan alasannya.",
                ),
                code="# error variance = (1 - reliability) * variance of the item, e.g.\n'item ~~ 0.12*item'",
                writeup=(
                    "The error variance of the single-item construct was fixed from its assumed reliability.",
                    "Varians galat konstruk berbutir tunggal ditetapkan berdasarkan reliabilitas yang diasumsikan.",
                ),
            ),
            _opt(
                "C",
                ("Check the data and the model text", "Periksa data dan teks model"),
                (
                    "the estimation stopped without converging although the model looks identified.",
                    "estimasi berhenti tanpa konvergen padahal model tampak teridentifikasi.",
                ),
                (
                    "Catches typos, items on very different scales and outliers.",
                    "Menemukan salah ketik, butir dengan skala sangat berbeda, dan pencilan.",
                ),
                (
                    "Takes time and may not fix a model that is too complex.",
                    "Butuh waktu dan mungkin tidak memperbaiki model yang terlalu rumit.",
                ),
                code="df[items].describe()",
            ),
        ]
        return Decision(
            issue="sem",
            status="problem",
            results=used,
            options=options,
            recommended="A" if bad("sem_identification") else "C",
            situation_msg=_m(
                "The model could not be estimated properly, so none of its numbers can be read yet.",
                "Model tidak dapat diestimasi dengan benar, sehingga belum ada angka yang bisa dibaca.",
            ),
            why_msg=_m(
                "An unidentified model has no single answer; a simpler model, with three or more items per factor, "
                "is the usual remedy (Kline, 2016, Ch. 6)."
                if bad("sem_identification")
                else "When an identified model does not converge, the cause is most often in the data or the model "
                "text (Kline, 2016).",
                "Model yang tidak teridentifikasi tidak punya satu jawaban; model yang lebih sederhana, dengan tiga "
                "butir atau lebih per faktor, adalah solusi yang lazim (Kline, 2016, Bab 6)."
                if bad("sem_identification")
                else "Bila model yang teridentifikasi tidak konvergen, penyebabnya paling sering ada pada data atau "
                "teks model (Kline, 2016).",
            ),
            next_msg=_m(
                "Fix the model, refit it and run pm.advise(fit) again.",
                "Perbaiki model, estimasi ulang dan jalankan pm.advise(fit) lagi.",
            ),
            sources=["kline2016", "brown2015"],
            links=links,
            title_msg=_m("SEM/CFA: the model cannot be estimated", "SEM/CFA: model tidak dapat diestimasi"),
        )

    # 2. Heywood case
    if bad("sem_heywood"):
        h = by["sem_heywood"]
        neg = list(h.details.get("negative_variances", []))
        zero_ok = bool(h.details.get("ci_includes_zero"))
        what = ", ".join(neg) if neg else "a parameter"
        fix_code = f"model + '\\n{neg[0]} ~~ 0.001*{neg[0]}'" if neg else "model"
        options = [
            _opt(
                "A",
                ("Fix the variance at a small positive value", "Tetapkan varians pada nilai positif kecil"),
                (
                    "the negative variance is small and its confidence interval includes zero (sampling noise).",
                    "varians negatifnya kecil dan selang kepercayaannya mencakup nol (gejolak sampel).",
                ),
                (
                    "An admissible solution with the same structure.",
                    "Solusi yang dapat diterima dengan struktur yang sama.",
                ),
                (
                    "It hides the problem if the model is wrong; report that you did it.",
                    "Menyembunyikan masalah bila modelnya keliru; laporkan bahwa Anda melakukannya.",
                ),
                code=f"fit2 = {call}({fix_code}, df)",
                writeup=(
                    "A small negative error variance, not significantly below zero, was fixed to 0.001.",
                    "Varians galat negatif yang kecil dan tidak signifikan di bawah nol ditetapkan sebesar 0,001.",
                ),
            ),
            _opt(
                "B",
                ("Change the model", "Ubah model"),
                (
                    "the variance is clearly below zero, or the factor has only two items.",
                    "variansnya jelas di bawah nol, atau faktornya hanya punya dua butir.",
                ),
                (
                    "Removes the cause, such as a missing cross-loading or a factor with too few items.",
                    "Menghilangkan penyebabnya, misalnya cross-loading yang terlewat atau faktor dengan terlalu sedikit butir.",
                ),
                (
                    "Your model changes and needs a theoretical reason.",
                    "Model Anda berubah dan memerlukan alasan teoretis.",
                ),
                code=f"fit2 = {call}(revised_model, df)",
                writeup=(
                    "Because of an inadmissible estimate, the model was revised.",
                    "Karena ada estimasi yang tidak dapat diterima, model direvisi.",
                ),
            ),
            _opt(
                "C",
                ("Check the data (outliers, sample size)", "Periksa data (pencilan, ukuran sampel)"),
                (
                    "the sample is small or a few respondents answered very unusually.",
                    "sampelnya kecil atau beberapa responden menjawab dengan sangat tidak biasa.",
                ),
                (
                    "Fixes the cause without changing your theory.",
                    "Memperbaiki penyebab tanpa mengubah teori Anda.",
                ),
                ("More data is not always possible.", "Menambah data tidak selalu mungkin."),
                code="pm.explain(fit.data)  # or look for extreme answers",
            ),
        ]
        return Decision(
            issue="sem",
            status="problem",
            results=[h],
            options=options,
            recommended="A" if zero_ok else "B",
            situation_msg=Msg(
                "There is an impossible estimate (Heywood case) for {what}.",
                "Ada estimasi yang mustahil (kasus Heywood) pada {what}.",
                what=what,
            ),
            why_msg=_m(
                "Its confidence interval includes zero, so it may be sampling noise; fixing it to a small positive "
                "value is then defensible (Kolenikov & Bollen, 2012)."
                if zero_ok
                else "A variance clearly below zero is a sign that the model is wrong somewhere, so fixing it would "
                "only hide the problem (Kolenikov & Bollen, 2012).",
                "Selang kepercayaannya mencakup nol, jadi mungkin hanya gejolak sampel; menetapkannya ke nilai "
                "positif kecil dapat dipertanggungjawabkan (Kolenikov & Bollen, 2012)."
                if zero_ok
                else "Varians yang jelas di bawah nol menandakan ada bagian model yang keliru, jadi menetapkannya hanya "
                "akan menyembunyikan masalah (Kolenikov & Bollen, 2012).",
            ),
            next_msg=_m(
                "Apply your choice, refit, and report what you did and why.",
                "Terapkan pilihan Anda, estimasi ulang, dan laporkan apa yang dilakukan beserta alasannya.",
            ),
            sources=["kolenikov_bollen", "kline2016"],
            links=links,
            title_msg=_m(
                "SEM/CFA: impossible estimate (Heywood case)", "SEM/CFA: estimasi mustahil (kasus Heywood)"
            ),
        )

    # 3. fit
    if fit_bad or fit_mixed:
        measurement_link()
        used = [r for r in results if r.key in (*fit_keys, "sem_chisq", "sem_modindices", "sem_residuals")]
        mi = by.get("sem_modindices")
        top = (mi.details.get("top") or [None])[0] if mi is not None else None
        same_factor_hint = False
        add_code = "fit2 = " + call + "(model + '\\n item_a ~~ item_b', df)"
        mi_en = mi_id = ""
        if top is not None:
            add_code = f"fit2 = {call}(model + '\\n{top['lhs']} {top['op']} {top['rhs']}', df)"
            mi_en = f" The largest modification index is {format_number(top['mi'], 1)} for {top['lhs']} {top['op']} {top['rhs']}."
            mi_id = f" Indeks modifikasi terbesar adalah {format_number(top['mi'], 1)} untuk {top['lhs']} {top['op']} {top['rhs']}."
            same_factor_hint = top["op"] == "~~"
        options = [
            _opt(
                "A",
                (
                    "Keep the model and report the fit honestly",
                    "Pertahankan model dan laporkan kecocokan apa adanya",
                ),
                (
                    "most indices are acceptable and the model comes from established theory.",
                    "sebagian besar indeks dapat diterima dan model berasal dari teori yang mapan.",
                ),
                (
                    "No capitalising on chance; your test stays a real test of your theory.",
                    "Tidak memanfaatkan kebetulan; uji Anda tetap menjadi uji teori yang sesungguhnya.",
                ),
                (
                    "Readers will see the weaker indices; discuss them as a limitation.",
                    "Pembaca akan melihat indeks yang lemah; bahas sebagai keterbatasan.",
                ),
                code="fit.fit_measures[['chisq', 'df', 'cfi', 'tli', 'rmsea', 'srmr']]",
                writeup=(
                    "The hypothesised model was retained; its fit was acceptable though not good on every index.",
                    "Model yang dihipotesiskan dipertahankan; kecocokannya dapat diterima meski tidak baik pada semua indeks.",
                ),
            ),
            _opt(
                "B",
                (
                    "Add a parameter you can justify by theory",
                    "Tambahkan parameter yang dapat dibenarkan secara teori",
                ),
                (
                    "a large modification index points to a link you can explain without the data, such as two items "
                    "with nearly the same wording (a residual covariance).",
                    "indeks modifikasi yang besar menunjuk hubungan yang dapat Anda jelaskan tanpa data, misalnya dua "
                    "butir dengan kalimat hampir sama (kovarians residual).",
                ),
                (
                    "Better fit and a model closer to how people really answered.",
                    "Kecocokan lebih baik dan model lebih dekat dengan cara responden menjawab.",
                ),
                (
                    "Each data-driven change makes the model fit this sample by chance; change one thing at a time and "
                    "report every change (MacCallum et al., 1992).",
                    "Setiap perubahan berdasarkan data membuat model cocok dengan sampel ini secara kebetulan; ubah satu "
                    "hal setiap kali dan laporkan setiap perubahan (MacCallum dkk., 1992).",
                ),
                code=add_code,
                writeup=(
                    "One residual covariance between items with overlapping wording was added on theoretical grounds.",
                    "Satu kovarians residual antara butir dengan kalimat yang mirip ditambahkan atas dasar teoretis.",
                ),
            ),
            _opt(
                "C",
                ("Rethink the measurement model", "Tinjau ulang model pengukuran"),
                (
                    "several indices are poor, or the misfit spreads over many items and constructs.",
                    "beberapa indeks buruk, atau ketidakcocokan menyebar pada banyak butir dan konstruk.",
                ),
                (
                    "Finds the real structure, for example weak items or two constructs that are one.",
                    "Menemukan struktur yang sebenarnya, misalnya butir yang lemah atau dua konstruk yang sebenarnya satu.",
                ),
                (
                    "A model built from this sample must be confirmed in a new sample before you can claim it.",
                    "Model yang dibangun dari sampel ini harus dikonfirmasi pada sampel baru sebelum dapat diklaim.",
                ),
                code="# explore with an EFA on half the data, confirm with CFA on the other half",
                writeup=(
                    "Because the hypothesised model fitted poorly, the measurement model was re-examined and the revised "
                    "model should be confirmed in new data.",
                    "Karena model yang dihipotesiskan kurang cocok, model pengukuran ditinjau ulang dan model revisi "
                    "perlu dikonfirmasi pada data baru.",
                ),
            ),
        ]
        n_poor = sum(bad(k) for k in fit_keys)
        if fit_mixed:
            rec: str | None = "A"
            why = _m(
                "No index is poor; some are just below the strict guidelines. Hu and Bentler's cutoffs are guides, "
                "and Marsh et al. (2004) warn against treating them as golden rules.",
                "Tidak ada indeks yang buruk; sebagian hanya sedikit di bawah pedoman yang ketat. Batas Hu dan Bentler "
                "adalah pedoman, dan Marsh dkk. (2004) mengingatkan agar tidak memperlakukannya sebagai aturan emas.",
            )
        elif n_poor >= 2:
            rec = "C"
            why = _m(
                "Several indices are poor, so the problem is unlikely to be a single missing parameter (Brown, 2015).",
                "Beberapa indeks buruk, jadi masalahnya kemungkinan bukan satu parameter yang terlewat (Brown, 2015).",
            )
        else:
            rec = None
            why = _m(
                "One index is poor. Whether B is right depends on whether you can name a reason for the largest "
                "modification index before looking at the numbers; only you know your items.",
                "Satu indeks buruk. Apakah B tepat bergantung pada apakah Anda bisa menyebut alasan untuk indeks "
                "modifikasi terbesar sebelum melihat angkanya; hanya Anda yang mengenal butir-butir Anda.",
            )
        del same_factor_hint
        return Decision(
            issue="sem",
            status=_status_of(used),
            results=used,
            options=options,
            recommended=rec,
            situation_msg=join(
                [
                    Msg(
                        "{what}{mi}",
                        "{what_id}{mi_id}",
                        what="The model misses part of the pattern in the data."
                        if fit_bad
                        else "The fit is mixed: some indices meet the guidelines and some fall a little short.",
                        what_id="Model melewatkan sebagian pola dalam data."
                        if fit_bad
                        else "Kecocokan campuran: sebagian indeks memenuhi pedoman dan sebagian sedikit di bawahnya.",
                        mi=mi_en,
                        mi_id=mi_id,
                    )
                ]
            ),
            why_msg=why,
            next_msg=_m(
                "Whatever you choose, report the fit indices of every model you fitted, not only the final one.",
                "Apa pun pilihan Anda, laporkan indeks kecocokan setiap model yang diestimasi, bukan hanya model akhir.",
            ),
            sources=["hu_bentler", "marsh2004", "maccallum1992", "brown2015"],
            links=links,
            title_msg=_m("SEM/CFA: model fit", "SEM/CFA: kecocokan model"),
        )

    # 4. weak items / reliability
    if bad("sem_loadings") or bad("sem_reliability") or bad("sem_ave"):
        used = [r for r in results if r.key in ("sem_loadings", "sem_reliability", "sem_ave")]
        load_det = by["sem_loadings"].details if "sem_loadings" in by else {}
        weak = list(load_det.get("weak", [])) if bad("sem_loadings") else []
        item = weak[0] if weak else "the weakest item"
        counts = load_det.get("items_per_factor", {})
        fac = (load_det.get("weak_factor") or [""])[0] if weak else ""
        can_drop = bool(weak) and counts.get(fac, 0) >= 4
        if can_drop:
            why_items = _m(
                "Hair et al. (2019) treat 0.50 as the minimum loading; dropping a clearly weak item usually helps, "
                "and the construct keeps at least three items.",
                "Hair dkk. (2019) menganggap 0,50 sebagai loading minimum; membuang butir yang jelas lemah biasanya "
                "membantu, dan konstruk tetap punya minimal tiga butir.",
            )
        elif weak:
            why_items = Msg(
                "{fac} has only {k} items, so dropping one would leave a fragile two-item factor (Brown, 2015); "
                "keep it, report the weak loading, and write better items for future data.",
                "{fac} hanya punya {k} butir, jadi membuang satu butir akan menyisakan faktor dua butir yang rapuh "
                "(Brown, 2015); pertahankan, laporkan loading yang lemah, dan susun butir yang lebih baik untuk data "
                "berikutnya.",
                fac=fac,
                k=counts.get(fac, 0),
            )
        else:
            why_items = _m(
                "No single item is below 0.50, so keep the items and report the reliability honestly.",
                "Tidak ada butir di bawah 0,50, jadi pertahankan butir dan laporkan reliabilitas apa adanya.",
            )
        options = [
            _opt(
                "A",
                ("Keep the item for content validity", "Pertahankan butir demi validitas isi"),
                (
                    "the item covers a part of the construct no other item covers, and omega stays 0.70 or more.",
                    "butir itu mencakup bagian konstruk yang tidak dicakup butir lain, dan omega tetap 0,70 atau lebih.",
                ),
                ("The construct keeps its full meaning.", "Konstruk tetap memiliki makna yang utuh."),
                (
                    "Lower AVE and a weaker measurement model.",
                    "AVE lebih rendah dan model pengukuran lebih lemah.",
                ),
                code="fit.reliability",
                writeup=(
                    "An item with a loading below 0.50 was retained for content validity.",
                    "Butir dengan loading di bawah 0,50 dipertahankan demi validitas isi.",
                ),
            ),
            _opt(
                "B",
                ("Drop the item and refit", "Buang butir dan estimasi ulang"),
                (
                    "the loading is clearly weak (below 0.50) and the construct still has three or more items.",
                    "loading-nya jelas lemah (di bawah 0,50) dan konstruk masih punya tiga butir atau lebih.",
                ),
                (
                    "Higher AVE and reliability, usually better fit.",
                    "AVE dan reliabilitas lebih tinggi, biasanya kecocokan lebih baik.",
                ),
                (
                    "The construct may lose part of its meaning; report which item you dropped and why.",
                    "Konstruk mungkin kehilangan sebagian maknanya; laporkan butir yang dibuang dan alasannya.",
                ),
                code=(
                    f"import re\nmodel2 = re.sub(r'\\s*\\+\\s*{item}\\b|\\b{item}\\s*\\+\\s*', '', model, count=1)"
                    f"  # drop {item} from its =~ line (and delete any other line that names it)\n"
                    f"fit2 = {call}(model2, df)"
                    if weak
                    else f"fit2 = {call}(model_without_the_weakest_item, df)"
                ),
                writeup=(
                    "Items with standardised loadings below 0.50 were removed (Hair et al., 2019).",
                    "Butir dengan loading terstandar di bawah 0,50 dikeluarkan (Hair dkk., 2019).",
                ),
            ),
            _opt(
                "C",
                ("Rewrite the item for the next survey", "Perbaiki kalimat butir untuk survei berikutnya"),
                (
                    "the item may have been misunderstood (double meaning, negative wording).",
                    "butir itu mungkin disalahpahami (makna ganda, kalimat negatif).",
                ),
                (
                    "Better measurement in future work.",
                    "Pengukuran yang lebih baik pada penelitian berikutnya.",
                ),
                ("Does not help the current data.", "Tidak membantu data yang sekarang."),
                code="",
            ),
        ]
        return Decision(
            issue="sem",
            status=_status_of(used),
            results=used,
            options=options,
            recommended="B" if can_drop else "A",
            situation_msg=Msg(
                "Some items reflect their construct weakly ({items}), which lowers reliability or AVE.",
                "Sebagian butir mencerminkan konstruknya dengan lemah ({items}), sehingga menurunkan reliabilitas atau AVE.",
                items=", ".join(weak) if weak else "omega/AVE",
            ),
            why_msg=why_items,
            next_msg=_m(
                "Drop at most one item at a time, refit, and check fit, omega and AVE again.",
                "Buang paling banyak satu butir setiap kali, estimasi ulang, lalu periksa kembali kecocokan, omega dan AVE.",
            ),
            sources=["hair", "fornell_larcker", "brown2015"],
            links=links,
            title_msg=_m("SEM/CFA: weak items", "SEM/CFA: butir yang lemah"),
        )

    # 5. discriminant validity
    if bad("sem_discriminant"):
        d = by["sem_discriminant"]
        pairs = d.details.get("pairs_htmt") or d.details.get("pairs_r") or []
        a, b = (pairs[0][0], pairs[0][1]) if pairs else ("f1", "f2")
        linked = [tuple(x) for x in d.details.get("linked", [])]
        is_linked = (a, b) in linked or (b, a) in linked
        options = [
            _opt(
                "A",
                ("Merge the two constructs", "Gabungkan kedua konstruk"),
                (
                    "theory allows the two to be one construct.",
                    "teori memungkinkan keduanya dianggap satu konstruk.",
                ),
                ("A simpler model that matches the data.", "Model lebih sederhana yang sesuai dengan data."),
                (
                    "You lose the distinction your theory made.",
                    "Anda kehilangan pembedaan yang dibuat teori.",
                ),
                code=f"# put the items of {a} and {b} under one factor and compare AIC/BIC",
                writeup=(
                    "Because the two constructs could not be distinguished, a model with one combined construct was compared.",
                    "Karena kedua konstruk tidak dapat dibedakan, model dengan satu konstruk gabungan dibandingkan.",
                ),
            ),
            _opt(
                "B",
                ("Keep them separate and discuss it", "Tetap pisahkan dan bahas"),
                (
                    "theory clearly separates them and the correlation is below 1.",
                    "teori jelas memisahkan keduanya dan korelasinya di bawah 1.",
                ),
                ("Your theoretical model stays intact.", "Model teoretis Anda tetap utuh."),
                (
                    "Their effects will be hard to separate; reviewers may object.",
                    "Pengaruh keduanya sulit dipisahkan; penelaah mungkin keberatan.",
                ),
                code="fit.htmt",
            ),
            _opt(
                "C",
                ("Revise the items", "Perbaiki butir"),
                (
                    "items of the two constructs sound alike to respondents.",
                    "butir kedua konstruk terdengar mirip bagi responden.",
                ),
                ("Clearer constructs in future data.", "Konstruk lebih jelas pada data berikutnya."),
                ("Does not help the current data.", "Tidak membantu data yang sekarang."),
                code="",
            ),
        ]
        return Decision(
            issue="sem",
            status="problem",
            results=[d],
            options=options,
            recommended="B" if is_linked else None,
            situation_msg=Msg(
                "{a} and {b} are hard to tell apart.", "{a} dan {b} sulit dibedakan.", a=a, b=b
            ),
            why_msg=Msg(
                "One of {a} and {b} predicts the other, for example the same construct measured twice, so a high "
                "correlation is expected and merging them would remove the effect you study; keep them separate "
                "and discuss the stability (Kline, 2016).",
                "Salah satu dari {a} dan {b} memprediksi yang lain, misalnya konstruk yang sama diukur dua kali, jadi "
                "korelasi tinggi memang wajar dan menggabungkannya akan menghilangkan pengaruh yang Anda teliti; "
                "pisahkan keduanya dan bahas kestabilannya (Kline, 2016).",
                a=a,
                b=b,
            )
            if is_linked
            else _m(
                "Whether to merge depends on your theory: the data show that respondents did not distinguish the two "
                "(Henseler et al., 2015).",
                "Apakah perlu digabung bergantung pada teori Anda: data menunjukkan responden tidak membedakan keduanya "
                "(Henseler dkk., 2015).",
            ),
            next_msg=_m(
                "Report the HTMT and the correlation, and explain in your discussion why the two constructs are "
                "expected to correlate so strongly.",
                "Laporkan HTMT dan korelasinya, dan jelaskan dalam pembahasan mengapa kedua konstruk memang diharapkan "
                "berkorelasi sangat kuat.",
            )
            if is_linked
            else _m(
                "Fit the merged model too and compare it with AIC and BIC (lower is better).",
                "Estimasi juga model gabungan dan bandingkan dengan AIC dan BIC (lebih kecil lebih baik).",
            ),
            sources=["henseler2015", "brown2015", "kline2016"],
            links=[x for x in links if "HTMT" not in x.en],
            title_msg=_m("SEM/CFA: discriminant validity", "SEM/CFA: validitas diskriminan"),
        )

    # 6. non-normal data: ML or robust?
    if bad("sem_normality"):
        r = by["sem_normality"]
        options = [
            _opt(
                "A",
                ("Keep plain ML", "Tetap dengan ML biasa"),
                (
                    "the departure from normality is mild (Mardia kurtosis z close to 2) and the sample is large.",
                    "penyimpangan dari normalitas ringan (z kurtosis Mardia mendekati 2) dan sampelnya besar.",
                ),
                (
                    "The standard method, matching most textbooks.",
                    "Metode standar, sesuai sebagian besar buku teks.",
                ),
                (
                    "Chi-square may be too large and p-values too small (Curran et al., 1996).",
                    "Chi-square mungkin terlalu besar dan p-value terlalu kecil (Curran dkk., 1996).",
                ),
                code="fit.estimates",
            ),
            _opt(
                "B",
                ("Refit with robust ML (MLR)", "Estimasi ulang dengan ML robust (MLR)"),
                (
                    "the items are Likert-type or skewed, which is the usual case in questionnaire research.",
                    "butir-butirnya berskala Likert atau menceng, yang lazim dalam penelitian kuesioner.",
                ),
                (
                    "The same estimates with robust standard errors, a scaled chi-square and robust CFI, TLI and "
                    "RMSEA (Yuan & Bentler, 2000; Brosseau-Liard & Savalei, 2014).",
                    "Estimasi yang sama dengan standard error robust, chi-square terskala, serta CFI, TLI dan RMSEA "
                    "robust (Yuan & Bentler, 2000; Brosseau-Liard & Savalei, 2014).",
                ),
                (
                    "The fit indices change a little; report that you used MLR.",
                    "Indeks kecocokan sedikit berubah; laporkan bahwa Anda memakai MLR.",
                ),
                code=f"fit2 = {call}(model, df, estimator='MLR')",
                writeup=(
                    "Because the data were not multivariate normal, the model was estimated with robust maximum "
                    "likelihood (MLR).",
                    "Karena data tidak normal multivariat, model diestimasi dengan maximum likelihood robust (MLR).",
                ),
            ),
            _opt(
                "C",
                ("Bootstrap the key effects", "Gunakan bootstrap untuk efek utama"),
                (
                    "you report indirect effects (a*b), whose sampling distribution is skewed.",
                    "Anda melaporkan efek tidak langsung (a*b), yang distribusi samplingnya menceng.",
                ),
                (
                    "Percentile intervals that assume neither normal data nor a normal a*b (Preacher & Hayes, 2008).",
                    "Selang persentil yang tidak mengasumsikan data normal maupun a*b yang normal (Preacher & Hayes, "
                    "2008).",
                ),
                (
                    "Takes some computing time; the fit indices are unchanged.",
                    "Butuh waktu komputasi; indeks kecocokan tidak berubah.",
                ),
                code="fit.bootstrap(n_boot=2000, seed=1)",
                writeup=(
                    "Indirect effects were tested with percentile bootstrap confidence intervals (2,000 resamples).",
                    "Efek tidak langsung diuji dengan selang kepercayaan bootstrap persentil (2.000 sampel ulang).",
                ),
            ),
        ]
        return Decision(
            issue="sem",
            status="problem",
            results=[r],
            options=options,
            recommended="B",
            situation_msg=_m(
                "The items are not multivariate normal, which maximum likelihood assumes.",
                "Butir-butir tidak berdistribusi normal multivariat, padahal maximum likelihood mengasumsikannya.",
            ),
            why_msg=_m(
                "ML estimates stay fair, but with non-normal data the chi-square is too large and standard errors too "
                "small (Curran et al., 1996); MLR corrects both and keeps the same estimates. Add the bootstrap (C) "
                "for indirect effects.",
                "Estimasi ML tetap wajar, tetapi pada data tidak normal chi-square terlalu besar dan standard error "
                "terlalu kecil (Curran dkk., 1996); MLR memperbaiki keduanya dengan estimasi yang sama. Tambahkan "
                "bootstrap (C) untuk efek tidak langsung.",
            ),
            next_msg=_m(
                "Refit with estimator='MLR' and read the robust fit indices and standard errors.",
                "Estimasi ulang dengan estimator='MLR' dan baca indeks kecocokan serta standard error robust-nya.",
            ),
            sources=[
                "curran1996",
                "yuan_bentler2000",
                "brosseau_savalei2014",
                "preacher_hayes2008",
                "mardia1970",
            ],
            links=[x for x in links if "Mardia" not in x.en],
            title_msg=_m("SEM/CFA: ML or robust estimation?", "SEM/CFA: estimasi ML atau robust?"),
        )
    return None


def _advise_invariance(results: list[Result], bad: Any, unclear: Any) -> Decision | None:
    """Options when a level of measurement invariance fails."""
    from .advisor import _opt

    level = next(
        (k for k in ("sem_inv_configural", "sem_inv_metric", "sem_inv_scalar", "sem_inv_strict") if bad(k)),
        None,
    )
    if level is None:
        mixed = [r for r in results if r.problem is None]
        if not mixed:
            return None
        return Decision(
            issue="sem",
            status="unclear",
            results=mixed,
            options=[
                _opt(
                    "A",
                    ("Follow the change in CFI and RMSEA", "Berpegang pada perubahan CFI dan RMSEA"),
                    (
                        "the sample is large (a few hundred or more).",
                        "sampelnya besar (beberapa ratus atau lebih).",
                    ),
                    ("Not misled by trivial differences.", "Tidak tertipu oleh perbedaan yang sepele."),
                    (
                        "Some reviewers expect a non-significant chi-square.",
                        "Sebagian penelaah mengharapkan chi-square yang tidak signifikan.",
                    ),
                    code="res.comparisons",
                    writeup=(
                        "Invariance was judged by the change in CFI (no more than 0.01) and RMSEA (no more than 0.015).",
                        "Invariansi dinilai dari perubahan CFI (tidak lebih dari 0,01) dan RMSEA (tidak lebih dari 0,015).",
                    ),
                ),
                _opt(
                    "B",
                    ("Follow the chi-square difference test", "Berpegang pada uji selisih chi-square"),
                    (
                        "the sample is small (about 200 or fewer).",
                        "sampelnya kecil (sekitar 200 atau kurang).",
                    ),
                    ("A formal test with a p-value.", "Uji formal dengan p-value."),
                    (
                        "Rejects invariance for tiny differences in large samples.",
                        "Menolak invariansi karena perbedaan kecil pada sampel besar.",
                    ),
                    code="res.comparisons[['chisq diff', 'df diff', 'pvalue']]",
                ),
            ],
            recommended=None,
            situation_msg=_m(
                "The chi-square difference is significant but CFI and RMSEA barely change.",
                "Selisih chi-square signifikan tetapi CFI dan RMSEA hampir tidak berubah.",
            ),
            why_msg=_m(
                "Cheung and Rensvold (2002) and Chen (2007) recommend the change in fit indices because the chi-square "
                "test is very sensitive to sample size; which to follow depends on your sample and field.",
                "Cheung dan Rensvold (2002) serta Chen (2007) menganjurkan perubahan indeks kecocokan karena uji "
                "chi-square sangat peka terhadap ukuran sampel; mana yang diikuti bergantung pada sampel dan bidang Anda.",
            ),
            next_msg=_m(
                "Report both and say which rule you followed.",
                "Laporkan keduanya dan sebutkan aturan yang Anda ikuti.",
            ),
            sources=["cheung_rensvold2002", "chen2007"],
            title_msg=_m(
                "Measurement invariance: tests disagree", "Invariansi pengukuran: hasil uji tidak sepakat"
            ),
        )
    r = next(x for x in results if x.key == level)
    if level == "sem_inv_configural":
        return Decision(
            issue="sem",
            status="problem",
            results=[r],
            options=[
                _opt(
                    "A",
                    ("Improve the model in each group first", "Perbaiki dulu model di setiap kelompok"),
                    (
                        "the model also fits poorly in single groups.",
                        "model juga kurang cocok di masing-masing kelompok.",
                    ),
                    ("A sound baseline for the invariance tests.", "Dasar yang kuat untuk uji invariansi."),
                    (
                        "Changes must be theory-based and the same in all groups.",
                        "Perubahan harus berdasar teori dan sama di semua kelompok.",
                    ),
                    code="pm.cfa(model, df[df[group] == value])",
                ),
                _opt(
                    "B",
                    ("Analyse the groups separately", "Analisis kelompok secara terpisah"),
                    (
                        "the construct genuinely differs between groups.",
                        "konstruk memang berbeda antarkelompok.",
                    ),
                    ("Honest about the difference in structure.", "Jujur tentang perbedaan struktur."),
                    (
                        "Groups cannot be compared on the construct.",
                        "Kelompok tidak dapat dibandingkan pada konstruk itu.",
                    ),
                ),
            ],
            recommended="A",
            situation_msg=_m(
                "The same model does not fit well in every group.",
                "Model yang sama tidak cocok dengan baik di setiap kelompok.",
            ),
            why_msg=_m(
                "Without configural invariance the stricter levels cannot be interpreted (Putnick & Bornstein, 2016).",
                "Tanpa invariansi konfigural, tingkat yang lebih ketat tidak dapat ditafsirkan (Putnick & Bornstein, 2016).",
            ),
            next_msg=_m(
                "Fit pm.cfa() in each group and compare.",
                "Estimasi pm.cfa() di setiap kelompok lalu bandingkan.",
            ),
            sources=["putnick2016"],
            title_msg=_m(
                "Measurement invariance: configural model", "Invariansi pengukuran: model konfigural"
            ),
        )
    what = {
        "sem_inv_metric": ("loadings", "=~"),
        "sem_inv_scalar": ("intercepts", "~1"),
        "sem_inv_strict": ("residual variances", "~~"),
    }[level]
    can_compare = {
        "sem_inv_metric": _m(
            "Do not compare relationships or means across groups.",
            "Jangan bandingkan hubungan atau rata-rata antarkelompok.",
        ),
        "sem_inv_scalar": _m(
            "Compare relationships (metric invariance holds), but not means.",
            "Bandingkan hubungan (invariansi metrik terpenuhi), tetapi jangan bandingkan rata-rata.",
        ),
        "sem_inv_strict": _m(
            "Compare latent means (scalar invariance holds), but not summed scores.",
            "Bandingkan rata-rata laten (invariansi skalar terpenuhi), tetapi jangan bandingkan skor jumlah.",
        ),
    }[level]
    failed = next(r for r in results if r.key == level)
    example = (
        failed.details.get("example_partial")
        or {
            "sem_inv_metric": "factor =~ item",
            "sem_inv_scalar": "item ~ 1",
            "sem_inv_strict": "item ~~ item",
        }[level]
    )
    group_arg = repr(failed.details.get("group", "group"))
    options = [
        _opt(
            "A",
            ("Test partial invariance", "Uji invariansi parsial"),
            (
                "one or two items differ between groups for a reason you can explain (wording, culture).",
                "satu atau dua butir berbeda antarkelompok karena alasan yang dapat dijelaskan (kalimat, budaya).",
            ),
            (
                "Keeps most constraints, so comparisons remain possible (Byrne et al., 1989).",
                "Sebagian besar batasan tetap, sehingga perbandingan masih mungkin (Byrne dkk., 1989).",
            ),
            (
                "Free only a few parameters, at least two items per factor must stay equal, and report which.",
                "Bebaskan hanya sedikit parameter, minimal dua butir per faktor harus tetap sama, dan laporkan yang mana.",
            ),
            code=f"pm.measurement_invariance(model, df, group={group_arg}, partial=['{example}'])",
            writeup=(
                f"Partial invariance was established by freeing the {what[0]} of selected items across groups.",
                f"Invariansi parsial ditetapkan dengan membebaskan {what[0]} butir tertentu antarkelompok.",
            ),
        ),
        _opt(
            "B",
            ("Stop at the last level that holds", "Berhenti pada tingkat terakhir yang terpenuhi"),
            (
                "you have no theory for which items differ.",
                "Anda tidak punya teori tentang butir mana yang berbeda.",
            ),
            ("No data-driven changes.", "Tanpa perubahan berdasarkan data."),
            can_compare,
            code="res.comparisons",
        ),
        _opt(
            "C",
            ("Revise the items for future studies", "Perbaiki butir untuk penelitian berikutnya"),
            (
                "items may be understood differently by the groups.",
                "butir mungkin dipahami berbeda oleh kelompok.",
            ),
            ("Better comparability later.", "Daya banding lebih baik di kemudian hari."),
            ("Does not help the current data.", "Tidak membantu data yang sekarang."),
        ),
    ]
    return Decision(
        issue="sem",
        status="problem",
        results=[r],
        options=options,
        recommended="B" if level == "sem_inv_strict" else None,
        situation_msg=Msg(
            "Making the {what} equal across groups makes the fit clearly worse.",
            "Menyamakan {what_id} antarkelompok membuat kecocokan jelas memburuk.",
            what=what[0],
            what_id={
                "loadings": "loading",
                "intercepts": "intersep",
                "residual variances": "varians residual",
            }[what[0]],
        ),
        why_msg=_m(
            "Strict invariance is rarely needed: latent means can be compared with scalar invariance (Putnick & "
            "Bornstein, 2016)."
            if level == "sem_inv_strict"
            else "Partial invariance is a sound choice only when you can explain which items differ; otherwise stop "
            "at the last level that holds (Byrne et al., 1989; Putnick & Bornstein, 2016).",
            "Invariansi ketat jarang diperlukan: rata-rata laten dapat dibandingkan dengan invariansi skalar (Putnick & "
            "Bornstein, 2016)."
            if level == "sem_inv_strict"
            else "Invariansi parsial hanya tepat bila Anda dapat menjelaskan butir mana yang berbeda; jika tidak, "
            "berhentilah pada tingkat terakhir yang terpenuhi (Byrne dkk., 1989; Putnick & Bornstein, 2016).",
        ),
        next_msg=_m(
            "Report the fit of every level and the decision rule you used.",
            "Laporkan kecocokan setiap tingkat dan aturan keputusan yang Anda pakai.",
        ),
        sources=["byrne1989", "putnick2016", "cheung_rensvold2002", "chen2007"],
        title_msg=Msg(
            "Measurement invariance: {lv} level",
            "Invariansi pengukuran: tingkat {lv_id}",
            lv=level.split("_")[-1],
            lv_id={"sem_inv_metric": "metrik", "sem_inv_scalar": "skalar", "sem_inv_strict": "ketat"}[level],
        ),
    )
