"""Decision advice for the families added in 0.4.0: reliability, discriminant validity, mediation,
moderation and the study context.

:mod:`plainmetrics.advisor` registers these handlers at import time, so ``pm.advise()`` weighs the new
results like the older ones.
"""

from __future__ import annotations

from typing import Any

from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg, Option, and_list
from ._result import Result, format_number

M = Msg

NEW_SOURCES = {
    "nunnally": "Nunnally, J. C., & Bernstein, I. H. (1994). Psychometric Theory (3rd ed.). McGraw-Hill.",
    "mcdonald": "McDonald, R. P. (1999). Test Theory: A Unified Treatment. Lawrence Erlbaum.",
    "mcneish": (
        "McNeish, D. (2018). Thanks coefficient alpha, we'll take it from here. Psychological Methods, 23(3), "
        "412-433."
    ),
    "hayes_coutts": (
        "Hayes, A. F., & Coutts, J. J. (2020). Use omega rather than Cronbach's alpha for estimating "
        "reliability. But... Communication Methods and Measures, 14(1), 1-24."
    ),
    "hair_pls": (
        "Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). A Primer on Partial Least Squares "
        "Structural Equation Modeling (PLS-SEM) (3rd ed.). Sage."
    ),
    "fornell_larcker": (
        "Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables "
        "and measurement error. Journal of Marketing Research, 18(1), 39-50."
    ),
    "henseler_htmt": (
        "Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity "
        "in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), "
        "115-135."
    ),
    "dijkstra_henseler": (
        "Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path modeling. MIS Quarterly, "
        "39(2), 297-316."
    ),
}
NEW_CITE = {
    "nunnally": "Nunnally & Bernstein, 1994",
    "mcdonald": "McDonald, 1999",
    "mcneish": "McNeish, 2018",
    "hayes_coutts": "Hayes & Coutts, 2020",
    "hair_pls": "Hair et al., 2022",
    "fornell_larcker": "Fornell & Larcker, 1981",
    "henseler_htmt": "Henseler et al., 2015",
    "dijkstra_henseler": "Dijkstra & Henseler, 2015",
}
NEW_ISSUES = {
    "reliability": ("Scale reliability", "Reliabilitas skala"),
    "discriminant_validity": (
        "Distinct scales (discriminant validity)",
        "Skala yang berbeda (validitas diskriminan)",
    ),
}

KEY_FAMILY = {
    "cronbach_alpha": "reliability",
    "omega": "reliability",
    "rho_a": "reliability",
    "rho_c": "reliability",
    "ave": "reliability",
    "htmt": "discriminant_validity",
}
FAMILY_ORDER = ["reliability", "discriminant_validity"]


def _opt(letter, label, when, gains, costs, code="", writeup=None, remedy="") -> Option:
    def m(x):
        return M(*x) if isinstance(x, tuple) else x

    return Option(
        letter=letter,
        label_msg=m(label),
        when_msg=m(when),
        gains_msg=m(gains),
        costs_msg=m(costs),
        code=code,
        writeup_msg=None if writeup is None else m(writeup),
        remedy=remedy,
    )


# ---------------------------------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------------------------------


def _by_scale(results: list[Result]) -> dict[str, dict[str, Result]]:
    out: dict[str, dict[str, Result]] = {}
    for r in results:
        out.setdefault(str(r.details.get("scale", "scale")), {})[r.key] = r
    return out


def _reliability(results: list[Result], ctx: Any) -> list[Decision]:
    decisions = []
    for scale, rs in _by_scale(results).items():
        d = _one_scale(scale, rs)
        if d is not None:
            decisions.append(d)
    return decisions


def _one_scale(scale: str, rs: dict[str, Result]) -> Decision | None:
    a = rs.get("cronbach_alpha")
    rel = [r for k, r in rs.items() if k in ("cronbach_alpha", "omega", "rho_a", "rho_c")]
    ave = rs.get("ave")
    if not rel:
        return None
    bands = {r.key: r.details.get("band") for r in rel}
    ok = [r for r in rel if r.details.get("band") == "good"]
    weak = [r for r in rel if r.details.get("band") in ("low", "poor")]
    high = [r for r in rel if r.details.get("band") == "too_high"]
    ave_low = ave is not None and ave.problem is True
    if not weak and not high and not ave_low:
        return None
    name = f" ({scale})" if scale not in ("scale", "items") else ""
    title = M("Scale reliability{s}", "Reliabilitas skala{s}", s=name)
    sources = ["nunnally", "hair_pls"]
    details: dict[str, Any] = {"scale": scale, "bands": bands}
    neg = sorted({i for r in rs.values() for i in r.details.get("negative_items", [])})
    if_deleted = dict(a.details.get("if_deleted", {})) if a is not None else {}
    alpha_now = a.statistic if a is not None else None
    better = (
        {i: v for i, v in if_deleted.items() if alpha_now is not None and v == v and v > alpha_now + 0.005}
        if a is not None
        else {}
    )
    k = len(if_deleted)
    loadings = dict(ave.details.get("loadings", {})) if ave is not None else {}
    spread = (max(loadings.values()) - min(loadings.values())) if loadings else 0.0
    details.update({"negative_items": neg, "better_without": better, "loading_spread": spread})
    vals = {r.key: format_number(r.statistic) for r in rel}
    evidence = M(
        "alpha = {a}, omega = {o}, rho_A = {ra}, rho_C = {rc}{ave}.",
        "alpha = {a}, omega = {o}, rho_A = {ra}, rho_C = {rc}{ave}.",
        a=vals.get("cronbach_alpha", "n/a"),
        o=vals.get("omega", "n/a"),
        ra=vals.get("rho_a", "n/a"),
        rc=vals.get("rho_c", "n/a"),
        ave="" if ave is None else f", AVE = {format_number(ave.statistic)}",
    )
    if neg:
        weak, ok = weak or rel, []
    if weak and ok:
        status = "mixed"
        situation = M(
            "The measures disagree: {e} Alpha is the strictest because it assumes every item measures the idea "
            "equally well; here the loadings differ by {sp}, so omega and rho_C, which allow unequal loadings, "
            "fit better (McNeish, 2018; Hayes & Coutts, 2020).",
            "Ukuran-ukurannya tidak sepakat: {e} Alpha paling ketat karena menganggap setiap item mengukur "
            "konsep sama baiknya; di sini loading berbeda sampai {sp}, jadi omega dan rho_C, yang membolehkan "
            "loading berbeda, lebih cocok (McNeish, 2018; Hayes & Coutts, 2020).",
            e=evidence,
            sp=format_number(spread, 2),
        )
        sources += ["mcneish", "hayes_coutts", "mcdonald"]
        options = [
            _opt(
                "A",
                (
                    "Report omega or rho_C as the main reliability",
                    "Laporkan omega atau rho_C sebagai reliabilitas utama",
                ),
                ("the items have clearly different loadings.", "loading item jelas berbeda-beda."),
                (
                    "A reliability that matches how your items behave.",
                    "Reliabilitas yang sesuai dengan perilaku item Anda.",
                ),
                (
                    "Some examiners still expect alpha, so report it next to omega.",
                    "Sebagian penguji masih meminta alpha, jadi laporkan juga di sampingnya.",
                ),
                writeup=(
                    "Because the item loadings differed, McDonald's omega and composite reliability were used as the "
                    "main reliability estimates, with Cronbach's alpha reported for comparison.",
                    "Karena loading item berbeda-beda, omega McDonald dan reliabilitas komposit dipakai sebagai "
                    "estimasi reliabilitas utama, dengan alpha Cronbach dilaporkan sebagai pembanding.",
                ),
            ),
            _opt(
                "B",
                ("Drop the weakest item", "Buang item yang paling lemah"),
                (
                    "alpha rises without an item and the remaining items still cover the idea.",
                    "alpha naik tanpa satu item dan item yang tersisa masih mencakup konsepnya.",
                ),
                ("A higher alpha and AVE.", "Alpha dan AVE yang lebih tinggi."),
                (
                    "The scale covers less of the idea, and you must explain why the item went.",
                    "Cakupan konsep berkurang, dan Anda harus menjelaskan alasan item dibuang.",
                ),
            ),
            _opt(
                "C",
                ("Keep everything and note the limitation", "Pertahankan semua dan catat keterbatasannya"),
                (
                    "the scale is a published one you should not change.",
                    "skalanya sudah baku dan sebaiknya tidak diubah.",
                ),
                (
                    "Your scale stays comparable with other studies.",
                    "Skala tetap bisa dibandingkan dengan penelitian lain.",
                ),
                (
                    "Effects that use this score will be somewhat weaker than the true ones.",
                    "Pengaruh yang memakai skor ini akan sedikit lebih lemah dari yang sebenarnya.",
                ),
            ),
        ]
        rec = "A" if spread >= 0.15 else ("B" if better and k >= 4 else "C")
        why = (
            M(
                "The loadings differ by {sp}, so alpha understates reliability here.",
                "Loading berbeda sampai {sp}, jadi alpha meremehkan reliabilitas di sini.",
                sp=format_number(spread, 2),
            )
            if rec == "A"
            else M(
                "The loadings are similar, so the measures disagree mostly because they sit near the 0.70 line.",
                "Loading cukup mirip, jadi ukuran-ukuran berbeda terutama karena nilainya dekat batas 0,70.",
            )
        )
    elif weak:
        status = "problem"
        situation = (
            M(
                "Some items run the opposite way to the others ({i}), so the scale mixes directions: {e}",
                "Ada item yang berlawanan arah dengan item lain ({i}), jadi skala mencampur arah: {e}",
                i=and_list(neg),
                e=evidence,
            )
            if neg
            else M(
                "Every reliability measure is below 0.70: {e} The items move together only partly.",
                "Semua ukuran reliabilitas di bawah 0,70: {e} Item-item hanya sebagian bergerak bersama.",
                e=evidence,
            )
        )
        options = [
            _opt(
                "A",
                ("Reverse-code the negatively worded items", "Balik kode item yang kalimatnya negatif"),
                (
                    "an item moves against the rest (a negative item-total correlation).",
                    "ada item yang bergerak berlawanan (korelasi item-total negatif).",
                ),
                (
                    "Often fixes reliability at once, without losing any item.",
                    "Sering langsung memperbaiki reliabilitas tanpa membuang item.",
                ),
                (
                    "None, if the item really is worded the other way.",
                    "Tidak ada, jika item itu memang berkalimat terbalik.",
                ),
                code=f"pm.reliability(df, reverse={neg!r}, scale_range=(1, 5))" if neg else "",
            ),
            _opt(
                "B",
                ("Drop the item that weakens the scale most", "Buang item yang paling melemahkan skala"),
                ("alpha rises clearly without one item.", "alpha naik jelas tanpa satu item."),
                ("A more reliable score.", "Skor yang lebih reliabel."),
                (
                    "Less coverage of the idea; keep at least three items.",
                    "Cakupan konsep berkurang; pertahankan minimal tiga item.",
                ),
            ),
            _opt(
                "C",
                ("Use a latent-variable model (CFA or SEM)", "Gunakan model variabel laten (CFA atau SEM)"),
                ("you cannot change the scale.", "Anda tidak bisa mengubah skalanya."),
                (
                    "The model corrects effects for measurement error.",
                    "Model mengoreksi pengaruh dari galat pengukuran.",
                ),
                ("More complex to fit and report.", "Lebih rumit diestimasi dan dilaporkan."),
            ),
        ]
        if neg:
            rec = "A"
            why = M(
                "Items {i} move against the rest, which is the usual sign of a negatively worded item.",
                "Item {i} bergerak berlawanan dengan yang lain, tanda umum item berkalimat negatif.",
                i=and_list(neg),
            )
        elif better and k >= 4:
            rec = "B"
            item = max(better, key=lambda i: better[i])
            why = M(
                "Without {i}, alpha rises to {v} and {k} items remain.",
                "Tanpa {i}, alpha naik menjadi {v} dan masih tersisa {k} item.",
                i=item,
                v=format_number(better[item]),
                k=k - 1,
            )
        else:
            rec = "C"
            why = M(
                "No single item is to blame, so changing the scale would not help much.",
                "Tidak ada satu item yang menjadi penyebab, jadi mengubah skala tidak banyak membantu.",
            )
    elif high:
        status = "watch"
        situation = M(
            "Reliability is above 0.95: {e} Items may repeat each other (Hair et al., 2022).",
            "Reliabilitas di atas 0,95: {e} Item-item mungkin saling mengulang (Hair dkk., 2022).",
            e=evidence,
        )
        options = [
            _opt(
                "A",
                (
                    "Drop one item of each near-duplicate pair",
                    "Buang satu item dari tiap pasangan yang hampir kembar",
                ),
                ("two items say almost the same thing.", "dua item berbunyi hampir sama."),
                (
                    "A shorter scale that covers the idea more widely.",
                    "Skala lebih pendek yang mencakup konsep lebih luas.",
                ),
                (
                    "You change a scale others may have used.",
                    "Anda mengubah skala yang mungkin dipakai orang lain.",
                ),
            ),
            _opt(
                "B",
                ("Keep the scale as it is", "Pertahankan skala apa adanya"),
                ("it is a published scale.", "skalanya sudah baku."),
                ("Comparable with other studies.", "Bisa dibandingkan dengan penelitian lain."),
                (
                    "Possible inflated links with other variables answered in the same way.",
                    "Hubungan dengan variabel lain bisa terlalu besar.",
                ),
            ),
        ]
        rec = None
        why = M(
            "Whether items are near copies depends on their wording, which the numbers cannot show.",
            "Apakah item hampir kembar bergantung pada kalimatnya, yang tidak terlihat dari angka.",
        )
    else:
        status = "watch"
        weak_items = list(ave.details.get("weak_items", [])) if ave is not None else []
        drop_items = list(ave.details.get("drop_items", [])) if ave is not None else []
        sources.append("fornell_larcker")
        situation = M(
            "The scale is reliable ({e}) but AVE is below 0.50, so convergent validity is not shown yet.",
            "Skala reliabel ({e}) tetapi AVE di bawah 0,50, jadi validitas konvergen belum terbukti.",
            e=evidence,
        )
        options = [
            _opt(
                "A",
                ("Drop items with loadings below 0.40", "Buang item dengan loading di bawah 0,40"),
                ("an item loads below 0.40.", "ada item dengan loading di bawah 0,40."),
                ("A higher AVE.", "AVE lebih tinggi."),
                ("Less coverage of the idea.", "Cakupan konsep berkurang."),
            ),
            _opt(
                "B",
                (
                    "Drop a 0.40-0.708 item only if AVE or rho_C rises",
                    "Buang item 0,40-0,708 hanya jika AVE atau rho_C naik",
                ),
                (
                    "the content stays covered without it (Hair et al., 2022).",
                    "isi konsep tetap tercakup tanpa item itu (Hair dkk., 2022).",
                ),
                ("Better convergent validity.", "Validitas konvergen lebih baik."),
                ("You must justify each dropped item.", "Setiap item yang dibuang harus dijelaskan."),
            ),
            _opt(
                "C",
                ("Keep the items and report the limitation", "Pertahankan item dan laporkan keterbatasannya"),
                (
                    "the scale is published or every item is needed for content.",
                    "skalanya baku atau setiap item dibutuhkan untuk isi.",
                ),
                ("No change to the scale.", "Skala tidak berubah."),
                (
                    "Weaker evidence that the items measure one idea.",
                    "Bukti lebih lemah bahwa item mengukur satu konsep.",
                ),
            ),
        ]
        rec = "A" if drop_items else ("B" if weak_items and len(loadings) >= 4 else "C")
        why = (
            M(
                "Items {i} load below 0.40.",
                "Item {i} memiliki loading di bawah 0,40.",
                i=and_list(drop_items),
            )
            if rec == "A"
            else M(
                "Weak items: {i}. With {k} items, dropping one still leaves enough to cover the idea.",
                "Item lemah: {i}. Dengan {k} item, membuang satu masih menyisakan cukup untuk mencakup konsep.",
                i=and_list(weak_items),
                k=len(loadings),
            )
            if rec == "B"
            else M(
                "With only {k} items, dropping one would leave too few to cover the idea.",
                "Dengan hanya {k} item, membuang satu akan menyisakan terlalu sedikit untuk mencakup konsep.",
                k=len(loadings),
            )
        )
    return Decision(
        issue="reliability",
        status=status,
        results=list(rs.values()),
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Rerun pm.reliability() after any change and report the final values with the items you kept.",
            "Jalankan lagi pm.reliability() setelah perubahan dan laporkan nilai akhirnya beserta item yang "
            "dipertahankan.",
        ),
        sources=sources,
        details=details,
        title_msg=title,
    )


def _discriminant(results: list[Result], ctx: Any) -> Decision | None:
    r = results[-1]
    if r.problem is not True:
        return None
    pairs = [
        (a, b, v)
        for a, b, v in r.details.get("pairs", [])
        if v == v and v >= r.details.get("threshold", 0.85)
    ]
    text = and_list([f"{a}-{b} ({format_number(v)})" for a, b, v in pairs])
    close = all(v < 0.90 for _, _, v in pairs)
    options = [
        _opt(
            "A",
            ("Accept HTMT up to 0.90", "Terima HTMT sampai 0,90"),
            (
                "the two ideas are close by nature (for example satisfaction and loyalty).",
                "kedua konsep memang berdekatan (misalnya kepuasan dan loyalitas).",
            ),
            (
                "No change to the scales; 0.90 is an accepted limit for close ideas (Henseler et al., 2015).",
                "Skala tidak berubah; 0,90 adalah batas yang diterima untuk konsep yang berdekatan (Henseler dkk., 2015).",
            ),
            (
                "Only valid if you can argue the ideas are close.",
                "Hanya sah jika Anda bisa berargumen bahwa konsepnya berdekatan.",
            ),
        ),
        _opt(
            "B",
            ("Reword or drop items that overlap", "Ubah atau buang item yang tumpang tindih"),
            ("some items could belong to either scale.", "ada item yang bisa masuk ke dua skala."),
            ("Cleaner, distinct scales.", "Skala yang lebih bersih dan berbeda."),
            ("You change the scales.", "Anda mengubah skala."),
        ),
        _opt(
            "C",
            ("Combine the two scales", "Gabungkan kedua skala"),
            (
                "theory allows treating them as one idea.",
                "teori membolehkan memperlakukannya sebagai satu konsep.",
            ),
            ("Removes the overlap entirely.", "Tumpang tindih hilang sepenuhnya."),
            ("You lose a variable from your model.", "Satu variabel hilang dari model Anda."),
        ),
    ]
    return Decision(
        issue="discriminant_validity",
        status="problem",
        results=[r],
        options=options,
        recommended="A" if close else "B",
        situation_msg=M(
            "HTMT is at or above {t} for {p}.",
            "HTMT mencapai {t} atau lebih untuk {p}.",
            t=format_number(r.details.get("threshold", 0.85), 2),
            p=text,
        ),
        why_msg=(
            M("Every flagged pair is below 0.90.", "Semua pasangan yang ditandai di bawah 0,90.")
            if close
            else M(
                "At least one pair is 0.90 or more, above even the lenient limit.",
                "Setidaknya satu pasangan 0,90 atau lebih, di atas batas yang longgar sekalipun.",
            )
        ),
        next_msg=M(
            "Look at the items of the flagged pairs and decide with your theory.",
            "Lihat item-item pasangan yang ditandai dan putuskan berdasarkan teori.",
        ),
        sources=["henseler_htmt"],
        details={"pairs": pairs},
    )


HANDLERS = {"reliability": _reliability, "discriminant_validity": _discriminant}


def register(key_family: dict, order: list, handlers: dict) -> None:
    """Add the new families to the advisor's tables (called once by :mod:`plainmetrics.advisor`)."""
    SOURCES.update({k: v for k, v in NEW_SOURCES.items() if k not in SOURCES})
    CITE.update({k: v for k, v in NEW_CITE.items() if k not in CITE})
    ISSUES.update({k: v for k, v in NEW_ISSUES.items() if k not in ISSUES})
    key_family.update(KEY_FAMILY)
    for fam in FAMILY_ORDER:
        if fam not in order:
            order.append(fam)
    handlers.update(HANDLERS)


# ---------------------------------------------------------------------------------------------------
# Mediation and moderation
# ---------------------------------------------------------------------------------------------------


def _mediation(results: list[Result], ctx: Any) -> list[Decision]:
    out = []
    for r in results:
        if r.key == "indirect_effect":
            d = _indirect_decision(r)
        elif r.key == "moderated_mediation":
            d = _modmed_decision(r)
        else:
            d = None
        if d is not None:
            out.append(d)
    return out


def _indirect_decision(r: Result) -> Decision | None:
    sig = bool(r.details.get("significant"))
    agrees = r.details.get("sobel_agrees")
    path = r.test.replace("Indirect effect ", "")
    title = M("Indirect effect {p}", "Pengaruh tidak langsung {p}", p=path)
    if agrees is False:
        options = [
            _opt(
                "A",
                ("Go by the bootstrap interval", "Ikuti interval bootstrap"),
                (
                    "as almost always: the indirect effect is a product, so it is rarely bell-shaped.",
                    "hampir selalu: pengaruh tidak langsung adalah hasil kali, jadi jarang berbentuk lonceng.",
                ),
                (
                    "The test that is most trustworthy in simulations (Hayes & Scharkow, 2013).",
                    "Uji yang paling bisa dipercaya dalam simulasi (Hayes & Scharkow, 2013).",
                ),
                (
                    "Some examiners still ask for Sobel; report it as a note.",
                    "Sebagian penguji masih meminta Sobel; laporkan sebagai catatan.",
                ),
                writeup=(
                    "Inference about the indirect effect was based on the bootstrap confidence interval, because the "
                    "Sobel test assumes a normal sampling distribution (Hayes & Scharkow, 2013).",
                    "Kesimpulan tentang pengaruh tidak langsung didasarkan pada interval kepercayaan bootstrap, karena "
                    "uji Sobel mengasumsikan distribusi sampling normal (Hayes & Scharkow, 2013).",
                ),
            ),
            _opt(
                "B",
                ("Report both and explain the difference", "Laporkan keduanya dan jelaskan perbedaannya"),
                ("your examiner expects Sobel.", "penguji Anda meminta Sobel."),
                ("Full transparency.", "Transparan sepenuhnya."),
                ("A longer explanation in the results.", "Penjelasan hasil jadi lebih panjang."),
            ),
            _opt(
                "C",
                ("Rerun with more bootstrap samples", "Jalankan ulang dengan lebih banyak sampel bootstrap"),
                (
                    "an interval limit sits very close to zero.",
                    "salah satu batas interval sangat dekat dengan nol.",
                ),
                ("A steadier interval limit.", "Batas interval yang lebih stabil."),
                ("A little more computing time.", "Sedikit lebih lama dihitung."),
                code="pm.mediation(df, x, m, y, boot=20000)",
            ),
        ]
        return Decision(
            issue="mediation",
            status="mixed",
            results=[r],
            options=options,
            recommended="A",
            situation_msg=M(
                "The bootstrap interval and the Sobel test disagree about whether the indirect effect is zero.",
                "Interval bootstrap dan uji Sobel tidak sepakat apakah pengaruh tidak langsung sama dengan nol.",
            ),
            why_msg=M(
                "The Sobel test assumes the indirect effect is bell-shaped, which a product of two paths rarely is; the "
                "bootstrap does not need that (Preacher & Hayes, 2008).",
                "Uji Sobel menganggap pengaruh tidak langsung berbentuk lonceng, padahal hasil kali dua jalur jarang "
                "begitu; bootstrap tidak membutuhkan anggapan itu (Preacher & Hayes, 2008).",
            ),
            next_msg=M(
                "Report the bootstrap interval as the test.", "Laporkan interval bootstrap sebagai ujinya."
            ),
            sources=["preacher_hayes", "hayes_scharkow", "sobel"],
            title_msg=title,
        )
    if not sig:
        options = [
            _opt(
                "A",
                ("Report that mediation was not supported", "Laporkan bahwa mediasi tidak didukung"),
                ("your sample is reasonably large.", "sampel Anda cukup besar."),
                ("An honest result.", "Hasil yang jujur."),
                ("None.", "Tidak ada."),
            ),
            _opt(
                "B",
                ("Check which path is weak", "Periksa jalur mana yang lemah"),
                ("you want to explain why.", "Anda ingin menjelaskan alasannya."),
                (
                    "Shows whether X fails to move M (path a) or M fails to move Y (path b).",
                    "Menunjukkan apakah X gagal menggerakkan M (jalur a) atau M gagal menggerakkan Y (jalur b).",
                ),
                (
                    "None; it uses the same output (report.paths()).",
                    "Tidak ada; memakai output yang sama (report.paths()).",
                ),
                code="report.paths()",
            ),
            _opt(
                "C",
                ("Collect more data", "Kumpulkan data tambahan"),
                (
                    "the sample is small and the estimate is not near zero.",
                    "sampel kecil dan estimasinya tidak dekat nol.",
                ),
                (
                    "More power to detect a small indirect effect.",
                    "Daya uji lebih besar untuk mendeteksi pengaruh kecil.",
                ),
                ("Time and cost.", "Waktu dan biaya."),
            ),
        ]
        return Decision(
            issue="mediation",
            status="unclear",
            results=[r],
            options=options,
            recommended="A",
            situation_msg=M(
                "The bootstrap interval includes zero, so the data do not show this indirect effect.",
                "Interval bootstrap memuat nol, jadi data tidak menunjukkan pengaruh tidak langsung ini.",
            ),
            why_msg=M(
                "A null result is a result; report it, and use path a and b to explain it.",
                "Hasil nol tetap hasil; laporkan, dan gunakan jalur a dan b untuk menjelaskannya.",
            ),
            next_msg=M(
                "Look at report.paths() to see the weak link.",
                "Lihat report.paths() untuk mata rantai yang lemah.",
            ),
            sources=["hayes", "zhao"],
            title_msg=title,
        )
    return None


def _modmed_decision(r: Result) -> Decision | None:
    sig = bool(r.details.get("significant"))
    conds = list(r.details.get("conditional_significant", []))
    if sig or not any(conds):
        return None
    options = [
        _opt(
            "A",
            (
                "Conclude the indirect effect does not clearly depend on the moderator",
                "Simpulkan pengaruh tidak langsung tidak jelas bergantung pada moderator",
            ),
            (
                "as the formal test: the index (or high-low difference) includes zero.",
                "sesuai uji formal: indeks (atau selisih tinggi-rendah) memuat nol.",
            ),
            (
                "The correct test of moderated mediation (Hayes, 2015).",
                "Uji yang tepat untuk mediasi termoderasi (Hayes, 2015).",
            ),
            (
                "You cannot claim the mechanism works only for some people.",
                "Anda tidak bisa mengklaim mekanisme hanya berlaku untuk sebagian orang.",
            ),
        ),
        _opt(
            "B",
            (
                "Describe the conditional effects as exploratory",
                "Gambarkan pengaruh bersyarat sebagai eksploratif",
            ),
            (
                "you want to show where the indirect effect is clearest.",
                "Anda ingin menunjukkan di mana pengaruh tidak langsung paling jelas.",
            ),
            ("Readers see the pattern.", "Pembaca melihat polanya."),
            (
                "One interval leaving out zero and another not does not show that they differ.",
                "Satu interval tanpa nol dan yang lain memuat nol tidak membuktikan keduanya berbeda.",
            ),
        ),
    ]
    return Decision(
        issue="mediation",
        status="mixed",
        results=[r],
        options=options,
        recommended="A",
        situation_msg=M(
            "Some conditional indirect effects leave out zero, but the test of whether they differ does not.",
            "Sebagian pengaruh tidak langsung bersyarat tidak memuat nol, tetapi uji apakah keduanya berbeda memuat nol.",
        ),
        why_msg=M(
            "The difference between effects is what moderated mediation claims, and that difference is not supported "
            "(Hayes, 2015).",
            "Yang diklaim mediasi termoderasi adalah perbedaan antarpengaruh, dan perbedaan itu tidak didukung "
            "(Hayes, 2015).",
        ),
        next_msg=M(
            "Report the index with its interval first.", "Laporkan indeks beserta intervalnya lebih dulu."
        ),
        sources=["hayes_2015", "hayes"],
        title_msg=M("Moderated mediation", "Mediasi termoderasi"),
    )


def _moderation(results: list[Result], ctx: Any) -> list[Decision]:
    out = []
    for r in results:
        if r.key != "interaction":
            continue
        if not r.details.get("significant"):
            out.append(
                Decision(
                    issue="moderation",
                    status="unclear",
                    results=[r],
                    options=[
                        _opt(
                            "A",
                            (
                                "Report no moderation and do not probe",
                                "Laporkan tidak ada moderasi dan jangan diurai",
                            ),
                            (
                                "as the default when the interaction is not significant.",
                                "sebagai pilihan utama bila interaksi tidak signifikan.",
                            ),
                            (
                                "Avoids reading noise as a pattern (Hayes, 2022).",
                                "Menghindari membaca gangguan sebagai pola (Hayes, 2022).",
                            ),
                            ("None.", "Tidak ada."),
                        ),
                        _opt(
                            "B",
                            ("Probe it, labelled as exploratory", "Uraikan, dengan label eksploratif"),
                            (
                                "theory strongly predicts the pattern.",
                                "teori sangat kuat memprediksi polanya.",
                            ),
                            (
                                "Shows the shape for future studies.",
                                "Menunjukkan bentuknya untuk penelitian berikutnya.",
                            ),
                            ("Cannot support a claim of moderation.", "Tidak bisa mendukung klaim moderasi."),
                        ),
                        _opt(
                            "C",
                            ("Check power and measurement", "Periksa daya uji dan pengukuran"),
                            (
                                "the sample is small or the scales are not very reliable.",
                                "sampel kecil atau skala kurang reliabel.",
                            ),
                            (
                                "Explains a possible missed effect: interactions are usually small (Aguinis et al., 2005).",
                                "Menjelaskan kemungkinan pengaruh yang terlewat: interaksi biasanya kecil (Aguinis dkk., 2005).",
                            ),
                            ("More work.", "Pekerjaan tambahan."),
                            code="pm.reliability(df[moderator_items])",
                        ),
                    ],
                    recommended="A",
                    situation_msg=M(
                        "The interaction is not significant (f2 = {f2}).",
                        "Interaksi tidak signifikan (f2 = {f2}).",
                        f2=format_number(r.details.get("f2")),
                    ),
                    why_msg=M(
                        "Without a significant interaction, differences between simple slopes are not supported.",
                        "Tanpa interaksi yang signifikan, perbedaan antar-simple slope tidak didukung.",
                    ),
                    next_msg=M(
                        "Report the interaction test and its effect size.",
                        "Laporkan uji interaksi dan ukuran pengaruhnya.",
                    ),
                    sources=["hayes", "aguinis"],
                    title_msg=M("Moderation: {t}", "Moderasi: {t}", t=r.test.replace("Interaction ", "")),
                )
            )
    return out


NEW_SOURCES.update(
    {
        "hayes": (
            "Hayes, A. F. (2022). Introduction to Mediation, Moderation, and Conditional Process Analysis (3rd ed.). "
            "Guilford Press."
        ),
        "preacher_hayes": (
            "Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing "
            "indirect effects in multiple mediator models. Behavior Research Methods, 40(3), 879-891."
        ),
        "hayes_scharkow": (
            "Hayes, A. F., & Scharkow, M. (2013). The relative trustworthiness of inferential tests of the indirect "
            "effect in statistical mediation analysis. Psychological Science, 24(10), 1918-1927."
        ),
        "sobel": (
            "Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. "
            "Sociological Methodology, 13, 290-312."
        ),
        "hayes_2015": "Hayes, A. F. (2015). An index and test of linear moderated mediation. Multivariate Behavioral Research, 50(1), 1-22.",
        "zhao": (
            "Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about mediation "
            "analysis. Journal of Consumer Research, 37(2), 197-206."
        ),
        "aguinis": (
            "Aguinis, H., Beaty, J. C., Boik, R. J., & Pierce, C. A. (2005). Effect size and power in assessing "
            "moderating effects of categorical variables using multiple regression: A 30-year review. Journal of "
            "Applied Psychology, 90(1), 94-107."
        ),
    }
)
NEW_CITE.update(
    {
        "hayes": "Hayes, 2022",
        "preacher_hayes": "Preacher & Hayes, 2008",
        "hayes_scharkow": "Hayes & Scharkow, 2013",
        "sobel": "Sobel, 1982",
        "hayes_2015": "Hayes, 2015",
        "zhao": "Zhao et al., 2010",
        "aguinis": "Aguinis et al., 2005",
    }
)
NEW_ISSUES.update(
    {
        "mediation": ("Mediation (indirect effects)", "Mediasi (pengaruh tidak langsung)"),
        "moderation": ("Moderation (interactions)", "Moderasi (interaksi)"),
    }
)
KEY_FAMILY.update(
    {"indirect_effect": "mediation", "moderated_mediation": "mediation", "interaction": "moderation"}
)
FAMILY_ORDER += ["mediation", "moderation"]
HANDLERS.update({"mediation": _mediation, "moderation": _moderation})


# ---------------------------------------------------------------------------------------------------
# The study context
# ---------------------------------------------------------------------------------------------------


def _context(results: list[Result], ctx: Any) -> Decision | None:
    keys = {r.key: r for r in results}
    options: list[Option] = []
    picks: list[Msg] = []
    letters = iter("ABCDE")
    if "context_mediator_in_model" in keys:
        r = keys["context_mediator_in_model"]
        options.append(
            _opt(
                next(letters),
                ("Test the indirect effect", "Uji pengaruh tidak langsung"),
                (
                    "a mediator sits in the regression as an ordinary predictor.",
                    "mediator masuk ke regresi sebagai prediktor biasa.",
                ),
                (
                    "Answers the 'how' question your study asks, with a bootstrap test.",
                    "Menjawab pertanyaan 'bagaimana' dalam penelitian Anda, dengan uji bootstrap.",
                ),
                ("One more analysis to report.", "Satu analisis lagi untuk dilaporkan."),
                code=r.text("next_step", "en").split("with ", 1)[-1].rstrip("."),
            )
        )
        picks.append(
            M(
                "A mediator is in the model, but its path is not tested.",
                "Ada mediator dalam model, tetapi jalurnya belum diuji.",
            )
        )
    if "context_moderator_without_interaction" in keys:
        r = keys["context_moderator_without_interaction"]
        options.append(
            _opt(
                next(letters),
                ("Test the moderation", "Uji moderasi"),
                (
                    "a moderator is in the model without a product term.",
                    "moderator ada di model tanpa suku perkalian.",
                ),
                (
                    "Answers the 'when' or 'for whom' question.",
                    "Menjawab pertanyaan 'kapan' atau 'untuk siapa'.",
                ),
                ("One more analysis to report.", "Satu analisis lagi untuk dilaporkan."),
                code=r.text("next_step", "en").split("with ", 1)[-1].rstrip("."),
            )
        )
        picks.append(M("A moderator has no interaction term yet.", "Moderator belum punya suku interaksi."))
    if "context_survey" in keys:
        options.append(
            _opt(
                next(letters),
                ("Check scale reliability", "Periksa reliabilitas skala"),
                (
                    "your variables are averages of questionnaire items.",
                    "variabel Anda adalah rata-rata item kuesioner.",
                ),
                (
                    "Shows your scores are dependable before you interpret effects.",
                    "Menunjukkan skor Anda dapat diandalkan sebelum pengaruh ditafsirkan.",
                ),
                ("Needs the item-level data.", "Membutuhkan data per item."),
                code="pm.reliability(df, scales)",
            )
        )
    if "context_nested" in keys:
        options.append(
            _opt(
                next(letters),
                ("Use cluster-robust standard errors", "Gunakan galat baku cluster-robust"),
                (
                    "rows are grouped in classes, schools or regions.",
                    "baris berkelompok dalam kelas, sekolah atau wilayah.",
                ),
                (
                    "Honest p-values for grouped data (Cameron & Miller, 2015).",
                    "p-value yang jujur untuk data berkelompok (Cameron & Miller, 2015).",
                ),
                (
                    "Needs a group identifier and enough groups (about 30 or more).",
                    "Membutuhkan penanda kelompok dan kelompok yang cukup (sekitar 30 atau lebih).",
                ),
                code="model = smf.ols(formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['school']})",
            )
        )
    if not options:
        return None
    size = next((r for r in results if r.key == "context_effect_size"), None)
    situation = M(
        "Given the roles you named, these analyses fit your design.",
        "Dengan peran yang Anda sebutkan, analisis berikut cocok dengan desain Anda.",
    )
    if size is not None:
        situation = situation + M(
            "Effect sizes: {fen}",
            "Ukuran pengaruh: {id_}",
            fen=size.text("verdict", "en"),
            id_=size.text("verdict", "id"),
        )
    why = (
        picks[0]
        if picks
        else M(
            "It is the first check your design calls for.",
            "Ini pemeriksaan pertama yang dibutuhkan desain Anda.",
        )
    )
    return Decision(
        issue="context",
        status="choice",
        results=list(results),
        options=options,
        recommended=options[0].letter,
        situation_msg=situation,
        why_msg=why,
        next_msg=M(
            "Run the suggested analysis and report it with the model.",
            "Jalankan analisis yang disarankan dan laporkan bersama model.",
        ),
        sources=["podsakoff", "cameron_miller"] if "context_nested" in keys else ["podsakoff"],
    )


def adapt_to_context(decisions: list[Decision], context: Any) -> None:
    """Change decisions that depend on variable roles (called by ``advise(..., context=...)``)."""
    for d in decisions:
        if d.issue != "multicollinearity":
            continue
        high = [str(v) for v in d.details.get("high_vif", [])]
        controls = [v for v in high if context.role_of(v) == "control"]
        if not high or not controls:
            continue
        if len(controls) == len(high):
            keep = next((o for o in d.options if o.label_msg.render("en").startswith("Keep")), None)
            d.status = "watch"
            if keep is not None:
                d.recommended = keep.letter
            d.why_msg = M(
                "Every overlapping predictor is a control ({c}). Overlap among controls makes their own estimates "
                "unstable but does not harm the effects you study, so no action is needed (Allison, 2012).",
                "Semua prediktor yang tumpang tindih adalah variabel kontrol ({c}). Tumpang tindih antarkontrol membuat "
                "estimasinya sendiri tidak stabil tetapi tidak merusak pengaruh yang Anda teliti, jadi tidak perlu "
                "tindakan (Allison, 2012).",
                c=and_list(controls),
            )
        else:
            d.links.append(
                M(
                    "{c} are controls; their overlap matters less, because you do not interpret them (Allison, 2012).",
                    "{c} adalah variabel kontrol; tumpang tindihnya kurang penting karena tidak Anda tafsirkan (Allison, 2012).",
                    c=and_list(controls),
                )
            )
        if "allison" not in d.sources:
            d.sources.append("allison")


NEW_SOURCES.update(
    {
        "allison": "Allison, P. (2012). When can you safely ignore multicollinearity? Statistical Horizons.",
        "podsakoff": (
            "Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). Common method biases in "
            "behavioral research: A critical review of the literature and recommended remedies. Journal of Applied "
            "Psychology, 88(5), 879-903."
        ),
    }
)
NEW_CITE.update({"allison": "Allison, 2012", "podsakoff": "Podsakoff et al., 2003"})
NEW_ISSUES.update({"context": ("Next analyses for your study", "Analisis berikutnya untuk penelitian Anda")})
KEY_FAMILY.update(
    {
        "context_effect_size": "context",
        "context_mediator_in_model": "context",
        "context_moderator_without_interaction": "context",
        "context_controls": "context",
        "context_survey": "context",
        "context_nested": "context",
        "context_outcome": "context",
    }
)
FAMILY_ORDER.insert(0, "context")
HANDLERS["context"] = _context
