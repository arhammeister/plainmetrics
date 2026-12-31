"""Checks, plain-language reading, write-up, plots and advice for :mod:`plainmetrics.efa`.

Kept apart from :mod:`plainmetrics.efa` so the numbers and the words stay easy
to review. Every user-facing text is a pair (English, Bahasa Indonesia).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._advice_core import Msg
from ._methods_core import BiResult, MethodReport, Section, Text
from ._result import format_number
from .efa import (
    _METHOD_NAMES,
    _ROTATION_NAMES,
    _SCORE_NAMES,
    _bartlett_result,
    _both_lists,
    _f2,
    _f3,
    _Input,
    _kmo_label,
    _kmo_results,
    _p_text,
    _require_matplotlib,
)
from .efa import _check as bi_result

if TYPE_CHECKING:  # pragma: no cover
    from .efa import EFAResult

ORTHO = ("varimax", "quartimax", "geominT")


def _rot_kind(rotation: str) -> str:
    if rotation == "none":
        return "none"
    return "orthogonal" if rotation in ORTHO else "oblique"


def _cross_loaders(fit: EFAResult, threshold: float = 0.32) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for item in fit.variables:
        row = fit.loadings.loc[item]
        big = [(f, float(v)) for f, v in row.items() if abs(v) >= threshold]
        if len(big) >= 2:
            out[item] = sorted(big, key=lambda t: -abs(t[1]))
    return out


def _close_calls(fit: EFAResult) -> list[tuple[str, float, float]]:
    """Items whose top loading is at least .40 but the next is within .20 of it (Howard, 2016)."""
    out: list[tuple[str, float, float]] = []
    if fit.n_factors < 2:
        return out
    for item in fit.variables:
        vals = np.sort(np.abs(fit.loadings.loc[item].to_numpy()))[::-1]
        if vals[0] >= 0.40 and vals[1] >= 0.30 and vals[0] - vals[1] < 0.20:
            out.append((item, float(vals[0]), float(vals[1])))
    return out


def _salient_counts(fit: EFAResult, threshold: float = 0.40) -> dict[str, int]:
    main = fit.main_factor()
    out = {}
    for f in fit.factor_names:
        out[f] = int(
            sum(1 for i in fit.variables if main[i] == f and abs(fit.loadings.loc[i, f]) >= threshold)
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------


def _sample_size_check(fit: EFAResult) -> BiResult:
    p = len(fit.variables)
    n = fit.n_obs
    mean_h2 = float(fit.communalities.mean())
    test = ("Sample size for factor analysis", "Ukuran sampel untuk analisis faktor")
    checks = (
        "Are there enough people for stable factors? The answer depends on the number of people (N), the "
        "people per item, and how strong the communalities are (MacCallum et al., 1999).",
        "Apakah jumlah responden cukup agar faktornya stabil? Jawabannya bergantung pada jumlah responden (N), "
        "responden per item, dan seberapa kuat komunalitasnya (MacCallum et al., 1999).",
    )
    if n is None:
        return bi_result(
            key="efa_sample_size",
            outcome="unknown",
            test=test,
            checks=checks,
            verdict=(
                "The number of people is unknown (no n_obs given).",
                "Jumlah responden tidak diketahui (n_obs tidak diberikan).",
            ),
            meaning=(
                "Without it, sample size and the chi-square-based fit statistics cannot be judged.",
                "Tanpanya, ukuran sampel dan statistik kecocokan berbasis chi-square tidak bisa dinilai.",
            ),
            next_step=(
                "Pass n_obs= with the correlation matrix.",
                "Berikan n_obs= bersama matriks korelasi.",
            ),
            problem=None,
            details={"n_items": p, "mean_h2": mean_h2},
        )
    ratio = n / p
    howto = (
        "Hair et al. (2019) ask for at least 5 people per item, preferably 10, and at least 100 people. "
        "MacCallum et al. (1999) showed that when most communalities are .60 or higher about 100 people can be "
        "enough, while low communalities (below .50) need several hundred.",
        "Hair et al. (2019) meminta minimal 5 responden per item, sebaiknya 10, dan minimal 100 responden. "
        "MacCallum et al. (1999) menunjukkan bahwa bila sebagian besar komunalitas .60 atau lebih, sekitar 100 "
        "responden bisa cukup, sedangkan komunalitas rendah (di bawah .50) memerlukan beberapa ratus responden.",
    )
    base = (
        f"N = {n} people for {p} items ({ratio:.1f} per item); the average communality (h2) is {_f2(mean_h2)}.",
        f"N = {n} responden untuk {p} item ({ratio:.1f} per item); rata-rata komunalitas (h2) {_f2(mean_h2)}.",
    )
    if n < 100 or ratio < 5:
        problem: bool | None = True
        verdict = (base[0] + " That is too few.", base[1] + " Itu terlalu sedikit.")
        meaning = (
            "With so few people the loadings can change a lot from sample to sample, so the factors may not "
            "replicate.",
            "Dengan responden sesedikit itu, loading bisa sangat berubah dari satu sampel ke sampel lain, "
            "sehingga faktornya mungkin tidak bisa direplikasi.",
        )
        nxt = (
            "Collect more data if you can; otherwise report the small sample as a limitation and keep the model "
            "simple (fewer factors).",
            "Kumpulkan data lagi bila memungkinkan; jika tidak, laporkan sampel kecil sebagai keterbatasan dan "
            "pertahankan model sederhana (lebih sedikit faktor).",
        )
    elif (n < 200 or ratio < 10) and mean_h2 < 0.5:
        problem = None
        verdict = (
            base[0] + " That is enough only if the factors are strong, and these communalities are low.",
            base[1] + " Ini hanya cukup bila faktornya kuat, sedangkan komunalitas ini rendah.",
        )
        meaning = (
            "The solution may be less stable than it looks.",
            "Solusinya mungkin kurang stabil daripada kelihatannya.",
        )
        nxt = (
            "Check that the factors make sense and, if possible, confirm them in new data.",
            "Pastikan faktornya masuk akal dan, bila mungkin, konfirmasi pada data baru.",
        )
    else:
        problem = False
        verdict = (base[0] + " That is enough.", base[1] + " Itu sudah cukup.")
        meaning = (
            "The loadings should be stable enough to interpret.",
            "Loading seharusnya cukup stabil untuk ditafsirkan.",
        )
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_sample_size",
        outcome="small" if problem else ("borderline" if problem is None else "ok"),
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(n),
        statistic_name="N",
        how_to_read=howto,
        details={"n_obs": n, "n_items": p, "ratio": ratio, "mean_h2": mean_h2},
    )


def _n_factors_check(fit: EFAResult) -> BiResult:
    k = fit.n_factors
    pa = fit.parallel.n_factors if fit.parallel is not None else None
    kaiser = int((fit.eigenvalues > 1).sum())
    mp = fit.map.n_factors
    rules_en = []
    rules_id = []
    if pa is not None:
        rules_en.append(f"parallel analysis {pa}")
        rules_id.append(f"analisis paralel {pa}")
    rules_en += [f"the Kaiser rule (eigenvalues above 1) {kaiser}", f"the MAP test {mp}"]
    rules_id += [f"aturan Kaiser (eigenvalue di atas 1) {kaiser}", f"uji MAP {mp}"]
    suggestions = [x for x in (pa, kaiser, mp) if x is not None]
    agree = len(set(suggestions)) == 1 and suggestions[0] == k
    chosen = (
        ("chosen by parallel analysis", "dipilih dengan analisis paralel")
        if fit.n_factors_chosen_by == "parallel"
        else ("chosen by you", "dipilih oleh Anda")
    )
    rules_en_text = ", ".join(rules_en[:-1]) + " and " + rules_en[-1]
    rules_id_text = ", ".join(rules_id[:-1]) + " dan " + rules_id[-1]
    verdict = (
        f"{k} factor(s) were fitted ({chosen[0]}). The rules suggest: {rules_en_text}.",
        f"{k} faktor dipasang ({chosen[1]}). Saran tiap aturan: {rules_id_text}.",
    )
    if agree:
        problem: bool | None = False
        meaning = (
            "All the rules agree, so the number of factors is well supported.",
            "Semua aturan sepakat, jadi jumlah faktor ini didukung dengan baik.",
        )
        nxt = ("Keep this number of factors.", "Pertahankan jumlah faktor ini.")
    else:
        problem = None
        meaning = (
            "The rules disagree, which is common. Parallel analysis is usually the most accurate; the Kaiser rule "
            "tends to keep too many factors and MAP sometimes too few (Fabrigar et al., 1999; Hayton et al., 2004). "
            "The final choice should also make sense: each factor needs several items with a clear shared meaning.",
            "Aturan-aturan itu tidak sepakat, dan ini wajar. Analisis paralel biasanya paling akurat; aturan Kaiser "
            "cenderung menyimpan terlalu banyak faktor dan MAP kadang terlalu sedikit (Fabrigar et al., 1999; "
            "Hayton et al., 2004). Pilihan akhir juga harus masuk akal: tiap faktor perlu beberapa item dengan "
            "makna bersama yang jelas.",
        )
        options = sorted(set(suggestions + [k]))
        code = ", ".join(f"pm.efa(data, n_factors={o})" for o in options)
        nxt = (
            f"Fit the neighbouring solutions ({code}) and keep the one whose factors are clearest; report the rules "
            "you used.",
            f"Jalankan solusi-solusi di sekitarnya ({code}) dan pilih yang faktornya paling jelas; laporkan aturan "
            "yang Anda pakai.",
        )
    return bi_result(
        key="efa_n_factors",
        outcome="agree" if agree else "disagree",
        test=("Number of factors", "Jumlah faktor"),
        checks=(
            "Is the number of factors right? Three rules are compared: parallel analysis (factors that beat random "
            "data; Horn, 1965), the Kaiser rule (eigenvalues above 1; Kaiser, 1960) and Velicer's (1976) MAP test. "
            "An eigenvalue is how much of all the items' variation a factor or component explains.",
            "Apakah jumlah faktornya tepat? Tiga aturan dibandingkan: analisis paralel (faktor yang mengalahkan "
            "data acak; Horn, 1965), aturan Kaiser (eigenvalue di atas 1; Kaiser, 1960) dan uji MAP Velicer (1976). "
            "Eigenvalue adalah seberapa banyak variasi seluruh item yang dijelaskan sebuah faktor atau komponen.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={
            "n_factors": k,
            "parallel": pa,
            "kaiser": kaiser,
            "map": mp,
            "chosen_by": fit.n_factors_chosen_by,
        },
    )


def _convergence_check(fit: EFAResult) -> BiResult:
    ok = fit.converged and fit.rotation_converged
    what_en = []
    what_id = []
    if not fit.converged:
        what_en.append(f"the extraction ({fit.method})")
        what_id.append(f"ekstraksi ({fit.method})")
    if not fit.rotation_converged:
        what_en.append(f"the {fit.rotation} rotation")
        what_id.append(f"rotasi {fit.rotation}")
    return bi_result(
        key="efa_convergence",
        outcome="ok" if ok else "failed",
        test=("Convergence of the estimation", "Konvergensi estimasi"),
        checks=(
            "Did the estimation finish properly? Factor extraction and rotation are found step by step; they "
            "should settle on a stable answer (converge).",
            "Apakah estimasi selesai dengan baik? Ekstraksi faktor dan rotasi dicari langkah demi langkah; "
            "keduanya harus berhenti pada jawaban yang stabil (konvergen).",
        ),
        verdict=(
            ("Both the extraction and the rotation converged.", "Ekstraksi dan rotasi sama-sama konvergen.")
            if ok
            else (
                f"{' and '.join(what_en).capitalize()} did not converge.",
                f"{' dan '.join(what_id).capitalize()} tidak konvergen.",
            )
        ),
        meaning=(
            ("The numbers are the settled answer.", "Angka-angkanya adalah jawaban yang sudah stabil.")
            if ok
            else (
                "The numbers may not be the final answer, so do not report them as they are.",
                "Angka-angkanya mungkin bukan jawaban akhir, jadi jangan dilaporkan apa adanya.",
            )
        ),
        next_step=(
            ("No action needed.", "Tidak perlu tindakan.")
            if ok
            else (
                "Try fewer factors, method='minres', or drop items with very low communalities.",
                "Coba lebih sedikit faktor, method='minres', atau buang item dengan komunalitas sangat rendah.",
            )
        ),
        problem=not ok,
        details={
            "extraction": fit.converged,
            "rotation": fit.rotation_converged,
            "iterations": fit.iterations,
        },
    )


def _heywood_check(fit: EFAResult) -> BiResult:
    bad = fit.communalities[fit.communalities >= 0.995]
    if len(bad):
        en, id_ = _both_lists([f"{i} (h2 = {_f3(v)})" for i, v in bad.items()])
        verdict = (
            f"Heywood case: {en} reach a communality of about 1 (.995 or more, the limit of the estimation).",
            f"Kasus Heywood: {id_} mencapai komunalitas sekitar 1 (.995 atau lebih, batas estimasi).",
        )
        meaning = (
            "An item cannot be explained more than 100%; a communality at or above 1 (a Heywood case) means the "
            "model is asking too much of the data: often too many factors, too few people, or an item that nearly "
            "duplicates another.",
            "Sebuah item tidak mungkin dijelaskan lebih dari 100%; komunalitas 1 atau lebih (kasus Heywood) berarti "
            "model terlalu banyak menuntut dari data: sering karena faktor terlalu banyak, responden terlalu "
            "sedikit, atau ada item yang hampir sama dengan item lain.",
        )
        nxt = (
            "Do not report this solution. Try one factor fewer, drop or merge the item, or use method='minres'.",
            "Jangan laporkan solusi ini. Coba satu faktor lebih sedikit, buang atau gabungkan item tersebut, atau "
            "gunakan method='minres'.",
        )
    else:
        top = fit.communalities.idxmax()
        verdict = (
            f"No Heywood case: every communality is below 1 (highest: {top}, {_f2(float(fit.communalities.max()))}).",
            f"Tidak ada kasus Heywood: semua komunalitas di bawah 1 (tertinggi: {top}, "
            f"{_f2(float(fit.communalities.max()))}).",
        )
        meaning = ("The solution is mathematically proper.", "Solusinya layak secara matematis.")
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_heywood",
        outcome="heywood" if len(bad) else "ok",
        test=("Heywood case (impossible communality)", "Kasus Heywood (komunalitas yang mustahil)"),
        checks=(
            "Is any item explained 100% or more? The communality (h2) is the share of an item's variation that "
            "the factors explain; it must stay below 1.",
            "Apakah ada item yang dijelaskan 100% atau lebih? Komunalitas (h2) adalah bagian variasi item yang "
            "dijelaskan faktor; nilainya harus di bawah 1.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=bool(len(bad)),
        statistic=float(fit.communalities.max()),
        statistic_name="highest h2",
        details={"items": list(bad.index)},
    )


def _weak_check(fit: EFAResult) -> BiResult:
    top = fit.loadings.abs().max(axis=1)
    weak = [i for i in fit.variables if fit.communalities[i] < 0.20 or top[i] < 0.40]
    if weak:
        en = _both_lists(
            [f"{i} (h2 = {_f3(fit.communalities[i])}, top loading {_f3(top[i])})" for i in weak]
        )[0]
        id_ = _both_lists(
            [f"{i} (h2 = {_f3(fit.communalities[i])}, loading tertinggi {_f3(top[i])})" for i in weak]
        )[1]
        verdict = (f"{len(weak)} weak item(s): {en}.", f"{len(weak)} item lemah: {id_}.")
        meaning = (
            "The factors explain little of these items, so they add noise more than meaning to the factors.",
            "Faktor hanya menjelaskan sedikit dari item-item ini, sehingga item tersebut lebih banyak menambah "
            "derau daripada makna.",
        )
        nxt = (
            "Read the wording of each weak item. Drop the weakest one, run the analysis again, and repeat; keep an "
            "item only if it is essential for the content of the scale (say so in your report).",
            "Baca kalimat setiap item lemah. Buang yang paling lemah, jalankan lagi analisisnya, lalu ulangi; "
            "pertahankan item hanya bila penting untuk isi skala (sebutkan dalam laporan Anda).",
        )
    else:
        verdict = (
            "Every item has a communality of .20 or more and a loading of at least .40 on some factor.",
            "Semua item memiliki komunalitas .20 atau lebih dan loading minimal .40 pada salah satu faktor.",
        )
        meaning = ("Every item is explained reasonably well.", "Setiap item dijelaskan dengan cukup baik.")
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_weak_items",
        outcome="weak" if weak else "ok",
        test=("Weak items (low communality or loading)", "Item lemah (komunalitas atau loading rendah)"),
        checks=(
            "Is each item explained well enough? A loading is how strongly a factor drives an item (like a "
            "correlation, from -1 to 1).",
            "Apakah setiap item dijelaskan dengan cukup baik? Loading adalah seberapa kuat sebuah faktor "
            "memengaruhi item (seperti korelasi, dari -1 sampai 1).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=bool(weak),
        how_to_read=(
            "Hair et al. (2019) treat loadings of .30 to .40 as only the minimum for interpretation; a communality "
            "below .20 means the factors explain less than a fifth of the item (Child, 2006).",
            "Hair et al. (2019) menganggap loading .30 sampai .40 hanya batas minimum untuk ditafsirkan; "
            "komunalitas di bawah .20 berarti faktor menjelaskan kurang dari seperlima item (Child, 2006).",
        ),
        details={"items": weak},
    )


def _cross_check(fit: EFAResult) -> BiResult:
    cross = _cross_loaders(fit)
    close = _close_calls(fit)
    if cross:
        parts = [f"{i} ({', '.join(f'{f} {_f2(v)}' for f, v in fl)})" for i, fl in cross.items()]
        en, id_ = _both_lists(parts)
        verdict = (
            f"{len(cross)} item(s) load .32 or more on two or more factors: {en}.",
            f"{len(cross)} item memiliki loading .32 atau lebih pada dua faktor atau lebih: {id_}.",
        )
        meaning = (
            "A cross-loading item measures more than one thing, which blurs the meaning of the factors and makes "
            "the scales overlap (Tabachnick & Fidell, 2019).",
            "Item yang cross-loading mengukur lebih dari satu hal, sehingga makna faktor menjadi kabur dan skala "
            "saling tumpang tindih (Tabachnick & Fidell, 2019).",
        )
        nxt = (
            "Read each item: if it truly belongs to two ideas, consider dropping it one item at a time and fitting "
            "again; if it is central to the content, keep it and report the cross-loading.",
            "Baca setiap item: bila memang mengandung dua gagasan, pertimbangkan membuangnya satu per satu lalu "
            "jalankan lagi; bila item itu inti dari isi skala, pertahankan dan laporkan cross-loading-nya.",
        )
    elif close:
        parts = [f"{i} ({_f2(a)} vs {_f2(b)})" for i, a, b in close]
        en, id_ = _both_lists(parts)
        verdict = (
            f"No item loads .32 or more on two factors, but {len(close)} item(s) have a second loading close to the "
            f"first: {en}.",
            f"Tidak ada item dengan loading .32 atau lebih pada dua faktor, tetapi {len(close)} item memiliki "
            f"loading kedua yang dekat dengan yang pertama: {id_}.",
        )
        meaning = (
            "Howard (2016) suggests the main loading should be at least .20 above any other.",
            "Howard (2016) menyarankan loading utama minimal .20 di atas loading lainnya.",
        )
        nxt = ("Keep an eye on these items.", "Perhatikan item-item ini.")
    else:
        verdict = (
            "No item loads .32 or more on more than one factor.",
            "Tidak ada item dengan loading .32 atau lebih pada lebih dari satu faktor.",
        )
        meaning = (
            "Each item belongs clearly to one factor (simple structure).",
            "Setiap item jelas masuk ke satu faktor (struktur sederhana).",
        )
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_cross_loadings",
        outcome="cross" if cross else ("close" if close else "ok"),
        test=("Cross-loadings", "Cross-loading"),
        checks=(
            "Does each item belong to one factor only? Tabachnick and Fidell (2019) treat loadings of .32 or more "
            "(about 10% shared variance) as meaningful; an item with two such loadings cross-loads.",
            "Apakah setiap item hanya masuk ke satu faktor? Tabachnick dan Fidell (2019) menganggap loading .32 "
            "atau lebih (sekitar 10% variasi bersama) bermakna; item dengan dua loading seperti itu disebut "
            "cross-loading.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=True if cross else (None if close else False),
        details={"items": {k: dict(v) for k, v in cross.items()}, "close": [c[0] for c in close]},
    )


def _few_items_check(fit: EFAResult) -> BiResult:
    counts = _salient_counts(fit)
    few = {f: c for f, c in counts.items() if c < 3}
    if few:
        en, id_ = _both_lists([f"{f} ({c})" for f, c in few.items()])
        verdict = (
            f"{len(few)} factor(s) have fewer than 3 items with a main loading of .40 or more: {en}.",
            f"{len(few)} faktor memiliki kurang dari 3 item dengan loading utama .40 atau lebih: {id_}.",
        )
        meaning = (
            "A factor with only one or two items is usually weak and unstable (Costello & Osborne, 2005); it may "
            "be a pair of similar items rather than a real factor.",
            "Faktor yang hanya berisi satu atau dua item biasanya lemah dan tidak stabil (Costello & Osborne, "
            "2005); bisa jadi itu hanya pasangan item yang mirip, bukan faktor yang sebenarnya.",
        )
        nxt = (
            "Try one factor fewer, or write more items for that idea in the next round of data collection.",
            "Coba satu faktor lebih sedikit, atau tulis lebih banyak item untuk gagasan itu pada pengumpulan data "
            "berikutnya.",
        )
    else:
        verdict = (
            f"Every factor has at least 3 items with a main loading of .40 or more (fewest: {min(counts.values())}).",
            f"Setiap faktor memiliki minimal 3 item dengan loading utama .40 atau lebih (paling sedikit: "
            f"{min(counts.values())}).",
        )
        meaning = ("Each factor is well defined.", "Setiap faktor terdefinisi dengan baik.")
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_few_items",
        outcome="few" if few else "ok",
        test=("Items per factor", "Jumlah item per faktor"),
        checks=(
            "Does every factor have enough items? A factor is best measured by at least three items that load "
            "mainly on it.",
            "Apakah setiap faktor punya cukup item? Sebuah faktor paling baik diukur oleh minimal tiga item yang "
            "loading utamanya ada pada faktor itu.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=bool(few),
        details={"counts": counts},
    )


def _rotation_check(fit: EFAResult) -> BiResult:
    kind = _rot_kind(fit.rotation)
    test = ("Choice of rotation", "Pilihan rotasi")
    checks = (
        "Does the rotation suit the data? Rotation turns the factors so each item loads mainly on one of them. "
        "Oblique rotations (oblimin, promax, geomin) let factors correlate; orthogonal ones (varimax, quartimax) "
        "force them to be uncorrelated. Tabachnick and Fidell (2019) suggest oblique when factor correlations "
        "reach .32 or more.",
        "Apakah rotasinya cocok dengan data? Rotasi memutar faktor agar setiap item loading utamanya pada satu "
        "faktor. Rotasi oblik (oblimin, promax, geomin) membiarkan faktor berkorelasi; rotasi ortogonal (varimax, "
        "quartimax) memaksa faktor tidak berkorelasi. Tabachnick dan Fidell (2019) menyarankan oblik bila korelasi "
        "antarfaktor mencapai .32 atau lebih.",
    )
    if kind == "none":
        return bi_result(
            key="efa_rotation",
            outcome="none",
            test=test,
            checks=checks,
            verdict=("The factors were not rotated.", "Faktor tidak dirotasi."),
            meaning=(
                "Unrotated factors are hard to read: the first factor takes a bit of every item.",
                "Faktor yang tidak dirotasi sulit dibaca: faktor pertama mengambil sedikit dari setiap item.",
            ),
            next_step=(
                "Use rotation='oblimin' (the default) unless you have a reason not to.",
                "Gunakan rotation='oblimin' (bawaan) kecuali ada alasan lain.",
            ),
            problem=True,
            details={"rotation": fit.rotation},
        )
    if kind == "oblique":
        assert fit.phi is not None  # noqa: S101
        off = fit.phi.to_numpy()[~np.eye(fit.n_factors, dtype=bool)]
        top = float(np.abs(off).max())
        i, j = np.unravel_index(np.argmax(np.abs(fit.phi.to_numpy() - np.eye(fit.n_factors))), fit.phi.shape)
        pair = f"{fit.factor_names[i]} and {fit.factor_names[j]}"
        pair_id = f"{fit.factor_names[i]} dan {fit.factor_names[j]}"
        if top >= 0.32:
            verdict = (
                f"The oblique rotation fits: the strongest factor correlation is {_f2(top)} ({pair}).",
                f"Rotasi oblik sudah tepat: korelasi antarfaktor terkuat {_f2(top)} ({pair_id}).",
            )
            meaning = (
                "The factors are related, so forcing them apart (orthogonal) would distort the loadings.",
                "Faktor-faktornya saling berkaitan, jadi memaksanya terpisah (ortogonal) akan mendistorsi loading.",
            )
        else:
            verdict = (
                f"Every factor correlation is below .32 (strongest: {_f2(top)}, {pair}).",
                f"Semua korelasi antarfaktor di bawah .32 (terkuat: {_f2(top)}, {pair_id}).",
            )
            meaning = (
                "The factors are nearly independent. The oblique rotation is still fine; an orthogonal rotation "
                "(varimax) would give almost the same loadings.",
                "Faktor-faktornya hampir independen. Rotasi oblik tetap boleh; rotasi ortogonal (varimax) akan "
                "memberi loading yang hampir sama.",
            )
        return bi_result(
            key="efa_rotation",
            outcome="oblique_ok",
            test=test,
            checks=checks,
            verdict=verdict,
            meaning=meaning,
            next_step=(
                "Report the factor correlation table and the pattern loadings.",
                "Laporkan tabel korelasi antarfaktor dan pattern loading.",
            ),
            problem=False,
            statistic=top,
            statistic_name="largest factor correlation",
            details={"max_phi": top},
        )
    top = 0.0
    if fit.oblimin_phi is not None:
        top = float(np.abs(fit.oblimin_phi.to_numpy() - np.eye(fit.n_factors)).max())
    if top >= 0.32:
        problem: bool | None = True
        verdict = (
            f"An orthogonal rotation ({fit.rotation}) was used, but an oblique rotation of the same factors finds a "
            f"factor correlation of {_f2(top)}.",
            f"Rotasi ortogonal ({fit.rotation}) dipakai, tetapi rotasi oblik pada faktor yang sama menemukan "
            f"korelasi antarfaktor {_f2(top)}.",
        )
        meaning = (
            "The factors are related, so forcing them to be uncorrelated hides that link and can blur the loadings.",
            "Faktor-faktornya saling berkaitan, jadi memaksanya tidak berkorelasi menyembunyikan kaitan itu dan "
            "bisa mengaburkan loading.",
        )
        nxt = (
            "Refit with rotation='oblimin' and report the factor correlations.",
            "Jalankan ulang dengan rotation='oblimin' dan laporkan korelasi antarfaktor.",
        )
    else:
        problem = False
        verdict = (
            f"An orthogonal rotation ({fit.rotation}) was used, and an oblique rotation finds factor correlations "
            f"no higher than {_f2(top)}.",
            f"Rotasi ortogonal ({fit.rotation}) dipakai, dan rotasi oblik menemukan korelasi antarfaktor tidak lebih "
            f"dari {_f2(top)}.",
        )
        meaning = (
            "The factors are nearly independent, so the orthogonal rotation is reasonable.",
            "Faktor-faktornya hampir independen, jadi rotasi ortogonal masuk akal.",
        )
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_rotation",
        outcome="orthogonal_bad" if problem else "orthogonal_ok",
        test=test,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=top,
        statistic_name="largest factor correlation",
        details={"max_phi_oblimin": top},
    )


def _fit_check(fit: EFAResult) -> BiResult:
    f = fit.fit
    rmsr = f["rmsr"]
    rmsea = f["rmsea"]
    tli = f["tli"]
    numbers = (
        f"RMSR = {_f3(rmsr)}, TLI = {_f3(tli)}, RMSEA = {_f3(rmsea)} (90% CI {_f3(f['rmsea_lower'])} to "
        f"{_f3(f['rmsea_upper'])}).",
        f"RMSR = {_f3(rmsr)}, TLI = {_f3(tli)}, RMSEA = {_f3(rmsea)} (CI 90% {_f3(f['rmsea_lower'])} sampai "
        f"{_f3(f['rmsea_upper'])}).",
    )
    if rmsr > 0.08:
        problem: bool | None = True
        verdict = (
            "The factors leave large gaps between the observed and reproduced correlations. " + numbers[0],
            "Faktor-faktor menyisakan selisih besar antara korelasi amatan dan korelasi hasil model. "
            + numbers[1],
        )
        meaning = (
            "Some item relations are not explained; one more factor, or dropping odd items, may be needed.",
            "Sebagian hubungan antar-item belum terjelaskan; mungkin perlu satu faktor lagi atau membuang item "
            "yang menyimpang.",
        )
        nxt = (
            "Look at the largest residuals (fit.residuals) and try one more factor.",
            "Lihat residual terbesar (fit.residuals) dan coba satu faktor lagi.",
        )
    elif (np.isfinite(rmsea) and rmsea > 0.08) or (np.isfinite(tli) and tli < 0.90):
        problem = None
        verdict = (
            "The residuals are small, but RMSEA or TLI is outside the usual range. " + numbers[0],
            "Residual kecil, tetapi RMSEA atau TLI berada di luar rentang biasa. " + numbers[1],
        )
        meaning = (
            "RMSEA and TLI come from the chi-square, which grows with the sample; in EFA they are guides, not "
            "pass/fail tests.",
            "RMSEA dan TLI berasal dari chi-square, yang membesar seiring ukuran sampel; dalam EFA keduanya hanya "
            "panduan, bukan uji lulus/gagal.",
        )
        nxt = (
            "Report them, compare with one factor more, and judge mostly by how interpretable the factors are.",
            "Laporkan, bandingkan dengan satu faktor lebih banyak, dan nilai terutama dari seberapa mudah faktor "
            "ditafsirkan.",
        )
    else:
        problem = False
        verdict = (
            "The factors reproduce the correlations well. " + numbers[0],
            "Faktor-faktor mereproduksi korelasi dengan baik. " + numbers[1],
        )
        meaning = (
            "Little of the item relations is left unexplained.",
            "Hanya sedikit hubungan antar-item yang tersisa tanpa penjelasan.",
        )
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    return bi_result(
        key="efa_fit",
        outcome="poor" if problem else ("mixed" if problem is None else "good"),
        test=("Model fit (residual correlations)", "Kecocokan model (korelasi residual)"),
        checks=(
            "Do the factors reproduce the correlations between items? RMSR (root mean square residual) is the "
            "typical gap between observed and reproduced correlations; RMSEA (root mean square error of "
            "approximation) is the misfit per degree of freedom; TLI (Tucker-Lewis index) compares the model with "
            "one that has no factors.",
            "Apakah faktor mereproduksi korelasi antar-item? RMSR (root mean square residual) adalah selisih khas "
            "antara korelasi amatan dan hasil model; RMSEA (root mean square error of approximation) adalah "
            "ketidakcocokan per derajat bebas; TLI (Tucker-Lewis index) membandingkan model dengan model tanpa faktor.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=rmsr,
        statistic_name="RMSR",
        how_to_read=(
            "Hu and Bentler (1999) suggest residuals (SRMR, like RMSR) of .08 or less, RMSEA of .06 or less and TLI "
            "of .95 or more; Browne and Cudeck (1993) call RMSEA up to .08 reasonable.",
            "Hu dan Bentler (1999) menyarankan residual (SRMR, seperti RMSR) .08 atau kurang, RMSEA .06 atau kurang "
            "dan TLI .95 atau lebih; Browne dan Cudeck (1993) menyebut RMSEA sampai .08 masih wajar.",
        ),
        details=dict(f),
    )


def _alpha_check(fit: EFAResult) -> BiResult | None:
    rel = fit.reliability.dropna(subset=["alpha_std"])
    if rel.empty:
        return None
    col = "alpha_raw" if rel["alpha_raw"].notna().all() else "alpha_std"
    vals = rel[col]
    low = vals[vals < 0.70]
    parts = [f"{f} ({_f2(v)})" for f, v in vals.items()]
    en, id_ = _both_lists(parts)
    if (vals < 0.60).any():
        problem: bool | None = True
    elif len(low):
        problem = None
    else:
        problem = False
    verdict = (f"Cronbach's alpha per factor: {en}.", f"Cronbach's alpha per faktor: {id_}.")
    if problem is False:
        meaning = (
            "The items of each factor hang together well enough to be added up into a score.",
            "Item-item setiap faktor cukup kompak untuk dijumlahkan menjadi satu skor.",
        )
        nxt = ("No action needed.", "Tidak perlu tindakan.")
    else:
        le, li = _both_lists(list(low.index))
        meaning = (
            f"The items of {le} do not hang together well; a summed score would be noisy.",
            f"Item-item pada {li} kurang kompak; skor jumlahnya akan banyak derau.",
        )
        nxt = (
            "Check for items that should be reverse-scored, weak items, or a factor with too few items; in an "
            "early (exploratory) study, alpha of .60 to .70 may still be accepted (Hair et al., 2019).",
            "Periksa item yang seharusnya dibalik skornya, item lemah, atau faktor dengan item terlalu sedikit; "
            "pada studi awal (eksploratori), alpha .60 sampai .70 masih bisa diterima (Hair et al., 2019).",
        )
    return bi_result(
        key="efa_alpha",
        outcome="good" if problem is False else ("low" if problem else "borderline"),
        test=("Reliability of each factor (Cronbach's alpha)", "Reliabilitas tiap faktor (Cronbach's alpha)"),
        checks=(
            "Do the items that load mainly on each factor hang together? Cronbach's alpha (Cronbach, 1951) runs "
            "from 0 to 1; negatively loading items are reversed first.",
            "Apakah item-item yang loading utamanya pada tiap faktor saling kompak? Cronbach's alpha (Cronbach, "
            "1951) bernilai 0 sampai 1; item dengan loading negatif dibalik dulu.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(vals.min()),
        statistic_name="lowest alpha",
        how_to_read=(
            "Nunnally (1978) asks for .70 or more; Hair et al. (2019) accept .60 in exploratory research.",
            "Nunnally (1978) meminta .70 atau lebih; Hair et al. (2019) menerima .60 untuk penelitian eksploratori.",
        ),
        details={"alpha": vals.to_dict(), "kind": col},
    )


def _checks(fit: EFAResult, inp: _Input, r_pd: np.ndarray) -> list[BiResult]:
    res_kmo, res_msa, _o, _m = _kmo_results(fit.variables, r_pd)
    out = [
        res_kmo,
        res_msa,
        _bartlett_result(r_pd, fit.n_obs),
        _sample_size_check(fit),
        _n_factors_check(fit),
    ]
    out += [_convergence_check(fit), _heywood_check(fit), _weak_check(fit)]
    if fit.n_factors > 1:
        out += [_cross_check(fit)]
    out += [_few_items_check(fit)]
    if fit.n_factors > 1:
        out.append(_rotation_check(fit))
    if fit.n_obs is not None and fit.fit["dof"] > 0:
        out.append(_fit_check(fit))
    a = _alpha_check(fit)
    if a is not None:
        out.append(a)
    return out


# ---------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------


def _suitability_section(fit: EFAResult) -> Section:
    lab = _kmo_label(fit.kmo_value)
    lines: list[Text | Msg] = [
        (
            f"KMO (how much the items share) = {_f2(fit.kmo_value)}: {lab[0]} (Kaiser, 1974). The lowest item MSA "
            f"is {fit.msa.idxmin()} ({_f2(float(fit.msa.min()))}).",
            f"KMO (seberapa banyak item berbagi informasi) = {_f2(fit.kmo_value)}: {lab[1]} (Kaiser, 1974). MSA item "
            f"terendah adalah {fit.msa.idxmin()} ({_f2(float(fit.msa.min()))}).",
        )
    ]
    b = fit.bartlett
    if np.isfinite(b["chisq"]):
        lines.append(
            (
                f"Bartlett's test: chi-square({b['df']:.0f}) = {format_number(b['chisq'], 2)}, {_p_text(b['p_value'])}"
                f" ({'the items are correlated' if b['p_value'] < 0.05 else 'the items are not clearly correlated'}).",
                f"Uji Bartlett: chi-square({b['df']:.0f}) = {format_number(b['chisq'], 2)}, {_p_text(b['p_value'])}"
                f" ({'item-item saling berkorelasi' if b['p_value'] < 0.05 else 'item-item tidak jelas berkorelasi'}).",
            )
        )
    if fit.n_obs is not None:
        p = len(fit.variables)
        miss: Text = ("", "")
        if fit.n_rows is not None and fit.missing == "pairwise" and fit.fit["harmonic_n"] < fit.n_obs - 0.5:
            miss = (
                f" Because of missing answers, each correlation rests on about {fit.fit['harmonic_n']:.0f} people "
                "(harmonic mean).",
                f" Karena ada jawaban yang kosong, setiap korelasi bertumpu pada sekitar {fit.fit['harmonic_n']:.0f} "
                "responden (rata-rata harmonik).",
            )
        lines.append(
            (
                f"N = {fit.n_obs} people and {p} items ({fit.n_obs / p:.1f} people per item).{miss[0]}",
                f"N = {fit.n_obs} responden dan {p} item ({fit.n_obs / p:.1f} responden per item).{miss[1]}",
            )
        )
    return Section(
        title=("Suitability of the data for factor analysis", "Kelayakan data untuk analisis faktor"),
        lines=lines,
    )


def _nfactors_section(fit: EFAResult) -> Section:
    kaiser = int((fit.eigenvalues > 1).sum())
    lines: list[Text | Msg] = []
    if fit.parallel is not None:
        pa = fit.parallel
        lines.append(
            (
                f"Parallel analysis (Horn, 1965): {pa.n_factors} factor(s) explain more than the 95% quantile of "
                f"{pa.n_iter} random data sets of the same size (seed {pa.seed}).",
                f"Analisis paralel (Horn, 1965): {pa.n_factors} faktor menjelaskan lebih banyak daripada kuantil 95% "
                f"dari {pa.n_iter} data acak berukuran sama (seed {pa.seed}).",
            )
        )
    lines.append(
        (
            f"Kaiser rule: {kaiser} eigenvalue(s) of the correlation matrix are above 1 (largest "
            f"{_f2(float(fit.eigenvalues.iloc[0]))}).",
            f"Aturan Kaiser: {kaiser} eigenvalue matriks korelasi di atas 1 (terbesar "
            f"{_f2(float(fit.eigenvalues.iloc[0]))}).",
        )
    )
    lines.append(
        (
            f"Velicer's MAP test: {fit.map.n_factors} factor(s).",
            f"Uji MAP Velicer: {fit.map.n_factors} faktor.",
        )
    )
    by = (
        ("chosen by parallel analysis", "dipilih dengan analisis paralel")
        if fit.n_factors_chosen_by == "parallel"
        else ("set by you", "ditentukan oleh Anda")
    )
    lines.append(
        (f"Fitted: {fit.n_factors} factor(s), {by[0]}.", f"Dipasang: {fit.n_factors} faktor, {by[1]}.")
    )
    tab = None
    if fit.parallel is not None:
        tab = (
            fit.parallel.table[["pc_observed", "pc_sim_q", "fa_observed", "fa_sim_q"]]
            .head(min(len(fit.variables), max(fit.n_factors + 3, 6)))
            .rename_axis(None)
        )
    return Section(
        title=("Number of factors", "Jumlah faktor"),
        lines=lines,
        table=tab,
        table_id_columns={
            "pc_observed": "komponen_amatan",
            "pc_sim_q": "komponen_acak_q95",
            "fa_observed": "faktor_amatan",
            "fa_sim_q": "faktor_acak_q95",
        },
    )


def _loadings_section(fit: EFAResult) -> Section:
    lines: list[Text | Msg] = [
        (
            f"A loading is how strongly a factor drives an item (like a correlation). Loadings below {fit.cut:g} are "
            "hidden. h2 (communality) is the share of the item explained by all factors, u2 = 1 - h2 is left to the "
            "item alone, and com (complexity; Hofmann, 1978) is about how many factors the item loads on.",
            f"Loading adalah seberapa kuat sebuah faktor memengaruhi item (seperti korelasi). Loading di bawah "
            f"{fit.cut:g} disembunyikan. h2 (komunalitas) adalah bagian item yang dijelaskan semua faktor, u2 = 1 - h2 "
            "adalah sisa milik item itu sendiri, dan com (kompleksitas; Hofmann, 1978) kira-kira menunjukkan berapa "
            "faktor yang dimuati item.",
        )
    ]
    for f in fit.factor_names:
        items = fit.items_of(f)
        if items:
            parts = [f"{i} ({_f2(float(fit.loadings.loc[i, f]))})" for i in items[:6]]
            en, id_ = _both_lists(parts, limit=6)
            more = len(items) - 6
            extra = (f" and {more} more", f" dan {more} lainnya") if more > 0 else ("", "")
            lines.append((f"{f} is mainly {en}{extra[0]}.", f"{f} terutama berisi {id_}{extra[1]}."))
        else:
            lines.append(
                (
                    f"{f} has no item whose main loading reaches {fit.cut:g}.",
                    f"{f} tidak memiliki item dengan loading utama mencapai {fit.cut:g}.",
                )
            )
    lines.append(
        (
            f"Mean item complexity = {fit.mean_complexity:.1f} (1 means every item loads on one factor only).",
            f"Rata-rata kompleksitas item = {fit.mean_complexity:.1f} (1 berarti setiap item hanya memuati satu "
            "faktor).",
        )
    )
    neg = [i for i in fit.variables if fit.loadings.loc[i, fit.main_factor()[i]] < 0]
    if neg:
        en, id_ = _both_lists(neg)
        lines.append(
            (
                f"Negative main loadings ({en}) usually mean reverse-worded items: high answers mean less of the factor.",
                f"Loading utama negatif ({id_}) biasanya menandakan item dengan kalimat terbalik: jawaban tinggi "
                "berarti faktornya lebih rendah.",
            )
        )
    if fit.is_oblique:
        lines.append(
            (
                "These are pattern loadings (the unique effect of each factor); the structure loadings (plain "
                "correlations of items with factors) are in fit.structure.",
                "Ini adalah pattern loading (pengaruh unik tiap faktor); structure loading (korelasi biasa item "
                "dengan faktor) ada di fit.structure.",
            )
        )
    return Section(
        title=("Loadings (which items go with which factor)", "Loading (item mana masuk faktor mana)"),
        lines=lines,
        table=fit._display_loadings(),
    )


def _variance_section(fit: EFAResult) -> Section:
    total = (
        float(fit.variance.loc["Cumulative Var"].iloc[-1])
        if fit.n_factors > 1
        else float(fit.variance.loc["Proportion Var"].iloc[0])
    )
    lines: list[Text | Msg] = [
        (
            f"Together the {fit.n_factors} factor(s) explain {total:.0%} of the variation in the items. SS loadings "
            "is the sum of squared loadings of a factor (its share of the items' variation).",
            f"Bersama-sama {fit.n_factors} faktor menjelaskan {total:.0%} variasi item. SS loadings adalah jumlah "
            "kuadrat loading sebuah faktor (bagiannya dari variasi item).",
        )
    ]
    if fit.is_oblique:
        lines.append(
            (
                "With correlated factors the shares overlap a little, so read them as approximate.",
                "Karena faktor berkorelasi, bagian-bagian itu sedikit tumpang tindih, jadi bacalah sebagai perkiraan.",
            )
        )
    rows = (
        ["SS loadings", "Proportion Var", "Cumulative Var"]
        if fit.n_factors > 1
        else ["SS loadings", "Proportion Var"]
    )
    tab = fit.variance.loc[rows].copy()
    tab.index = pd.Index(rows)
    return Section(
        title=("Variance explained by the factors", "Varians yang dijelaskan faktor"),
        lines=lines,
        table=tab,
    )


def _phi_section(fit: EFAResult) -> Section | None:
    if fit.phi is None:
        return None
    ph = fit.phi.to_numpy()
    k = fit.n_factors
    i, j = np.unravel_index(np.argmax(np.abs(ph - np.eye(k))), ph.shape)
    return Section(
        title=("Correlations between the factors", "Korelasi antarfaktor"),
        lines=[
            (
                f"The rotation let the factors correlate. The strongest link is {fit.factor_names[i]} with "
                f"{fit.factor_names[j]} (r = {_f2(float(ph[i, j]))}).",
                f"Rotasi membiarkan faktor berkorelasi. Kaitan terkuat adalah {fit.factor_names[i]} dengan "
                f"{fit.factor_names[j]} (r = {_f2(float(ph[i, j]))}).",
            )
        ],
        table=fit.phi,
        digits=2,
    )


def _fit_section(fit: EFAResult) -> Section | None:
    f = fit.fit
    lines: list[Text | Msg] = [
        (
            f"RMSR (typical gap between observed and reproduced correlations) = {_f2(f['rmsr'])}; corrected for "
            f"degrees of freedom = {_f2(f['crms'])}. Fit based on off-diagonal values = {_f2(f['fit_off'])}.",
            f"RMSR (selisih khas antara korelasi amatan dan hasil model) = {_f2(f['rmsr'])}; dikoreksi derajat "
            f"bebas = {_f2(f['crms'])}. Kecocokan berdasarkan nilai di luar diagonal = {_f2(f['fit_off'])}.",
        )
    ]
    if fit.n_obs is not None and f["dof"] > 0:
        lines.append(
            (
                f"Likelihood chi-square({f['dof']:.0f}) = {format_number(f['chi_square'], 2)}, {_p_text(f['p_value'])}; "
                f"empirical chi-square = {format_number(f['empirical_chi_square'], 2)}, {_p_text(f['empirical_p'])}. "
                "With many people the chi-square is almost always significant, so it is not a pass/fail test here.",
                f"Chi-square likelihood({f['dof']:.0f}) = {format_number(f['chi_square'], 2)}, {_p_text(f['p_value'])}; "
                f"chi-square empiris = {format_number(f['empirical_chi_square'], 2)}, {_p_text(f['empirical_p'])}. "
                "Dengan banyak responden chi-square hampir selalu signifikan, jadi di sini bukan uji lulus/gagal.",
            )
        )
        lines.append(
            (
                f"TLI (Tucker-Lewis index) = {_f3(f['tli'])}; RMSEA = {_f3(f['rmsea'])}, 90% CI {_f3(f['rmsea_lower'])} "
                f"to {_f3(f['rmsea_upper'])}; BIC = {format_number(f['bic'], 2)} (lower is better when comparing "
                "numbers of factors).",
                f"TLI (Tucker-Lewis index) = {_f3(f['tli'])}; RMSEA = {_f3(f['rmsea'])}, CI 90% {_f3(f['rmsea_lower'])} "
                f"sampai {_f3(f['rmsea_upper'])}; BIC = {format_number(f['bic'], 2)} (makin kecil makin baik saat "
                "membandingkan jumlah faktor).",
            )
        )
    elif fit.n_obs is None:
        lines.append(
            (
                "Chi-square, TLI, RMSEA and BIC need the number of people (n_obs).",
                "Chi-square, TLI, RMSEA dan BIC membutuhkan jumlah responden (n_obs).",
            )
        )
    else:
        lines.append(
            (
                "The model has no degrees of freedom left, so chi-square, TLI, RMSEA and BIC cannot be computed.",
                "Model tidak menyisakan derajat bebas, sehingga chi-square, TLI, RMSEA dan BIC tidak bisa dihitung.",
            )
        )
    return Section(
        title=(
            "Fit (how well the factors reproduce the correlations)",
            "Kecocokan (seberapa baik faktor mereproduksi korelasi)",
        ),
        lines=lines,
    )


def _reliability_section(fit: EFAResult) -> Section:
    rel = fit.reliability
    lines: list[Text | Msg] = [
        (
            f"Each factor's items are those whose largest loading is on it and at least {fit.cut:g}. alpha_raw uses the "
            "answers as they are; alpha_std uses the correlations (standardised items). Items with negative loadings "
            "are reversed first.",
            f"Item setiap faktor adalah item yang loading terbesarnya pada faktor itu dan minimal {fit.cut:g}. "
            "alpha_raw memakai jawaban apa adanya; alpha_std memakai korelasi (item distandardisasi). Item dengan "
            "loading negatif dibalik dulu.",
        )
    ]
    tab = rel[["n_items", "alpha_raw", "alpha_std", "reversed"]].rename_axis(None)
    return Section(
        title=(
            "Reliability of each factor (Cronbach's alpha)",
            "Reliabilitas tiap faktor (Cronbach's alpha)",
        ),
        lines=lines,
        table=tab,
        table_id_columns={"n_items": "jumlah_item", "reversed": "dibalik"},
        digits=3,
    )


def _scores_section(fit: EFAResult) -> Section:
    lines: list[Text | Msg] = []
    if fit.scores is not None and fit.score_method is not None:
        nm = _SCORE_NAMES[fit.score_method]
        lines.append(
            (
                f"Factor scores for each person were computed with the {nm[0]} method (fit.scores).",
                f"Skor faktor tiap responden dihitung dengan metode {nm[1]} (fit.scores).",
            )
        )
        nmiss = int(fit.scores.iloc[:, 0].isna().sum())
        if nmiss:
            lines.append(
                (
                    f"{nmiss} people have no score because they skipped at least one item.",
                    f"{nmiss} responden tidak memiliki skor karena melewatkan minimal satu item.",
                )
            )
    else:
        lines.append(
            (
                "No factor scores were computed (scores=None, or only a correlation matrix was given).",
                "Skor faktor tidak dihitung (scores=None, atau hanya matriks korelasi yang diberikan).",
            )
        )
    lowest = fit.score_adequacy["correlation_of_scores"].idxmin()
    lines.append(
        (
            "How well regression scores can track each factor: a correlation of .80 or more is good, and the minimum "
            f"correlation of possible scores should be above 0 (Grice, 2001). Lowest: {lowest} "
            f"({_f2(float(fit.score_adequacy.loc[lowest, 'correlation_of_scores']))}).",
            "Seberapa baik skor regresi mengikuti tiap faktor: korelasi .80 atau lebih tergolong baik, dan korelasi "
            f"minimum skor yang mungkin sebaiknya di atas 0 (Grice, 2001). Terendah: {lowest} "
            f"({_f2(float(fit.score_adequacy.loc[lowest, 'correlation_of_scores']))}).",
        )
    )
    return Section(
        title=("Factor scores", "Skor faktor"),
        lines=lines,
        table=fit.score_adequacy,
        table_id_columns={
            "correlation_of_scores": "korelasi_skor",
            "multiple_R2": "R2_ganda",
            "minimum_correlation": "korelasi_minimum",
        },
    )


def _build_report(fit: EFAResult, checks: bool = True) -> MethodReport:
    rot = _ROTATION_NAMES.get(fit.rotation, (fit.rotation, fit.rotation))
    meth = _METHOD_NAMES[fit.method]
    n_text = f"N = {fit.n_obs}" if fit.n_obs is not None else "N unknown"
    n_text_id = f"N = {fit.n_obs}" if fit.n_obs is not None else "N tidak diketahui"
    method: Text = (
        f"Exploratory factor analysis: {fit.n_factors} factor(s), {meth[0]} extraction, {rot[0]} rotation, "
        f"{len(fit.variables)} items, {n_text}",
        f"Analisis faktor eksploratori: {fit.n_factors} faktor, ekstraksi {meth[1]}, rotasi {rot[1]}, "
        f"{len(fit.variables)} item, {n_text_id}",
    )
    about: Text = (
        "Exploratory factor analysis (EFA) looks for a few hidden factors that explain why some items move "
        "together. Each factor is read from the items that load strongly on it. Numbers match R psych::fa.",
        "Analisis faktor eksploratori (EFA) mencari beberapa faktor tersembunyi yang menjelaskan mengapa sebagian "
        "item bergerak bersama. Setiap faktor dibaca dari item-item yang loading-nya kuat pada faktor itu. Angkanya "
        "sama dengan R psych::fa.",
    )
    sections = [
        _suitability_section(fit),
        _nfactors_section(fit),
        _loadings_section(fit),
        _variance_section(fit),
    ]
    ph = _phi_section(fit)
    if ph is not None:
        sections.append(ph)
    fs = _fit_section(fit)
    if fs is not None:
        sections.append(fs)
    sections += [_reliability_section(fit), _scores_section(fit)]
    if fit.notes:
        sections.append(Section(title=("Notes", "Catatan"), lines=list(fit.notes)))
    tables: dict[str, pd.DataFrame] = {
        "loadings": fit.loadings,
        "loadings_sorted": fit.loadings_table(),
        "structure": fit.structure,
        "communalities": pd.DataFrame(
            {"h2": fit.communalities, "u2": fit.uniquenesses, "com": fit.complexity}
        ),
        "variance": fit.variance,
        "fit": fit.fit_table(),
        "reliability": fit.reliability,
        "score_adequacy": fit.score_adequacy,
        "msa": pd.DataFrame({"MSA": fit.msa}),
        "eigenvalues": fit.scree_table(),
        "map": fit.map.table,
    }
    if fit.phi is not None:
        tables["phi"] = fit.phi
    return MethodReport(
        title="Checks for the exploratory factor analysis",
        title_id="Pemeriksaan analisis faktor eksploratori",
        results=list(fit.checks) if checks else [],
        notes=[],
        method=method,
        about=about,
        sections=sections,
        tables=tables,
        fitted=fit,
    )


def _write_up(fit: EFAResult) -> Text:
    meth = _METHOD_NAMES[fit.method]
    rot = fit.rotation
    p = len(fit.variables)
    en = [
        f"An exploratory factor analysis with {meth[0]} extraction and {rot} rotation was run on the {p} items"
        + (f" (N = {fit.n_obs})." if fit.n_obs is not None else ".")
    ]
    id_ = [
        f"Analisis faktor eksploratori dengan ekstraksi {meth[1]} dan rotasi {rot} dilakukan pada {p} item"
        + (f" (N = {fit.n_obs})." if fit.n_obs is not None else ".")
    ]
    b = fit.bartlett
    kmo_part = f"The Kaiser-Meyer-Olkin measure was {_f2(fit.kmo_value)}"
    kmo_part_id = f"Nilai Kaiser-Meyer-Olkin sebesar {_f2(fit.kmo_value)}"
    if np.isfinite(b["chisq"]):
        sig = b["p_value"] < 0.05
        en.append(
            kmo_part
            + f" and Bartlett's test of sphericity was {'significant' if sig else 'not significant'}, "
            f"chi-square({b['df']:.0f}) = {format_number(b['chisq'], 2)}, {_p_text(b['p_value'])}."
        )
        id_.append(
            kmo_part_id + f" dan uji sferisitas Bartlett {'signifikan' if sig else 'tidak signifikan'}, "
            f"chi-square({b['df']:.0f}) = {format_number(b['chisq'], 2)}, {_p_text(b['p_value'])}."
        )
    else:
        en.append(kmo_part + ".")
        id_.append(kmo_part_id + ".")
    kaiser = int((fit.eigenvalues > 1).sum())
    if fit.parallel is not None:
        en.append(
            f"Parallel analysis suggested {fit.parallel.n_factors} factor(s), the Kaiser criterion {kaiser} and "
            f"Velicer's MAP test {fit.map.n_factors}; {fit.n_factors} factor(s) were retained."
        )
        id_.append(
            f"Analisis paralel menyarankan {fit.parallel.n_factors} faktor, kriteria Kaiser {kaiser} dan uji MAP "
            f"Velicer {fit.map.n_factors}; {fit.n_factors} faktor dipertahankan."
        )
    else:
        en.append(
            f"The Kaiser criterion suggested {kaiser} factor(s) and Velicer's MAP test {fit.map.n_factors}; {fit.n_factors} were retained."
        )
        id_.append(
            f"Kriteria Kaiser menyarankan {kaiser} faktor dan uji MAP Velicer {fit.map.n_factors}; {fit.n_factors} faktor dipertahankan."
        )
    total = (
        float(fit.variance.loc["Cumulative Var"].iloc[-1])
        if fit.n_factors > 1
        else float(fit.variance.loc["Proportion Var"].iloc[0])
    )
    en.append(f"Together the factors explained {total * 100:.1f}% of the variance.")
    id_.append(f"Secara bersama-sama faktor-faktor tersebut menjelaskan {total * 100:.1f}% varians.")
    if fit.phi is not None and fit.n_factors > 1:
        off = np.abs(fit.phi.to_numpy()[~np.eye(fit.n_factors, dtype=bool)])
        en.append(
            f"Factor correlations ranged from {_f2(float(off.min()))} to {_f2(float(off.max()))} in absolute value."
        )
        id_.append(
            f"Korelasi antarfaktor berkisar antara {_f2(float(off.min()))} dan {_f2(float(off.max()))} (nilai mutlak)."
        )
    f = fit.fit
    if fit.n_obs is not None and f["dof"] > 0:
        en.append(
            f"Fit: RMSR = {_f2(f['rmsr'])}, TLI = {_f3(f['tli'])}, RMSEA = {_f3(f['rmsea'])} "
            f"(90% CI [{_f3(f['rmsea_lower'])}, {_f3(f['rmsea_upper'])}])."
        )
        id_.append(
            f"Kecocokan: RMSR = {_f2(f['rmsr'])}, TLI = {_f3(f['tli'])}, RMSEA = {_f3(f['rmsea'])} "
            f"(CI 90% [{_f3(f['rmsea_lower'])}; {_f3(f['rmsea_upper'])}])."
        )
    rel = fit.reliability.dropna(subset=["alpha_std"])
    if not rel.empty:
        col = "alpha_raw" if rel["alpha_raw"].notna().all() else "alpha_std"
        en.append("Cronbach's alpha was " + ", ".join(f"{_f2(v)} ({k})" for k, v in rel[col].items()) + ".")
        id_.append(
            "Cronbach's alpha sebesar " + ", ".join(f"{_f2(v)} ({k})" for k, v in rel[col].items()) + "."
        )
    en.append("Analyses used plainmetrics, which reproduces R psych::fa (Revelle, 2024).")
    id_.append("Analisis menggunakan plainmetrics, yang mereproduksi R psych::fa (Revelle, 2024).")
    return " ".join(en), " ".join(id_)


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------


def _scree_axes(table: pd.DataFrame, ax: Any = None, quantile: float | None = None) -> Any:
    plt = _require_matplotlib()
    if ax is None:
        _fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.asarray(table.index, dtype=float)
    ax.plot(x, table["pc_observed"], "o-", color="#1d4ed8", label="Components, observed")
    if "fa_observed" in table:
        ax.plot(x, table["fa_observed"], "^-", color="#047857", label="Factors, observed")
    q = f"{quantile:.0%}" if quantile else ""
    if "pc_sim_q" in table:
        ax.plot(
            x, table["pc_sim_q"], "--", color="#1d4ed8", alpha=0.7, label=f"Components, random data ({q})"
        )
    if "fa_sim_q" in table:
        ax.plot(x, table["fa_sim_q"], "--", color="#047857", alpha=0.7, label=f"Factors, random data ({q})")
    ax.axhline(1.0, color="#9ca3af", lw=1, ls=":", label="Kaiser rule (eigenvalue 1)")
    ax.set_xlabel("Factor / component number")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("Scree plot with parallel analysis", loc="left", fontsize=10)
    ax.legend(fontsize=8)
    return ax


def _loadings_axes(fit: EFAResult, ax: Any = None) -> Any:
    plt = _require_matplotlib()
    order = fit._sorted_items()
    tab = fit.loadings.loc[order]
    if ax is None:
        _fig, ax = plt.subplots(figsize=(1.2 * fit.n_factors + 3, 0.28 * len(order) + 1.5))
    im = ax.imshow(tab.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(fit.n_factors))
    ax.set_xticklabels(fit.factor_names)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    for i in range(len(order)):
        for j in range(fit.n_factors):
            v = float(tab.iloc[i, j])
            if abs(v) >= fit.cut:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.6 else "black",
                )
    ax.figure.colorbar(im, ax=ax, label="Loading")
    ax.set_title("Factor loadings", loc="left", fontsize=10)
    return ax


# ---------------------------------------------------------------------------------------------------
# Advice
# ---------------------------------------------------------------------------------------------------


_FALLBACK_SOURCES: dict[str, list[str]] = {
    "efa_fit": ["hu_bentler1999", "browne_cudeck1993"],
    "efa_alpha": ["nunnally1978", "cronbach1951", "hair"],
    "efa_sample_size": ["maccallum1999", "hair"],
    "efa_kmo": ["kaiser1974"],
    "efa_bartlett": ["bartlett1950"],
    "efa_cross_loadings": ["howard2016", "tabachnick2019"],
    "efa_parallel": ["horn1965", "hayton2004"],
    "efa_map": ["velicer1976"],
}


def advise_efa(results: list[Any], ctx: Any) -> Any:
    """Weigh the EFA checks and offer options for the most pressing dilemma."""
    from ._advice_core import Decision
    from .advisor import _opt, _status

    by = {r.key: r for r in results}
    nf_check = by.get("efa_n_factors")
    k_fit = int(nf_check.details.get("n_factors", 2)) if nf_check is not None else 2
    status = _status(results)
    if status is None:
        return None
    flagged = [r for r in results if r.problem is True]
    unclear = [r for r in results if r.problem is None]
    others: list[Msg] = []
    for r in flagged + unclear:
        others.append(
            Msg(
                "{name}: {verdict}",
                "{name}: {verdict}",
                name=Msg(r.name("en"), r.name("id")),
                verdict=Msg(r.text("verdict", "en"), r.text("verdict", "id")),
            )
        )

    def decision(
        title: Text,
        situation: Text,
        why: Text,
        nxt: Text,
        options: list[Any],
        rec: str | None,
        sources: list[str],
        focus: list[str],
    ) -> Any:
        rest = [m for m, r in zip(others, flagged + unclear, strict=True) if r.key not in focus]
        return Decision(
            issue="efa",
            status=status,
            results=results,
            options=options,
            recommended=rec,
            situation_msg=Msg(*situation),
            why_msg=Msg(*why),
            next_msg=Msg(*nxt),
            sources=sources,
            links=rest[:4],
            title_msg=Msg(*title),
        )

    suit = [by[k] for k in ("efa_kmo", "efa_bartlett", "efa_msa") if k in by and by[k].problem is True]
    if suit:
        bart_bad = "efa_bartlett" in by and by["efa_bartlett"].problem is True
        return decision(
            (
                "Exploratory factor analysis: suitability of the items",
                "Analisis faktor eksploratori: kelayakan item",
            ),
            (
                "The suitability checks (KMO, item MSA or Bartlett's test) say the items do not share enough for a "
                "trustworthy factor analysis.",
                "Pemeriksaan kelayakan (KMO, MSA item atau uji Bartlett) menunjukkan item-item tidak cukup berbagi "
                "informasi untuk analisis faktor yang dapat dipercaya.",
            ),
            (
                "Bartlett's test cannot rule out that every correlation is zero, so any factors found here may be "
                "noise; dropping items will not create shared variation (Bartlett, 1950; Hair et al., 2019).",
                "Uji Bartlett tidak bisa menolak kemungkinan semua korelasi bernilai nol, jadi faktor yang ditemukan "
                "di sini bisa jadi hanya derau; membuang item tidak akan menciptakan variasi bersama (Bartlett, "
                "1950; Hair et al., 2019).",
            )
            if bart_bad
            else (
                "Dropping items with an MSA below .50 often fixes the problem without changing the meaning of the "
                "scale (Kaiser, 1974; Hair et al., 2019).",
                "Membuang item dengan MSA di bawah .50 sering menyelesaikan masalah tanpa mengubah makna skala "
                "(Kaiser, 1974; Hair et al., 2019).",
            ),
            (
                "Check the coding first (reverse-scored items, missing-value codes such as 99); if the items still "
                "do not correlate, do not report factors.",
                "Periksa pengodean dulu (item yang harus dibalik, kode data kosong seperti 99); bila item tetap tidak "
                "berkorelasi, jangan laporkan faktor.",
            )
            if bart_bad
            else (
                "Run pm.kmo(data) and drop the lowest-MSA item first; then fit the EFA again.",
                "Jalankan pm.kmo(data) dan buang dulu item dengan MSA terendah; lalu jalankan EFA lagi.",
            ),
            [
                _opt(
                    "A",
                    ("Drop the items with low MSA", "Buang item dengan MSA rendah"),
                    ("a few items have an MSA below .50.", "beberapa item memiliki MSA di bawah .50."),
                    (
                        "A cleaner set of items that share enough to factor.",
                        "Kumpulan item yang lebih bersih dan cukup berbagi untuk difaktorkan.",
                    ),
                    (
                        "The scale loses some content; say which items were dropped and why.",
                        "Skala kehilangan sebagian isi; sebutkan item yang dibuang dan alasannya.",
                    ),
                    code="pm.kmo(data)  # then pm.efa(data.drop(columns=['item']))",
                    writeup=(
                        "Items with a measure of sampling adequacy below .50 were removed before factoring (Kaiser, 1974).",
                        "Item dengan measure of sampling adequacy di bawah .50 dibuang sebelum analisis faktor (Kaiser, 1974).",
                    ),
                ),
                _opt(
                    "B",
                    ("Check coding and collect more data", "Periksa pengodean dan kumpulkan data lagi"),
                    (
                        "the whole set is weak or the sample is small.",
                        "seluruh item lemah atau sampelnya kecil.",
                    ),
                    (
                        "Keeps every item and may reveal coding errors (for example unreversed items).",
                        "Semua item dipertahankan dan dapat mengungkap kesalahan pengodean (misalnya item yang belum dibalik).",
                    ),
                    ("Takes time; the analysis waits.", "Butuh waktu; analisis harus menunggu."),
                ),
                _opt(
                    "C",
                    ("Do not factor these items", "Jangan memfaktorkan item-item ini"),
                    (
                        "Bartlett's test is not significant: the items are basically unrelated.",
                        "uji Bartlett tidak signifikan: item-item pada dasarnya tidak berkaitan.",
                    ),
                    (
                        "Avoids reporting factors that are not there.",
                        "Menghindari pelaporan faktor yang sebenarnya tidak ada.",
                    ),
                    (
                        "You need another way to summarise the items, such as reporting them one by one.",
                        "Anda perlu cara lain untuk merangkum item, misalnya melaporkannya satu per satu.",
                    ),
                ),
            ],
            "C" if bart_bad else "A",
            ["kaiser1974", "bartlett1950", "hair"],
            ["efa_kmo", "efa_bartlett", "efa_msa"],
        )
    if ("efa_heywood" in by and by["efa_heywood"].problem) or (
        "efa_convergence" in by and by["efa_convergence"].problem
    ):
        return decision(
            (
                "Exploratory factor analysis: an improper solution",
                "Analisis faktor eksploratori: solusi yang tidak layak",
            ),
            (
                "The solution has a Heywood case (a communality of 1 or more) or did not converge, so it cannot be "
                "reported as it is.",
                "Solusi memiliki kasus Heywood (komunalitas 1 atau lebih) atau tidak konvergen, sehingga tidak bisa "
                "dilaporkan apa adanya.",
            ),
            (
                "Improper solutions usually mean too many factors for the data or a near-duplicate item; one factor "
                "fewer is the usual first fix (Fabrigar et al., 1999).",
                "Solusi yang tidak layak biasanya berarti faktor terlalu banyak untuk data atau ada item yang hampir "
                "kembar; satu faktor lebih sedikit adalah perbaikan pertama yang lazim (Fabrigar et al., 1999).",
            ),
            (
                "Refit with one factor fewer and compare.",
                "Jalankan ulang dengan satu faktor lebih sedikit dan bandingkan.",
            ),
            [
                _opt(
                    "A",
                    ("Fit one factor fewer", "Pasang satu faktor lebih sedikit"),
                    (
                        "the extra factor holds only one or two items.",
                        "faktor tambahan hanya berisi satu atau dua item.",
                    )
                    if k_fit > 1
                    else (
                        "more than one factor was fitted (not possible here: only one factor was fitted).",
                        "dipasang lebih dari satu faktor (tidak mungkin di sini: hanya satu faktor yang dipasang).",
                    ),
                    ("A proper, simpler solution.", "Solusi yang layak dan lebih sederhana."),
                    (
                        "You may lose a small but real factor.",
                        "Anda mungkin kehilangan faktor kecil yang nyata.",
                    ),
                    code=f"pm.efa(data, n_factors={max(k_fit - 1, 1)})",
                ),
                _opt(
                    "B",
                    ("Drop or merge the offending item", "Buang atau gabungkan item bermasalah"),
                    ("one item nearly duplicates another.", "satu item hampir sama dengan item lain."),
                    ("Keeps the number of factors.", "Jumlah faktor tetap."),
                    ("The scale loses an item.", "Skala kehilangan satu item."),
                ),
                _opt(
                    "C",
                    ("Switch to minimum residual extraction", "Beralih ke ekstraksi minimum residual"),
                    ("the problem appeared with method='ml'.", "masalah muncul dengan method='ml'."),
                    (
                        "minres is more forgiving with small samples.",
                        "minres lebih toleran pada sampel kecil.",
                    ),
                    (
                        "Loses the maximum likelihood fit tests.",
                        "Kehilangan uji kecocokan maximum likelihood.",
                    ),
                    code="pm.efa(data, method='minres')",
                ),
            ],
            "A" if k_fit > 1 else "B",
            ["fabrigar1999", "revelle_psych"],
            ["efa_heywood", "efa_convergence"],
        )
    nf = by.get("efa_n_factors")
    if nf is not None and nf.problem is None:
        d = nf.details
        sug = sorted({x for x in (d.get("parallel"), d.get("kaiser"), d.get("map")) if x is not None})
        pa = d.get("parallel")
        return decision(
            (
                "Exploratory factor analysis: number of factors",
                "Analisis faktor eksploratori: jumlah faktor",
            ),
            (
                f"The rules for the number of factors disagree: parallel analysis {pa}, Kaiser {d.get('kaiser')}, "
                f"MAP {d.get('map')}; you fitted {d.get('n_factors')}.",
                f"Aturan jumlah faktor tidak sepakat: analisis paralel {pa}, Kaiser {d.get('kaiser')}, MAP "
                f"{d.get('map')}; Anda memasang {d.get('n_factors')}.",
            ),
            (
                "Parallel analysis is the most accurate single rule, and the Kaiser rule is known to keep too many "
                "factors; the best practice is to compare neighbouring solutions and keep the most interpretable one "
                "(Fabrigar et al., 1999; Hayton et al., 2004).",
                "Analisis paralel adalah aturan tunggal yang paling akurat, dan aturan Kaiser dikenal menyimpan "
                "terlalu banyak faktor; praktik terbaik adalah membandingkan solusi di sekitarnya dan memilih yang "
                "paling mudah ditafsirkan (Fabrigar et al., 1999; Hayton et al., 2004).",
            ),
            (
                "Fit each suggested number, read the loadings, and report which rules you used and why you chose.",
                "Jalankan setiap jumlah yang disarankan, baca loading-nya, dan laporkan aturan yang dipakai serta "
                "alasan pilihan Anda.",
            ),
            [
                _opt(
                    "A",
                    ("Follow parallel analysis", "Ikuti analisis paralel"),
                    (
                        "the parallel-analysis factors are interpretable.",
                        "faktor hasil analisis paralel dapat ditafsirkan.",
                    ),
                    (
                        "The most defensible rule in the literature.",
                        "Aturan yang paling dapat dipertanggungjawabkan dalam literatur.",
                    ),
                    (
                        "It can still over- or under-extract by one with very large or small samples.",
                        "Masih bisa kelebihan atau kekurangan satu faktor pada sampel yang sangat besar atau kecil.",
                    ),
                    code=f"pm.efa(data, n_factors={pa})" if pa else "pm.efa(data)",
                    writeup=(
                        "The number of factors was chosen by parallel analysis (Horn, 1965).",
                        "Jumlah faktor ditentukan dengan analisis paralel (Horn, 1965).",
                    ),
                ),
                _opt(
                    "B",
                    (
                        "Compare neighbouring solutions and keep the clearest",
                        "Bandingkan solusi di sekitarnya dan pilih yang paling jelas",
                    ),
                    (
                        "the rules differ by one or two factors.",
                        "aturan-aturan berbeda satu atau dua faktor.",
                    ),
                    (
                        "A choice grounded in both statistics and meaning.",
                        "Pilihan yang berdasar pada statistik sekaligus makna.",
                    ),
                    (
                        "More work, and the choice involves judgement you must explain.",
                        "Lebih banyak kerja, dan pilihannya melibatkan penilaian yang harus Anda jelaskan.",
                    ),
                    code="; ".join(f"pm.efa(data, n_factors={k})" for k in sug),
                    writeup=(
                        "Solutions with "
                        + ", ".join(str(k) for k in sug)
                        + " factors were compared and the most interpretable was retained.",
                        "Solusi dengan "
                        + ", ".join(str(k) for k in sug)
                        + " faktor dibandingkan dan yang paling mudah ditafsirkan dipertahankan.",
                    ),
                ),
                _opt(
                    "C",
                    (
                        "Follow the Kaiser rule (eigenvalues above 1)",
                        "Ikuti aturan Kaiser (eigenvalue di atas 1)",
                    ),
                    ("a supervisor or journal insists on it.", "pembimbing atau jurnal mengharuskannya."),
                    ("Familiar and simple.", "Dikenal luas dan sederhana."),
                    (
                        "Often keeps too many factors (Fabrigar et al., 1999).",
                        "Sering menyimpan terlalu banyak faktor (Fabrigar et al., 1999).",
                    ),
                    code=f"pm.efa(data, n_factors={d.get('kaiser')})",
                ),
            ],
            "B" if len(sug) > 1 else "A",
            ["horn1965", "kaiser1960", "velicer1976", "fabrigar1999", "hayton2004"],
            ["efa_n_factors"],
        )
    item_keys = ("efa_cross_loadings", "efa_weak_items", "efa_few_items")
    if any(k in by and by[k].problem is True for k in item_keys):
        return decision(
            ("Exploratory factor analysis: problem items", "Analisis faktor eksploratori: item bermasalah"),
            (
                "Some items are weak, cross-load on two factors, or leave a factor with fewer than three items.",
                "Sebagian item lemah, cross-loading pada dua faktor, atau membuat sebuah faktor berisi kurang dari "
                "tiga item.",
            ),
            (
                "Removing one item at a time and refitting keeps the structure clean, but every dropped item narrows "
                "the content; items essential to the meaning can be kept and reported (Costello & Osborne, 2005; "
                "Tabachnick & Fidell, 2019).",
                "Membuang satu item demi satu lalu menjalankan ulang menjaga struktur tetap bersih, tetapi setiap "
                "item yang dibuang mempersempit isi; item yang penting bagi makna boleh dipertahankan dan dilaporkan "
                "(Costello & Osborne, 2005; Tabachnick & Fidell, 2019).",
            ),
            (
                "Start with the weakest or most cross-loading item, refit, and repeat; stop as soon as the structure is clear.",
                "Mulailah dari item paling lemah atau paling cross-loading, jalankan ulang, dan ulangi; berhenti "
                "begitu strukturnya jelas.",
            ),
            [
                _opt(
                    "A",
                    ("Drop the problem items one at a time", "Buang item bermasalah satu per satu"),
                    (
                        "the items are not central to what the scale should measure.",
                        "item tersebut bukan inti dari apa yang ingin diukur skala.",
                    ),
                    (
                        "Clearer factors and cleaner scale scores.",
                        "Faktor lebih jelas dan skor skala lebih bersih.",
                    ),
                    (
                        "Narrower content; results may not match the original scale.",
                        "Isi lebih sempit; hasil mungkin tidak sama dengan skala aslinya.",
                    ),
                    code=f"pm.efa(data.drop(columns=['item']), n_factors={k_fit})",
                    writeup=(
                        "Items that were weak or cross-loaded were removed one at a time and the analysis was repeated.",
                        "Item yang lemah atau cross-loading dibuang satu per satu dan analisis diulang.",
                    ),
                ),
                _opt(
                    "B",
                    (
                        "Keep them for content validity and report",
                        "Pertahankan demi validitas isi dan laporkan",
                    ),
                    (
                        "the item is essential to the meaning of the factor or the scale is an established one.",
                        "item itu penting bagi makna faktor atau skalanya sudah baku.",
                    ),
                    (
                        "The scale stays complete and comparable with other studies.",
                        "Skala tetap lengkap dan sebanding dengan penelitian lain.",
                    ),
                    (
                        "Factors overlap and scale scores are less pure.",
                        "Faktor tumpang tindih dan skor skala kurang murni.",
                    ),
                ),
                _opt(
                    "C",
                    ("Try a different number of factors", "Coba jumlah faktor yang berbeda"),
                    (
                        "several problems sit on the same factor or a factor has only one or two items.",
                        "beberapa masalah berada pada faktor yang sama atau sebuah faktor hanya berisi satu atau dua item.",
                    ),
                    ("May fix many items at once.", "Bisa memperbaiki banyak item sekaligus."),
                    ("The new solution must be checked again.", "Solusi baru harus diperiksa lagi."),
                    code=f"pm.efa(data, n_factors={max(k_fit - 1, 1)})",
                ),
            ],
            "C" if ("efa_few_items" in by and by["efa_few_items"].problem) else None,
            ["costello2005", "tabachnick2019", "howard2016", "child2006", "hair"],
            list(item_keys),
        )
    rotr = by.get("efa_rotation")
    if rotr is not None and rotr.problem is True:
        return decision(
            (
                "Exploratory factor analysis: orthogonal or oblique rotation",
                "Analisis faktor eksploratori: rotasi ortogonal atau oblik",
            ),
            (
                "The factors were kept uncorrelated (or not rotated), but they appear to be related.",
                "Faktor dibuat tidak berkorelasi (atau tidak dirotasi), padahal tampaknya saling berkaitan.",
            ),
            (
                "In the social sciences factors are usually related; an oblique rotation shows that and gives cleaner "
                "loadings, while an orthogonal one is simpler only when correlations are below .32 (Fabrigar et al., "
                "1999; Tabachnick & Fidell, 2019).",
                "Dalam ilmu sosial faktor biasanya saling berkaitan; rotasi oblik memperlihatkannya dan memberi loading "
                "yang lebih bersih, sedangkan rotasi ortogonal lebih sederhana hanya bila korelasi di bawah .32 "
                "(Fabrigar et al., 1999; Tabachnick & Fidell, 2019).",
            ),
            ("Refit with rotation='oblimin'.", "Jalankan ulang dengan rotation='oblimin'."),
            [
                _opt(
                    "A",
                    ("Use an oblique rotation (oblimin)", "Gunakan rotasi oblik (oblimin)"),
                    (
                        "factor correlations reach .32 or more.",
                        "korelasi antarfaktor mencapai .32 atau lebih.",
                    ),
                    (
                        "Honest about related factors; cleaner loadings.",
                        "Jujur terhadap faktor yang berkaitan; loading lebih bersih.",
                    ),
                    (
                        "You report pattern and structure loadings and a factor correlation table.",
                        "Anda melaporkan pattern dan structure loading serta tabel korelasi antarfaktor.",
                    ),
                    code="pm.efa(data, rotation='oblimin')",
                    writeup=(
                        "An oblique (oblimin) rotation was used because the factors were correlated.",
                        "Rotasi oblik (oblimin) dipakai karena faktor-faktornya berkorelasi.",
                    ),
                ),
                _opt(
                    "B",
                    ("Keep the orthogonal rotation (varimax)", "Pertahankan rotasi ortogonal (varimax)"),
                    (
                        "theory says the factors are independent, or you need uncorrelated scores.",
                        "teori menyatakan faktor independen, atau Anda membutuhkan skor yang tidak berkorelasi.",
                    ),
                    ("One loading table, easy to report.", "Satu tabel loading, mudah dilaporkan."),
                    (
                        "Hides real links between factors and can blur loadings.",
                        "Menyembunyikan kaitan nyata antarfaktor dan bisa mengaburkan loading.",
                    ),
                    code="pm.efa(data, rotation='varimax')",
                ),
            ],
            "A",
            ["fabrigar1999", "tabachnick2019"],
            ["efa_rotation"],
        )
    if flagged or unclear:
        first = (flagged + unclear)[0]
        return decision(
            ("Exploratory factor analysis: worth a look", "Analisis faktor eksploratori: perlu dilihat"),
            (first.text("verdict", "en"), first.text("verdict", "id")),
            (first.text("meaning", "en"), first.text("meaning", "id")),
            (first.text("next_step", "en"), first.text("next_step", "id")),
            [
                _opt(
                    "A",
                    ("Follow the check's next step", "Ikuti langkah berikutnya dari pemeriksaan"),
                    ("the issue matters for your conclusions.", "masalah itu penting bagi kesimpulan Anda."),
                    ("Addresses the issue directly.", "Menangani masalah secara langsung."),
                    ("Some extra work.", "Sedikit kerja tambahan."),
                ),
                _opt(
                    "B",
                    ("Report it as a limitation", "Laporkan sebagai keterbatasan"),
                    (
                        "the issue is minor or cannot be fixed now.",
                        "masalahnya kecil atau tidak bisa diperbaiki sekarang.",
                    ),
                    ("Transparent, no change to the analysis.", "Transparan, tanpa mengubah analisis."),
                    (
                        "Readers may trust the result a little less.",
                        "Pembaca mungkin sedikit kurang percaya pada hasilnya.",
                    ),
                ),
            ],
            None,
            _FALLBACK_SOURCES.get(first.key, ["revelle_psych"]),
            [first.key],
        )
    return None  # pragma: no cover - status is not None only when something is flagged or unclear
