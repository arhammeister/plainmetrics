"""Advice for conjoint analyses: the real choices a student faces after the checks.

Registered with :func:`plainmetrics.advise` by :mod:`plainmetrics.conjoint`.
"""

from __future__ import annotations

from typing import Any

from ._advice_core import Decision, Msg
from ._result import Result

KEYS = [
    "conjoint_df",
    "conjoint_fit",
    "conjoint_heterogeneity",
    "conjoint_reversals",
    "conjoint_balance",
    "conjoint_levels",
    "conjoint_dominance",
    "conjoint_holdout",
    "conjoint_design",
    "conjoint_cbc_sample",
    "conjoint_cbc_fit",
    "conjoint_cbc_price",
    "conjoint_cbc_reversals",
    "conjoint_cbc_balance",
    "conjoint_cbc_levels",
    "conjoint_cbc_dominance",
    "conjoint_cbc_holdout",
]

#: Which issue is weighed first when several are flagged.
PRIORITY = [
    "conjoint_cbc_fit",
    "conjoint_df",
    "conjoint_design",
    "conjoint_fit",
    "conjoint_heterogeneity",
    "conjoint_cbc_price",
    "conjoint_reversals",
    "conjoint_cbc_reversals",
    "conjoint_cbc_sample",
    "conjoint_holdout",
    "conjoint_cbc_holdout",
    "conjoint_dominance",
    "conjoint_cbc_dominance",
    "conjoint_balance",
    "conjoint_cbc_balance",
    "conjoint_levels",
    "conjoint_cbc_levels",
]

T = tuple[str, str]


def _o(letter: str, label: T, when: T, gains: T, costs: T, code: str, writeup: T) -> Any:
    from .advisor import _opt

    return _opt(letter, label, when, gains, costs, code=code, writeup=writeup)


def _plan(key: str, r: Result) -> tuple[list[Any], str | None, T, T, list[str]]:
    """Options, recommended letter, why, next step and sources for one flagged check."""
    if key == "conjoint_df":
        return (
            [
                _o(
                    "A",
                    ("Report the whole-sample results", "Laporkan hasil seluruh sampel"),
                    ("The data are already collected.", "Data sudah terkumpul."),
                    (
                        "Part-worths that pool everyone's ratings are stable.",
                        "Part-worth gabungan semua orang stabil.",
                    ),
                    ("Differences between people stay hidden.", "Perbedaan antarorang tetap tersembunyi."),
                    "fit.partworths; fit.importance['aggregate']",
                    (
                        "Because there were few profiles for the number of parameters, results are reported for the "
                        "whole sample.",
                        "Karena jumlah profil sedikit dibanding jumlah parameter, hasil dilaporkan untuk seluruh sampel.",
                    ),
                ),
                _o(
                    "B",
                    (
                        "Add profiles or cut levels in a new round",
                        "Tambah profil atau kurangi level pada putaran baru",
                    ),
                    ("You can still collect data.", "Anda masih bisa mengumpulkan data."),
                    ("Reliable part-worths for each person.", "Part-worth per orang yang andal."),
                    (
                        "More work for respondents; a longer survey.",
                        "Tugas responden bertambah; survei lebih panjang.",
                    ),
                    "pm.conjoint_design(attributes, n_profiles=...)",
                    (
                        "The design was extended so that each respondent rated at least 1.5 times as many profiles as "
                        "parameters (Orme, 2010).",
                        "Desain diperluas sehingga setiap responden menilai sedikitnya 1,5 kali lebih banyak profil "
                        "daripada parameter (Orme, 2010).",
                    ),
                ),
                _o(
                    "C",
                    ("Switch to choice-based conjoint", "Beralih ke konjoin berbasis pilihan"),
                    (
                        "You plan a new study with many attributes, or want shares and willingness to pay.",
                        "Anda merencanakan penelitian baru dengan banyak atribut, atau ingin pangsa pasar dan "
                        "kesediaan membayar.",
                    ),
                    (
                        "Choices are closer to real buying and are pooled across people, so each person needs fewer "
                        "tasks.",
                        "Pilihan lebih mirip pembelian nyata dan digabung antarorang, sehingga tiap orang perlu lebih "
                        "sedikit tugas.",
                    ),
                    (
                        "A choice gives less information than a rating; individual part-worths need hierarchical Bayes.",
                        "Satu pilihan memberi informasi lebih sedikit daripada rating; part-worth per orang perlu "
                        "hierarchical Bayes.",
                    ),
                    "pm.choice_conjoint(data, 'chosen', attributes, choice_set='task', respondent='id')",
                    (
                        "A choice-based conjoint design was used (Louviere & Woodworth, 1983).",
                        "Desain konjoin berbasis pilihan digunakan (Louviere & Woodworth, 1983).",
                    ),
                ),
            ],
            "A",
            (
                "The data you have cannot support part-worths for each person, so the safest reading is the "
                "whole-sample one.",
                "Data yang ada tidak cukup untuk part-worth per orang, jadi bacaan yang paling aman adalah hasil "
                "seluruh sampel.",
            ),
            (
                "Report the aggregate results and name the limitation; plan B or C for the next study.",
                "Laporkan hasil agregat dan sebutkan keterbatasannya; rencanakan B atau C untuk penelitian berikutnya.",
            ),
            ["orme2010", "green_srinivasan1990", "louviere_woodworth1983"],
        )
    if key == "conjoint_fit":
        return (
            [
                _o(
                    "A",
                    ("Keep everyone", "Pertahankan semua responden"),
                    (
                        "Few respondents fit poorly, or you cannot tell careless from different.",
                        "Hanya sedikit yang kurang cocok, atau Anda tidak bisa membedakan asal-asalan dari berbeda.",
                    ),
                    (
                        "No data thrown away; no suspicion of cherry-picking.",
                        "Tidak ada data dibuang; tidak dicurigai memilih-milih data.",
                    ),
                    (
                        "Noise from careless answers stays in the averages.",
                        "Gangguan dari jawaban asal-asalan tetap ada di rata-rata.",
                    ),
                    "fit",
                    (
                        "All respondents were kept in the analysis.",
                        "Semua responden dipertahankan dalam analisis.",
                    ),
                ),
                _o(
                    "B",
                    ("Remove the poor-fit respondents", "Keluarkan responden yang kurang cocok"),
                    (
                        "There is outside evidence they were careless (very fast answers, failed attention checks).",
                        "Ada bukti lain bahwa mereka asal-asalan (menjawab sangat cepat, gagal attention check).",
                    ),
                    ("Cleaner part-worths.", "Part-worth lebih bersih."),
                    (
                        "Smaller sample; it can look like cherry-picking if done only for nicer numbers.",
                        "Sampel mengecil; bisa tampak memilih-milih data bila dilakukan hanya demi angka lebih bagus.",
                    ),
                    "fit.without_poor_fit()",
                    (
                        "Respondents whose adjusted R2 was 0 or below, or who gave identical ratings to all profiles, were removed.",
                        "Responden dengan R2 disesuaikan 0 atau kurang, atau yang memberi nilai sama untuk semua profil, dikeluarkan.",
                    ),
                ),
                _o(
                    "C",
                    ("Report both (sensitivity check)", "Laporkan keduanya (uji sensitivitas)"),
                    (
                        "You are not sure, which is most of the time.",
                        "Anda tidak yakin, yang biasanya terjadi.",
                    ),
                    (
                        "Readers see whether the conclusions depend on those people.",
                        "Pembaca melihat apakah kesimpulan bergantung pada orang-orang itu.",
                    ),
                    ("One more table to explain.", "Satu tabel lagi yang perlu dijelaskan."),
                    "fit2 = fit.without_poor_fit(); fit.importance, fit2.importance",
                    (
                        "Results were estimated with and without poorly fitting respondents, and both are reported.",
                        "Hasil diestimasi dengan dan tanpa responden yang kurang cocok, dan keduanya dilaporkan.",
                    ),
                ),
            ],
            "C",
            (
                "Removing people changes the sample, so show that the main results hold either way.",
                "Mengeluarkan responden mengubah sampel, jadi tunjukkan bahwa hasil utama tetap sama.",
            ),
            (
                "Run fit.without_poor_fit() and compare importance and part-worths; adjust the write-up if they differ.",
                "Jalankan fit.without_poor_fit() lalu bandingkan kepentingan dan part-worth; sesuaikan laporan bila berbeda.",
            ),
            ["hair", "orme2010"],
        )
    if key == "conjoint_heterogeneity":
        return (
            [
                _o(
                    "A",
                    ("Report only whole-sample results", "Laporkan hanya hasil seluruh sampel"),
                    (
                        "You need one simple summary, for example for a product decision for everyone.",
                        "Anda perlu satu ringkasan sederhana, misalnya untuk keputusan produk bagi semua orang.",
                    ),
                    ("Simple and stable.", "Sederhana dan stabil."),
                    (
                        "Opposite tastes cancel out; the average person may not exist.",
                        "Selera yang berlawanan saling meniadakan; orang rata-rata mungkin tidak ada.",
                    ),
                    "fit.importance['aggregate']",
                    ("Aggregate part-worths were reported.", "Part-worth agregat dilaporkan."),
                ),
                _o(
                    "B",
                    (
                        "Use individual results and look for segments",
                        "Gunakan hasil per orang dan cari segmen",
                    ),
                    (
                        "People differ clearly (the F test is significant).",
                        "Selera orang jelas berbeda (uji F signifikan).",
                    ),
                    (
                        "Shows groups who want different products; importance averaged per person.",
                        "Menunjukkan kelompok yang menginginkan produk berbeda; kepentingan dirata-ratakan per orang.",
                    ),
                    (
                        "More analysis; segments must be described and named.",
                        "Analisis bertambah; segmen perlu dijelaskan dan diberi nama.",
                    ),
                    "pm.kmeans(fit.individual_partworths.drop(columns='constant'), k=3)",
                    (
                        "Individual part-worths were clustered to find preference segments (Green & Srinivasan, 1990).",
                        "Part-worth per orang dikelompokkan untuk menemukan segmen preferensi (Green & Srinivasan, 1990).",
                    ),
                ),
                _o(
                    "C",
                    (
                        "Latent class or hierarchical Bayes models",
                        "Model latent class atau hierarchical Bayes",
                    ),
                    (
                        "You have a choice-based study and software for these models.",
                        "Anda punya studi berbasis pilihan dan perangkat lunak untuk model ini.",
                    ),
                    (
                        "Segments and individual part-worths estimated in one model.",
                        "Segmen dan part-worth per orang diestimasi dalam satu model.",
                    ),
                    (
                        "Not in plainmetrics; needs specialised software (e.g. R bayesm).",
                        "Belum ada di plainmetrics; perlu perangkat lunak khusus (mis. R bayesm).",
                    ),
                    "",
                    (
                        "Preference heterogeneity was modelled with hierarchical Bayes (Rossi et al., 2005).",
                        "Heterogenitas preferensi dimodelkan dengan hierarchical Bayes (Rossi dkk., 2005).",
                    ),
                ),
            ],
            "B",
            (
                "With clear differences between people, one set of part-worths hides real groups.",
                "Bila perbedaan antarorang jelas, satu set part-worth menyembunyikan kelompok yang nyata.",
            ),
            (
                "Report importance averaged per person and cluster the individual part-worths.",
                "Laporkan kepentingan rata-rata per orang dan kelompokkan part-worth per orang.",
            ),
            ["chow1960", "green_srinivasan1990", "rossi2005"],
        )
    if key in ("conjoint_reversals", "conjoint_cbc_reversals"):
        return (
            [
                _o(
                    "A",
                    (
                        "Keep the results and explain the reversal",
                        "Pertahankan hasil dan jelaskan pembalikannya",
                    ),
                    (
                        "The reversal is small or its confidence intervals overlap.",
                        "Pembalikannya kecil atau selang kepercayaannya tumpang tindih.",
                    ),
                    ("Honest; no data changed.", "Jujur; tidak ada data yang diubah."),
                    (
                        "Some results look odd and need a sentence of explanation.",
                        "Sebagian hasil tampak janggal dan perlu dijelaskan.",
                    ),
                    "fit.partworths",
                    (
                        "A reversal for an ordered attribute was found and is discussed.",
                        "Ditemukan pembalikan pada atribut berurutan dan dibahas.",
                    ),
                ),
                _o(
                    "B",
                    ("Check without respondents who reverse", "Periksa tanpa responden yang membalik"),
                    (
                        "Many individual reversals suggest careless answers.",
                        "Banyak pembalikan individual menandakan jawaban asal-asalan.",
                    ),
                    (
                        "Shows whether a few people drive the oddity.",
                        "Menunjukkan apakah segelintir orang yang menyebabkan kejanggalan.",
                    ),
                    (
                        "Smaller sample; report it as a sensitivity check only.",
                        "Sampel mengecil; laporkan hanya sebagai uji sensitivitas.",
                    ),
                    "bad = next(r for r in fit.checks if r.key.endswith('_reversals')).details['respondents']",
                    (
                        "As a sensitivity check, the analysis was repeated without respondents showing reversals.",
                        "Sebagai uji sensitivitas, analisis diulang tanpa responden yang mengalami pembalikan.",
                    ),
                ),
                _o(
                    "C",
                    ("Enter the attribute as a number", "Masukkan atribut sebagai angka"),
                    (
                        "The levels are numbers (such as prices) and you expect a straight-line effect.",
                        "Levelnya berupa angka (seperti harga) dan Anda mengharapkan efek garis lurus.",
                    ),
                    (
                        "One coefficient; noise between neighbouring levels is smoothed out.",
                        "Satu koefisien; gangguan antarlevel yang berdekatan menjadi halus.",
                    ),
                    (
                        "Assumes equal steps; hides a real bend.",
                        "Mengasumsikan langkah yang sama; menyembunyikan lengkungan yang nyata.",
                    ),
                    "pm.choice_conjoint(..., price='price')",
                    ("Price was entered as a linear term.", "Harga dimasukkan sebagai suku linear."),
                ),
            ][: 3 if key == "conjoint_cbc_reversals" else 2],
            "A",
            (
                "A reversal is a finding, not an error to hide; first see whether it is larger than the noise.",
                "Pembalikan adalah temuan, bukan kesalahan yang harus disembunyikan; lihat dulu apakah lebih besar dari "
                "gangguan acak.",
            ),
            (
                "Compare the confidence intervals of the reversed levels and explain the result.",
                "Bandingkan selang kepercayaan level yang terbalik dan jelaskan hasilnya.",
            ),
            ["orme2010", "hair"],
        )
    if key == "conjoint_cbc_price":
        return (
            [
                _o(
                    "A",
                    (
                        "Report part-worths and importance, not WTP",
                        "Laporkan part-worth dan kepentingan, bukan WTP",
                    ),
                    (
                        "The price effect is unclear or has the wrong sign.",
                        "Efek harga tidak jelas atau tandanya salah.",
                    ),
                    ("No misleading money values.", "Tidak ada nilai uang yang menyesatkan."),
                    ("No willingness to pay in the thesis.", "Tidak ada kesediaan membayar dalam skripsi."),
                    "fit.partworths; fit.importance",
                    (
                        "Willingness to pay was not reported because the price coefficient was not clearly negative.",
                        "Kesediaan membayar tidak dilaporkan karena koefisien harga tidak jelas negatif.",
                    ),
                ),
                _o(
                    "B",
                    ("Check how price is coded", "Periksa pengodean harga"),
                    (
                        "Price may be in the wrong units or mixed with other columns.",
                        "Harga mungkin dalam satuan yang salah atau tercampur dengan kolom lain.",
                    ),
                    ("Fixes a data error if there is one.", "Memperbaiki kesalahan data bila ada."),
                    ("Takes a little time.", "Perlu sedikit waktu."),
                    "data['price'].describe()",
                    ("Price coding was verified.", "Pengodean harga telah diverifikasi."),
                ),
            ],
            "A" if r.outcome != "no_price" else None,
            (
                "WTP divides by the price coefficient, so it is only meaningful when that coefficient is clearly "
                "negative (Hensher et al., 2015).",
                "WTP dibagi dengan koefisien harga, jadi hanya bermakna bila koefisien itu jelas negatif (Hensher dkk., 2015).",
            ),
            (
                "Check the price column; if it is right, report part-worths without WTP.",
                "Periksa kolom harga; bila sudah benar, laporkan part-worth tanpa WTP.",
            ),
            ["hensher2015", "train2009"],
        )
    if key in ("conjoint_dominance", "conjoint_cbc_dominance"):
        return (
            [
                _o(
                    "A",
                    ("Report it as a finding", "Laporkan sebagai temuan"),
                    (
                        "The attribute truly matters most to buyers.",
                        "Atribut itu memang paling penting bagi pembeli.",
                    ),
                    ("A clear, useful message.", "Pesan yang jelas dan berguna."),
                    (
                        "Smaller attributes are measured less precisely.",
                        "Atribut kecil terukur kurang tepat.",
                    ),
                    "fit.importance",
                    ("One attribute dominated the preferences.", "Satu atribut mendominasi preferensi."),
                ),
                _o(
                    "B",
                    ("Narrow its range in a new study", "Persempit rentangnya pada penelitian baru"),
                    (
                        "Its levels were far apart (e.g. a very wide price range).",
                        "Levelnya berjauhan (mis. rentang harga sangat lebar).",
                    ),
                    (
                        "Better balance; other attributes get measured well.",
                        "Lebih seimbang; atribut lain terukur dengan baik.",
                    ),
                    ("Needs new data.", "Perlu data baru."),
                    "pm.conjoint_design({...})",
                    (
                        "Attribute ranges were set to realistic market values.",
                        "Rentang atribut disesuaikan dengan nilai pasar yang realistis.",
                    ),
                ),
            ],
            "A",
            (
                "Importance depends on the levels tested; say so when one attribute dominates.",
                "Kepentingan bergantung pada level yang diuji; sebutkan hal itu bila satu atribut mendominasi.",
            ),
            (
                "Report the dominance and the range of levels you tested.",
                "Laporkan dominasi tersebut dan rentang level yang Anda uji.",
            ),
            ["hair", "orme2010"],
        )
    if key in ("conjoint_levels", "conjoint_cbc_levels"):
        return (
            [
                _o(
                    "A",
                    (
                        "Compare importance with care and say why",
                        "Bandingkan kepentingan dengan hati-hati dan jelaskan",
                    ),
                    ("The data are collected.", "Data sudah terkumpul."),
                    ("Honest reading at no cost.", "Bacaan yang jujur tanpa biaya."),
                    (
                        "Rankings between close attributes stay uncertain.",
                        "Urutan antara atribut yang berdekatan tetap tidak pasti.",
                    ),
                    "fit.importance",
                    (
                        "Because attributes had different numbers of levels, importance comparisons were interpreted "
                        "with caution (Wittink et al., 1990).",
                        "Karena jumlah level atribut berbeda, perbandingan kepentingan ditafsirkan dengan hati-hati "
                        "(Wittink dkk., 1990).",
                    ),
                ),
                _o(
                    "B",
                    ("Use equal numbers of levels next time", "Gunakan jumlah level yang sama di lain waktu"),
                    ("You are still designing the study.", "Anda masih merancang penelitian."),
                    ("Fair importance comparisons.", "Perbandingan kepentingan yang adil."),
                    (
                        "Some attributes get levels they do not naturally have.",
                        "Sebagian atribut mendapat level yang sebenarnya tidak alami.",
                    ),
                    "pm.conjoint_design({'a': [1, 2, 3], 'b': ['x', 'y', 'z']})",
                    (
                        "All attributes had the same number of levels.",
                        "Semua atribut memiliki jumlah level yang sama.",
                    ),
                ),
            ],
            "A",
            (
                "The number-of-levels effect is a design feature; you cannot remove it afterwards, only report it.",
                "Efek jumlah level adalah sifat desain; tidak bisa dihilangkan setelahnya, hanya dilaporkan.",
            ),
            (
                "Add one sentence about it in your limitations.",
                "Tambahkan satu kalimat tentang hal ini di bagian keterbatasan.",
            ),
            ["wittink1990"],
        )
    if key in ("conjoint_balance", "conjoint_cbc_balance", "conjoint_design"):
        return (
            [
                _o(
                    "A",
                    ("Read rare levels with care", "Baca level yang jarang dengan hati-hati"),
                    ("The data are collected.", "Data sudah terkumpul."),
                    ("No new work.", "Tidak ada pekerjaan tambahan."),
                    ("Wide intervals for rare levels.", "Selang lebar untuk level yang jarang."),
                    "fit.partworths",
                    (
                        "Part-worths of rarely shown levels were interpreted with caution.",
                        "Part-worth level yang jarang ditampilkan ditafsirkan dengan hati-hati.",
                    ),
                ),
                _o(
                    "B",
                    ("Build a balanced, efficient design", "Susun desain yang seimbang dan efisien"),
                    ("You can still change the survey.", "Anda masih bisa mengubah survei."),
                    (
                        "Precise part-worths with fewer profiles.",
                        "Part-worth yang tepat dengan profil lebih sedikit.",
                    ),
                    ("A new round of data collection.", "Perlu putaran pengumpulan data baru."),
                    "pm.conjoint_design(attributes, n_profiles=...)",
                    (
                        "Profiles were built as a D-efficient design (Kuhfeld et al., 1994).",
                        "Profil disusun sebagai desain D-efisien (Kuhfeld dkk., 1994).",
                    ),
                ),
            ],
            "A" if key != "conjoint_design" else "B",
            (
                "An uneven design lowers precision but does not bias the part-worths.",
                "Desain yang tidak seimbang menurunkan ketepatan, tetapi tidak membuat part-worth bias.",
            ),
            (
                "Check the confidence intervals of rare levels.",
                "Periksa selang kepercayaan level yang jarang.",
            ),
            ["kuhfeld1994"],
        )
    # model fit, sample size and holdouts
    return (
        [
            _o(
                "A",
                ("Report with a clear caution", "Laporkan dengan catatan yang jelas"),
                (
                    "The data are collected and nothing is coded wrongly.",
                    "Data sudah terkumpul dan tidak ada salah pengodean.",
                ),
                ("Honest reporting.", "Pelaporan yang jujur."),
                ("Weak conclusions.", "Kesimpulan lemah."),
                "fit",
                (
                    "The model's predictive power was limited, which is noted as a limitation.",
                    "Daya prediksi model terbatas, dan dicatat sebagai keterbatasan.",
                ),
            ),
            _o(
                "B",
                (
                    "Collect more data or improve the design",
                    "Kumpulkan lebih banyak data atau perbaiki desain",
                ),
                (
                    "You still have time for another round.",
                    "Anda masih punya waktu untuk putaran berikutnya.",
                ),
                ("Stronger, more stable results.", "Hasil lebih kuat dan stabil."),
                ("Time and cost.", "Waktu dan biaya."),
                "pm.conjoint_design(attributes, n_profiles=...)",
                ("More data were collected.", "Data tambahan dikumpulkan."),
            ),
        ],
        None,
        (
            "Whether to collect more depends on your time and budget, which the data cannot show.",
            "Perlu tidaknya mengumpulkan data lagi bergantung pada waktu dan biaya Anda, yang tidak terlihat dari data.",
        ),
        (
            "Check the coding first; then decide between A and B.",
            "Periksa pengodean dulu; lalu pilih A atau B.",
        ),
        ["johnson_orme1996", "mcfadden1979", "hair"],
    )


def advise_conjoint(results: list[Result], ctx: Any) -> Decision | None:
    """Weigh the conjoint checks and return one decision (or None when every check is fine)."""
    from .advisor import _status

    status = _status(results)
    if status is None:
        return None
    by = {r.key: r for r in results}
    flagged = [k for k in PRIORITY if k in by and by[k].problem is True]
    unclear = [k for k in PRIORITY if k in by and by[k].problem is None]
    main = flagged[0] if flagged else unclear[0]
    r = by[main]
    options, rec, why, nxt, sources = _plan(main, r)
    others = [by[k] for k in (flagged + unclear) if k != main]
    links = [
        Msg(
            "{a}: {b}",
            "{c}: {d}",
            a=o.test,
            b=o.verdict,
            c=getattr(o, "texts", {}).get("id", {}).get("test", o.test),
            d=getattr(o, "texts", {}).get("id", {}).get("verdict", o.verdict),
        )
        for o in others
    ]
    texts = getattr(r, "texts", {}).get("id", {})
    situation = Msg(
        "{v} {m}",
        "{vi} {mi}",
        v=r.verdict,
        m=r.meaning,
        vi=texts.get("verdict", r.verdict),
        mi=texts.get("meaning", r.meaning),
    )
    return Decision(
        issue="conjoint",
        status="problem" if flagged and status != "mixed" else ("mixed" if flagged else "watch"),
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=Msg(why[0], why[1]),
        next_msg=Msg(nxt[0], nxt[1]),
        sources=sources,
        links=links,
        title_msg=Msg(
            "Conjoint analysis: {t}", "Analisis konjoin: {ti}", t=r.test, ti=texts.get("test", r.test)
        ),
        details={"main": main, "flagged": flagged, "unclear": unclear},
    )
