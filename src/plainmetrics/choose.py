"""Choosing a test: "which test should I use?", "which post-hoc test?", and one-call compare().

:func:`which_test` and :func:`which_posthoc` return a
:class:`~plainmetrics._advice_core.Decision`, the same object the decision
advisor uses: the options (A, B, C, D), when each fits, what it gains and
costs, code to run it, and a suggestion with the reason and its sources.

:func:`compare` does everything in one call: it checks the assumptions,
picks the test, runs it, and runs the right post-hoc test when needed.

This module also teaches :func:`plainmetrics.advise` to weigh the results of
:func:`plainmetrics.group_assumptions`, so ``pm.advise(pm.group_assumptions(df, y=..., group=...))``
says which comparison to run.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from . import _advice_core as core
from ._advice_core import Decision, DecisionReport, Option
from ._result import Report, Result
from ._twolang import M

core.SOURCES.update(
    {
        "delacre2017": (
            "Delacre, M., Lakens, D., & Leys, C. (2017). Why psychologists should by default use Welch's "
            "t-test instead of Student's t-test. International Review of Social Psychology, 30(1), 92-101."
        ),
        "delacre2019": (
            "Delacre, M., Leys, C., Mora, Y. L., & Lakens, D. (2019). Taking parametric assumptions "
            "seriously: Arguments for the use of Welch's F-test instead of the classical F-test in one-way "
            "ANOVA. International Review of Social Psychology, 32(1), 13."
        ),
        "field2018": "Field, A. (2018). Discovering Statistics Using IBM SPSS Statistics (5th ed.). SAGE.",
        "conover1999": "Conover, W. J. (1999). Practical Nonparametric Statistics (3rd ed.). Wiley.",
        "hollander2014": (
            "Hollander, M., Wolfe, D. A., & Chicken, E. (2014). Nonparametric Statistical Methods "
            "(3rd ed.). Wiley."
        ),
        "maxwell2018": (
            "Maxwell, S. E., Delaney, H. D., & Kelley, K. (2018). Designing Experiments and Analyzing Data "
            "(3rd ed.). Routledge."
        ),
        "games1976": (
            "Games, P. A., & Howell, J. F. (1976). Pairwise multiple comparison procedures with unequal n's "
            "and/or variances: A Monte Carlo study. Journal of Educational Statistics, 1(2), 113-125."
        ),
        "dunn1964": "Dunn, O. J. (1964). Multiple comparisons using rank sums. Technometrics, 6(3), 241-252.",
        "brunner2000": (
            "Brunner, E., & Munzel, U. (2000). The nonparametric Behrens-Fisher problem: Asymptotic theory "
            "and a small-sample approximation. Biometrical Journal, 42(1), 17-25."
        ),
        "fagerland2012": (
            "Fagerland, M. W. (2012). t-tests, non-parametric tests, and large studies: A paradox of "
            "statistical practice? BMC Medical Research Methodology, 12, 78."
        ),
    }
)
core.CITE.update(
    {
        "delacre2017": "Delacre et al., 2017",
        "delacre2019": "Delacre et al., 2019",
        "field2018": "Field, 2018",
        "conover1999": "Conover, 1999",
        "hollander2014": "Hollander et al., 2014",
        "maxwell2018": "Maxwell et al., 2018",
        "games1976": "Games & Howell, 1976",
        "dunn1964": "Dunn, 1964",
        "brunner2000": "Brunner & Munzel, 2000",
        "fagerland2012": "Fagerland, 2012",
    }
)
core.ISSUES.update(
    {
        "group_comparison": ("Which test to compare groups", "Uji mana untuk membandingkan kelompok"),
        "posthoc_choice": ("Which post-hoc test", "Uji post-hoc mana"),
    }
)

OUTCOMES = ("numeric", "ordinal", "binary", "category")


def _opt(letter: str, label: M, when: M, gains: M, costs: M, code: str = "") -> Option:
    return Option(letter=letter, label_msg=label, when_msg=when, gains_msg=gains, costs_msg=costs, code=code)


def _numeric_options(k: int, paired: bool) -> list[Option]:
    two = k == 2
    if paired:
        return [
            _opt(
                "A",
                M(
                    "Paired t-test" if two else "Repeated-measures ANOVA",
                    "Uji t berpasangan" if two else "ANOVA pengukuran berulang",
                ),
                M(
                    "The changes (or the values in each condition) are roughly bell-shaped, or there are 30+ cases.",
                    "Perubahan (atau nilai tiap kondisi) kira-kira berbentuk lonceng, atau ada 30+ kasus.",
                ),
                M(
                    "Most power; reports the average change with a confidence interval.",
                    "Daya paling besar; melaporkan rata-rata perubahan beserta selang kepercayaan.",
                ),
                M(
                    "Outliers and strong skew in a small sample can mislead it.",
                    "Pencilan dan kemencengan kuat pada sampel kecil dapat menyesatkannya.",
                ),
                "pm.paired_ttest(before, after)"
                if two
                else "pm.rm_anova(df, y=..., within=..., subject=...)",
            ),
            _opt(
                "B",
                M(
                    "Wilcoxon signed-rank test" if two else "Friedman test",
                    "Uji peringkat bertanda Wilcoxon" if two else "Uji Friedman",
                ),
                M(
                    "Small sample with skew or outliers, or the outcome is ordinal (ratings).",
                    "Sampel kecil dengan kemencengan atau pencilan, atau variabel hasil ordinal (rating).",
                ),
                M(
                    "Needs no bell shape; outliers have little pull.",
                    "Tidak perlu bentuk lonceng; pencilan berpengaruh kecil.",
                ),
                M(
                    "Speaks about typical values (ranks), not averages.",
                    "Berbicara tentang nilai khas (peringkat), bukan rata-rata.",
                ),
                "pm.wilcoxon_signed_rank(before, after)" if two else "pm.friedman(wide_df)",
            ),
            _opt(
                "C",
                M("Sign test" if two else "Quade test", "Uji tanda" if two else "Uji Quade"),
                M(
                    "Only the direction of change can be trusted."
                    if two
                    else "Few conditions and cases differ a lot in their range.",
                    "Hanya arah perubahan yang dapat dipercaya."
                    if two
                    else "Sedikit kondisi dan kasus sangat berbeda rentangnya.",
                ),
                M(
                    "Assumes almost nothing."
                    if two
                    else "Often more power than Friedman with 3-5 conditions.",
                    "Hampir tanpa asumsi."
                    if two
                    else "Sering lebih kuat daripada Friedman pada 3-5 kondisi.",
                ),
                M(
                    "Least power." if two else "Less familiar to readers.",
                    "Daya paling kecil." if two else "Kurang dikenal pembaca.",
                ),
                "pm.sign_test(before, after)" if two else "pm.quade(wide_df)",
            ),
            _opt(
                "D",
                M("Permutation test (paired)", "Uji permutasi (berpasangan)"),
                M(
                    "You want a test of the average change without assuming a shape.",
                    "Anda ingin menguji rata-rata perubahan tanpa mengasumsikan bentuk.",
                ),
                M(
                    "Exact or near-exact p-value for the mean change.",
                    "p-value eksak atau mendekati eksak untuk rata-rata perubahan.",
                ),
                M(
                    "Randomness (fixed by a seed); two conditions only.",
                    "Ada unsur acak (ditetapkan dengan seed); hanya dua kondisi.",
                ),
                "pm.permutation_test(before, after, paired=True)",
            ),
        ]
    return [
        _opt(
            "A",
            M(
                "Student's t-test" if two else "Classic one-way ANOVA",
                "Uji t Student" if two else "ANOVA satu arah klasik",
            ),
            M(
                "Roughly bell-shaped groups with similar spreads and similar sizes.",
                "Kelompok kira-kira berbentuk lonceng dengan sebaran dan ukuran yang mirip.",
            ),
            M("The textbook test; the most familiar to readers.", "Uji buku teks; paling dikenal pembaca."),
            M(
                "Wrong p-values when spreads differ and group sizes differ.",
                "p-value keliru bila sebaran dan ukuran kelompok berbeda.",
            ),
            "pm.ttest(a, b, equal_var=True)" if two else "pm.anova_oneway(df, y=..., group=...)",
        ),
        _opt(
            "B",
            M(
                "Welch's t-test" if two else "Welch's ANOVA (with Games-Howell post-hoc)",
                "Uji t Welch" if two else "ANOVA Welch (dengan post-hoc Games-Howell)",
            ),
            M(
                "Roughly bell-shaped groups or 30+ per group, whatever the spreads.",
                "Kelompok kira-kira berbentuk lonceng atau 30+ per kelompok, apa pun sebarannya.",
            ),
            M(
                "Keeps the error rate right when spreads differ and loses almost nothing when they do not.",
                "Menjaga tingkat kesalahan tetap benar saat sebaran berbeda dan hampir tidak rugi saat sama.",
            ),
            M(
                "Readers may expect the classic test; one line explains the choice.",
                "Pembaca mungkin mengharapkan uji klasik; satu kalimat cukup menjelaskan pilihan ini.",
            ),
            "pm.ttest(a, b)" if two else "pm.anova_oneway(df, y=..., group=..., method='welch')",
        ),
        _opt(
            "C",
            M(
                "Mann-Whitney U test" if two else "Kruskal-Wallis test (with Dunn post-hoc)",
                "Uji U Mann-Whitney" if two else "Uji Kruskal-Wallis (dengan post-hoc Dunn)",
            ),
            M(
                "Small groups with skew or outliers, or an ordinal outcome (ratings, ranks).",
                "Kelompok kecil dengan kemencengan atau pencilan, atau variabel hasil ordinal (rating, peringkat).",
            ),
            M(
                "Needs no bell shape; outliers have little pull.",
                "Tidak perlu bentuk lonceng; pencilan berpengaruh kecil.",
            ),
            M(
                "Compares typical values (which group tends to be higher), not averages; with very different "
                "spreads use Brunner-Munzel instead.",
                "Membandingkan nilai khas (kelompok mana cenderung lebih tinggi), bukan rata-rata; jika sebaran "
                "sangat berbeda pakai Brunner-Munzel.",
            ),
            "pm.mann_whitney(a, b)" if two else "pm.kruskal_wallis(df, y=..., group=...)",
        ),
        _opt(
            "D",
            M(
                "Brunner-Munzel test" if two else "Permutation or bootstrap approach",
                "Uji Brunner-Munzel" if two else "Pendekatan permutasi atau bootstrap",
            ),
            M(
                "Skewed data and clearly different spreads."
                if two
                else "You want averages but cannot trust the bell shape.",
                "Data menceng dan sebaran jelas berbeda."
                if two
                else "Anda ingin rata-rata tetapi tidak dapat mengandalkan bentuk lonceng.",
            ),
            M(
                "Rank-based and safe with unequal spreads." if two else "No shape assumption.",
                "Berbasis peringkat dan aman dengan sebaran berbeda." if two else "Tanpa asumsi bentuk.",
            ),
            M(
                "Less familiar to readers." if two else "More work to report; random elements need a seed.",
                "Kurang dikenal pembaca." if two else "Lebih repot dilaporkan; unsur acak memerlukan seed.",
            ),
            "pm.brunner_munzel(a, b)" if two else "pm.bootstrap_ci(a, b) for each pair",
        ),
    ]


def which_test(
    data=None,
    *,
    y: str | None = None,
    group: str | None = None,
    outcome: str = "numeric",
    groups: int | None = None,
    paired: bool = False,
    normal: bool | None = None,
    equal_spread: bool | None = None,
    min_group_size: int | None = None,
    ordered_groups: bool = False,
    alpha: float = 0.05,
) -> Decision:
    """Which test should I use to compare groups? Options, a suggestion and the reason.

    Give the data (``data=``, ``y=``, ``group=``) to have the assumptions
    checked for you, or describe the situation in words:

    Parameters
    ----------
    outcome : {"numeric", "ordinal", "binary", "category"}
        Numbers (scores, money), ordered ratings, yes/no, or unordered categories.
    groups : int
        How many groups or conditions.
    paired : bool
        True when the same cases are measured in every condition.
    normal, equal_spread : bool, optional
        What you know about the shape and spreads (None if unknown).
    min_group_size : int, optional
        The size of the smallest group.
    ordered_groups : bool
        True when the groups have a natural order (low, medium, high), so a
        trend test fits.

    Returns
    -------
    Decision
        ``print()`` it to read the options and the suggestion;
        ``.recommended`` is the letter, ``.option().code`` the code.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}; got {outcome!r}.")
    results: list[Result] = []
    if data is not None:
        from .anova import group_assumptions

        if paired:
            raise ValueError(
                "For paired data describe the situation (paired=True, groups=..., normal=...) "
                "instead of passing data."
            )
        rep = group_assumptions(data=data, y=y, group=group, alpha=alpha)
        results = list(rep.results)
        shape = [r for r in results if r.key == "group_shape"]
        spread = [r for r in results if r.key == "levene"]
        normal = not any(r.problem for r in shape) if normal is None else normal
        equal_spread = not any(r.problem for r in spread) if equal_spread is None else equal_spread
        sizes = [r.details["n"] for r in shape]
        min_group_size = min(sizes) if sizes else min_group_size
        groups = len(shape) if groups is None else groups
    if groups is None:
        raise ValueError("Say how many groups (groups=...) or pass the data.")
    if groups < 2:
        raise ValueError("Comparing groups needs at least 2 groups.")
    return _decide(results, outcome, groups, paired, normal, equal_spread, min_group_size, ordered_groups)


def _decide(results, outcome, k, paired, normal, equal_spread, nmin, ordered) -> Decision:
    sources = ["delacre2017", "delacre2019", "fagerland2012", "conover1999"]
    if outcome in ("binary", "category"):
        return _categorical_decision(results, outcome, k, paired)
    opts = _numeric_options(k, paired)
    large = nmin is not None and nmin >= 30
    if outcome == "ordinal":
        rec, why = (
            "B" if paired else "C",
            M(
                "The outcome is ordinal (ratings), so averages are not meaningful and a rank-based test fits.",
                "Variabel hasil ordinal (rating), jadi rata-rata kurang bermakna dan uji berbasis peringkat cocok.",
            ),
        )
    elif normal is False and not large:
        rec, why = (
            "B" if paired else "C",
            M(
                "At least one group is clearly not bell-shaped and the smallest group has fewer than 30 values, so "
                "tests on averages may give wrong p-values; the rank-based test does not depend on shape.",
                "Setidaknya satu kelompok jelas tidak berbentuk lonceng dan kelompok terkecil kurang dari 30 nilai, "
                "jadi uji rata-rata bisa memberi p-value keliru; uji berbasis peringkat tidak bergantung pada bentuk.",
            ),
        )
        if not paired and equal_spread is False and k == 2:
            rec = "D"
            why = M(
                "The groups are skewed and their spreads differ, so the Brunner-Munzel test is the safest "
                "rank-based choice.",
                "Kelompok menceng dan sebarannya berbeda, jadi uji Brunner-Munzel adalah pilihan berbasis "
                "peringkat yang paling aman.",
            )
            sources.append("brunner2000")
    else:
        rec = "A" if paired else "B"
        if paired:
            why = M(
                "The shape looks fine (or the sample is large), so the test on averages gives the most "
                "information.",
                "Bentuk tampak layak (atau sampel besar), jadi uji rata-rata memberi informasi paling banyak.",
            )
        elif equal_spread is False:
            why = M(
                "The spreads differ, so the classic test can give wrong p-values; Welch's version fixes this.",
                "Sebaran berbeda, jadi uji klasik bisa memberi p-value keliru; versi Welch memperbaikinya.",
            )
        else:
            why = M(
                "Welch's version is as good as the classic test when spreads are equal and much safer when they "
                "are not, so it is the recommended default.",
                "Versi Welch sama baiknya dengan uji klasik saat sebaran sama dan jauh lebih aman saat tidak, jadi "
                "versi ini menjadi pilihan bawaan yang disarankan.",
            )
    if ordered and not paired and k > 2:
        opts.append(
            _opt(
                "E",
                M("Jonckheere-Terpstra trend test", "Uji tren Jonckheere-Terpstra"),
                M(
                    "The groups have a natural order and you expect values to rise or fall with it.",
                    "Kelompok memiliki urutan alami dan Anda mengharapkan nilai naik atau turun mengikutinya.",
                ),
                M(
                    "More power than Kruskal-Wallis for an ordered pattern.",
                    "Lebih kuat daripada Kruskal-Wallis untuk pola berurutan.",
                ),
                M("Answers only the trend question.", "Hanya menjawab pertanyaan tren."),
                "pm.jonckheere_terpstra(low, medium, high, alternative='greater')",
            )
        )
    flagged = [r for r in results if r.problem is True]
    status = (
        "choice"
        if not results
        else ("mixed" if flagged and len(flagged) < len(results) else ("problem" if flagged else "choice"))
    )
    situation = M(
        "Comparing {k} {kind} on a {o} outcome.",
        "Membandingkan {k} {kind_id} pada variabel hasil {o_id}.",
        k=k,
        kind="conditions of the same cases" if paired else "separate groups",
        kind_id="kondisi pada kasus yang sama" if paired else "kelompok terpisah",
        o=outcome,
        o_id={"numeric": "numerik", "ordinal": "ordinal"}[outcome],
    )
    if results:
        situation = situation + M(
            "The checks found: {s}.",
            "Pemeriksaan menemukan: {s_id}.",
            s=", ".join(r.short("en") for r in results),
            s_id=", ".join(r.short("id") for r in results),
        )
    nxt = M(
        "Run the suggested test (code above). pm.compare() does the checks, the test and the post-hoc in one call.",
        "Jalankan uji yang disarankan (kode di atas). pm.compare() menjalankan pemeriksaan, uji dan post-hoc "
        "dalam satu panggilan.",
    )
    return Decision(
        issue="group_comparison",
        status=status,
        results=results,
        options=opts,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=nxt,
        sources=sources,
        details={
            "groups": k,
            "paired": paired,
            "normal": normal,
            "equal_spread": equal_spread,
            "min_group_size": nmin,
        },
    )


def _categorical_decision(results, outcome, k, paired) -> Decision:
    if paired:
        opts = [
            _opt(
                "A",
                M(
                    "McNemar's test" if k == 2 else "Cochran's Q test",
                    "Uji McNemar" if k == 2 else "Uji Q Cochran",
                ),
                M(
                    "A yes/no answer measured on the same cases.",
                    "Jawaban ya/tidak diukur pada kasus yang sama.",
                ),
                M(
                    "Uses the cases that changed; exact version for small counts.",
                    "Memakai kasus yang berubah; versi eksak untuk frekuensi kecil.",
                ),
                M("Only for yes/no outcomes.", "Hanya untuk hasil ya/tidak."),
                "pm.mcnemar(table)" if k == 2 else "pm.cochran_q(binary_df)",
            ),
            _opt(
                "B",
                M("Bowker or Stuart-Maxwell test", "Uji Bowker atau Stuart-Maxwell"),
                M(
                    "Three or more categories measured twice on the same cases.",
                    "Tiga kategori atau lebih diukur dua kali pada kasus yang sama.",
                ),
                M(
                    "Tests whether moves are balanced (Bowker) or shares changed (Stuart-Maxwell).",
                    "Menguji apakah perpindahan seimbang (Bowker) atau proporsi berubah (Stuart-Maxwell).",
                ),
                M("Two measurements only.", "Hanya dua pengukuran."),
                "pm.stuart_maxwell(table)",
            ),
        ]
        rec = "A" if outcome == "binary" else "B"
    else:
        opts = [
            _opt(
                "A",
                M("Chi-square test of independence", "Uji chi-kuadrat independensi"),
                M(
                    "Expected counts are 5 or more in at least 80% of cells.",
                    "Frekuensi harapan 5 atau lebih pada setidaknya 80% sel.",
                ),
                M(
                    "The standard test, with Cramer's V and residuals.",
                    "Uji standar, dengan Cramer's V dan residual.",
                ),
                M("Unreliable with small expected counts.", "Kurang andal dengan frekuensi harapan kecil."),
                "pm.chi_square(df, x=..., y=...)",
            ),
            _opt(
                "B",
                M("Fisher's exact test", "Uji eksak Fisher"),
                M("Small samples or small expected counts.", "Sampel kecil atau frekuensi harapan kecil."),
                M(
                    "Exact p-value; odds ratio with exact interval for 2 x 2.",
                    "p-value eksak; rasio odds dengan selang eksak untuk 2 x 2.",
                ),
                M("Slow for big tables.", "Lambat untuk tabel besar."),
                "pm.fisher_exact(df, x=..., y=...)",
            ),
            _opt(
                "C",
                M("Cochran-Armitage trend test", "Uji tren Cochran-Armitage"),
                M("Yes/no outcome across ordered groups.", "Hasil ya/tidak di sepanjang kelompok berurutan."),
                M(
                    "More power for a rising or falling share.",
                    "Lebih kuat untuk proporsi yang naik atau turun.",
                ),
                M("Answers only the trend question.", "Hanya menjawab pertanyaan tren."),
                "pm.cochran_armitage(table)",
            ),
        ]
        rec = "A"
    why = M(
        "This is the standard test for this kind of outcome and design.",
        "Ini uji standar untuk jenis hasil dan desain ini.",
    )
    return Decision(
        issue="group_comparison",
        status="choice",
        results=results,
        options=opts,
        recommended=rec,
        situation_msg=M(
            "Comparing {k} groups on a {o} outcome.",
            "Membandingkan {k} kelompok pada hasil {o_id}.",
            k=k,
            o=outcome,
            o_id="ya/tidak" if outcome == "binary" else "kategorik",
        ),
        why_msg=why,
        next_msg=M("Run the suggested test.", "Jalankan uji yang disarankan."),
        sources=["conover1999", "field2018"],
    )


def which_posthoc(
    after: str = "anova",
    *,
    equal_spread: bool | None = True,
    equal_sizes: bool | None = True,
    control: bool = False,
    planned: bool = False,
    complex_contrasts: bool = False,
) -> Decision:
    """Which post-hoc test fits? Options, a suggestion and the reason.

    Parameters
    ----------
    after : {"anova", "welch", "kruskal", "friedman", "rm_anova", "cochran", "chi_square"}
        The overall test that came first.
    equal_spread : bool, optional
        Do the groups have similar spreads? (Levene's test helps.)
    equal_sizes : bool, optional
        Are the groups about the same size?
    control : bool
        True if you only want each group against one control group.
    planned : bool
        True if you decided on a few comparisons before seeing the data.
    complex_contrasts : bool
        True if you also want comparisons such as "A and B together versus C".
    """
    afters = ("anova", "welch", "kruskal", "friedman", "rm_anova", "cochran", "chi_square")
    if after not in afters:
        raise ValueError(f"after must be one of {afters}; got {after!r}.")
    P = "pm.posthoc(df, y=..., group=..., method='{m}'{extra})"
    if after == "anova" and equal_spread is not False:
        opts = [
            _opt(
                "A",
                M("Tukey HSD (Tukey-Kramer)", "Tukey HSD (Tukey-Kramer)"),
                M("All pairs, exploratory.", "Semua pasangan, eksploratif."),
                M(
                    "Exact error control for all pairs; intervals for every difference.",
                    "Kontrol kesalahan tepat untuk semua pasangan; selang untuk setiap selisih.",
                ),
                M("Assumes equal spreads.", "Mengasumsikan sebaran yang sama."),
                P.format(m="tukey", extra=""),
            ),
            _opt(
                "B",
                M("Dunnett", "Dunnett"),
                M("Each group against one control.", "Tiap kelompok terhadap satu kontrol."),
                M(
                    "More power than Tukey because it makes fewer comparisons.",
                    "Lebih kuat daripada Tukey karena perbandingannya lebih sedikit.",
                ),
                M("Says nothing about pairs without the control.", "Tidak membahas pasangan tanpa kontrol."),
                P.format(m="dunnett", extra=", control='...'"),
            ),
            _opt(
                "C",
                M("Holm (or Bonferroni) on planned pairs", "Holm (atau Bonferroni) pada pasangan terencana"),
                M(
                    "A few comparisons fixed before seeing the data.",
                    "Beberapa perbandingan yang ditetapkan sebelum melihat data.",
                ),
                M(
                    "Simple and powerful for few comparisons.",
                    "Sederhana dan kuat untuk sedikit perbandingan.",
                ),
                M("Loses power quickly with many pairs.", "Cepat kehilangan daya bila pasangan banyak."),
                P.format(m="holm", extra=""),
            ),
            _opt(
                "D",
                M("Scheffe", "Scheffe"),
                M("You will also test complex contrasts.", "Anda juga akan menguji kontras kompleks."),
                M(
                    "Valid for any contrast, chosen at any time.",
                    "Sah untuk kontras apa pun, dipilih kapan saja.",
                ),
                M("Most conservative for simple pairs.", "Paling konservatif untuk pasangan sederhana."),
                P.format(m="scheffe", extra=""),
            ),
            _opt(
                "E",
                M("Hochberg's GT2 or Gabriel", "GT2 Hochberg atau Gabriel"),
                M(
                    "Equal spreads but very different group sizes.",
                    "Sebaran sama tetapi ukuran kelompok sangat berbeda.",
                ),
                M(
                    "Keeps error control with unequal sizes (Gabriel has more power, GT2 is safer when sizes differ a lot).",
                    "Menjaga kontrol kesalahan dengan ukuran tidak sama (Gabriel lebih kuat, GT2 lebih aman bila ukuran "
                    "sangat berbeda).",
                ),
                M("Less familiar than Tukey.", "Kurang dikenal daripada Tukey."),
                P.format(m="gt2", extra=""),
            ),
        ]
        rec = (
            "B"
            if control
            else ("C" if planned else ("D" if complex_contrasts else ("E" if equal_sizes is False else "A")))
        )
        why = M(
            "Tukey is the standard for all pairs with equal spreads; the other options fit a control group, "
            "planned pairs, complex contrasts or very unequal sizes.",
            "Tukey adalah standar untuk semua pasangan dengan sebaran sama; pilihan lain cocok untuk kelompok "
            "kontrol, pasangan terencana, kontras kompleks atau ukuran yang sangat berbeda.",
        )
        sources = ["maxwell2018", "field2018"]
    elif after in ("anova", "welch"):
        opts = [
            _opt(
                "A",
                M("Games-Howell", "Games-Howell"),
                M("Unequal spreads, all pairs.", "Sebaran berbeda, semua pasangan."),
                M(
                    "Keeps error control with unequal spreads and sizes; good power.",
                    "Menjaga kontrol kesalahan dengan sebaran dan ukuran berbeda; daya baik.",
                ),
                M(
                    "Slightly liberal with very small groups (under 6).",
                    "Sedikit liberal pada kelompok sangat kecil (di bawah 6).",
                ),
                P.format(m="games-howell", extra=""),
            ),
            _opt(
                "B",
                M("Dunnett's T3 or Tamhane's T2", "T3 Dunnett atau T2 Tamhane"),
                M("Unequal spreads and small groups.", "Sebaran berbeda dan kelompok kecil."),
                M(
                    "Conservative: false alarms stay below alpha.",
                    "Konservatif: alarm palsu tetap di bawah alpha.",
                ),
                M("Less power than Games-Howell.", "Daya lebih kecil daripada Games-Howell."),
                P.format(m="dunnett-t3", extra=""),
            ),
            _opt(
                "C",
                M("Welch t-tests with Holm", "Uji t Welch dengan Holm"),
                M("A few planned pairs.", "Beberapa pasangan terencana."),
                M("Simple; powerful for few pairs.", "Sederhana; kuat untuk sedikit pasangan."),
                M("Loses power with many pairs.", "Kehilangan daya bila pasangan banyak."),
                P.format(m="welch-t", extra=", p_adjust_method='holm'"),
            ),
        ]
        rec = "C" if planned else "A"
        why = M(
            "With unequal spreads, Games-Howell is the usual choice (Games and Howell, 1976); T3 or T2 when "
            "groups are very small.",
            "Dengan sebaran berbeda, Games-Howell adalah pilihan umum (Games dan Howell, 1976); T3 atau T2 bila "
            "kelompok sangat kecil.",
        )
        sources = ["games1976", "field2018"]
    elif after == "kruskal":
        opts = [
            _opt(
                "A",
                M("Dunn's test with Holm", "Uji Dunn dengan Holm"),
                M("All pairs after Kruskal-Wallis.", "Semua pasangan setelah Kruskal-Wallis."),
                M(
                    "Uses the same ranks as Kruskal-Wallis; widely reported.",
                    "Memakai peringkat yang sama dengan Kruskal-Wallis; banyak dilaporkan.",
                ),
                M("Less power than Conover-Iman.", "Daya lebih kecil daripada Conover-Iman."),
                P.format(m="dunn", extra=", p_adjust_method='holm'"),
            ),
            _opt(
                "B",
                M("Conover-Iman", "Conover-Iman"),
                M("All pairs; you want more power.", "Semua pasangan; Anda ingin daya lebih besar."),
                M("More power than Dunn.", "Lebih kuat daripada Dunn."),
                M(
                    "Less familiar; valid only after a clear Kruskal-Wallis result.",
                    "Kurang dikenal; sah hanya setelah hasil Kruskal-Wallis yang jelas.",
                ),
                P.format(m="conover", extra=", p_adjust_method='holm'"),
            ),
            _opt(
                "C",
                M("Dwass-Steel-Critchlow-Fligner", "Dwass-Steel-Critchlow-Fligner"),
                M(
                    "All pairs, ranking each pair separately.",
                    "Semua pasangan, memeringkat tiap pasangan terpisah.",
                ),
                M(
                    "Each comparison uses only its two groups; controls error for all pairs.",
                    "Tiap perbandingan hanya memakai dua kelompoknya; mengontrol kesalahan untuk semua pasangan.",
                ),
                M("Less familiar.", "Kurang dikenal."),
                P.format(m="dscf", extra=""),
            ),
            _opt(
                "D",
                M("Dunn against a control", "Dunn terhadap kontrol"),
                M("Each group against one control.", "Tiap kelompok terhadap satu kontrol."),
                M("Fewer comparisons, more power.", "Perbandingan lebih sedikit, daya lebih besar."),
                M("Ignores pairs without the control.", "Mengabaikan pasangan tanpa kontrol."),
                P.format(m="dunn-control", extra=", control='...'"),
            ),
        ]
        rec = "D" if control else "A"
        why = M(
            "Dunn's test (Dunn, 1964) with Holm's adjustment is the standard follow-up to Kruskal-Wallis.",
            "Uji Dunn (Dunn, 1964) dengan penyesuaian Holm adalah tindak lanjut standar Kruskal-Wallis.",
        )
        sources = ["dunn1964", "conover1999"]
    elif after in ("friedman", "rm_anova"):
        PB = "pm.posthoc_blocks(wide_df, method='{m}')"
        opts = [
            _opt(
                "A",
                M("Nemenyi", "Nemenyi"),
                M("All pairs after Friedman.", "Semua pasangan setelah Friedman."),
                M(
                    "Uses the Friedman ranks; controls error for all pairs.",
                    "Memakai peringkat Friedman; mengontrol kesalahan untuk semua pasangan.",
                ),
                M("Conservative.", "Konservatif."),
                PB.format(m="nemenyi"),
            ),
            _opt(
                "B",
                M("Conover with Holm", "Conover dengan Holm"),
                M("All pairs; more power.", "Semua pasangan; daya lebih besar."),
                M("More power than Nemenyi.", "Lebih kuat daripada Nemenyi."),
                M("Less familiar.", "Kurang dikenal."),
                PB.format(m="conover"),
            ),
            _opt(
                "C",
                M("Pairwise Wilcoxon signed-rank with Holm", "Wilcoxon bertanda berpasangan dengan Holm"),
                M("A few planned pairs.", "Beberapa pasangan terencana."),
                M(
                    "Easy to explain; each pair uses only its two conditions.",
                    "Mudah dijelaskan; tiap pasangan hanya memakai dua kondisinya.",
                ),
                M("Loses power with many pairs.", "Kehilangan daya bila pasangan banyak."),
                PB.format(m="wilcoxon"),
            ),
            _opt(
                "D",
                M("Pairwise paired t-tests with Holm", "Uji t berpasangan dengan Holm"),
                M("After repeated-measures ANOVA.", "Setelah ANOVA pengukuran berulang."),
                M("Averages and intervals.", "Rata-rata dan selang."),
                M("Needs roughly bell-shaped changes.", "Perubahan perlu kira-kira berbentuk lonceng."),
                PB.format(m="paired-t"),
            ),
        ]
        rec = "D" if after == "rm_anova" else ("C" if planned else "A")
        why = M(
            "Nemenyi is the classic follow-up to Friedman; paired t-tests with Holm follow repeated-measures ANOVA.",
            "Nemenyi adalah tindak lanjut klasik Friedman; uji t berpasangan dengan Holm mengikuti ANOVA pengukuran "
            "berulang.",
        )
        sources = ["conover1999", "hollander2014"]
    elif after == "cochran":
        opts = [
            _opt(
                "A",
                M("Pairwise McNemar with Holm", "McNemar berpasangan dengan Holm"),
                M("After Cochran's Q.", "Setelah Q Cochran."),
                M("Simple and standard.", "Sederhana dan standar."),
                M("Many pairs reduce power.", "Banyak pasangan mengurangi daya."),
                "pm.posthoc_cochran(binary_df)",
            )
        ]
        rec = "A"
        why = M(
            "Pairwise McNemar tests are the standard follow-up to Cochran's Q.",
            "Uji McNemar berpasangan adalah tindak lanjut standar Q Cochran.",
        )
        sources = ["conover1999"]
    else:
        opts = [
            _opt(
                "A",
                M("Marascuilo procedure", "Prosedur Marascuilo"),
                M("All pairs of shares.", "Semua pasangan proporsi."),
                M(
                    "Controls error for all pairs at once.",
                    "Mengontrol kesalahan untuk semua pasangan sekaligus.",
                ),
                M("Conservative.", "Konservatif."),
                "pm.posthoc_proportions(successes, totals)",
            ),
            _opt(
                "B",
                M("Pairwise two-proportion tests with Holm", "Uji dua proporsi berpasangan dengan Holm"),
                M(
                    "A few pairs, or you want p-values per pair.",
                    "Beberapa pasangan, atau Anda ingin p-value per pasangan.",
                ),
                M("Familiar; adjusted p-values.", "Dikenal; p-value disesuaikan."),
                M("Less power with many pairs.", "Daya berkurang bila pasangan banyak."),
                "pm.posthoc_proportions(successes, totals, method='z-test')",
            ),
        ]
        rec = "B" if planned else "A"
        why = M(
            "Marascuilo compares every pair of shares with one overall error rate.",
            "Marascuilo membandingkan setiap pasangan proporsi dengan satu tingkat kesalahan keseluruhan.",
        )
        sources = ["conover1999"]
    return Decision(
        issue="posthoc_choice",
        status="choice",
        results=[],
        options=opts,
        recommended=rec,
        situation_msg=M(
            "Following up a clear {a} result.",
            "Menindaklanjuti hasil {a} yang jelas.",
            a=after.replace("_", " "),
        ),
        why_msg=why,
        next_msg=M(
            "Run the suggested post-hoc test (code above).",
            "Jalankan uji post-hoc yang disarankan (kode di atas).",
        ),
        sources=sources,
        details={"after": after},
    )


def compare(
    data,
    y: str,
    group: str,
    *,
    subject: str | None = None,
    outcome: str = "numeric",
    control: str | None = None,
    alpha: float = 0.05,
) -> DecisionReport:
    """Compare groups in one call: check assumptions, choose the test, run it, and run the post-hoc test.

    Parameters
    ----------
    data : long DataFrame
    y : str
        The outcome column.
    group : str
        The group (or condition) column.
    subject : str, optional
        For repeated measures: the column identifying each case.
    outcome : {"numeric", "ordinal"}
    control : str, optional
        A control group: the post-hoc test then compares each group with it.

    Returns
    -------
    DecisionReport
        The assumption checks, the chosen test and the post-hoc test as
        results, with the choice explained as a decision.
    """
    from .anova import anova_oneway, rm_anova
    from .nonparametric import brunner_munzel, friedman, kruskal_wallis, mann_whitney, wilcoxon_signed_rank
    from .posthoc import posthoc, posthoc_blocks
    from .ttests import independent_ttest, paired_ttest

    if not isinstance(data, pd.DataFrame):
        raise TypeError("compare() needs a DataFrame with the outcome and group columns.")
    k = int(data[group].dropna().nunique())
    if k < 2:
        raise ValueError(f"Column {group!r} has fewer than 2 groups.")
    results: list = []
    notes: list[str] = []
    if subject is not None:
        wide = data.pivot_table(
            index=subject, columns=group, values=y, aggfunc="mean", observed=True
        ).dropna()
        d = wide.to_numpy()
        diffs = d[:, 0] - d[:, 1] if k == 2 else (d - d.mean(axis=1, keepdims=True)).ravel()
        from scipy import stats as st

        shape_ok = bool(st.shapiro(diffs).pvalue >= alpha) if diffs.size >= 3 else True
        dec = _decide([], outcome, k, True, shape_ok, None, wide.shape[0], False)
        if dec.recommended == "A":
            main = (
                paired_ttest(wide.iloc[:, 0], wide.iloc[:, 1], alpha=alpha)
                if k == 2
                else rm_anova(data, y, group, subject, alpha=alpha)
            )
        else:
            main = (
                wilcoxon_signed_rank(wide.iloc[:, 0], wide.iloc[:, 1], alpha=alpha)
                if k == 2
                else friedman(wide, alpha=alpha)
            )
        mains = list(main.results) if isinstance(main, Report) else [main]
        results += mains
        if k > 2 and any(r.problem for r in mains if getattr(r, "kind", "finding") == "finding"):
            results.append(
                posthoc_blocks(wide, method="paired-t" if dec.recommended == "A" else "nemenyi", alpha=alpha)
            )
        return DecisionReport(title="Comparing conditions", results=results, notes=notes, decisions=[dec])
    dec = which_test(data, y=y, group=group, outcome=outcome, alpha=alpha)
    results += dec.results
    rec = dec.recommended
    if k == 2:
        main = {
            "A": lambda: independent_ttest(data=data, y=y, group=group, equal_var=True, alpha=alpha),
            "B": lambda: independent_ttest(data=data, y=y, group=group, alpha=alpha),
            "C": lambda: mann_whitney(data=data, y=y, group=group, alpha=alpha),
            "D": lambda: brunner_munzel(data=data, y=y, group=group, alpha=alpha),
        }[rec or "B"]()
        results.append(main)
    else:
        if rec in ("A", "B", "D"):
            method = "classic" if rec == "A" else "welch"
            main = anova_oneway(data=data, y=y, group=group, method=method, alpha=alpha)
            ph_method = "dunnett" if control else ("tukey" if rec == "A" else "games-howell")
        else:
            main = kruskal_wallis(data=data, y=y, group=group, alpha=alpha)
            ph_method = "dunn-control" if control else "dunn"
        results.append(main)
        if main.problem:
            results.append(
                posthoc(data=data, y=y, group=group, method=ph_method, control=control, alpha=alpha)
            )
        else:
            notes.append("The overall test found no clear difference, so no post-hoc test was run.")
    return DecisionReport(title="Comparing groups", results=results, notes=notes, decisions=[dec])


# --- Teach advise() about group comparisons --------------------------------------------------------


def _advise_groups(results: list[Result], ctx: Any) -> Decision:
    shape = [r for r in results if r.key == "group_shape"]
    spread = [r for r in results if r.key in ("levene", "bartlett")]
    normal = not any(r.problem for r in shape) if shape else None
    equal = not any(r.problem for r in spread) if spread else None
    sizes = [int(r.details["n"]) for r in shape if r.details.get("n")]
    k = len(shape) if shape else 2
    return _decide(results, "numeric", max(k, 2), False, normal, equal, min(sizes) if sizes else None, False)


def _register() -> None:
    from . import advisor

    for key in ("group_shape", "levene", "bartlett"):
        advisor._KEY_FAMILY.setdefault(key, "group_comparison")
    if "group_comparison" not in advisor.ORDER:
        advisor.ORDER.append("group_comparison")
    advisor._HANDLERS.setdefault("group_comparison", _advise_groups)


_register()
