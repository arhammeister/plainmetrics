"""t-tests: compare one average with a target, two groups, or two measurements of the same cases.

Every function returns a :class:`~plainmetrics._twolang.TestResult` with the
means, the difference and its confidence interval, Cohen's d and Hedges' g
with confidence intervals, and a plain explanation in English or Bahasa
Indonesia. Numbers match R's ``t.test`` and ``effectsize::cohens_d``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from . import _effects as fx
from ._compat import check_alpha
from ._groupdata import check_alternative, check_conf, clean, paired_from, samples_from
from ._twolang import M, TestResult, make, num, pp

_SIDE = {
    "two-sided": ("", ""),
    "greater": (" (one-sided: is it larger?)", " (satu sisi: apakah lebih besar?)"),
    "less": (" (one-sided: is it smaller?)", " (satu sisi: apakah lebih kecil?)"),
}


def _ci_text(lo: float, hi: float, conf: float) -> M:
    c = int(round(conf * 100))
    return M("{c}% CI {lo} to {hi}", "SK {c}% {lo} sampai {hi}", c=c, lo=num(lo), hi=num(hi))


def _sig_meaning(size_en: str, size_id: str, effect_name: str, d: float) -> M:
    return M(
        "A gap this size would rarely appear by chance if the true averages were the same. "
        "The effect is {size} ({name} = {d}), which tells you how big the gap is, not just that it exists.",
        "Selisih sebesar ini jarang muncul karena kebetulan jika rata-rata sebenarnya sama. Efeknya {size_id} "
        "({name} = {d}); ukuran ini menunjukkan seberapa besar selisihnya, bukan hanya bahwa selisih itu ada.",
        size=size_en,
        size_id=size_id,
        name=effect_name,
        d=num(d),
    )


_NS_MEANING = M(
    "The data do not show a clear difference. That is not proof that there is none: a small sample can "
    "miss a real difference. The confidence interval shows which differences are still possible.",
    "Data tidak menunjukkan perbedaan yang jelas. Itu bukan bukti bahwa perbedaannya tidak ada: sampel kecil "
    "bisa melewatkan perbedaan yang nyata. Selang kepercayaan menunjukkan selisih mana yang masih mungkin.",
)


def _next(sig: bool, check_call: str) -> M:
    if sig:
        return M(
            "Report the averages, the difference with its confidence interval and the effect size, not only "
            "the p-value. Check the assumptions with {call}. If the values are very skewed or have outliers "
            "in a small sample, confirm with the rank-based version.",
            "Laporkan rata-rata, selisih beserta selang kepercayaannya dan ukuran efek, bukan hanya p-value. "
            "Periksa asumsi dengan {call}. Jika nilai sangat menceng atau ada pencilan pada sampel kecil, "
            "pastikan dengan versi berbasis peringkat.",
            call=check_call,
        )
    return M(
        "Report the difference with its confidence interval. If a difference of practical size is still "
        "inside the interval, the study may be too small; pm.power_ttest(d=..., power=0.8) shows the sample you would need. "
        "Check the assumptions with {call}.",
        "Laporkan selisih beserta selang kepercayaannya. Jika selisih yang berarti secara praktis masih ada "
        "di dalam selang, studi mungkin terlalu kecil; pm.power_ttest(d=..., power=0.8) menunjukkan ukuran sampel yang "
        "diperlukan. Periksa asumsi dengan {call}.",
        call=check_call,
    )


def _size(es) -> tuple[str, str]:
    from ._twolang import SIZE_WORDS

    return SIZE_WORDS.get(es.size or "negligible", ("", ""))


def one_sample_ttest(
    x,
    mu: float = 0.0,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """One-sample t-test: is the average different from a target value ``mu``?

    Parameters
    ----------
    x : array-like
        The values. Missing values are dropped.
    mu : float, default 0
        The target value, for example a national average or a passing mark.
    alternative : {"two-sided", "greater", "less"}
        "greater" asks whether the average is above ``mu``. Choose a one-sided
        test only if you fixed the direction before seeing the data.
    alpha : float, default 0.05
    conf_level : float, default 0.95

    Returns
    -------
    TestResult
        ``details`` holds the mean, SD, n, df, the CI of the mean and Hedges' g.

    Notes
    -----
    Assumes independent values from a roughly bell-shaped population; with
    30 or more values the test is robust to moderate skew. The rank-based
    alternative is :func:`plainmetrics.wilcoxon_signed_rank` (with ``mu``)
    or :func:`plainmetrics.sign_test` (for the median).
    Matches R ``t.test(x, mu = mu)``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    x = clean(x, "x", 2)
    if np.std(x) == 0:
        raise ValueError("All values are the same, so a t-test cannot be run (the SD is zero).")
    res = stats.ttest_1samp(x, mu, alternative=alt)
    ci = res.confidence_interval(conf)
    mean = float(np.mean(x))
    d, g = fx.cohens_d_one(x, mu, conf, alt)
    sig = bool(res.pvalue < alpha)
    df = int(x.size - 1)
    side_en, side_id = _SIDE[alt]
    nums = M(
        "t({df}) = {t}, {p}; mean {m}, {ci}",
        "t({df}) = {t}, {p}; rata-rata {m}, {ci}",
        df=df,
        t=num(res.statistic),
        p=pp(res.pvalue),
        m=num(mean),
        ci=_ci_text(ci.low, ci.high, conf),
    )
    if sig:
        verdict = M(
            "The average ({m}) differs from {mu}{side} ({nums}).",
            "Rata-rata ({m}) berbeda dari {mu}{side_id} ({nums}).",
            m=num(mean),
            mu=num(mu),
            side=side_en,
            side_id=side_id,
            nums=nums,
        )
    else:
        verdict = M(
            "No clear sign that the average ({m}) differs from {mu}{side} ({nums}).",
            "Tidak ada tanda jelas bahwa rata-rata ({m}) berbeda dari {mu}{side_id} ({nums}).",
            m=num(mean),
            mu=num(mu),
            side=side_en,
            side_id=side_id,
            nums=nums,
        )
    s_en, s_id = _size(d)
    return make(
        test="One-sample t-test",
        test_id="Uji t satu sampel",
        key="one_sample_ttest",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        alpha=alpha,
        significant=sig,
        statistic_name="t",
        checks=M(
            "Whether the average of one set of values differs from a target value ({mu}).",
            "Apakah rata-rata satu kelompok nilai berbeda dari nilai acuan ({mu}).",
            mu=num(mu),
        ),
        null=M("the true average equals {mu}", "rata-rata sebenarnya sama dengan {mu}", mu=num(mu)),
        verdict=verdict,
        meaning=_sig_meaning(s_en, s_id, "Cohen's d", d.value) if sig else _NS_MEANING,
        next_step=_next(sig, "pm.group_assumptions(x)"),
        effect=d,
        effects=[g],
        details={
            "mean": mean,
            "sd": float(np.std(x, ddof=1)),
            "n": int(x.size),
            "df": df,
            "mu": float(mu),
            "ci": (float(ci.low), float(ci.high)),
            "conf_level": conf,
            "alternative": alt,
            "hedges_g": g.value,
        },
    )


def independent_ttest(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    equal_var: bool = False,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Independent-samples t-test: do two separate groups differ on average?

    Welch's version (``equal_var=False``, the default) does not assume the two
    groups have the same spread and is the safer choice (Delacre, Lakens and
    Leys, 2017). ``equal_var=True`` gives Student's classic pooled t-test.

    Parameters
    ----------
    *groups : two array-likes, or a dict of two groups
        Or pass ``data=`` with ``y=`` and ``group=`` columns.
    equal_var : bool, default False
    alternative : {"two-sided", "greater", "less"}
        "greater" asks whether the first group's average is larger.
    alpha, conf_level : float

    Returns
    -------
    TestResult
        ``details`` holds both means and SDs, the difference, its CI, df and
        Hedges' g. Cohen's d uses the pooled SD for Student's test and the
        average of the two variances for Welch's test.

    Notes
    -----
    Matches R ``t.test(x, y, var.equal = ...)`` and
    ``effectsize::cohens_d(x, y, pooled_sd = ...)``. Rank-based alternative:
    :func:`plainmetrics.mann_whitney`; for unequal spreads and shapes,
    :func:`plainmetrics.brunner_munzel`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) != 2:
        raise ValueError(
            f"An independent t-test compares exactly 2 groups; got {len(samples)}. For 3 or more "
            "groups use pm.anova_oneway()."
        )
    a, b = samples
    if np.std(a) == 0 and np.std(b) == 0:
        raise ValueError("Every value is the same within each group, so the t-test cannot be run.")
    res = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alt)
    ci = res.confidence_interval(conf)
    df = float(res.df)
    d, g = fx.cohens_d_two(a, b, conf, alt, pooled=equal_var)
    sig = bool(res.pvalue < alpha)
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    side_en, side_id = _SIDE[alt]
    nums = M(
        "t({df}) = {t}, {p}; difference {diff}, {ci}",
        "t({df}) = {t}, {p}; selisih {diff}, {ci}",
        df=num(df, 2) if not equal_var else int(df),
        t=num(res.statistic),
        p=pp(res.pvalue),
        diff=num(m1 - m2),
        ci=_ci_text(ci.low, ci.high, conf),
    )
    params = {"g1": names[0], "g2": names[1], "m1": num(m1), "m2": num(m2), "nums": nums}
    if sig:
        verdict = M(
            "{g1} and {g2} differ on average{side}: {m1} vs {m2} ({nums}).",
            "{g1} dan {g2} berbeda rata-ratanya{side_id}: {m1} vs {m2} ({nums}).",
            side=side_en,
            side_id=side_id,
            **params,
        )
    else:
        verdict = M(
            "No clear difference between the averages of {g1} ({m1}) and {g2} ({m2}){side} ({nums}).",
            "Tidak ada perbedaan jelas antara rata-rata {g1} ({m1}) dan {g2} ({m2}){side_id} ({nums}).",
            side=side_en,
            side_id=side_id,
            **params,
        )
    s_en, s_id = _size(d)
    which = "Welch" if not equal_var else "Student"
    return make(
        test=f"Independent-samples t-test ({which})",
        test_id=f"Uji t sampel independen ({which})",
        key="independent_ttest",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        alpha=alpha,
        significant=sig,
        statistic_name="t",
        checks=M(
            "Whether two separate groups have different averages."
            + (" Welch's version does not assume equal spreads." if not equal_var else ""),
            "Apakah dua kelompok yang terpisah memiliki rata-rata yang berbeda."
            + (" Versi Welch tidak mengasumsikan sebaran yang sama." if not equal_var else ""),
        ),
        null=M(
            "the two groups have the same true average",
            "kedua kelompok memiliki rata-rata sebenarnya yang sama",
        ),
        verdict=verdict,
        meaning=_sig_meaning(s_en, s_id, "Cohen's d", d.value) if sig else _NS_MEANING,
        next_step=_next(sig, "pm.group_assumptions(df, y=..., group=...)"),
        effect=d,
        effects=[g],
        details={
            "groups": names,
            "means": (m1, m2),
            "sds": (float(np.std(a, ddof=1)), float(np.std(b, ddof=1))),
            "ns": (int(a.size), int(b.size)),
            "difference": m1 - m2,
            "ci": (float(ci.low), float(ci.high)),
            "df": df,
            "equal_var": bool(equal_var),
            "alternative": alt,
            "conf_level": conf,
            "hedges_g": g.value,
        },
    )


def paired_ttest(
    x,
    y=None,
    *,
    data=None,
    before: str | None = None,
    after: str | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Paired t-test: did the same cases change between two measurements?

    Use it for before-and-after scores of the same students, or two ratings
    of the same products. The test works on the differences ``x - y``.

    Parameters
    ----------
    x, y : array-like of the same length
        Or pass ``data=`` with ``before=`` and ``after=`` column names.
        Pairs with a missing value are dropped.
    alternative : {"two-sided", "greater", "less"}
        "greater" asks whether x tends to be larger than y.

    Returns
    -------
    TestResult
        Effect size is Cohen's d_z (mean difference over the SD of the
        differences), with Hedges' g as a second effect size.

    Notes
    -----
    Matches R ``t.test(x, y, paired = TRUE)`` and
    ``effectsize::cohens_d(x, y, paired = TRUE)``. Rank-based alternative:
    :func:`plainmetrics.wilcoxon_signed_rank`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    a, b, names = paired_from(x, y, data, before, after)
    diff = a - b
    if np.std(diff) == 0:
        raise ValueError("Every pair changed by exactly the same amount, so the t-test cannot be run.")
    res = stats.ttest_rel(a, b, alternative=alt)
    ci = res.confidence_interval(conf)
    d, g = fx.cohens_d_paired(diff, conf, alt)
    sig = bool(res.pvalue < alpha)
    md = float(np.mean(diff))
    df = int(diff.size - 1)
    side_en, side_id = _SIDE[alt]
    nums = M(
        "t({df}) = {t}, {p}; mean change {md}, {ci}",
        "t({df}) = {t}, {p}; rata-rata perubahan {md}, {ci}",
        df=df,
        t=num(res.statistic),
        p=pp(res.pvalue),
        md=num(md),
        ci=_ci_text(ci.low, ci.high, conf),
    )
    params = {"a": names[0], "b": names[1], "nums": nums, "n": int(diff.size)}
    if sig:
        verdict = M(
            "{a} and {b} differ for the same {n} cases{side} ({nums}).",
            "{a} dan {b} berbeda pada {n} kasus yang sama{side_id} ({nums}).",
            side=side_en,
            side_id=side_id,
            **params,
        )
    else:
        verdict = M(
            "No clear change between {a} and {b} for the same {n} cases{side} ({nums}).",
            "Tidak ada perubahan jelas antara {a} dan {b} pada {n} kasus yang sama{side_id} ({nums}).",
            side=side_en,
            side_id=side_id,
            **params,
        )
    s_en, s_id = _size(d)
    return make(
        test="Paired t-test",
        test_id="Uji t berpasangan",
        key="paired_ttest",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        alpha=alpha,
        significant=sig,
        statistic_name="t",
        checks=M(
            "Whether the same cases score differently on two measurements, using each case's change.",
            "Apakah kasus yang sama memberi nilai berbeda pada dua pengukuran, memakai perubahan tiap kasus.",
        ),
        null=M("the average change is zero", "rata-rata perubahan sama dengan nol"),
        verdict=verdict,
        meaning=_sig_meaning(s_en, s_id, "Cohen's d_z", d.value) if sig else _NS_MEANING,
        next_step=_next(sig, "pm.group_assumptions(x - y)"),
        effect=d,
        effects=[g],
        details={
            "names": names,
            "mean_difference": md,
            "sd_difference": float(np.std(diff, ddof=1)),
            "n": int(diff.size),
            "df": df,
            "ci": (float(ci.low), float(ci.high)),
            "alternative": alt,
            "conf_level": conf,
            "hedges_g": g.value,
        },
    )


def ttest(
    x=None,
    y=None,
    *,
    mu: float | None = None,
    paired: bool = False,
    equal_var: bool = False,
    data=None,
    group: str | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """One call for every t-test.

    - ``ttest(x, mu=70)``: one sample against a target.
    - ``ttest(a, b)``: two independent groups (Welch by default).
    - ``ttest(before, after, paired=True)``: the same cases measured twice.
    - ``ttest(data=df, y="score", group="class")``: two groups in a DataFrame.
    """
    if data is not None and group is not None:
        if not isinstance(y, str):
            raise ValueError("With data= and group=, give the outcome column name as y='...'.")
        return independent_ttest(
            data=data,
            y=y,
            group=group,
            equal_var=equal_var,
            alternative=alternative,
            alpha=alpha,
            conf_level=conf_level,
        )
    if x is None:
        raise ValueError(
            "Give the values: ttest(x, mu=...), ttest(a, b) or ttest(before, after, paired=True)."
        )
    if y is None:
        return one_sample_ttest(
            x, 0.0 if mu is None else mu, alternative=alternative, alpha=alpha, conf_level=conf_level
        )
    if paired:
        return paired_ttest(x, y, alternative=alternative, alpha=alpha, conf_level=conf_level)
    return independent_ttest(
        x, y, equal_var=equal_var, alternative=alternative, alpha=alpha, conf_level=conf_level
    )
