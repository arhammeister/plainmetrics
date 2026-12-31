"""Nonparametric tests: rank, sign, scale, distribution, trend, randomness,
correlation and resampling tests, each with effect sizes and plain explanations.

They do not assume bell-shaped data. Most compare typical values (medians,
or more exactly the chance that a value from one group beats a value from
another); some compare spreads or whole distributions.

Every function names its R (or scipy) reference in its docstring, and the
tests check the numbers against it.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import _effects as fx
from ._compat import check_alpha
from ._groupdata import (
    blocks_from,
    check_alternative,
    check_conf,
    clean,
    describe,
    paired_from,
    samples_from,
)
from ._result import Result
from ._twolang import EffectSize, M, TestResult, make, num, pp, size_word

# ---------------------------------------------------------------------------------------------
# Shared wording, by the kind of question a test answers
# ---------------------------------------------------------------------------------------------

_SIG = {
    "location": (
        "The groups differ in their typical values ({nums}).",
        "Kelompok berbeda dalam nilai khasnya ({nums}).",
    ),
    "location2": (
        "{a} tends to have {dir} values than {b} ({nums}).",
        "{a} cenderung memiliki nilai yang {dir_id} daripada {b} ({nums}).",
    ),
    "paired": (
        "The two measurements differ for the same cases: values tend to be {dir} in {a} ({nums}).",
        "Kedua pengukuran berbeda pada kasus yang sama: nilai cenderung {dir_id} pada {a} ({nums}).",
    ),
    "one": ("The typical value differs from {mu} ({nums}).", "Nilai khas berbeda dari {mu} ({nums})."),
    "scale": ("The groups differ in spread ({nums}).", "Kelompok berbeda dalam sebarannya ({nums})."),
    "dist2": ("The distributions differ ({nums}).", "Distribusinya berbeda ({nums})."),
    "dist1": (
        "The data do not follow the {dist} distribution ({nums}).",
        "Data tidak mengikuti distribusi {dist} ({nums}).",
    ),
    "trend": (
        "The values change steadily across the ordered groups ({nums}).",
        "Nilai berubah secara teratur di sepanjang kelompok berurutan ({nums}).",
    ),
    "corr": ("The two variables move together ({nums}).", "Kedua variabel bergerak bersama ({nums})."),
    "random": ("The order of the values is not random ({nums}).", "Urutan nilai tidak acak ({nums})."),
    "blocks": (
        "The conditions differ in their typical values within blocks ({nums}).",
        "Kondisi berbeda dalam nilai khasnya di dalam blok ({nums}).",
    ),
}
_NS = {
    "location": (
        "No clear difference in typical values between the groups ({nums}).",
        "Tidak ada perbedaan jelas nilai khas antar kelompok ({nums}).",
    ),
    "location2": (
        "No clear difference between {a} and {b} ({nums}).",
        "Tidak ada perbedaan jelas antara {a} dan {b} ({nums}).",
    ),
    "paired": (
        "No clear difference between {a} and {b} for the same cases ({nums}).",
        "Tidak ada perbedaan jelas antara {a} dan {b} pada kasus yang sama ({nums}).",
    ),
    "one": (
        "No clear sign that the typical value differs from {mu} ({nums}).",
        "Tidak ada tanda jelas bahwa nilai khas berbeda dari {mu} ({nums}).",
    ),
    "scale": ("No clear difference in spread ({nums}).", "Tidak ada perbedaan jelas dalam sebaran ({nums})."),
    "dist2": (
        "No clear difference between the distributions ({nums}).",
        "Tidak ada perbedaan jelas antara distribusinya ({nums}).",
    ),
    "dist1": (
        "No clear sign that the data depart from the {dist} distribution ({nums}).",
        "Tidak ada tanda jelas bahwa data menyimpang dari distribusi {dist} ({nums}).",
    ),
    "trend": (
        "No clear steady change across the ordered groups ({nums}).",
        "Tidak ada perubahan teratur yang jelas di sepanjang kelompok berurutan ({nums}).",
    ),
    "corr": (
        "No clear link between the two variables ({nums}).",
        "Tidak ada hubungan jelas antara kedua variabel ({nums}).",
    ),
    "random": (
        "No clear sign that the order is not random ({nums}).",
        "Tidak ada tanda jelas bahwa urutannya tidak acak ({nums}).",
    ),
    "blocks": (
        "No clear difference between the conditions ({nums}).",
        "Tidak ada perbedaan jelas antar kondisi ({nums}).",
    ),
}
_MEAN_SIG = {
    "location": (
        "Values in some groups tend to be higher than in others. Rank tests compare where values sit "
        "in the combined order, so they hold up with skewed data and outliers.",
        "Nilai pada beberapa kelompok cenderung lebih tinggi daripada kelompok lain. Uji peringkat "
        "membandingkan posisi nilai dalam urutan gabungan, jadi tahan terhadap data menceng dan pencilan.",
    ),
    "scale": (
        "One group's values are more spread out than another's.",
        "Nilai satu kelompok lebih menyebar daripada kelompok lain.",
    ),
    "dist": (
        "The shapes, centres or spreads differ somewhere; the test does not say which.",
        "Bentuk, pusat atau sebarannya berbeda di suatu tempat; uji ini tidak menyebut yang mana.",
    ),
    "trend": (
        "The ordered groups follow a steady upward or downward pattern, which a test without order "
        "would have less power to see.",
        "Kelompok berurutan mengikuti pola naik atau turun yang teratur, yang kurang terlihat oleh uji "
        "tanpa urutan.",
    ),
    "corr": (
        "Higher values of one tend to go with higher (or lower) values of the other. A link is not proof "
        "of cause.",
        "Nilai tinggi pada satu variabel cenderung berpasangan dengan nilai tinggi (atau rendah) pada "
        "variabel lain. Hubungan bukan bukti sebab-akibat.",
    ),
    "random": (
        "Similar values cluster together (too few runs) or alternate (too many runs).",
        "Nilai serupa mengumpul (terlalu sedikit run) atau berselang-seling (terlalu banyak run).",
    ),
}
_MEAN_NS = (
    "The data do not show a clear difference. That is not proof there is none; a small sample can miss it.",
    "Data tidak menunjukkan perbedaan yang jelas. Itu bukan bukti bahwa perbedaannya tidak ada; sampel kecil bisa "
    "melewatkannya.",
)


def _result(
    *,
    kind: str,
    test: str,
    test_id: str,
    key: str,
    stat: float,
    stat_name: str,
    p: float,
    alpha: float,
    checks: M,
    null: M,
    nums: M,
    effect: EffectSize | None = None,
    effects: list[EffectSize] | None = None,
    table=None,
    details: dict | None = None,
    next_sig: M | None = None,
    next_ns: M | None = None,
    meaning_kind: str | None = None,
    extra: dict | None = None,
    stat_name_id: str = "",
) -> TestResult:
    sig = bool(p < alpha)
    params = {"nums": nums, **(extra or {})}
    en, id_ = (_SIG if sig else _NS)[kind]
    fields = {f for t in (en, id_) for f in _fields(t)}
    verdict = M(en, id_, **{k: v for k, v in params.items() if k in fields})
    mk = meaning_kind or {
        "location2": "location",
        "paired": "location",
        "one": "location",
        "blocks": "location",
        "dist1": "dist",
        "dist2": "dist",
    }.get(kind, kind)
    meaning = M(*_MEAN_SIG[mk]) if sig else M(*_MEAN_NS)
    if effect is not None and effect.size and sig:
        meaning = meaning + M(
            "The effect size, {e}, says how big the difference is.",
            "Ukuran efek, {e_id}, menunjukkan seberapa besar perbedaannya.",
            e=effect.render("en"),
            e_id=effect.render("id"),
        )
    default_next = M(
        "Report the test statistic, p-value and the effect size with its interval.",
        "Laporkan statistik uji, p-value dan ukuran efek beserta selangnya.",
    )
    next_step = (next_sig or default_next) if sig else (next_ns or default_next)
    return make(
        test=test,
        test_id=test_id,
        key=key,
        statistic=stat,
        p_value=p,
        alpha=alpha,
        significant=sig,
        statistic_name=stat_name,
        statistic_name_id=stat_name_id,
        checks=checks,
        null=null,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        effect=effect,
        effects=effects,
        table=table,
        details=details,
    )


def _fields(text: str) -> set[str]:
    import string

    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def _dir(x: float) -> tuple[str, str]:
    return ("higher", "lebih tinggi") if x > 0 else ("lower", "lebih rendah")


# ---------------------------------------------------------------------------------------------
# Exact null distributions (for Hodges-Lehmann intervals)
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _signrank_cdf(n: int) -> np.ndarray:
    """P(V <= v) for the Wilcoxon signed-rank statistic with n non-zero values (no ties)."""
    top = n * (n + 1) // 2
    counts = np.zeros(top + 1)
    counts[0] = 1.0
    for k in range(1, n + 1):
        counts[k:] = counts[k:] + counts[: top + 1 - k].copy()
    return np.cumsum(counts) / 2.0**n


@lru_cache(maxsize=64)
def _ranksum_cdf(m: int, n: int) -> np.ndarray:
    """P(U <= u) for the Mann-Whitney U with group sizes m and n (no ties)."""
    # Simple and safe: dynamic programming over partitions inside an m x n box.
    dp = np.zeros((m + 1, n + 1, m * n + 1))
    for j in range(n + 1):
        dp[0, j, 0] = 1.0
    for i in range(1, m + 1):
        dp[i, 0, 0] = 1.0
        for j in range(1, n + 1):
            a = dp[i - 1, j]  # largest value is an x: it beats all j y-values
            shifted = np.zeros(m * n + 1)
            shifted[j:] = a[: m * n + 1 - j]
            dp[i, j] = shifted + dp[i, j - 1]
    counts = dp[m, n]
    return np.cumsum(counts) / counts.sum()


def _qdist(cdf: np.ndarray, prob: float) -> int:
    """Smallest value q with P(X <= q) >= prob (R's qsignrank / qwilcox)."""
    return int(np.searchsorted(cdf, prob - 1e-12, side="left"))


def hodges_lehmann_one(d: np.ndarray, conf: float, alternative: str = "two-sided", correct: bool = True):
    """Hodges-Lehmann pseudomedian (median of Walsh averages) with the interval of R's
    ``wilcox.test(x, conf.int = TRUE)``: exact without ties and n < 50, otherwise the
    normal approximation with continuity correction (as R)."""
    d = np.asarray(d, dtype=float)
    n = d.size
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2)
    est = float(np.median(walsh))
    nz = d[d != 0]
    ties = len(np.unique(np.abs(nz))) < nz.size or nz.size < n
    a = 1 - conf
    if not ties and n < 50:
        cdf = _signrank_cdf(n)
        if alternative == "two-sided":
            qu = _qdist(cdf, a / 2)
            if qu == 0:
                qu = 1
            ql = n * (n + 1) // 2 - qu
            return est, (float(walsh[qu - 1]), float(walsh[ql])), "exact"
        if alternative == "greater":
            qu = max(_qdist(cdf, a), 1)
            return est, (float(walsh[qu - 1]), math.inf), "exact"
        qu = max(_qdist(cdf, a), 1)
        ql = n * (n + 1) // 2 - qu
        return est, (-math.inf, float(walsh[ql])), "exact"

    def wdiff(mu: float, zq: float) -> float:
        xd = d - mu
        xd = xd[xd != 0]
        nx = xd.size
        if nx == 0:
            return -zq
        dr = stats.rankdata(np.abs(xd))
        zd = dr[xd > 0].sum() - nx * (nx + 1) / 4
        _, cnt = np.unique(dr, return_counts=True)
        sigma = math.sqrt(nx * (nx + 1) * (2 * nx + 1) / 24 - (cnt**3 - cnt).sum() / 48)
        corr = 0.0
        if correct:
            corr = {"two-sided": math.copysign(0.5, zd) if zd != 0 else 0.0, "greater": 0.5, "less": -0.5}[
                alternative
            ]
        return (zd - corr) / sigma - zq

    def root(zq: float) -> float:
        lo, hi = float(d.min()), float(d.max())
        if wdiff(lo, zq) <= 0:
            return lo
        if wdiff(hi, zq) >= 0:
            return hi
        return float(optimize.brentq(wdiff, lo, hi, args=(zq,), xtol=1e-10))

    if alternative == "two-sided":
        ci = (root(stats.norm.ppf(1 - a / 2)), root(stats.norm.ppf(a / 2)))
    elif alternative == "greater":
        ci = (root(stats.norm.ppf(1 - a)), math.inf)
    else:
        ci = (-math.inf, root(stats.norm.ppf(a)))
    return est, ci, "asymptotic"


def hodges_lehmann_two(
    x: np.ndarray, y: np.ndarray, conf: float, alternative: str = "two-sided", correct: bool = True
):
    """Hodges-Lehmann shift (median of all differences x - y) with the interval of
    R's ``wilcox.test(x, y, conf.int = TRUE)``."""
    m, n = x.size, y.size
    diffs = np.sort(np.subtract.outer(x, y).ravel())
    est = float(np.median(diffs))
    pooled = np.concatenate([x, y])
    ties = len(np.unique(pooled)) < pooled.size
    a = 1 - conf
    if not ties and m < 50 and n < 50:
        cdf = _ranksum_cdf(m, n)
        if alternative == "two-sided":
            qu = max(_qdist(cdf, a / 2), 1)
            ql = m * n - qu
            return est, (float(diffs[qu - 1]), float(diffs[ql])), "exact"
        qu = max(_qdist(cdf, a), 1)
        if alternative == "greater":
            return est, (float(diffs[qu - 1]), math.inf), "exact"
        return est, (-math.inf, float(diffs[m * n - qu])), "exact"

    def wdiff(d: float, zq: float) -> float:
        dr = stats.rankdata(np.concatenate([x - d, y]))
        nties = np.unique(dr, return_counts=True)[1]
        dz = dr[:m].sum() - m * (m + 1) / 2 - m * n / 2
        corr = 0.0
        if correct:
            corr = {"two-sided": math.copysign(0.5, dz) if dz != 0 else 0.0, "greater": 0.5, "less": -0.5}[
                alternative
            ]
        sigma = math.sqrt((m * n / 12) * ((m + n + 1) - (nties**3 - nties).sum() / ((m + n) * (m + n - 1))))
        return (dz - corr) / sigma - zq

    def root(zq: float) -> float:
        lo, hi = float(diffs[0]), float(diffs[-1])
        if wdiff(lo, zq) <= 0:
            return lo
        if wdiff(hi, zq) >= 0:
            return hi
        return float(optimize.brentq(wdiff, lo, hi, args=(zq,), xtol=1e-10))

    if alternative == "two-sided":
        ci = (root(stats.norm.ppf(1 - a / 2)), root(stats.norm.ppf(a / 2)))
    elif alternative == "greater":
        ci = (root(stats.norm.ppf(1 - a)), math.inf)
    else:
        ci = (-math.inf, root(stats.norm.ppf(a)))
    return est, ci, "asymptotic"


def _method(method: str) -> str:
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError("method must be 'auto', 'exact' or 'asymptotic'.")
    return method


# ---------------------------------------------------------------------------------------------
# One sample and paired: sign test, Wilcoxon signed-rank
# ---------------------------------------------------------------------------------------------


def sign_test(
    x,
    y=None,
    *,
    mu: float = 0.0,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Sign test: is the median different from ``mu`` (or did paired values change)?

    Counts how many values lie above versus below ``mu`` (or how many pairs
    went up versus down) and uses the exact binomial test. Values equal to
    ``mu`` are dropped. It assumes almost nothing, so it has less power than
    the Wilcoxon signed-rank test.

    Returns the median with its distribution-free (order statistic)
    confidence interval. Matches R ``binom.test(sum(d > 0), sum(d != 0))``
    and ``coin::sign_test`` (exact).
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    if y is None:
        d = clean(x, "x", 1) - mu
        names = ["values", ""]
    else:
        a, b, names = paired_from(x, y)
        d = a - b - mu
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    if pos + neg == 0:
        raise ValueError("Every value equals mu, so the sign test has nothing to count.")
    res = stats.binomtest(pos, pos + neg, 0.5, alternative=alt)
    med = float(np.median(d + mu))
    full = np.sort(d + mu)
    n = full.size
    k = int(stats.binom.ppf((1 - conf) / 2, n, 0.5))
    lo, hi = (float(full[k - 1]), float(full[n - k])) if 1 <= k <= n - k + 1 else (-math.inf, math.inf)
    share = pos / (pos + neg)
    nums = M(
        "{pos} above and {neg} below, {p}; median {m}",
        "{pos} di atas dan {neg} di bawah, {p}; median {m}",
        pos=pos,
        neg=neg,
        p=pp(res.pvalue),
        m=num(med),
    )
    one = y is None
    da, di = _dir(pos - neg)
    return _result(
        kind="one" if one else "paired",
        test="Sign test",
        test_id="Uji tanda",
        key="sign_test",
        stat=float(pos),
        stat_name="positive signs",
        stat_name_id="tanda positif",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether values fall above and below {mu} equally often."
            if one
            else "Whether pairs go up and down equally often.",
            "Apakah nilai sama seringnya berada di atas dan di bawah {mu}."
            if one
            else "Apakah pasangan sama seringnya naik dan turun.",
            mu=num(mu),
        ),
        null=M(
            "the median is {mu}" if one else "ups and downs are equally likely",
            "mediannya {mu}" if one else "naik dan turun sama mungkinnya",
            mu=num(mu),
        ),
        nums=nums,
        effect=EffectSize(
            "share of positive signs",
            share,
            (float(res.proportion_ci(conf).low), float(res.proportion_ci(conf).high)),
            conf,
            None,
            name_id="proporsi tanda positif",
        ),
        effects=[EffectSize("median", med, (lo, hi), conf, None, name_id="median")],
        details={"positive": pos, "negative": neg, "zeros": int((d == 0).sum()), "median_ci": (lo, hi)},
        extra={"mu": num(mu), "a": names[0], "b": names[1], "dir": da, "dir_id": di},
    )


def wilcoxon_signed_rank(
    x,
    y=None,
    *,
    mu: float = 0.0,
    alternative: str = "two-sided",
    method: str = "auto",
    correction: bool = True,
    zero_method: str = "wilcox",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Wilcoxon signed-rank test: one sample against ``mu``, or two paired measurements.

    Parameters
    ----------
    x, y : array-like
        One sample (``y=None``) or two paired measurements of the same cases.
    mu : float, default 0
    alternative : {"two-sided", "greater", "less"}
    method : {"auto", "exact", "asymptotic"}
        "auto" is exact below 50 non-zero differences without ties, as R.
    correction : bool, default True
        Continuity correction for the asymptotic p-value (R's default).
    zero_method : {"wilcox", "pratt"}
        "wilcox" drops zero differences (R's default); "pratt" keeps them
        in the ranking (Pratt, 1959).

    Returns
    -------
    TestResult
        V (sum of ranks of the positive differences), the matched-pairs
        rank-biserial correlation with CI (as ``effectsize::rank_biserial``)
        and the Hodges-Lehmann pseudomedian with its CI (as R's
        ``wilcox.test(..., conf.int = TRUE)``).

    Notes
    -----
    Matches R ``wilcox.test(x, y, paired = TRUE, mu = mu)``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    method = _method(method)
    if zero_method not in ("wilcox", "pratt"):
        raise ValueError("zero_method must be 'wilcox' or 'pratt'.")
    if y is None:
        d = clean(x, "x", 1) - mu
        names = ["values", ""]
    else:
        a, b, names = paired_from(x, y)
        d = a - b - mu
    nz = d[d != 0]
    if nz.size == 0:
        raise ValueError("Every difference is zero, so the test cannot be run.")
    ties = len(np.unique(np.abs(nz))) < nz.size
    zeros = nz.size < d.size
    use_exact = method == "exact" or (method == "auto" and nz.size < 50 and not ties and not zeros)
    if use_exact and (ties or zeros):
        use_exact = False
    if zero_method == "wilcox":
        ranks = stats.rankdata(np.abs(nz))
        v = float(ranks[nz > 0].sum())
        n = nz.size
        if use_exact:
            cdf = _signrank_cdf(n)
            pl = cdf[int(v)]  # P(V <= v)
            pu = 1 - (cdf[int(v) - 1] if v >= 1 else 0.0)  # P(V >= v)
            p = {"two-sided": min(1.0, 2 * min(pl, pu)), "less": pl, "greater": pu}[alt]
            z = None
        else:
            _, cnt = np.unique(ranks, return_counts=True)
            sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - (cnt**3 - cnt).sum() / 48)
            zc = v - n * (n + 1) / 4
            corr = 0.0
            if correction:
                corr = {
                    "two-sided": math.copysign(0.5, zc) if zc != 0 else 0.0,
                    "greater": 0.5,
                    "less": -0.5,
                }[alt]
            z = (zc - corr) / sigma
            p = {
                "two-sided": 2 * min(stats.norm.cdf(z), stats.norm.sf(z)),
                "less": stats.norm.cdf(z),
                "greater": stats.norm.sf(z),
            }[alt]
    else:
        res = stats.wilcoxon(
            d, zero_method="pratt", correction=correction, alternative=alt, method="asymptotic"
        )
        p = float(res.pvalue)
        ranks = stats.rankdata(np.abs(d))
        v = float(ranks[d > 0].sum())
        z = None
        use_exact = False
    rb = fx.rank_biserial_paired(d, conf, alt)
    est, ci, how = hodges_lehmann_one(d + mu, conf, alt, correction)
    one = y is None
    da, di = _dir(rb.value)
    nums = M(
        "V = {v}, {p}; pseudomedian {e}", "V = {v}, {p}; pseudomedian {e}", v=num(v, 1), p=pp(p), e=num(est)
    )
    return _result(
        kind="one" if one else "paired",
        test="Wilcoxon signed-rank test",
        test_id="Uji peringkat bertanda Wilcoxon",
        key="wilcoxon_signed_rank",
        stat=v,
        stat_name="V",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether values sit symmetrically around {mu}, using the size and sign of each difference."
            if one
            else "Whether paired values differ, using the size and sign of each case's change.",
            "Apakah nilai tersebar simetris di sekitar {mu}, memakai besar dan tanda tiap selisih."
            if one
            else "Apakah nilai berpasangan berbeda, memakai besar dan tanda perubahan tiap kasus.",
            mu=num(mu),
        ),
        null=M(
            "the differences are centred on zero" if not one else "the values are centred on {mu}",
            "selisih berpusat di nol" if not one else "nilai berpusat di {mu}",
            mu=num(mu),
        ),
        nums=nums,
        effect=rb,
        effects=[
            EffectSize(
                "Hodges-Lehmann pseudomedian", est, ci, conf, None, name_id="pseudomedian Hodges-Lehmann"
            )
        ],
        details={
            "V": v,
            "z": z,
            "exact": use_exact,
            "n_nonzero": int(nz.size),
            "zeros": int(d.size - nz.size),
            "ties": bool(ties),
            "hl_estimate": est,
            "hl_ci": ci,
            "hl_method": how,
            "alternative": alt,
        },
        extra={"mu": num(mu), "a": names[0], "b": names[1], "dir": da, "dir_id": di},
        next_sig=M(
            "Report V, p, the rank-biserial correlation and the pseudomedian with its interval.",
            "Laporkan V, p, korelasi rank-biserial dan pseudomedian beserta selangnya.",
        ),
    )


# ---------------------------------------------------------------------------------------------
# Two independent groups
# ---------------------------------------------------------------------------------------------


def mann_whitney(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    alternative: str = "two-sided",
    method: str = "auto",
    correction: bool = True,
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Mann-Whitney U test (Wilcoxon rank-sum test): do two separate groups differ in typical values?

    Parameters
    ----------
    *groups : two array-likes or a dict, or ``data=`` with ``y=`` and ``group=``
    alternative : {"two-sided", "greater", "less"}
        "greater" asks whether the first group tends to have larger values.
    method : {"auto", "exact", "asymptotic"}
        "auto" is exact when both groups have fewer than 50 values and there
        are no ties, as R.
    correction : bool, default True

    Returns
    -------
    TestResult
        W (= U of the first group, as R), the rank-biserial correlation
        (equal to Cliff's delta) with CI, the probability of superiority
        (Vargha-Delaney A), and the Hodges-Lehmann shift with its CI.

    Notes
    -----
    Matches R ``wilcox.test(x, y, conf.int = TRUE)`` and
    ``effectsize::rank_biserial``. It compares the chance that a value from
    one group beats a value from the other; it is a test of medians only
    when both groups have the same shape. When spreads differ, use
    :func:`brunner_munzel`.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    method = _method(method)
    names, samples = samples_from(groups, data, y, group, minimum=1)
    if len(samples) != 2:
        raise ValueError(
            f"The Mann-Whitney test compares exactly 2 groups; got {len(samples)}. "
            "For 3 or more use pm.kruskal_wallis()."
        )
    a, b = samples
    pooled = np.concatenate([a, b])
    ties = len(np.unique(pooled)) < pooled.size
    use_exact = method == "exact" or (method == "auto" and a.size < 50 and b.size < 50 and not ties)
    if use_exact and ties:
        use_exact = False
    res = stats.mannwhitneyu(
        a, b, alternative=alt, use_continuity=correction, method="exact" if use_exact else "asymptotic"
    )
    u = float(res.statistic)
    rb = fx.rank_biserial_two(a, b, conf, alt)
    ps = u / (a.size * b.size)
    est, ci, how = hodges_lehmann_two(a, b, conf, alt, correction)
    da, di = _dir(rb.value)
    nums = M(
        "W = {w}, {p}; shift {e}", "W = {w}, {p}; pergeseran {e}", w=num(u, 1), p=pp(res.pvalue), e=num(est)
    )
    return _result(
        kind="location2",
        test="Mann-Whitney U test",
        test_id="Uji U Mann-Whitney",
        key="mann_whitney",
        stat=u,
        stat_name="W",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether values in one group tend to be larger than in the other, using ranks instead of the "
            "values themselves.",
            "Apakah nilai pada satu kelompok cenderung lebih besar daripada kelompok lain, memakai peringkat "
            "alih-alih nilainya sendiri.",
        ),
        null=M(
            "a value from either group is equally likely to be the larger one",
            "nilai dari kedua kelompok sama mungkinnya menjadi yang lebih besar",
        ),
        nums=nums,
        effect=rb,
        effects=[
            EffectSize(
                "probability of superiority (A)",
                ps,
                None,
                conf,
                None,
                name_id="probabilitas superioritas (A)",
            ),
            EffectSize("Hodges-Lehmann shift", est, ci, conf, None, name_id="pergeseran Hodges-Lehmann"),
        ],
        table=describe(names, samples),
        details={
            "U": u,
            "exact": use_exact,
            "ties": bool(ties),
            "hl_estimate": est,
            "hl_ci": ci,
            "hl_method": how,
            "alternative": alt,
            "groups": names,
        },
        extra={"a": names[0], "b": names[1], "dir": da, "dir_id": di},
        next_sig=M(
            "Report W (or U), p, the rank-biserial correlation and the medians of both groups. If the "
            "spreads differ a lot, confirm with pm.brunner_munzel().",
            "Laporkan W (atau U), p, korelasi rank-biserial dan median kedua kelompok. Jika sebaran sangat "
            "berbeda, pastikan dengan pm.brunner_munzel().",
        ),
    )


def brunner_munzel(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Brunner-Munzel test: do two groups differ, without assuming equal spreads or shapes?

    A safer alternative to the Mann-Whitney test when the groups' spreads
    differ. The effect size is the estimated chance that a value from the
    second group exceeds one from the first (ties count half), with a
    t-based confidence interval (Brunner and Munzel, 2000).
    Matches ``scipy.stats.brunnermunzel`` and R ``brunnermunzel::brunnermunzel.test``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) != 2:
        raise ValueError("The Brunner-Munzel test compares exactly 2 groups.")
    a, b = samples
    res = stats.brunnermunzel(a, b, alternative=alt)
    n1, n2 = a.size, b.size
    r = stats.rankdata(np.concatenate([a, b]))
    r1, r2 = r[:n1], r[n1:]
    phat = (r2.mean() - (n2 + 1) / 2) / n1
    ri1, ri2 = stats.rankdata(a), stats.rankdata(b)
    s1 = ((r1 - ri1 - r1.mean() + (n1 + 1) / 2) ** 2).sum() / (n1 - 1)
    s2 = ((r2 - ri2 - r2.mean() + (n2 + 1) / 2) ** 2).sum() / (n2 - 1)
    se = math.sqrt(s1 / (n1 * n2**2) + s2 / (n2 * n1**2))
    df = (
        (s1 / n2 + s2 / n1) ** 2 / ((s1 / n2) ** 2 / (n1 - 1) + (s2 / n1) ** 2 / (n2 - 1))
        if se > 0
        else float("nan")
    )
    q = stats.t.ppf(1 - (1 - conf) / 2, df) if math.isfinite(df) else float("nan")
    ci = (max(0.0, phat - q * se), min(1.0, phat + q * se))
    da, di = _dir(0.5 - phat)
    nums = M(
        "BM = {s}, {p}; P(X2 > X1) = {ph}",
        "BM = {s}, {p}; P(X2 > X1) = {ph}",
        s=num(res.statistic),
        p=pp(res.pvalue),
        ph=num(phat),
    )
    return _result(
        kind="location2",
        test="Brunner-Munzel test",
        test_id="Uji Brunner-Munzel",
        key="brunner_munzel",
        stat=float(res.statistic),
        stat_name="BM",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether a value from one group tends to beat a value from the other, allowing the groups to "
            "have different spreads and shapes.",
            "Apakah nilai dari satu kelompok cenderung mengalahkan nilai dari kelompok lain, dengan kelompok "
            "boleh memiliki sebaran dan bentuk berbeda.",
        ),
        null=M(
            "a value from either group is equally likely to be the larger one (P = 0.5)",
            "nilai dari kedua kelompok sama mungkinnya menjadi yang lebih besar (P = 0,5)",
        ),
        nums=nums,
        effect=EffectSize("P(X2 > X1)", float(phat), ci, conf, None),
        table=describe(names, samples),
        details={"df": df, "phat": float(phat), "groups": names},
        extra={"a": names[0], "b": names[1], "dir": da, "dir_id": di},
    )


# ---------------------------------------------------------------------------------------------
# Linear rank tests with scores (k groups): Kruskal-Wallis, van der Waerden, Savage, and scale tests
# ---------------------------------------------------------------------------------------------


def _scores(kind: str, pooled: np.ndarray) -> np.ndarray:
    n = pooled.size
    r = stats.rankdata(pooled)
    if kind == "rank":
        return r
    if kind == "normal":
        return stats.norm.ppf(r / (n + 1))
    if kind == "savage":
        # Savage scores a_i = sum_{j=n-i+1}^{n} 1/j - 1, averaged over tied positions (coin's average-scores).
        base = np.cumsum(1.0 / np.arange(n, 0, -1)) - 1
        lo = stats.rankdata(pooled, method="min").astype(int)
        hi = stats.rankdata(pooled, method="max").astype(int)
        csum = np.concatenate([[0.0], np.cumsum(base)])
        return (csum[hi] - csum[lo - 1]) / (hi - lo + 1)
    if kind == "klotz":
        return stats.norm.ppf(r / (n + 1)) ** 2
    if kind == "mood":
        return (r - (n + 1) / 2) ** 2
    if kind == "ansari":
        return np.minimum(r, n - r + 1)
    raise ValueError(kind)


def _linear_rank(samples: list[np.ndarray], kind: str) -> tuple[float, float, int, np.ndarray]:
    """Chi-square statistic of a linear rank test with given scores (permutation variance), df = k - 1."""
    pooled = np.concatenate(samples)
    if kind == "conover":
        # Squared ranks of absolute distances from each group's own mean (Conover, 1999).
        a = stats.rankdata(np.concatenate([np.abs(s - s.mean()) for s in samples])) ** 2
    else:
        a = _scores(kind, pooled)
    n = pooled.size
    abar = a.mean()
    s2 = ((a - abar) ** 2).sum() / (n - 1)
    stat, start = 0.0, 0
    sums = []
    for s in samples:
        aj = a[start : start + s.size]
        sums.append(aj.mean())
        stat += s.size * (aj.mean() - abar) ** 2
        start += s.size
    stat /= s2
    k = len(samples)
    return float(stat), float(stats.chi2.sf(stat, k - 1)), k - 1, np.array(sums)


def kruskal_wallis(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    alpha: float = 0.05,
    conf_level: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> TestResult:
    """Kruskal-Wallis H test: do three or more separate groups differ in typical values?

    The rank-based alternative to one-way ANOVA. Ties are corrected for.

    Returns
    -------
    TestResult
        H with df and p, epsilon squared of ranks (``effectsize::rank_epsilon_squared``)
        with a percentile bootstrap CI (``n_boot`` resamples within groups,
        seeded for reproducibility), and eta squared based on H
        (``rstatix::kruskal_effsize``).

    Notes
    -----
    Matches R ``kruskal.test``. Follow a clear result with
    :func:`plainmetrics.posthoc` (``method="dunn"``, ``"conover"``,
    ``"nemenyi"`` or ``"dscf"``).
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    names, samples = samples_from(groups, data, y, group, minimum=1)
    if len(samples) < 2:
        raise ValueError("The Kruskal-Wallis test needs at least 2 groups.")
    pooled = np.concatenate(samples)
    if np.unique(pooled).size == 1:
        raise ValueError("All values are identical, so there is nothing to rank.")
    res = stats.kruskal(*samples)
    h, n, k = float(res.statistic), pooled.size, len(samples)

    def eps_of(ss):
        hh = stats.kruskal(*ss).statistic
        return hh / ((n**2 - 1) / (n + 1))

    eps = h / ((n**2 - 1) / (n + 1))
    eps_ci = fx.bootstrap_ci(eps_of, samples, conf, n_boot, seed) if n_boot else None
    eta_h = (h - k + 1) / (n - k)
    nums = M("H({df}) = {h}, {p}", "H({df}) = {h}, {p}", df=k - 1, h=num(h), p=pp(res.pvalue))
    return _result(
        kind="location",
        test="Kruskal-Wallis test",
        test_id="Uji Kruskal-Wallis",
        key="kruskal_wallis",
        stat=h,
        stat_name="H",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether {k} separate groups differ in their typical values, using ranks.",
            "Apakah {k} kelompok yang terpisah berbeda dalam nilai khasnya, memakai peringkat.",
            k=k,
        ),
        null=M(
            "all groups come from the same distribution", "semua kelompok berasal dari distribusi yang sama"
        ),
        nums=nums,
        effect=EffectSize(
            "epsilon squared (ranks)",
            float(eps),
            eps_ci,
            conf,
            size_word(eps, fx.ETA_CUTS),
            name_id="epsilon kuadrat (peringkat)",
        ),
        effects=[
            EffectSize(
                "eta squared (H)",
                float(eta_h),
                None,
                conf,
                size_word(eta_h, fx.ETA_CUTS),
                name_id="eta kuadrat (H)",
            )
        ],
        table=describe(names, samples),
        details={"df": k - 1, "n": int(n), "groups": names, "bootstrap": {"n_boot": n_boot, "seed": seed}},
        next_sig=M(
            "See which groups differ with a post-hoc test: pm.posthoc(df, y=..., group=..., method='dunn'). "
            "pm.which_posthoc() helps you choose.",
            "Lihat kelompok mana yang berbeda dengan uji post-hoc: pm.posthoc(df, y=..., group=..., "
            "method='dunn'). pm.which_posthoc() membantu memilih.",
        ),
    )


def van_der_waerden(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Van der Waerden (normal scores) test: do 2+ groups differ in typical values?

    Like Kruskal-Wallis, but ranks are turned into normal scores, which gives
    more power when the data are close to bell-shaped. Matches
    ``coin::normal_test`` (asymptotic).
    """
    return _score_test(
        groups,
        data,
        y,
        group,
        alpha,
        "normal",
        "Van der Waerden test",
        "Uji van der Waerden",
        "van_der_waerden",
        "location",
    )


def savage_test(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Savage (exponential scores) test: do 2+ groups differ, with extra weight on the largest values?

    Suited to skewed outcomes such as waiting times or lifetimes. Matches
    ``coin::savage_test`` (asymptotic).
    """
    return _score_test(
        groups, data, y, group, alpha, "savage", "Savage test", "Uji Savage", "savage", "location"
    )


def klotz_test(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Klotz (squared normal scores) test of equal spreads. Matches ``coin::klotz_test``."""
    return _score_test(
        groups, data, y, group, alpha, "klotz", "Klotz test (spread)", "Uji Klotz (sebaran)", "klotz", "scale"
    )


def conover_squared_ranks(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Conover's squared ranks test of equal spreads (squared ranks of distances from each group's mean).
    Matches ``coin::conover_test``."""
    return _score_test(
        groups,
        data,
        y,
        group,
        alpha,
        "conover",
        "Conover squared ranks test (spread)",
        "Uji peringkat kuadrat Conover (sebaran)",
        "conover_squared_ranks",
        "scale",
    )


def _score_test(groups, data, y, group, alpha, kind, test, test_id, key, question) -> TestResult:
    alpha = check_alpha(alpha)
    names, samples = samples_from(groups, data, y, group, minimum=1)
    if len(samples) < 2:
        raise ValueError(f"The {test} needs at least 2 groups.")
    stat, p, df, _ = _linear_rank(samples, kind)
    nums = M("chi-squared({df}) = {s}, {p}", "chi-kuadrat({df}) = {s}, {p}", df=df, s=num(stat), p=pp(p))
    checks = {
        "location": M(
            "Whether {k} groups differ in typical values, using scores of the ranks.",
            "Apakah {k} kelompok berbeda dalam nilai khas, memakai skor dari peringkat.",
            k=len(samples),
        ),
        "scale": M(
            "Whether {k} groups differ in spread, using scores of the ranks.",
            "Apakah {k} kelompok berbeda dalam sebaran, memakai skor dari peringkat.",
            k=len(samples),
        ),
    }[question]
    return _result(
        kind=question,
        test=test,
        test_id=test_id,
        key=key,
        stat=stat,
        stat_name="chi-squared",
        stat_name_id="chi-kuadrat",
        p=p,
        alpha=alpha,
        checks=checks,
        null=M(
            "all groups come from the same distribution", "semua kelompok berasal dari distribusi yang sama"
        ),
        nums=nums,
        table=describe(names, samples),
        details={"df": df, "groups": names},
    )


# ---------------------------------------------------------------------------------------------
# Spread (scale) tests for two or more groups
# ---------------------------------------------------------------------------------------------


def _scale_result(test, test_id, key, stat, stat_name, p, alpha, names, samples, details=None, nums=None):
    sds = [float(np.std(s, ddof=1)) for s in samples]
    mads = [float(stats.median_abs_deviation(s)) for s in samples]
    nums = nums or M("{st} = {s}, {p}", "{st} = {s}, {p}", st=stat_name, s=num(stat), p=pp(p))
    tab = describe(names, samples)
    tab["mad"] = mads
    return _result(
        kind="scale",
        test=test,
        test_id=test_id,
        key=key,
        stat=stat,
        stat_name=stat_name,
        p=p,
        alpha=alpha,
        checks=M(
            "Whether the groups differ in how spread out their values are, without assuming a bell shape.",
            "Apakah kelompok berbeda dalam seberapa menyebar nilainya, tanpa mengasumsikan bentuk lonceng.",
        ),
        null=M("the groups have the same spread", "kelompok memiliki sebaran yang sama"),
        nums=nums,
        table=tab,
        details={"sds": sds, "mads": mads, **(details or {})},
        next_sig=M(
            "If you were going to compare averages, use Welch's versions (pm.ttest, "
            "pm.anova_oneway(method='welch')) or pm.brunner_munzel().",
            "Jika Anda hendak membandingkan rata-rata, pakai versi Welch (pm.ttest, "
            "pm.anova_oneway(method='welch')) atau pm.brunner_munzel().",
        ),
    )


def fligner_killeen(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Fligner-Killeen test of equal spreads: robust to non-normal data and outliers.
    Matches R ``fligner.test``."""
    alpha = check_alpha(alpha)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("The Fligner-Killeen test needs at least 2 groups.")
    res = stats.fligner(*samples, center="median")
    nums = M(
        "chi-squared({df}) = {s}, {p}",
        "chi-kuadrat({df}) = {s}, {p}",
        df=len(samples) - 1,
        s=num(res.statistic),
        p=pp(res.pvalue),
    )
    return _scale_result(
        "Fligner-Killeen test (spread)",
        "Uji Fligner-Killeen (sebaran)",
        "fligner_killeen",
        float(res.statistic),
        "chi-squared",
        float(res.pvalue),
        alpha,
        names,
        samples,
        nums=nums,
    )


def ansari_bradley(
    *groups,
    data=None,
    y=None,
    group=None,
    alternative: str = "two-sided",
    method: str = "auto",
    alpha: float = 0.05,
) -> TestResult:
    """Ansari-Bradley test: do two groups with the same median differ in spread?
    Matches R ``ansari.test`` (exact without ties and n < 50, otherwise normal)."""
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    method = _method(method)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) != 2:
        raise ValueError("The Ansari-Bradley test compares exactly 2 groups.")
    a, b = samples
    pooled = np.concatenate([a, b])
    ties = len(np.unique(pooled)) < pooled.size
    if method == "auto":
        method = "exact" if (a.size < 50 and b.size < 50 and not ties) else "asymptotic"
    try:
        res = stats.ansari(a, b, alternative=alt, method=method)
    except TypeError:  # pragma: no cover - scipy before 1.16 chooses exact below 55 per group without ties
        res = stats.ansari(a, b, alternative=alt)
    return _scale_result(
        "Ansari-Bradley test (spread)",
        "Uji Ansari-Bradley (sebaran)",
        "ansari_bradley",
        float(res.statistic),
        "AB",
        float(res.pvalue),
        alpha,
        names,
        samples,
        details={"method": method},
    )


def mood_scale(
    *groups, data=None, y=None, group=None, alternative: str = "two-sided", alpha: float = 0.05
) -> TestResult:
    """Mood's two-sample test of spread (squared distance of ranks from the middle).
    Matches R ``mood.test``."""
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) != 2:
        raise ValueError("Mood's test of spread compares exactly 2 groups.")
    res = stats.mood(samples[0], samples[1], alternative=alt)
    return _scale_result(
        "Mood's test (spread)",
        "Uji Mood (sebaran)",
        "mood_scale",
        float(res.statistic),
        "Z",
        float(res.pvalue),
        alpha,
        names,
        samples,
    )


def siegel_tukey(
    *groups, data=None, y=None, group=None, alternative: str = "two-sided", alpha: float = 0.05
) -> TestResult:
    """Siegel-Tukey test: do two groups differ in spread?

    Values are ranked from both ends towards the middle (1 for the smallest,
    2 and 3 for the two largest, 4 and 5 for the next smallest, and so on),
    then compared with a Mann-Whitney test on those ranks, without
    continuity correction. Ties get the average of their Siegel-Tukey ranks.
    Following Siegel and Tukey (1960); checked against R ``wilcox.test`` on
    the same Siegel-Tukey ranks.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) != 2:
        raise ValueError("The Siegel-Tukey test compares exactly 2 groups.")
    a, b = samples
    a = a - np.median(a)
    b = b - np.median(b)
    pooled = np.concatenate([a, b])
    order = np.argsort(pooled, kind="mergesort")
    n = pooled.size
    st = np.empty(n)
    lo, hi, rank, turn = 0, n - 1, 1, 0
    seq = []
    while lo <= hi:
        if turn % 4 in (0, 3):
            seq.append(lo)
            lo += 1
        else:
            seq.append(hi)
            hi -= 1
        turn += 1
    for pos in seq:
        st[order[pos]] = rank
        rank += 1
    sorted_vals = pooled[order]
    for v in np.unique(sorted_vals):
        idx = pooled == v
        st[idx] = st[idx].mean()
    sa, sb = st[: a.size], st[a.size :]
    res = stats.mannwhitneyu(sa, sb, alternative=alt, use_continuity=False, method="asymptotic")
    return _scale_result(
        "Siegel-Tukey test (spread)",
        "Uji Siegel-Tukey (sebaran)",
        "siegel_tukey",
        float(res.statistic),
        "W",
        float(res.pvalue),
        alpha,
        names,
        samples,
        details={"note": "values centred on group medians first"},
    )


# ---------------------------------------------------------------------------------------------
# Median test, distribution tests
# ---------------------------------------------------------------------------------------------


def moods_median(
    *groups, data=None, y=None, group=None, correction: bool = True, alpha: float = 0.05
) -> TestResult:
    """Mood's median test: do 2+ groups have the same median?

    Counts the values above and at-or-below the overall median in each group
    and runs a chi-square test on that table (with Yates' correction for two
    groups). Matches R ``chisq.test`` on that table and ``scipy.stats.median_test``.
    """
    alpha = check_alpha(alpha)
    names, samples = samples_from(groups, data, y, group, minimum=1)
    if len(samples) < 2:
        raise ValueError("Mood's median test needs at least 2 groups.")
    stat, p, grand, tab = stats.median_test(*samples, ties="below", correction=correction)
    v = fx.cramers_v(
        float(stats.chi2_contingency(tab, correction=False)[0]), int(tab.sum()), 2, len(samples), 0.95
    )
    nums = M(
        "chi-squared({df}) = {s}, {p}; overall median {m}",
        "chi-kuadrat({df}) = {s}, {p}; median keseluruhan {m}",
        df=len(samples) - 1,
        s=num(stat),
        p=pp(p),
        m=num(grand),
    )
    table = describe(names, samples)
    table["above_median"] = tab[0]
    return _result(
        kind="location",
        test="Mood's median test",
        test_id="Uji median Mood",
        key="moods_median",
        stat=float(stat),
        stat_name="chi-squared",
        stat_name_id="chi-kuadrat",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether the groups have the same median, by counting values above the overall median.",
            "Apakah kelompok memiliki median yang sama, dengan menghitung nilai di atas median keseluruhan.",
        ),
        null=M("all groups share the same median", "semua kelompok memiliki median yang sama"),
        nums=nums,
        effect=v,
        table=table,
        details={"grand_median": float(grand), "contingency": tab},
        next_sig=M(
            "Mood's median test has low power; Kruskal-Wallis usually finds more. Report the medians.",
            "Uji median Mood memiliki daya rendah; Kruskal-Wallis biasanya menemukan lebih banyak. Laporkan "
            "mediannya.",
        ),
    )


_DISTS = {
    "norm": ("normal", "normal"),
    "expon": ("exponential", "eksponensial"),
    "uniform": ("uniform", "seragam"),
    "lognorm": ("log-normal", "log-normal"),
    "gamma": ("gamma", "gamma"),
    "weibull_min": ("Weibull", "Weibull"),
    "t": ("t", "t"),
    "logistic": ("logistic", "logistik"),
    "poisson": ("Poisson", "Poisson"),
}


def ks_test(
    x,
    y=None,
    *,
    dist: str = "norm",
    params: tuple = (),
    alternative: str = "two-sided",
    method: str = "auto",
    alpha: float = 0.05,
) -> TestResult:
    """Kolmogorov-Smirnov test: one sample against a named distribution, or two samples against each other.

    Parameters
    ----------
    x : array-like
    y : array-like, optional
        A second sample for the two-sample test.
    dist : str, default "norm"
        A scipy distribution name ("norm", "expon", "uniform", "lognorm",
        "gamma", ...). ``params`` gives its parameters, which must be known
        in advance. Estimating them from the same data makes the p-value too
        large: for normality with estimated mean and SD use
        :func:`plainmetrics.lilliefors`.
    method : {"auto", "exact", "asymptotic"}

    Notes
    -----
    Matches R ``ks.test(x, "pnorm", ...)`` and ``ks.test(x, y)``.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    method = _method(method)
    x = clean(x, "x", 2)
    if y is None:
        if not hasattr(stats, dist):
            raise ValueError(
                f"Unknown distribution {dist!r}; use a scipy.stats name such as 'norm' or 'expon'."
            )
        cdf = getattr(stats, dist)(*params).cdf
        res = stats.kstest(x, cdf, alternative=alt, method="auto" if method == "auto" else method)
        name_en, name_id = _DISTS.get(dist, (dist, dist))
        nums = M("D = {d}, {p}", "D = {d}, {p}", d=num(res.statistic), p=pp(res.pvalue))
        return _result(
            kind="dist1",
            test="Kolmogorov-Smirnov test (one sample)",
            test_id="Uji Kolmogorov-Smirnov (satu sampel)",
            key="ks_one",
            stat=float(res.statistic),
            stat_name="D",
            p=float(res.pvalue),
            alpha=alpha,
            checks=M(
                "Whether the data follow a {d} distribution with the given parameters.",
                "Apakah data mengikuti distribusi {d_id} dengan parameter yang diberikan.",
                d=name_en,
                d_id=name_id,
            ),
            null=M("the data follow that distribution", "data mengikuti distribusi itu"),
            nums=nums,
            details={"dist": dist, "params": tuple(params)},
            extra={"dist": name_en},
        )
    yv = clean(y, "y", 2)
    res = stats.ks_2samp(x, yv, alternative=alt, method="auto" if method == "auto" else method)
    nums = M("D = {d}, {p}", "D = {d}, {p}", d=num(res.statistic), p=pp(res.pvalue))
    return _result(
        kind="dist2",
        test="Kolmogorov-Smirnov test (two samples)",
        test_id="Uji Kolmogorov-Smirnov (dua sampel)",
        key="ks_two",
        stat=float(res.statistic),
        stat_name="D",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether two samples come from the same distribution, using the largest gap between their "
            "cumulative shares.",
            "Apakah dua sampel berasal dari distribusi yang sama, memakai selisih terbesar antara proporsi "
            "kumulatifnya.",
        ),
        null=M(
            "both samples come from the same distribution", "kedua sampel berasal dari distribusi yang sama"
        ),
        nums=nums,
        details={"location": float(getattr(res, "statistic_location", np.nan))},
    )


def cramer_von_mises(x, y=None, *, dist: str = "norm", params: tuple = (), alpha: float = 0.05) -> TestResult:
    """Cramer-von Mises test: one sample against a distribution, or two samples.

    Uses the whole gap between the cumulative shares, not only the largest
    point, so it often has more power than Kolmogorov-Smirnov. Matches
    ``goftest::cvm.test`` (one sample) and ``scipy.stats.cramervonmises_2samp``.
    """
    alpha = check_alpha(alpha)
    x = clean(x, "x", 2)
    if y is None:
        if not hasattr(stats, dist):
            raise ValueError(f"Unknown distribution {dist!r}.")
        res = stats.cramervonmises(x, getattr(stats, dist)(*params).cdf)
        name_en, name_id = _DISTS.get(dist, (dist, dist))
        nums = M("W-squared = {w}, {p}", "W-kuadrat = {w}, {p}", w=num(res.statistic), p=pp(res.pvalue))
        return _result(
            kind="dist1",
            test="Cramer-von Mises test (one sample)",
            test_id="Uji Cramer-von Mises (satu sampel)",
            key="cvm_one",
            stat=float(res.statistic),
            stat_name="W-squared",
            stat_name_id="W-kuadrat",
            p=float(res.pvalue),
            alpha=alpha,
            checks=M(
                "Whether the data follow a {d} distribution with the given parameters.",
                "Apakah data mengikuti distribusi {d_id} dengan parameter yang diberikan.",
                d=name_en,
                d_id=name_id,
            ),
            null=M("the data follow that distribution", "data mengikuti distribusi itu"),
            nums=nums,
            extra={"dist": name_en},
        )
    yv = clean(y, "y", 2)
    res = stats.cramervonmises_2samp(x, yv)
    nums = M("T = {t}, {p}", "T = {t}, {p}", t=num(res.statistic), p=pp(res.pvalue))
    return _result(
        kind="dist2",
        test="Cramer-von Mises test (two samples)",
        test_id="Uji Cramer-von Mises (dua sampel)",
        key="cvm_two",
        stat=float(res.statistic),
        stat_name="T",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether two samples come from the same distribution.",
            "Apakah dua sampel berasal dari distribusi yang sama.",
        ),
        null=M(
            "both samples come from the same distribution", "kedua sampel berasal dari distribusi yang sama"
        ),
        nums=nums,
    )


def anderson_ksamp(*groups, data=None, y=None, group=None, alpha: float = 0.05) -> TestResult:
    """Anderson-Darling k-sample test: do 2+ samples come from the same distribution?

    Gives extra weight to the tails. Uses the midrank version (Scholz and
    Stephens, 1987, version 2). The standardized statistic T.AD matches
    ``kSamples::ad.test`` (version 2). The asymptotic p-value interpolates
    Scholz and Stephens' table as ``scipy.stats.anderson_ksamp``; kSamples
    uses a longer table, so p-values agree to about two significant digits.
    """
    alpha = check_alpha(alpha)
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("The Anderson-Darling k-sample test needs at least 2 groups.")
    try:
        res = stats.anderson_ksamp(samples, variant="midrank")
    except TypeError:  # pragma: no cover - scipy before 1.17
        res = stats.anderson_ksamp(samples, midrank=True)
    stat, p = float(res.statistic), float(res.pvalue)
    nums = M("T.AD = {a}, {p}", "T.AD = {a}, {p}", a=num(stat), p=pp(p))
    return _result(
        kind="dist2",
        test="Anderson-Darling k-sample test",
        test_id="Uji Anderson-Darling k-sampel",
        key="anderson_ksamp",
        stat=stat,
        stat_name="T.AD",
        p=p,
        alpha=alpha,
        checks=M(
            "Whether {k} samples come from the same distribution, with extra weight on the tails.",
            "Apakah {k} sampel berasal dari distribusi yang sama, dengan bobot lebih pada ekor.",
            k=len(samples),
        ),
        null=M(
            "all samples come from the same distribution", "semua sampel berasal dari distribusi yang sama"
        ),
        nums=nums,
        table=describe(names, samples),
    )


# ---------------------------------------------------------------------------------------------
# Blocked (repeated) designs: Friedman, Quade, Page, Kendall's W
# ---------------------------------------------------------------------------------------------


def friedman(
    data,
    *,
    y=None,
    within=None,
    subject=None,
    alpha: float = 0.05,
    conf_level: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> TestResult:
    """Friedman test: do 3+ conditions measured on the same cases differ in typical values?

    The rank-based alternative to one-way repeated-measures ANOVA. Each case
    (block) ranks its own conditions.

    Parameters
    ----------
    data : wide table (rows: cases, columns: conditions) or long DataFrame
        For long data, name ``y``, ``within`` and ``subject``.

    Returns
    -------
    TestResult
        Friedman chi-square, and Kendall's W (agreement, 0 to 1) with a
        bootstrap CI over cases.

    Notes
    -----
    Matches R ``friedman.test`` and ``rstatix::friedman_effsize``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    mat, conds, _ = blocks_from(data, y, within, subject)
    n, k = mat.shape
    if k < 2:
        raise ValueError("The Friedman test needs at least 2 conditions.")
    chi = _friedman_stat(mat)
    p = float(stats.chi2.sf(chi, k - 1))
    w = chi / (n * (k - 1))
    ci = (
        fx.bootstrap_rows_ci(lambda m: _friedman_stat(m) / (m.shape[0] * (k - 1)), mat, conf, n_boot, seed)
        if n_boot
        else None
    )
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    table = pd.DataFrame(
        {"condition": conds, "median": np.median(mat, axis=0), "mean_rank": ranks.mean(axis=0)}
    )
    nums = M(
        "chi-squared({df}) = {c}, {p}, n = {n}",
        "chi-kuadrat({df}) = {c}, {p}, n = {n}",
        df=k - 1,
        c=num(chi),
        p=pp(p),
        n=n,
    )
    return _result(
        kind="blocks",
        test="Friedman test",
        test_id="Uji Friedman",
        key="friedman",
        stat=float(chi),
        stat_name="chi-squared",
        stat_name_id="chi-kuadrat",
        p=p,
        alpha=alpha,
        checks=M(
            "Whether {k} conditions measured on the same {n} cases differ, ranking the conditions within "
            "each case.",
            "Apakah {k} kondisi yang diukur pada {n} kasus yang sama berbeda, dengan memeringkat kondisi di "
            "dalam tiap kasus.",
            k=k,
            n=n,
        ),
        null=M(
            "every condition is equally likely to rank first",
            "setiap kondisi sama mungkinnya menempati peringkat pertama",
        ),
        nums=nums,
        effect=EffectSize("Kendall's W", float(w), ci, conf, size_word(w, fx.W_CUTS), name_id="W Kendall"),
        table=table,
        details={"df": k - 1, "n": n, "conditions": conds},
        next_sig=M(
            "See which conditions differ with pm.posthoc_blocks(data, method='nemenyi' or 'conover').",
            "Lihat kondisi mana yang berbeda dengan pm.posthoc_blocks(data, method='nemenyi' atau 'conover').",
        ),
    )


def _friedman_stat(mat: np.ndarray) -> float:
    n, k = mat.shape
    r = np.apply_along_axis(stats.rankdata, 1, mat)
    rj = r.sum(axis=0)
    ties = 0.0
    for row in mat:
        _, c = np.unique(row, return_counts=True)
        ties += (c**3 - c).sum()
    num_ = 12 * ((rj - n * (k + 1) / 2) ** 2).sum()
    den = n * k * (k + 1) - ties / (k - 1)
    if den == 0:
        raise ValueError("Every case gave all conditions the same value, so there is nothing to rank.")
    return float(num_ / den)


def kendalls_w(data, *, y=None, within=None, subject=None, alpha: float = 0.05) -> TestResult:
    """Kendall's coefficient of concordance W: do raters (rows) agree on the order of items (columns)?

    W runs from 0 (no agreement) to 1 (complete agreement), corrected for
    ties; the test is Friedman's chi-square. Same numbers as :func:`friedman`,
    worded for agreement between raters.
    """
    r = friedman(data, y=y, within=within, subject=subject, alpha=alpha, n_boot=0)
    w = r.effect.value if r.effect is not None else float("nan")
    p_val = r.p_value if r.p_value is not None else 1.0
    sig = bool(p_val < alpha)
    nums = M(
        "W = {w}, chi-squared({df}) = {c}, {p}",
        "W = {w}, chi-kuadrat({df}) = {c}, {p}",
        w=num(w),
        df=r.details["df"],
        c=num(r.statistic),
        p=pp(r.p_value),
    )
    return make(
        test="Kendall's W (agreement)",
        test_id="W Kendall (kesepakatan)",
        key="kendalls_w",
        statistic=w,
        p_value=r.p_value,
        alpha=alpha,
        significant=sig,
        statistic_name="W",
        checks=M(
            "Whether the raters agree on how to order the items.",
            "Apakah para penilai sepakat dalam mengurutkan item.",
        ),
        null=M("the raters' orders are unrelated", "urutan para penilai tidak saling berkaitan"),
        verdict=(
            M(
                "The raters agree beyond chance ({nums}).",
                "Para penilai sepakat melebihi kebetulan ({nums}).",
                nums=nums,
            )
            if sig
            else M(
                "No clear agreement among the raters ({nums}).",
                "Tidak ada kesepakatan jelas di antara penilai ({nums}).",
                nums=nums,
            )
        ),
        meaning=M(
            "W of {w} means {lvl} agreement.",
            "W sebesar {w} berarti kesepakatan {lvl_id}.",
            w=num(w),
            lvl={"negligible": "almost no", "small": "weak", "medium": "moderate", "large": "strong"}[
                size_word(w, fx.W_CUTS)
            ],
            lvl_id={"negligible": "hampir tidak ada", "small": "lemah", "medium": "sedang", "large": "kuat"}[
                size_word(w, fx.W_CUTS)
            ],
        ),
        next_step=M("Report W, chi-square, df and p.", "Laporkan W, chi-kuadrat, df dan p."),
        effect=r.effect,
        table=r.table,
        details=r.details,
    )


def quade(data, *, y=None, within=None, subject=None, alpha: float = 0.05) -> TestResult:
    """Quade test: do 3+ conditions measured on the same cases differ?

    Like Friedman's test, but cases with a wider range of values count more.
    Often more powerful than Friedman with few conditions. Matches R
    ``quade.test``.
    """
    alpha = check_alpha(alpha)
    mat, conds, _ = blocks_from(data, y, within, subject)
    b, k = mat.shape
    r = np.apply_along_axis(stats.rankdata, 1, mat)
    q = stats.rankdata(mat.max(axis=1) - mat.min(axis=1))
    s = q[:, None] * (r - (k + 1) / 2)
    a = (s**2).sum()
    bb = (s.sum(axis=0) ** 2).sum() / b
    if a == bb:
        raise ValueError(
            "The Quade statistic cannot be computed for these data (no variation between ranks)."
        )
    f = (b - 1) * bb / (a - bb)
    df1, df2 = k - 1, (b - 1) * (k - 1)
    p = float(stats.f.sf(f, df1, df2))
    nums = M("F({d1}, {d2}) = {f}, {p}", "F({d1}, {d2}) = {f}, {p}", d1=df1, d2=df2, f=num(f), p=pp(p))
    table = pd.DataFrame({"condition": conds, "median": np.median(mat, axis=0), "mean_rank": r.mean(axis=0)})
    return _result(
        kind="blocks",
        test="Quade test",
        test_id="Uji Quade",
        key="quade",
        stat=float(f),
        stat_name="F",
        p=p,
        alpha=alpha,
        checks=M(
            "Whether {k} conditions on the same cases differ, giving more weight to cases whose values vary "
            "more.",
            "Apakah {k} kondisi pada kasus yang sama berbeda, dengan bobot lebih pada kasus yang nilainya lebih "
            "bervariasi.",
            k=k,
        ),
        null=M("the conditions do not differ", "kondisi tidak berbeda"),
        nums=nums,
        table=table,
        details={"df1": df1, "df2": df2, "conditions": conds},
        next_sig=M(
            "See which conditions differ with pm.posthoc_blocks(data, method='quade').",
            "Lihat kondisi mana yang berbeda dengan pm.posthoc_blocks(data, method='quade').",
        ),
    )


def page_trend(
    data,
    *,
    y=None,
    within=None,
    subject=None,
    predicted_ranks=None,
    method: str = "auto",
    alpha: float = 0.05,
) -> TestResult:
    """Page's trend test: do values rise steadily across ordered conditions measured on the same cases?

    The columns must be in the predicted order, from expected lowest to
    expected highest (or give ``predicted_ranks``). Matches
    ``scipy.stats.page_trend_test`` (exact for small samples) and Page (1963).
    """
    alpha = check_alpha(alpha)
    method = _method(method)
    mat, conds, _ = blocks_from(data, y, within, subject)
    res = stats.page_trend_test(mat, predicted_ranks=predicted_ranks, method=method)
    nums = M("L = {l}, {p}", "L = {l}, {p}", l=num(res.statistic, 1), p=pp(res.pvalue))
    return _result(
        kind="trend",
        test="Page's trend test",
        test_id="Uji tren Page",
        key="page_trend",
        stat=float(res.statistic),
        stat_name="L",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether values rise steadily across conditions in the predicted order, for the same cases.",
            "Apakah nilai naik secara teratur di sepanjang kondisi sesuai urutan yang diprediksi, pada kasus "
            "yang sama.",
        ),
        null=M("there is no trend across the conditions", "tidak ada tren di sepanjang kondisi"),
        nums=nums,
        details={"method": res.method, "conditions": conds},
    )


# ---------------------------------------------------------------------------------------------
# Trend across ordered independent groups: Jonckheere-Terpstra
# ---------------------------------------------------------------------------------------------


def jonckheere_terpstra(
    *groups,
    data=None,
    y=None,
    group=None,
    alternative: str = "two-sided",
    method: str = "auto",
    n_perm: int = 20000,
    seed: int = 0,
    alpha: float = 0.05,
) -> TestResult:
    """Jonckheere-Terpstra test: do values rise (or fall) steadily across ordered groups?

    Give the groups in their natural order (for example low, medium, high
    dose). More powerful than Kruskal-Wallis when an ordered pattern is
    expected.

    Parameters
    ----------
    alternative : {"two-sided", "greater", "less"}
        "greater" means values increase with the group order.
    method : {"auto", "exact", "asymptotic"}
        "exact" uses the permutation distribution (exact enumeration for
        small samples without ties, otherwise ``n_perm`` seeded random
        permutations). "asymptotic" uses the normal approximation with the
        variance corrected for ties (Hollander and Wolfe). "auto" is exact
        without ties when the total is below 50.

    Notes
    -----
    The statistic and its asymptotic p-value match ``kSamples::jt.test``.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    method = _method(method)
    names, samples = samples_from(groups, data, y, group, minimum=1)
    if len(samples) < 2:
        raise ValueError("The Jonckheere-Terpstra test needs at least 2 ordered groups.")
    jt = _jt_stat(samples)
    pooled = np.concatenate(samples)
    ns = np.array([s.size for s in samples])
    N = pooled.size
    mean = (N**2 - (ns**2).sum()) / 4
    _, t = np.unique(pooled, return_counts=True)
    var = (
        (N * (N - 1) * (2 * N + 5) - (ns * (ns - 1) * (2 * ns + 5)).sum() - (t * (t - 1) * (2 * t + 5)).sum())
        / 72
        + (ns * (ns - 1) * (ns - 2)).sum() * (t * (t - 1) * (t - 2)).sum() / (36 * N * (N - 1) * (N - 2))
        + (ns * (ns - 1)).sum() * (t * (t - 1)).sum() / (8 * N * (N - 1))
    )
    z = (jt - mean) / math.sqrt(var)
    ties = int(np.max(t)) > 1
    use_exact = method == "exact" or (method == "auto" and N < 50 and not ties)
    how = "asymptotic"
    if use_exact:
        perm = _jt_perm(samples, n_perm, seed)
        how = perm[1]
        dist = perm[0]
        pu = float((dist >= jt - 1e-9).mean())
        pl = float((dist <= jt + 1e-9).mean())
        p = {"greater": pu, "less": pl, "two-sided": min(1.0, 2 * min(pu, pl))}[alt]
    else:
        p = {"greater": stats.norm.sf(z), "less": stats.norm.cdf(z), "two-sided": 2 * stats.norm.sf(abs(z))}[
            alt
        ]
    tau = (jt - mean) / (N**2 - (ns**2).sum()) * 2
    nums = M("JT = {j}, z = {z}, {p}", "JT = {j}, z = {z}, {p}", j=num(jt, 1), z=num(z), p=pp(p))
    return _result(
        kind="trend",
        test="Jonckheere-Terpstra test",
        test_id="Uji Jonckheere-Terpstra",
        key="jonckheere",
        stat=float(jt),
        stat_name="JT",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether values rise or fall steadily across {k} groups given in their natural order.",
            "Apakah nilai naik atau turun secara teratur di sepanjang {k} kelompok yang diberikan sesuai urutan "
            "alaminya.",
            k=len(samples),
        ),
        null=M(
            "there is no ordered trend across the groups", "tidak ada tren berurutan di sepanjang kelompok"
        ),
        nums=nums,
        effect=EffectSize(
            "Kendall's tau (JT)",
            float(tau),
            None,
            0.95,
            size_word(tau, fx.R_CUTS),
            name_id="tau Kendall (JT)",
        ),
        table=describe(names, samples),
        details={"z": float(z), "variance": float(var), "p_method": how, "groups": names},
    )


def _jt_stat(samples: list[np.ndarray]) -> float:
    total = 0.0
    for i, j in combinations(range(len(samples)), 2):
        d = np.subtract.outer(samples[j], samples[i])
        total += (d > 0).sum() + 0.5 * (d == 0).sum()
    return float(total)


def _jt_perm(samples, n_perm, seed):
    pooled = np.concatenate(samples)
    sizes = [s.size for s in samples]
    cuts = np.cumsum(sizes)[:-1]
    N = pooled.size
    from math import factorial

    n_ways = factorial(N)
    for s in sizes:
        n_ways //= factorial(s)
    if n_ways <= 50_000:
        idx_all = np.arange(N)
        dist = []

        def rec(remaining, k, chosen):
            if k == len(sizes) - 1:
                parts = [*chosen, list(remaining)]
                dist.append(_jt_stat([pooled[p] for p in parts]))
                return
            for comb in combinations(remaining, sizes[k]):
                rest = [i for i in remaining if i not in comb]
                rec(rest, k + 1, [*chosen, list(comb)])

        rec(list(idx_all), 0, [])
        return np.array(dist), "exact"
    rng = np.random.default_rng(seed)
    sims = np.empty(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(pooled)
        sims[b] = _jt_stat(np.split(perm, cuts))
    obs = _jt_stat(samples)
    return np.append(sims, obs), f"Monte Carlo ({n_perm} permutations, seed {seed})"


# ---------------------------------------------------------------------------------------------
# Randomness and trend in one series
# ---------------------------------------------------------------------------------------------


def runs_test(x, *, cutoff="median", alternative: str = "two-sided", alpha: float = 0.05) -> TestResult:
    """Wald-Wolfowitz runs test: is the order of values random?

    Values are split into above and below ``cutoff`` (the median by default;
    values equal to it are dropped), and the number of runs is compared with
    what chance gives. Too few runs means clustering or a trend; too many
    means alternation. Matches R ``tseries::runs.test`` on the same signs.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        raise ValueError("The runs test needs at least 3 values.")
    c = (
        float(np.median(x))
        if cutoff == "median"
        else (float(np.mean(x)) if cutoff == "mean" else float(cutoff))
    )
    s = x[x != c] > c
    return _runs(s, alt, alpha, "Runs test (randomness)", "Uji run (keacakan)", "runs_test", c)


def _runs(
    s: np.ndarray, alt: str, alpha: float, test: str, test_id: str, key: str, cutoff=None
) -> TestResult:
    n1, n2 = int(s.sum()), int((~s).sum())
    if n1 == 0 or n2 == 0:
        raise ValueError("All values fall on one side, so runs cannot be counted.")
    runs = 1 + int((s[1:] != s[:-1]).sum())
    n = n1 + n2
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n**2 * (n - 1))
    z = (runs - mu) / math.sqrt(var)
    p = {"two-sided": 2 * stats.norm.sf(abs(z)), "less": stats.norm.cdf(z), "greater": stats.norm.sf(z)}[alt]
    nums = M(
        "{r} runs (expected {e}), z = {z}, {p}",
        "{r} run (harapan {e}), z = {z}, {p}",
        r=runs,
        e=num(mu, 1),
        z=num(z),
        p=pp(p),
    )
    return _result(
        kind="random",
        test=test,
        test_id=test_id,
        key=key,
        stat=float(z),
        stat_name="z",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether values above and below the cut-off follow each other in random order.",
            "Apakah nilai di atas dan di bawah batas muncul dalam urutan acak.",
        ),
        null=M("the order is random", "urutannya acak"),
        nums=nums,
        details={"runs": runs, "n_above": n1, "n_below": n2, "expected_runs": mu, "cutoff": cutoff},
        next_sig=M(
            "Plot the values in order. For a time series, check for trend (pm.mann_kendall) and "
            "autocorrelation (pm.ljung_box).",
            "Gambarkan nilai sesuai urutan. Untuk deret waktu, periksa tren (pm.mann_kendall) dan "
            "autokorelasi (pm.ljung_box).",
        ),
    )


def wald_wolfowitz(x, y, *, alpha: float = 0.05) -> TestResult:
    """Wald-Wolfowitz two-sample runs test: do two samples come from the same distribution?

    Sorts both samples together and counts runs of group labels; few runs
    mean the samples separate. One-sided (too few runs), normal approximation.
    Ties between the samples are not allowed. Matches R
    ``tseries::runs.test(..., alternative = "less")`` on the label sequence.
    """
    alpha = check_alpha(alpha)
    a, b = clean(x, "x", 2), clean(y, "y", 2)
    if np.intersect1d(a, b).size:
        raise ValueError(
            "Some values appear in both samples; the two-sample runs test needs no ties between them."
        )
    labels = np.concatenate([np.ones(a.size, bool), np.zeros(b.size, bool)])
    order = np.argsort(np.concatenate([a, b]), kind="mergesort")
    r = _runs(
        labels[order],
        "less",
        alpha,
        "Wald-Wolfowitz runs test (two samples)",
        "Uji run Wald-Wolfowitz (dua sampel)",
        "wald_wolfowitz",
    )
    r.msgs["checks"] = M(
        "Whether two samples mix evenly when sorted together; few runs of the same label mean they differ.",
        "Apakah dua sampel bercampur merata bila diurutkan bersama; sedikit run label yang sama "
        "berarti keduanya berbeda.",
    )
    r.checks = r.msgs["checks"].render("en")
    return r


def mann_kendall(x, *, alternative: str = "two-sided", alpha: float = 0.05) -> TestResult:
    """Mann-Kendall trend test: does a series rise or fall over time (not necessarily in a straight line)?

    Uses Kendall's S of the values against their order, with the variance
    corrected for ties and a continuity correction. Matches R
    ``cor.test(x, seq_along(x), method = "kendall", exact = FALSE, continuity = TRUE)``
    for the p-value and gives Sen's slope with its confidence interval.
    Assumes no autocorrelation; with autocorrelated data the p-value is too small.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    x = clean(x, "x", 4)
    n = x.size
    t = np.arange(n, dtype=float)
    s = float(sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n)))
    _, cnt = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - (cnt * (cnt - 1) * (2 * cnt + 5)).sum()) / 18
    sc = s - math.copysign(1, s) if s != 0 else 0.0
    if alt == "greater":
        sc = s - 1
    elif alt == "less":
        sc = s + 1
    z = sc / math.sqrt(var)
    p = {"two-sided": 2 * stats.norm.sf(abs(z)), "greater": stats.norm.sf(z), "less": stats.norm.cdf(z)}[alt]
    tau = stats.kendalltau(t, x).statistic
    ts = stats.theilslopes(x, t)
    nums = M(
        "S = {s}, z = {z}, {p}; Sen's slope {sl} per step",
        "S = {s}, z = {z}, {p}; kemiringan Sen {sl} per langkah",
        s=num(s, 0),
        z=num(z),
        p=pp(p),
        sl=num(ts.slope),
    )
    return _result(
        kind="trend",
        test="Mann-Kendall trend test",
        test_id="Uji tren Mann-Kendall",
        key="mann_kendall",
        stat=s,
        stat_name="S",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether the series tends to go up or down over time.",
            "Apakah deret cenderung naik atau turun seiring waktu.",
        ),
        null=M("there is no trend over time", "tidak ada tren seiring waktu"),
        nums=nums,
        effect=EffectSize(
            "Kendall's tau-b", float(tau), None, 0.95, size_word(tau, fx.R_CUTS), name_id="tau-b Kendall"
        ),
        effects=[
            EffectSize(
                "Sen's slope",
                float(ts.slope),
                (float(ts.low_slope), float(ts.high_slope)),
                0.95,
                None,
                name_id="kemiringan Sen",
            )
        ],
        details={"z": float(z), "variance": float(var)},
    )


def cox_stuart(x, *, alternative: str = "two-sided", alpha: float = 0.05) -> TestResult:
    """Cox-Stuart trend test: pairs each value in the first half with one in the second half and
    runs a sign test on the changes. Simple and assumption-light (Cox and Stuart, 1955).
    Matches R ``binom.test`` on the same signs."""
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    x = clean(x, "x", 4)
    n = x.size
    c = n // 2
    first, second = x[:c], x[n - c :]
    d = second - first
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    if pos + neg == 0:
        raise ValueError("No pair changed, so the Cox-Stuart test has nothing to count.")
    res = stats.binomtest(pos, pos + neg, 0.5, alternative=alt)
    nums = M(
        "{pos} up and {neg} down, {p}", "{pos} naik dan {neg} turun, {p}", pos=pos, neg=neg, p=pp(res.pvalue)
    )
    return _result(
        kind="trend",
        test="Cox-Stuart trend test",
        test_id="Uji tren Cox-Stuart",
        key="cox_stuart",
        stat=float(pos),
        stat_name="increases",
        stat_name_id="kenaikan",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether later values tend to be higher (or lower) than earlier ones.",
            "Apakah nilai belakangan cenderung lebih tinggi (atau rendah) daripada nilai awal.",
        ),
        null=M("there is no trend", "tidak ada tren"),
        nums=nums,
        details={"up": pos, "down": neg},
    )


# ---------------------------------------------------------------------------------------------
# Rank correlation
# ---------------------------------------------------------------------------------------------


def _pairs(x, y, data):
    if data is not None:
        x, y = data[x], data[y]
    a = pd.to_numeric(pd.Series(np.asarray(x).ravel()), errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(np.asarray(y).ravel()), errors="coerce").to_numpy(dtype=float)
    if a.size != b.size:
        raise ValueError(f"x and y need the same length; got {a.size} and {b.size}.")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 4:
        raise ValueError("A rank correlation needs at least 4 complete pairs.")
    return a, b


def spearman(
    x,
    y,
    *,
    data=None,
    alternative: str = "two-sided",
    method: str = "auto",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Spearman's rank correlation rho: do two variables rise and fall together (not only in a straight line)?

    Parameters
    ----------
    method : {"auto", "exact", "asymptotic"}
        "exact" uses the full permutation distribution (n up to 9 without
        ties, as R's exact method). "asymptotic" uses the t approximation.
        "auto" is exact for n <= 9 without ties.

    Returns
    -------
    TestResult
        rho with a Fisher-z confidence interval using the Bonett-Wright
        (2000) standard error, sqrt((1 + rho^2 / 2) / (n - 3)).

    Notes
    -----
    Matches R ``cor.test(x, y, method = "spearman", exact = ...)``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    method = _method(method)
    a, b = _pairs(x, y, data)
    n = a.size
    rho = float(stats.spearmanr(a, b).statistic)
    ties = len(np.unique(a)) < n or len(np.unique(b)) < n
    use_exact = (method == "exact" or (method == "auto" and n <= 9)) and not ties and n <= 9
    if use_exact:
        rb = stats.rankdata(b)
        ra = stats.rankdata(a)
        d_obs = ((ra - rb) ** 2).sum()
        ds = np.array([((ra - np.array(perm)) ** 2).sum() for perm in permutations(rb)])
        pl = float((ds >= d_obs - 1e-9).mean())  # small D = positive rho
        pu = float((ds <= d_obs + 1e-9).mean())
        p = {"greater": pu, "less": pl, "two-sided": min(1.0, 2 * min(pu, pl))}[alt]
    else:
        t = (
            rho * math.sqrt((n - 2) / max(1e-300, 1 - rho**2))
            if abs(rho) < 1
            else math.copysign(math.inf, rho)
        )
        p = {
            "two-sided": 2 * stats.t.sf(abs(t), n - 2),
            "greater": stats.t.sf(t, n - 2),
            "less": stats.t.cdf(t, n - 2),
        }[alt]
    se = math.sqrt((1 + rho**2 / 2) / (n - 3))
    ci = fx.fisher_z_ci(rho, se, conf, alt)
    nums = M("rho = {r}, {p}, n = {n}", "rho = {r}, {p}, n = {n}", r=num(rho), p=pp(p), n=n)
    return _result(
        kind="corr",
        test="Spearman's rank correlation",
        test_id="Korelasi peringkat Spearman",
        key="spearman",
        stat=rho,
        stat_name="rho",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether two variables tend to rise and fall together, using their ranks.",
            "Apakah dua variabel cenderung naik dan turun bersama, memakai peringkatnya.",
        ),
        null=M("the ranks are unrelated (rho = 0)", "peringkatnya tidak berkaitan (rho = 0)"),
        nums=nums,
        effect=EffectSize("Spearman's rho", rho, ci, conf, size_word(rho, fx.R_CUTS), name_id="rho Spearman"),
        details={"n": n, "exact": use_exact, "ties": bool(ties)},
    )


def kendall(
    x,
    y,
    *,
    data=None,
    variant: str = "b",
    alternative: str = "two-sided",
    method: str = "auto",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Kendall's rank correlation tau: the balance of pairs that agree versus disagree in order.

    Parameters
    ----------
    variant : {"b", "c"}, default "b"
        tau-b corrects for ties (best for square tables and most data);
        tau-c (Stuart's) suits rectangular tables of ordered categories.
    method : {"auto", "exact", "asymptotic"}
        "auto" is exact for n < 50 without ties, as R.

    Returns
    -------
    TestResult
        tau with a Fisher-z confidence interval using the Fieller and others
        (1957) standard error, sqrt(0.437 / (n - 4)).

    Notes
    -----
    Matches R ``cor.test(x, y, method = "kendall")``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    method = _method(method)
    if variant not in ("b", "c"):
        raise ValueError("variant must be 'b' or 'c'.")
    a, b = _pairs(x, y, data)
    n = a.size
    ties = len(np.unique(a)) < n or len(np.unique(b)) < n
    m = method
    if m == "auto":
        m = "exact" if (n < 50 and not ties) else "asymptotic"
    if m == "exact" and ties:
        m = "asymptotic"
    res = stats.kendalltau(a, b, variant=variant, alternative=alt, method=m)
    tau = float(res.statistic)
    se = math.sqrt(0.437 / (n - 4)) if n > 4 else float("nan")
    ci = fx.fisher_z_ci(tau, se, conf, alt) if math.isfinite(se) else None
    nums = M(
        "tau-{v} = {t}, {p}, n = {n}",
        "tau-{v} = {t}, {p}, n = {n}",
        v=variant,
        t=num(tau),
        p=pp(res.pvalue),
        n=n,
    )
    return _result(
        kind="corr",
        test=f"Kendall's tau-{variant}",
        test_id=f"tau-{variant} Kendall",
        key="kendall",
        stat=tau,
        stat_name=f"tau-{variant}",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "Whether pairs of cases tend to be ordered the same way on both variables.",
            "Apakah pasangan kasus cenderung berurutan sama pada kedua variabel.",
        ),
        null=M("the orders are unrelated (tau = 0)", "urutannya tidak berkaitan (tau = 0)"),
        nums=nums,
        effect=EffectSize(
            f"Kendall's tau-{variant}",
            tau,
            ci,
            conf,
            size_word(tau, fx.R_CUTS),
            name_id=f"tau-{variant} Kendall",
        ),
        details={"n": n, "method": m},
    )


def goodman_kruskal_gamma(x, y, *, data=None, alpha: float = 0.05, conf_level: float = 0.95) -> TestResult:
    """Goodman and Kruskal's gamma: association between two ordered variables, ignoring tied pairs.

    The asymptotic standard error is Goodman and Kruskal's (1963) ASE1, as
    used by SPSS and ``DescTools::GoodmanKruskalGamma``; the p-value uses the
    ASE under no association (ASE0).
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    a, b = _pairs(x, y, data)
    tab = pd.crosstab(a, b).to_numpy(dtype=float)
    r, c = tab.shape
    conc = np.zeros_like(tab)
    disc = np.zeros_like(tab)
    for i in range(r):
        for j in range(c):
            conc[i, j] = tab[:i, :j].sum() + tab[i + 1 :, j + 1 :].sum()
            disc[i, j] = tab[:i, j + 1 :].sum() + tab[i + 1 :, :j].sum()
    P = (tab * conc).sum()
    Q = (tab * disc).sum()
    if P + Q == 0:
        raise ValueError("Every pair is tied, so gamma cannot be computed.")
    g = (P - Q) / (P + Q)
    ase1 = 4 / (P + Q) ** 2 * math.sqrt((tab * (Q * conc - P * disc) ** 2).sum())
    ase0 = 2 / (P + Q) * math.sqrt((tab * (conc - disc) ** 2).sum() - (P - Q) ** 2 / tab.sum())
    z = g / ase0 if ase0 > 0 else float("inf")
    p = float(2 * stats.norm.sf(abs(z)))
    q = stats.norm.ppf(1 - (1 - conf) / 2)
    ci = (max(-1.0, g - q * ase1), min(1.0, g + q * ase1))
    nums = M("gamma = {g}, z = {z}, {p}", "gamma = {g}, z = {z}, {p}", g=num(g), z=num(z), p=pp(p))
    return _result(
        kind="corr",
        test="Goodman-Kruskal gamma",
        test_id="Gamma Goodman-Kruskal",
        key="gamma",
        stat=float(g),
        stat_name="gamma",
        p=p,
        alpha=alpha,
        checks=M(
            "Whether two ordered variables move together, counting agreeing versus disagreeing pairs.",
            "Apakah dua variabel berurutan bergerak bersama, dengan menghitung pasangan yang sejalan versus "
            "berlawanan.",
        ),
        null=M("there is no association (gamma = 0)", "tidak ada asosiasi (gamma = 0)"),
        nums=nums,
        effect=EffectSize("gamma", float(g), ci, conf, size_word(g, fx.R_CUTS)),
        details={"concordant_pairs": P / 2, "discordant_pairs": Q / 2, "ase1": ase1, "ase0": ase0},
    )


def somers_d(x, y, *, data=None, alpha: float = 0.05) -> TestResult:
    """Somers' d: asymmetric association of an ordered outcome ``y`` with an ordered predictor ``x``.
    Matches ``scipy.stats.somersd`` (d of y given x)."""
    alpha = check_alpha(alpha)
    a, b = _pairs(x, y, data)
    res = stats.somersd(a, b)
    nums = M("d = {d}, {p}", "d = {d}, {p}", d=num(res.statistic), p=pp(res.pvalue))
    return _result(
        kind="corr",
        test="Somers' d",
        test_id="d Somers",
        key="somers_d",
        stat=float(res.statistic),
        stat_name="d",
        p=float(res.pvalue),
        alpha=alpha,
        checks=M(
            "How well the order of x predicts the order of y.", "Seberapa baik urutan x memprediksi urutan y."
        ),
        null=M(
            "x's order says nothing about y's (d = 0)", "urutan x tidak memberi informasi tentang y (d = 0)"
        ),
        nums=nums,
        effect=EffectSize(
            "Somers' d",
            float(res.statistic),
            None,
            0.95,
            size_word(res.statistic, fx.R_CUTS),
            name_id="d Somers",
        ),
    )


# ---------------------------------------------------------------------------------------------
# Resampling: permutation and bootstrap
# ---------------------------------------------------------------------------------------------

_STATS: dict[str, Any] = {"mean": np.mean, "median": np.median}


def permutation_test(
    x,
    y,
    *,
    paired: bool = False,
    statistic: str = "mean",
    alternative: str = "two-sided",
    n_resamples: int = 9999,
    seed: int = 0,
    alpha: float = 0.05,
) -> TestResult:
    """Permutation test of a difference between two groups (or two paired measurements).

    Shuffles group labels (or the signs of paired differences) to see how
    often chance gives a difference as large as the one observed. Exact when
    all arrangements can be listed (up to ``n_resamples``), otherwise a
    seeded Monte Carlo test. Needs no assumption about shape.

    Parameters
    ----------
    statistic : {"mean", "median"}
        The difference compared: of means or of medians.

    Notes
    -----
    For means, the exact p-value matches
    ``coin::oneway_test(..., distribution = "exact")`` (independent) and
    ``coin::symmetry_test`` style sign flips (paired); built on
    ``scipy.stats.permutation_test``.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    if statistic not in _STATS:
        raise ValueError("statistic must be 'mean' or 'median'.")
    f = _STATS[statistic]
    if paired:
        a, b, names = paired_from(x, y)
        d = a - b
        res = stats.permutation_test(
            (d,),
            lambda z, axis=-1: f(z, axis=axis),
            permutation_type="samples",
            alternative=alt,
            n_resamples=n_resamples,
            rng=np.random.default_rng(seed),
        )
        obs = float(f(d))
    else:
        a, b = clean(x, "x", 2), clean(y, "y", 2)
        names = ["x", "y"]
        res = stats.permutation_test(
            (a, b),
            lambda u, v, axis=-1: f(u, axis=axis) - f(v, axis=axis),
            permutation_type="independent",
            alternative=alt,
            n_resamples=n_resamples,
            rng=np.random.default_rng(seed),
        )
        obs = float(f(a) - f(b))
    null = np.asarray(res.null_distribution)
    p_val = float(res.pvalue)
    if alt == "two-sided":
        # Two-sided as coin and most textbooks: |difference| at least as large as observed.
        hits = int((np.abs(null) >= abs(obs) * (1 - 1e-12)).sum())
        exact = null.size < n_resamples
        p_val = hits / null.size if exact else (hits + 1) / (null.size + 1)
    da, di = _dir(obs)
    nums = M(
        "difference in {s}s {d}, {p} ({b} rearrangements)",
        "selisih {s_id} {d}, {p} ({b} susunan ulang)",
        s=statistic,
        s_id="rata-rata" if statistic == "mean" else "median",
        d=num(obs),
        p=pp(p_val),
        b=len(null),
    )
    return _result(
        kind="paired" if paired else "location2",
        test="Permutation test",
        test_id="Uji permutasi",
        key="permutation_test",
        stat=obs,
        stat_name=f"difference in {statistic}s",
        p=p_val,
        alpha=alpha,
        checks=M(
            "How often shuffling the labels gives a difference as big as the observed one.",
            "Seberapa sering pengacakan label menghasilkan selisih sebesar yang teramati.",
        ),
        null=M("the labels do not matter (no difference)", "label tidak berpengaruh (tidak ada selisih)"),
        nums=nums,
        details={
            "n_resamples": len(null),
            "exact": bool(null.size < n_resamples),
            "seed": seed,
            "statistic": statistic,
        },
        extra={"a": names[0], "b": names[1], "dir": da, "dir_id": di},
    )


def bootstrap_ci(
    x,
    y=None,
    *,
    statistic: str = "mean",
    paired: bool = False,
    method: str = "BCa",
    conf_level: float = 0.95,
    n_resamples: int = 9999,
    seed: int = 0,
) -> TestResult:
    """Bootstrap confidence interval for a mean or median, or for the difference between two groups.

    Parameters
    ----------
    method : {"BCa", "percentile", "basic"}, default "BCa"
        BCa (bias-corrected and accelerated) is the most accurate in most
        cases (Efron and Tibshirani, 1993).

    Notes
    -----
    Built on ``scipy.stats.bootstrap``, seeded for reproducibility. The
    result is an interval, not a test; the verdict says whether it excludes 0
    (for a difference).
    """
    conf = check_conf(conf_level)
    if statistic not in _STATS:
        raise ValueError("statistic must be 'mean' or 'median'.")
    if method not in ("BCa", "percentile", "basic"):
        raise ValueError("method must be 'BCa', 'percentile' or 'basic'.")
    f = _STATS[statistic]
    rng = np.random.default_rng(seed)
    data: tuple[Any, ...]
    fn: Any
    if y is None:
        a = clean(x, "x", 2)
        data, fn, est = (a,), (lambda z, axis=-1: f(z, axis=axis)), float(f(a))
        what_en, what_id = f"the {statistic}", ("rata-rata" if statistic == "mean" else "median")
    elif paired:
        a, b, _ = paired_from(x, y)
        d = a - b
        data, fn, est = (d,), (lambda z, axis=-1: f(z, axis=axis)), float(f(d))
        what_en, what_id = (
            f"the {statistic} change",
            f"perubahan {'rata-rata' if statistic == 'mean' else 'median'}",
        )
    else:
        a, b = clean(x, "x", 2), clean(y, "y", 2)
        data, fn = (a, b), (lambda u, v, axis=-1: f(u, axis=axis) - f(v, axis=axis))
        est = float(f(a) - f(b))
        what_en = f"the difference in {statistic}s"
        what_id = f"selisih {'rata-rata' if statistic == 'mean' else 'median'}"
    res = stats.bootstrap(
        data, fn, n_resamples=n_resamples, method=method, confidence_level=conf, rng=rng, paired=False
    )
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    excludes = y is not None and (lo > 0 or hi < 0)
    nums = M(
        "{e}, {c}% CI {lo} to {hi}",
        "{e}, SK {c}% {lo} sampai {hi}",
        e=num(est),
        c=int(round(conf * 100)),
        lo=num(lo),
        hi=num(hi),
    )
    return make(
        test=f"Bootstrap confidence interval ({method})",
        test_id=f"Selang kepercayaan bootstrap ({method})",
        key="bootstrap_ci",
        statistic=est,
        p_value=None,
        alpha=None,
        significant=excludes if y is not None else None,
        statistic_name="estimate",
        statistic_name_id="estimasi",
        checks=M(
            "The range of plausible values for {w}, by resampling the data many times.",
            "Rentang nilai yang masuk akal untuk {w_id}, dengan mengambil ulang sampel data berkali-kali.",
            w=what_en,
            w_id=what_id,
        ),
        verdict=(
            M(
                "The interval for {w} excludes 0 ({nums}).",
                "Selang untuk {w_id} tidak memuat 0 ({nums}).",
                w=what_en,
                w_id=what_id,
                nums=nums,
            )
            if excludes
            else M(
                "The interval for {w}: {nums}.",
                "Selang untuk {w_id}: {nums}.",
                w=what_en,
                w_id=what_id,
                nums=nums,
            )
        ),
        meaning=M(
            "Values inside the interval fit the data; the bootstrap needs no bell-shape assumption.",
            "Nilai di dalam selang sesuai dengan data; bootstrap tidak memerlukan asumsi bentuk lonceng.",
        ),
        next_step=M(
            "Report the estimate with its interval and the number of resamples ({b}, seed {s}).",
            "Laporkan estimasi beserta selangnya dan jumlah pengambilan ulang ({b}, seed {s}).",
            b=n_resamples,
            s=seed,
        ),
        details={
            "ci": (lo, hi),
            "standard_error": float(res.standard_error),
            "method": method,
            "n_resamples": n_resamples,
            "seed": seed,
        },
    )


def bootstrap_test(
    x, y, *, n_resamples: int = 9999, seed: int = 0, alternative: str = "two-sided", alpha: float = 0.05
) -> TestResult:
    """Bootstrap test of equal means for two groups (Efron and Tibshirani, 1993, Algorithm 16.2).

    Each group is shifted to the pooled mean (so the null is true), resampled
    with replacement, and the Welch t statistic of each resample is compared
    with the observed one. Seeded for reproducibility. Allows unequal spreads.
    """
    alpha = check_alpha(alpha)
    alt = check_alternative(alternative)
    a, b = clean(x, "x", 2), clean(y, "y", 2)

    def welch(u, v):
        return (u.mean() - v.mean()) / math.sqrt(u.var(ddof=1) / u.size + v.var(ddof=1) / v.size)

    t_obs = welch(a, b)
    zbar = np.concatenate([a, b]).mean()
    a0, b0 = a - a.mean() + zbar, b - b.mean() + zbar
    rng = np.random.default_rng(seed)
    ts = np.empty(n_resamples)
    for i in range(n_resamples):
        ua = a0[rng.integers(0, a.size, a.size)]
        ub = b0[rng.integers(0, b.size, b.size)]
        sd = math.sqrt(ua.var(ddof=1) / ua.size + ub.var(ddof=1) / ub.size)
        ts[i] = (ua.mean() - ub.mean()) / sd if sd > 0 else 0.0
    p = {
        "greater": (1 + (ts >= t_obs).sum()) / (n_resamples + 1),
        "less": (1 + (ts <= t_obs).sum()) / (n_resamples + 1),
        "two-sided": (1 + (np.abs(ts) >= abs(t_obs)).sum()) / (n_resamples + 1),
    }[alt]
    da, di = _dir(t_obs)
    nums = M(
        "t = {t}, bootstrap {p} ({b} resamples)",
        "t = {t}, bootstrap {p} ({b} pengambilan ulang)",
        t=num(t_obs),
        p=pp(p),
        b=n_resamples,
    )
    return _result(
        kind="location2",
        test="Bootstrap test of equal means",
        test_id="Uji bootstrap kesamaan rata-rata",
        key="bootstrap_test",
        stat=float(t_obs),
        stat_name="t",
        p=float(p),
        alpha=alpha,
        checks=M(
            "Whether two groups have different averages, judging chance by resampling instead of a formula.",
            "Apakah dua kelompok memiliki rata-rata berbeda, menilai kebetulan dengan pengambilan ulang "
            "alih-alih rumus.",
        ),
        null=M(
            "both groups have the same true average", "kedua kelompok memiliki rata-rata sebenarnya yang sama"
        ),
        nums=nums,
        details={"n_resamples": n_resamples, "seed": seed},
        extra={"a": "x", "b": "y", "dir": da, "dir_id": di},
    )


# ---------------------------------------------------------------------------------------------
# Robust slopes and standalone effect sizes
# ---------------------------------------------------------------------------------------------


def theil_sen(x, y, *, data=None, conf_level: float = 0.95, alpha: float = 0.05) -> TestResult:
    """Theil-Sen slope: the median of the slopes between every pair of points.

    A straight-line slope that a few outliers cannot drag around. The
    interval follows Sen (1968); the test of slope = 0 is Kendall's tau
    test of y against x. Matches ``scipy.stats.theilslopes`` and
    ``cor.test(x, y, method = "kendall")``.
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    a, b = _pairs(x, y, data)
    res = stats.theilslopes(b, a, alpha=conf)
    kt = stats.kendalltau(a, b)
    nums = M(
        "slope {s} ({c}% CI {lo} to {hi}); Kendall {p}",
        "kemiringan {s} (SK {c}% {lo} sampai {hi}); Kendall {p}",
        s=num(res.slope),
        c=int(round(conf * 100)),
        lo=num(res.low_slope),
        hi=num(res.high_slope),
        p=pp(kt.pvalue),
    )
    return _result(
        kind="corr",
        test="Theil-Sen slope",
        test_id="Kemiringan Theil-Sen",
        key="theil_sen",
        stat=float(res.slope),
        stat_name="slope",
        stat_name_id="kemiringan",
        p=float(kt.pvalue),
        alpha=alpha,
        checks=M(
            "The typical change in y for one unit of x, robust to outliers.",
            "Perubahan khas y untuk satu satuan x, tahan terhadap pencilan.",
        ),
        null=M("the slope is zero", "kemiringannya nol"),
        nums=nums,
        effect=EffectSize(
            "Theil-Sen slope",
            float(res.slope),
            (float(res.low_slope), float(res.high_slope)),
            conf,
            None,
            name_id="kemiringan Theil-Sen",
        ),
        details={"intercept": float(res.intercept), "siegel_slope": float(stats.siegelslopes(b, a).slope)},
    )


def cliffs_delta(x, y, conf_level: float = 0.95) -> EffectSize:
    """Cliff's delta: P(X > Y) - P(X < Y), from -1 to 1 (equal to the rank-biserial correlation).
    Interval as ``effectsize::cliffs_delta``. Sizes follow Romano and others (2006): 0.147, 0.33, 0.474."""
    a, b = clean(x, "x", 1), clean(y, "y", 1)
    es = fx.rank_biserial_two(a, b, check_conf(conf_level), "two-sided")
    return EffectSize(
        "Cliff's delta",
        es.value,
        es.ci,
        es.conf_level,
        size_word(es.value, (0.147, 0.33, 0.474)),
        name_id="delta Cliff",
    )


def vargha_delaney_a(x, y) -> EffectSize:
    """Vargha-Delaney A: the chance that a value from x beats one from y (ties count half).
    0.5 means no difference; sizes 0.56, 0.64, 0.71 (Vargha and Delaney, 2000)."""
    a, b = clean(x, "x", 1), clean(y, "y", 1)
    d = np.subtract.outer(a, b)
    val = float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)
    return EffectSize("Vargha-Delaney A", val, None, 0.95, size_word(val - 0.5, (0.06, 0.14, 0.21)))


def hodges_lehmann(x, y=None, *, paired: bool = False, conf_level: float = 0.95) -> EffectSize:
    """Hodges-Lehmann estimate with its interval: the pseudomedian of one sample (or of
    paired differences), or the shift between two independent groups. Matches R
    ``wilcox.test(..., conf.int = TRUE)$estimate`` and ``$conf.int`` (without ties)."""
    conf = check_conf(conf_level)
    if y is None:
        est, ci, _ = hodges_lehmann_one(clean(x, "x", 2), conf)
        return EffectSize(
            "Hodges-Lehmann pseudomedian", est, ci, conf, None, name_id="pseudomedian Hodges-Lehmann"
        )
    if paired:
        a, b, _ = paired_from(x, y)
        est, ci, _ = hodges_lehmann_one(a - b, conf)
        return EffectSize(
            "Hodges-Lehmann pseudomedian", est, ci, conf, None, name_id="pseudomedian Hodges-Lehmann"
        )
    est, ci, _ = hodges_lehmann_two(clean(x, "x", 1), clean(y, "y", 1), conf)
    return EffectSize("Hodges-Lehmann shift", est, ci, conf, None, name_id="pergeseran Hodges-Lehmann")


def cramer_von_mises_any(
    x: Any, y: Any = None, *, dist: str | None = None, params: tuple = (), alpha: float = 0.05
) -> Result:
    """One call for every Cramer-von Mises test (this is ``pm.cramer_von_mises``).

    - ``cramer_von_mises(x)``: is a series, or a model's errors, bell-shaped?
      Estimates the mean and spread from the data (``nortest::cvm.test``).
    - ``cramer_von_mises(x, dist="uniform")`` or ``params=(...)``: one sample
      against a fully named distribution (``goftest::cvm.test``).
    - ``cramer_von_mises(a, b)``: do two samples come from the same
      distribution (``scipy.stats.cramervonmises_2samp``)?
    """
    if y is None and dist is None and not params:
        from .normality_more import cramer_von_mises as cvm_normality

        return cvm_normality(x, alpha=alpha)
    return cramer_von_mises(x, y, dist=dist or "norm", params=params, alpha=alpha)
