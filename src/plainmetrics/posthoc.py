"""Post-hoc tests: after a clear ANOVA, Kruskal-Wallis, Friedman, Cochran's Q or chi-square
result, find out which groups differ.

One entry point per design:

- :func:`posthoc` for separate groups (after one-way ANOVA or Kruskal-Wallis),
- :func:`posthoc_blocks` for the same cases measured in several conditions
  (after repeated-measures ANOVA, Friedman or Quade),
- :func:`posthoc_cochran` for yes/no answers measured several times (after Cochran's Q),
- :func:`posthoc_proportions` for shares in several groups (after a chi-square test),

plus :func:`p_adjust`, which adjusts any list of p-values as R's ``p.adjust``.

Every method lists its R or scipy reference; the tests check the numbers.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import integrate, stats

from ._compat import check_alpha
from ._groupdata import blocks_from, check_alternative, check_conf, samples_from
from ._twolang import M, TestResult, make

# ---------------------------------------------------------------------------------------------
# p-value adjustment
# ---------------------------------------------------------------------------------------------

P_ADJUST = ("none", "bonferroni", "sidak", "holm", "holm-sidak", "hochberg", "hommel", "BH", "BY")
_ALIASES = {
    "fdr": "BH",
    "bh": "BH",
    "by": "BY",
    "fdr_bh": "BH",
    "fdr_by": "BY",
    "benjamini-hochberg": "BH",
    "benjamini-yekutieli": "BY",
}


def p_adjust(p, method: str = "holm") -> np.ndarray:
    """Adjust p-values for multiple comparisons, as R's ``p.adjust``.

    Parameters
    ----------
    p : array-like of p-values
    method : str, default "holm"
        "bonferroni", "holm" (Holm, 1979), "hochberg" (Hochberg, 1988),
        "hommel" (Hommel, 1988), "BH" or "fdr" (Benjamini and Hochberg,
        1995, false discovery rate), "BY" (Benjamini and Yekutieli, 2001),
        "sidak", "holm-sidak", or "none".

    Notes
    -----
    Holm controls the family-wise error rate and is always at least as
    powerful as Bonferroni, so it is a good default. BH controls the false
    discovery rate: use it for many comparisons in exploratory work.
    """
    method = _ALIASES.get(method, method)
    if method not in P_ADJUST:
        raise ValueError(f"method must be one of {P_ADJUST}; got {method!r}.")
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    if np.any((q < 0) | (q > 1)):
        raise ValueError("p-values must be between 0 and 1.")
    o = np.argsort(q)
    ro = np.argsort(o)
    s = q[o]
    i = np.arange(1, n + 1)
    if method == "none":
        adj = s.copy()
    elif method == "bonferroni":
        adj = np.minimum(1, s * n)
    elif method == "sidak":
        adj = 1 - (1 - s) ** n
    elif method == "holm":
        adj = np.minimum(1, np.maximum.accumulate((n - i + 1) * s))
    elif method == "holm-sidak":
        adj = np.maximum.accumulate(1 - (1 - s) ** (n - i + 1))
    elif method == "hochberg":
        adj = np.minimum(1, np.minimum.accumulate(((n - i + 1) * s)[::-1])[::-1])
    elif method == "BH":
        adj = np.minimum(1, np.minimum.accumulate((n / i * s)[::-1])[::-1])
    elif method == "BY":
        c = (1 / i).sum()
        adj = np.minimum(1, np.minimum.accumulate((c * n / i * s)[::-1])[::-1])
    else:  # hommel, as R's p.adjust
        pa = np.full(n, np.min(n * s / i))
        q2 = pa.copy()
        for m in range(n - 1, 1, -1):
            i1 = np.arange(n - m + 1)
            i2 = np.arange(n - m + 1, n)
            q1 = np.min(m * s[i2] / np.arange(2, m + 1))
            q2[i1] = np.minimum(m * s[i1], q1)
            q2[i2] = q2[n - m]
            pa = np.maximum(pa, q2)
        adj = np.maximum(pa, s)
    out[ok] = adj[ro]
    return out


# ---------------------------------------------------------------------------------------------
# Studentized maximum modulus (for GT2, Gabriel and Dunnett's T3)
# ---------------------------------------------------------------------------------------------


def smm_cdf(c: float, m: int, df: float) -> float:
    """P(max |T_i| <= c) for m independent t statistics sharing one variance estimate with df.

    Equals the multivariate t probability with an identity correlation
    (``mvtnorm::pmvt(corr = diag(m))``), checked in the tests.
    """
    if c <= 0:
        return 0.0
    if not math.isfinite(df):
        return float((2 * stats.norm.cdf(c) - 1) ** m)
    log_const = math.log(2) + (df / 2) * math.log(df / 2) - math.lgamma(df / 2)

    def integrand(s: float) -> float:
        if s <= 0:
            return 0.0
        dens = math.exp(log_const + (df - 1) * math.log(s) - df * s * s / 2)
        return (2 * stats.norm.cdf(c * s) - 1) ** m * dens

    val, _ = integrate.quad(integrand, 0, np.inf, limit=200, epsabs=1e-11, epsrel=1e-10)
    return float(min(1.0, max(0.0, val)))


def smm_quantile(prob: float, m: int, df: float) -> float:
    from scipy.optimize import brentq

    return float(brentq(lambda c: smm_cdf(c, m, df) - prob, 1e-6, 100.0, xtol=1e-10))


# ---------------------------------------------------------------------------------------------
# Parametric post-hoc tests for separate groups
# ---------------------------------------------------------------------------------------------

PARAMETRIC = (
    "tukey",
    "lsd",
    "bonferroni",
    "sidak",
    "holm",
    "hochberg",
    "hommel",
    "BH",
    "BY",
    "scheffe",
    "snk",
    "duncan",
    "regwq",
    "games-howell",
    "tamhane",
    "dunnett-t3",
    "gt2",
    "gabriel",
    "dunnett",
    "welch-t",
)
NONPARAMETRIC = ("dunn", "conover", "nemenyi", "dscf", "mann-whitney", "van-der-waerden", "dunn-control")
_NAMES = {
    "tukey": ("Tukey HSD (Tukey-Kramer)", "Tukey HSD (Tukey-Kramer)"),
    "lsd": ("Fisher's LSD (no adjustment)", "LSD Fisher (tanpa penyesuaian)"),
    "bonferroni": ("Bonferroni", "Bonferroni"),
    "sidak": ("Sidak", "Sidak"),
    "holm": ("Holm", "Holm"),
    "hochberg": ("Hochberg", "Hochberg"),
    "hommel": ("Hommel", "Hommel"),
    "BH": ("Benjamini-Hochberg (false discovery rate)", "Benjamini-Hochberg (false discovery rate)"),
    "BY": ("Benjamini-Yekutieli (false discovery rate)", "Benjamini-Yekutieli (false discovery rate)"),
    "scheffe": ("Scheffe", "Scheffe"),
    "snk": ("Student-Newman-Keuls", "Student-Newman-Keuls"),
    "duncan": ("Duncan's multiple range test", "Uji jarak berganda Duncan"),
    "regwq": ("Ryan-Einot-Gabriel-Welsch Q (REGWQ)", "Ryan-Einot-Gabriel-Welsch Q (REGWQ)"),
    "games-howell": ("Games-Howell", "Games-Howell"),
    "tamhane": ("Tamhane's T2", "T2 Tamhane"),
    "dunnett-t3": ("Dunnett's T3", "T3 Dunnett"),
    "gt2": ("Hochberg's GT2", "GT2 Hochberg"),
    "gabriel": ("Gabriel", "Gabriel"),
    "dunnett": ("Dunnett (each group against a control)", "Dunnett (tiap kelompok terhadap kontrol)"),
    "welch-t": ("Pairwise Welch t-tests", "Uji t Welch berpasangan"),
    "dunn": ("Dunn's test", "Uji Dunn"),
    "conover": ("Conover-Iman test", "Uji Conover-Iman"),
    "nemenyi": ("Nemenyi test", "Uji Nemenyi"),
    "dscf": ("Dwass-Steel-Critchlow-Fligner test", "Uji Dwass-Steel-Critchlow-Fligner"),
    "mann-whitney": ("Pairwise Mann-Whitney tests", "Uji Mann-Whitney berpasangan"),
    "van-der-waerden": ("Van der Waerden pairwise test", "Uji berpasangan van der Waerden"),
    "dunn-control": ("Dunn's test against a control", "Uji Dunn terhadap kontrol"),
}


def _pairs(k: int, control: int | None):
    if control is None:
        return list(combinations(range(k), 2))
    return [(control, j) for j in range(k) if j != control]


def _cohen_d_pair(a, b):
    sp = math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else float("nan")


def _stepwise(means, se_fn, pairs, df, k, method, alpha):
    """SNK, Duncan and REGWQ: range tests with the closure rule (a pair inside a
    non-significant range is not significant). Returns q and adjusted p per pair."""
    order = np.argsort(means)
    pos = {g: i for i, g in enumerate(order)}
    out = {}
    raw = {}
    for i, j in combinations(range(k), 2):
        a, b = sorted((pos[i], pos[j]))
        span = b - a + 1
        gi, gj = order[a], order[b]
        q = abs(means[gj] - means[gi]) / se_fn(gi, gj)
        pr = float(stats.studentized_range.sf(q, span, df))
        if method == "snk":
            pa = pr
        elif method == "duncan":
            pa = 1 - (1 - pr) ** (1 / (span - 1))
        else:  # regwq
            pa = 1 - (1 - pr) ** (k / span) if span < k - 1 else pr
        raw[(a, b)] = (q, min(1.0, pa))
    for (a, b), (q, pa) in raw.items():
        worst = pa
        for (c, d), (_, pc) in raw.items():
            if c <= a and d >= b:
                worst = max(worst, pc)
        out[(order[a], order[b])] = (q, worst)
    res = {}
    for i, j in pairs:
        key = (i, j) if (i, j) in out else (j, i)
        res[(i, j)] = out[key]
    return res


def _parametric(names, samples, method, alpha, conf, control, alternative, p_adjust_method):
    k = len(samples)
    n = np.array([s.size for s in samples], dtype=float)
    means = np.array([s.mean() for s in samples])
    var = np.array([s.var(ddof=1) for s in samples])
    N = n.sum()
    dfe = N - k
    mse = ((n - 1) * var).sum() / dfe
    pairs = _pairs(k, control if method == "dunnett" else None)
    m = len(pairs)
    a = 1 - conf
    rows = []
    if method in ("snk", "duncan", "regwq"):
        if method == "duncan":
            # Duncan's test uses the harmonic mean group size when sizes differ (as SPSS, agricolae, PMCMRplus).
            nh = k / (1 / n).sum()
            se_fn = lambda i, j: math.sqrt(mse / nh)  # noqa: E731
        else:
            se_fn = lambda i, j: math.sqrt(mse / 2 * (1 / n[i] + 1 / n[j]))  # noqa: E731
        sw = _stepwise(means, se_fn, pairs, dfe, k, method, alpha)
    if method == "dunnett":
        try:
            dres = stats.dunnett(
                *[samples[j] for j in range(k) if j != control],
                control=samples[control],
                alternative=alternative,
                rng=np.random.default_rng(0),
            )
        except AttributeError as err:  # pragma: no cover - old scipy
            raise ValueError("Dunnett's test needs scipy 1.11 or newer.") from err
        dci = dres.confidence_interval(conf)
    raw_p = []
    for _idx, (i, j) in enumerate(pairs):
        diff = means[i] - means[j]
        se = math.sqrt(mse * (1 / n[i] + 1 / n[j]))
        welch_se = math.sqrt(var[i] / n[i] + var[j] / n[j])
        welch_df = (var[i] / n[i] + var[j] / n[j]) ** 2 / (
            (var[i] / n[i]) ** 2 / (n[i] - 1) + (var[j] / n[j]) ** 2 / (n[j] - 1)
        )
        lo = hi = float("nan")
        if method == "tukey":
            stat = abs(diff) / se * math.sqrt(2)
            p = float(stats.studentized_range.sf(stat, k, dfe))
            half = stats.studentized_range.ppf(conf, k, dfe) / math.sqrt(2) * se
            lo, hi = diff - half, diff + half
            stat_name = "q"
        elif method in ("lsd", "bonferroni", "sidak", "holm", "hochberg", "hommel", "BH", "BY"):
            stat = diff / se
            p = float(2 * stats.t.sf(abs(stat), dfe))
            level = {"lsd": a, "bonferroni": a / m, "sidak": 1 - (1 - a) ** (1 / m)}.get(method)
            if level is not None:
                half = stats.t.ppf(1 - level / 2, dfe) * se
                lo, hi = diff - half, diff + half
            stat_name = "t"
        elif method == "scheffe":
            stat = diff**2 / (se**2 * (k - 1))
            p = float(stats.f.sf(stat, k - 1, dfe))
            half = math.sqrt((k - 1) * stats.f.ppf(conf, k - 1, dfe)) * se
            lo, hi = diff - half, diff + half
            stat_name = "F"
        elif method in ("snk", "duncan", "regwq"):
            stat, p = sw[(i, j)]
            stat_name = "q"
        elif method == "games-howell":
            stat = abs(diff) / welch_se * math.sqrt(2)
            p = float(stats.studentized_range.sf(stat, k, welch_df))
            half = stats.studentized_range.ppf(conf, k, welch_df) / math.sqrt(2) * welch_se
            lo, hi = diff - half, diff + half
            stat_name = "q"
        elif method in ("tamhane", "welch-t"):
            stat = diff / welch_se
            pw = float(2 * stats.t.sf(abs(stat), welch_df))
            if method == "tamhane":
                p = 1 - (1 - pw) ** m
                level = 1 - (1 - a) ** (1 / m)
            else:
                p = pw
                level = a
            half = stats.t.ppf(1 - level / 2, welch_df) * welch_se
            lo, hi = diff - half, diff + half
            stat_name = "t"
        elif method == "dunnett-t3":
            stat = diff / welch_se
            p = 1 - smm_cdf(abs(stat), m, welch_df)
            half = smm_quantile(conf, m, welch_df) * welch_se
            lo, hi = diff - half, diff + half
            stat_name = "t"
        elif method == "gt2":
            stat = diff / se
            p = 1 - smm_cdf(abs(stat), m, dfe)
            half = smm_quantile(conf, m, dfe) * se
            lo, hi = diff - half, diff + half
            stat_name = "t"
        elif method == "gabriel":
            se_g = math.sqrt(mse) * (1 / math.sqrt(2 * n[i]) + 1 / math.sqrt(2 * n[j]))
            stat = diff / se_g
            p = 1 - smm_cdf(abs(stat), m, dfe)
            half = smm_quantile(conf, m, dfe) * se_g
            lo, hi = diff - half, diff + half
            stat_name = "t"
        elif method == "dunnett":
            jj = j if j < control else j - 1
            diff = means[j] - means[i]  # treatment minus control
            stat = float(dres.statistic[jj])
            p = float(dres.pvalue[jj])
            lo, hi = float(dci.low[jj]), float(dci.high[jj])
            stat_name = "t"
            i, j = j, i
        else:  # pragma: no cover - guarded by caller
            raise ValueError(method)
        raw_p.append(p)
        rows.append(
            {
                "group1": names[i],
                "group2": names[j],
                "difference": diff,
                "statistic": stat,
                "p_adj": min(1.0, p),
                "ci_low": lo,
                "ci_high": hi,
                "cohens_d": _cohen_d_pair(samples[i], samples[j]),
            }
        )
    table = pd.DataFrame(rows)
    if method in ("bonferroni", "sidak", "holm", "hochberg", "hommel", "BH", "BY"):
        table.insert(4, "p_raw", raw_p)
        table["p_adj"] = p_adjust(raw_p, method)
    elif method == "welch-t" and p_adjust_method:
        table.insert(4, "p_raw", raw_p)
        table["p_adj"] = p_adjust(raw_p, p_adjust_method)
    return table, stat_name, {"mse": mse, "df_error": dfe}


# ---------------------------------------------------------------------------------------------
# Rank-based post-hoc tests for separate groups
# ---------------------------------------------------------------------------------------------


def _nonparametric(names, samples, method, control, p_adjust_method, alternative):
    k = len(samples)
    pooled = np.concatenate(samples)
    N = pooled.size
    ranks = stats.rankdata(pooled)
    n = np.array([s.size for s in samples], dtype=float)
    idx = np.cumsum([0, *n.astype(int)])
    rbar = np.array([ranks[idx[g] : idx[g + 1]].mean() for g in range(k)])
    _, t = np.unique(pooled, return_counts=True)
    tie = (t**3 - t).sum()
    pairs = _pairs(k, control)
    rows, raw = [], []
    stat_name = "z"
    if method in ("dunn", "dunn-control"):
        s2 = N * (N + 1) / 12 - tie / (12 * (N - 1))
        for i, j in pairs:
            z = (rbar[i] - rbar[j]) / math.sqrt(s2 * (1 / n[i] + 1 / n[j]))
            p = 2 * stats.norm.sf(abs(z))
            raw.append(p)
            rows.append(
                {"group1": names[i], "group2": names[j], "mean_rank_diff": rbar[i] - rbar[j], "statistic": z}
            )
    elif method == "conover":
        h = stats.kruskal(*samples).statistic
        s2 = (1 / (N - 1)) * ((ranks**2).sum() - N * (N + 1) ** 2 / 4)
        dfe = N - k
        for i, j in pairs:
            tt = (rbar[i] - rbar[j]) / math.sqrt(s2 * (N - 1 - h) / (N - k) * (1 / n[i] + 1 / n[j]))
            p = 2 * stats.t.sf(abs(tt), dfe)
            raw.append(p)
            rows.append(
                {"group1": names[i], "group2": names[j], "mean_rank_diff": rbar[i] - rbar[j], "statistic": tt}
            )
        stat_name = "t"
    elif method == "nemenyi":
        for i, j in pairs:
            q = abs(rbar[i] - rbar[j]) / math.sqrt((N * (N + 1) / 12) * (1 / n[i] + 1 / n[j])) * math.sqrt(2)
            p = float(stats.studentized_range.sf(q, k, np.inf))
            raw.append(p)
            rows.append(
                {"group1": names[i], "group2": names[j], "mean_rank_diff": rbar[i] - rbar[j], "statistic": q}
            )
        stat_name = "q"
    elif method == "dscf":
        for i, j in pairs:
            a, b = samples[i], samples[j]
            ni, nj = a.size, b.size
            rr = stats.rankdata(np.concatenate([a, b]))
            w = rr[ni:].sum()
            _, tt = np.unique(np.concatenate([a, b]), return_counts=True)
            nn = ni + nj
            u = nj * (nn + 1) / 2
            v = ni * nj / 12 * (nn + 1 - (tt**3 - tt).sum() / (nn * (nn - 1)))
            q = math.sqrt(2) * (w - u) / math.sqrt(v)
            p = float(stats.studentized_range.sf(abs(q), k, np.inf))
            raw.append(p)
            rows.append(
                {"group1": names[i], "group2": names[j], "mean_rank_diff": rbar[i] - rbar[j], "statistic": q}
            )
        stat_name = "q"
    elif method == "mann-whitney":
        for i, j in pairs:
            res = stats.mannwhitneyu(
                samples[i],
                samples[j],
                alternative="two-sided",
                method="auto"
                if len(np.unique(np.concatenate([samples[i], samples[j]])))
                == samples[i].size + samples[j].size
                else "asymptotic",
            )
            raw.append(float(res.pvalue))
            rows.append(
                {
                    "group1": names[i],
                    "group2": names[j],
                    "mean_rank_diff": rbar[i] - rbar[j],
                    "statistic": float(res.statistic),
                }
            )
        stat_name = "W"
    elif method == "van-der-waerden":
        a = stats.norm.ppf(ranks / (N + 1))
        abar = np.array([a[idx[g] : idx[g + 1]].mean() for g in range(k)])
        s2 = (a**2).sum() / (N - 1)
        t1 = sum(n[g] * abar[g] ** 2 for g in range(k)) / s2
        dfe = N - k
        for i, j in pairs:
            tt = (abar[i] - abar[j]) / math.sqrt(s2 * (N - 1 - t1) / (N - k) * (1 / n[i] + 1 / n[j]))
            raw.append(2 * stats.t.sf(abs(tt), dfe))
            rows.append(
                {
                    "group1": names[i],
                    "group2": names[j],
                    "mean_score_diff": abar[i] - abar[j],
                    "statistic": tt,
                }
            )
        stat_name = "t"
    else:  # pragma: no cover
        raise ValueError(method)
    table = pd.DataFrame(rows)
    table["p_raw"] = raw
    if method in ("nemenyi", "dscf"):
        table["p_adj"] = table["p_raw"]
    else:
        table["p_adj"] = p_adjust(raw, p_adjust_method)
    return table, stat_name


# ---------------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------------


def _summary_result(table, method, stat_name, names, alpha, conf, design, extra=None, p_adjust_method=None):
    sig_rows = table[table["p_adj"] < alpha]
    sig = len(sig_rows) > 0
    name_en, name_id = _NAMES.get(method, (method, method))
    if p_adjust_method and method in (
        "dunn",
        "conover",
        "mann-whitney",
        "van-der-waerden",
        "dunn-control",
        "welch-t",
        "paired-t",
        "wilcoxon",
        "conover-blocks",
        "mcnemar",
        "z-test",
    ):
        name_en = f"{name_en}, {p_adjust_method} adjustment"
        name_id = f"{name_id}, penyesuaian {p_adjust_method}"
    pairs_txt = "; ".join(f"{r.group1} vs {r.group2}" for r in sig_rows.itertuples())
    total = len(table)
    if sig:
        verdict = M(
            "{s} of {t} pairs differ: {pairs}.",
            "{s} dari {t} pasangan berbeda: {pairs}.",
            s=len(sig_rows),
            t=total,
            pairs=pairs_txt,
        )
        meaning = M(
            "Only the pairs listed show a clear difference once the number of comparisons is allowed for. "
            "Pairs not listed may still differ by a small amount the study could not detect.",
            "Hanya pasangan yang disebut yang menunjukkan perbedaan jelas setelah jumlah perbandingan "
            "diperhitungkan. Pasangan lain mungkin tetap berbeda sedikit yang tidak terdeteksi studi ini.",
        )
    else:
        verdict = M(
            "No pair differs clearly after allowing for {t} comparisons.",
            "Tidak ada pasangan yang berbeda jelas setelah memperhitungkan {t} perbandingan.",
            t=total,
        )
        meaning = M(
            "This can happen even after a clear overall test: the overall test pools all groups, while "
            "each pair has less information. Report the overall result and the largest difference.",
            "Ini bisa terjadi walau uji keseluruhan jelas: uji keseluruhan menggabungkan semua kelompok, "
            "sedangkan tiap pasangan memiliki informasi lebih sedikit. Laporkan hasil keseluruhan dan "
            "selisih terbesar.",
        )
    next_step = M(
        "Report the method, the adjusted p-value and the difference with its interval for each pair. "
        "pm.which_posthoc() explains when each method fits.",
        "Laporkan metode, p-value yang disesuaikan dan selisih beserta selangnya untuk tiap pasangan. "
        "pm.which_posthoc() menjelaskan kapan tiap metode cocok.",
    )
    checks = {
        "groups": M(
            "Which pairs of the {k} groups differ, keeping the chance of any false alarm under control.",
            "Pasangan mana dari {k} kelompok yang berbeda, dengan menjaga peluang alarm palsu.",
            k=len(names),
        ),
        "blocks": M(
            "Which pairs of the {k} conditions differ for the same cases.",
            "Pasangan mana dari {k} kondisi yang berbeda pada kasus yang sama.",
            k=len(names),
        ),
        "proportions": M(
            "Which pairs of the {k} groups have different shares.",
            "Pasangan mana dari {k} kelompok yang memiliki proporsi berbeda.",
            k=len(names),
        ),
    }[design]
    table = table.copy()
    table["significant"] = table["p_adj"] < alpha
    return make(
        test=f"Post-hoc: {name_en}",
        test_id=f"Post-hoc: {name_id}",
        key="posthoc",
        statistic=None,
        p_value=float(table["p_adj"].min()) if len(table) else None,
        alpha=alpha,
        significant=sig,
        statistic_name=stat_name,
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        table=table,
        details={"method": method, "p_adjust": p_adjust_method, "groups": names, **(extra or {})},
    )


def posthoc(
    *groups,
    data=None,
    y: str | None = None,
    group: str | None = None,
    method: str = "tukey",
    p_adjust_method: str = "holm",
    control: str | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    conf_level: float = 0.95,
) -> TestResult:
    """Which pairs of separate groups differ? Every common post-hoc test in one call.

    Parameters
    ----------
    *groups, data, y, group
        The groups, as for :func:`plainmetrics.anova_oneway`.
    method : str, default "tukey"
        After ANOVA (equal spreads): "tukey" (Tukey-Kramer, the usual choice),
        "lsd" (no adjustment), "bonferroni", "sidak", "holm", "hochberg",
        "hommel", "BH" and "BY" (all on pooled t-tests), "scheffe" (any
        contrast, most conservative), "snk", "duncan", "regwq" (stepwise
        range tests), "gt2" and "gabriel" (unequal group sizes), "dunnett"
        (each group against ``control``).
        After Welch's ANOVA (unequal spreads): "games-howell", "tamhane",
        "dunnett-t3", "welch-t" (with ``p_adjust_method``).
        After Kruskal-Wallis: "dunn", "conover", "van-der-waerden",
        "mann-whitney" (all with ``p_adjust_method``), "nemenyi", "dscf"
        (Dwass-Steel-Critchlow-Fligner; Steel-Dwass), "dunn-control" (each
        group against ``control``). Nemenyi's test, like PMCMRplus with the
        Tukey distribution, is not corrected for ties.
    p_adjust_method : str, default "holm"
        For the methods that adjust p-values: see :func:`p_adjust`.
    control : str, optional
        Name of the control group for "dunnett" and "dunn-control".
    alternative : {"two-sided", "greater", "less"}
        Only for "dunnett" ("greater": treatment above control).

    Returns
    -------
    TestResult
        ``table`` has one row per pair: difference (or mean rank
        difference), statistic, adjusted p-value, confidence interval where
        the method defines one, Cohen's d (parametric methods) and whether
        the pair differs.

    Notes
    -----
    References for the numbers (see the tests): R ``TukeyHSD`` and
    ``pairwise.t.test``; ``rstatix::games_howell_test`` and
    ``rstatix::dunn_test``; ``mutoss::snk`` and ``mutoss::regwq``;
    ``multcomp`` (Dunnett); ``mvtnorm`` (studentized maximum modulus for
    GT2, Gabriel and T3); scikit-posthocs, which ports R's PMCMRplus
    (Scheffe, Tamhane, Conover, Nemenyi, DSCF, van der Waerden, Duncan);
    and Duncan's significant ranges as corrected by Harter (1960).
    """
    alpha, conf = check_alpha(alpha), check_conf(conf_level)
    alt = check_alternative(alternative)
    method = {
        "tukey-kramer": "tukey",
        "hsd": "tukey",
        "games_howell": "games-howell",
        "t3": "dunnett-t3",
        "fdr": "BH",
        "bh": "BH",
        "by": "BY",
        "dwass-steel": "dscf",
        "steel-dwass": "dscf",
        "conover-iman": "conover",
        "wilcoxon": "mann-whitney",
        "mann_whitney": "mann-whitney",
    }.get(method, method)
    if method not in PARAMETRIC + NONPARAMETRIC:
        raise ValueError(f"Unknown method {method!r}. Choose one of {PARAMETRIC + NONPARAMETRIC}.")
    names, samples = samples_from(groups, data, y, group, minimum=2)
    if len(samples) < 2:
        raise ValueError("Post-hoc tests need at least 2 groups (usually 3 or more).")
    ctrl = None
    if method in ("dunnett", "dunn-control"):
        if control is None:
            raise ValueError(f"method={method!r} compares each group with a control: give control='name'.")
        if str(control) not in names:
            raise ValueError(f"control {control!r} is not one of the groups: {names}.")
        ctrl = names.index(str(control))
    if method in PARAMETRIC:
        if alt != "two-sided" and method != "dunnett":
            raise ValueError("One-sided post-hoc tests are available only for method='dunnett'.")
        table, stat_name, extra = _parametric(names, samples, method, alpha, conf, ctrl, alt, p_adjust_method)
    else:
        table, stat_name = _nonparametric(names, samples, method, ctrl, p_adjust_method, alt)
        extra = {}
    return _summary_result(
        table,
        method,
        stat_name,
        names,
        alpha,
        conf,
        "groups",
        extra,
        p_adjust_method
        if method in ("dunn", "conover", "mann-whitney", "van-der-waerden", "dunn-control", "welch-t")
        else None,
    )


def posthoc_blocks(
    data,
    *,
    y: str | None = None,
    within: str | None = None,
    subject: str | None = None,
    method: str = "nemenyi",
    p_adjust_method: str = "holm",
    alpha: float = 0.05,
) -> TestResult:
    """Which pairs of conditions differ, when the same cases were measured in every condition?

    Parameters
    ----------
    data : wide table (rows: cases, columns: conditions) or long DataFrame with y, within, subject
    method : str, default "nemenyi"
        After Friedman: "nemenyi" (Nemenyi, 1963), "conover" (Conover, with
        ``p_adjust_method``), "siegel" (Siegel and Castellan, with
        ``p_adjust_method``), "miller" (Miller, 1966), "wilcoxon" (pairwise
        Wilcoxon signed-rank, with ``p_adjust_method``).
        After Quade: "quade" (Conover's Quade post-hoc, with ``p_adjust_method``).
        After repeated-measures ANOVA: "paired-t" (pairwise paired t-tests,
        with ``p_adjust_method``).

    Notes
    -----
    References: scikit-posthocs (ports of PMCMRplus ``frdAllPairsNemenyiTest``,
    ``frdAllPairsConoverTest``, ``frdAllPairsSiegelTest``,
    ``frdAllPairsMillerTest``, ``quadeAllPairsTest``) and R
    ``pairwise.wilcox.test(paired = TRUE)`` / ``pairwise.t.test(paired = TRUE)``.
    """
    alpha = check_alpha(alpha)
    methods = ("nemenyi", "conover", "siegel", "miller", "wilcoxon", "quade", "paired-t")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}; got {method!r}.")
    mat, conds, _ = blocks_from(data, y, within, subject)
    b, k = mat.shape
    r = np.apply_along_axis(stats.rankdata, 1, mat)
    rs = r.sum(axis=0)
    pairs = list(combinations(range(k), 2))
    rows, raw = [], []
    stat_name = "z"
    if method in ("nemenyi", "siegel", "miller"):
        for i, j in pairs:
            dr = rs[i] - rs[j]
            if method == "nemenyi":
                q = abs(dr) / math.sqrt(b * k * (k + 1) / 6) * math.sqrt(2)
                p = float(stats.studentized_range.sf(q, k, np.inf))
                stat, stat_name = q, "q"
            elif method == "siegel":
                z = dr / math.sqrt(b * k * (k + 1) / 6)
                p = float(2 * stats.norm.sf(abs(z)))
                stat = z
            else:
                z = abs(dr) / math.sqrt(b * k * (k + 1) / 6)
                p = float(stats.chi2.sf(z**2, k - 1))
                stat, stat_name = z**2, "chi-squared"
            raw.append(p)
            rows.append({"group1": conds[i], "group2": conds[j], "rank_sum_diff": dr, "statistic": stat})
    elif method == "conover":
        a1 = (r**2).sum()
        c1 = b * k * (k + 1) ** 2 / 4
        t1 = (k - 1) * ((rs**2).sum() - b * c1) / (a1 - c1)
        se = math.sqrt(2 * b * (a1 - c1) / ((b - 1) * (k - 1)) * (1 - t1 / (b * (k - 1))))
        for i, j in pairs:
            tt = (rs[i] - rs[j]) / se
            raw.append(float(2 * stats.t.sf(abs(tt), (b - 1) * (k - 1))))
            rows.append(
                {"group1": conds[i], "group2": conds[j], "rank_sum_diff": rs[i] - rs[j], "statistic": tt}
            )
        stat_name = "t"
    elif method == "quade":
        q = stats.rankdata(mat.max(axis=1) - mat.min(axis=1))
        s = q[:, None] * (r - (k + 1) / 2)
        a = (s**2).sum()
        bb = (s.sum(axis=0) ** 2).sum() / b
        sj = s.sum(axis=0)
        se = math.sqrt(2 * b * (a - bb) / ((b - 1) * (k - 1)))
        for i, j in pairs:
            tt = (sj[i] - sj[j]) / se
            raw.append(float(2 * stats.t.sf(abs(tt), (b - 1) * (k - 1))))
            rows.append(
                {"group1": conds[i], "group2": conds[j], "weighted_rank_diff": sj[i] - sj[j], "statistic": tt}
            )
        stat_name = "t"
    elif method == "wilcoxon":
        for i, j in pairs:
            d = mat[:, i] - mat[:, j]
            nz = d[d != 0]
            ex = nz.size < 50 and len(np.unique(np.abs(nz))) == nz.size and nz.size == d.size
            res = stats.wilcoxon(
                mat[:, i], mat[:, j], method="exact" if ex else "asymptotic", correction=not ex
            )
            raw.append(float(res.pvalue))
            rows.append(
                {
                    "group1": conds[i],
                    "group2": conds[j],
                    "median_diff": float(np.median(d)),
                    "statistic": float(res.statistic),
                }
            )
        stat_name = "V"
    else:  # paired-t
        for i, j in pairs:
            res = stats.ttest_rel(mat[:, i], mat[:, j])
            raw.append(float(res.pvalue))
            rows.append(
                {
                    "group1": conds[i],
                    "group2": conds[j],
                    "mean_diff": float(np.mean(mat[:, i] - mat[:, j])),
                    "statistic": float(res.statistic),
                }
            )
        stat_name = "t"
    table = pd.DataFrame(rows)
    table["p_raw"] = raw
    adjusts = method in ("conover", "siegel", "wilcoxon", "quade", "paired-t")
    table["p_adj"] = p_adjust(raw, p_adjust_method) if adjusts else table["p_raw"]
    label = {
        "nemenyi": "nemenyi",
        "conover": "conover-blocks",
        "siegel": "siegel",
        "miller": "miller",
        "wilcoxon": "wilcoxon",
        "quade": "quade",
        "paired-t": "paired-t",
    }[method]
    _NAMES.update(
        {
            "conover-blocks": ("Conover test for blocked data", "Uji Conover untuk data blok"),
            "siegel": ("Siegel-Castellan test for blocked data", "Uji Siegel-Castellan untuk data blok"),
            "miller": ("Miller's test for blocked data", "Uji Miller untuk data blok"),
            "wilcoxon": (
                "Pairwise Wilcoxon signed-rank tests",
                "Uji peringkat bertanda Wilcoxon berpasangan",
            ),
            "quade": ("Quade post-hoc test", "Uji post-hoc Quade"),
            "paired-t": ("Pairwise paired t-tests", "Uji t berpasangan per pasangan"),
        }
    )
    if method == "nemenyi":
        label = "nemenyi"
    return _summary_result(
        table,
        label,
        stat_name,
        conds,
        alpha,
        0.95,
        "blocks",
        {"blocks": b},
        p_adjust_method if adjusts else None,
    )


def posthoc_cochran(data, *, p_adjust_method: str = "holm", alpha: float = 0.05) -> TestResult:
    """Which pairs of conditions differ in the share of yes answers (after Cochran's Q)?

    Runs a McNemar test (chi-square with continuity correction) for every
    pair of columns and adjusts the p-values. Matches
    ``rstatix::pairwise_mcnemar_test`` (``correct = TRUE``).
    """
    alpha = check_alpha(alpha)
    df = pd.DataFrame(data).dropna()
    names = [str(c) for c in df.columns]
    x = df.to_numpy(dtype=float)
    rows, raw = [], []
    for i, j in combinations(range(x.shape[1]), 2):
        b = int(((x[:, i] == 1) & (x[:, j] == 0)).sum())
        c = int(((x[:, i] == 0) & (x[:, j] == 1)).sum())
        if b + c == 0:
            stat, p = 0.0, 1.0
        else:
            stat = (abs(b - c) - 1) ** 2 / (b + c)
            p = float(stats.chi2.sf(stat, 1))
        raw.append(p)
        rows.append(
            {
                "group1": names[i],
                "group2": names[j],
                "share_diff": x[:, i].mean() - x[:, j].mean(),
                "statistic": stat,
            }
        )
    table = pd.DataFrame(rows)
    table["p_raw"] = raw
    table["p_adj"] = p_adjust(raw, p_adjust_method)
    _NAMES["mcnemar"] = ("Pairwise McNemar tests", "Uji McNemar berpasangan")
    return _summary_result(
        table, "mcnemar", "chi-squared", names, alpha, 0.95, "blocks", None, p_adjust_method
    )


def posthoc_proportions(
    successes,
    totals,
    *,
    names=None,
    method: str = "marascuilo",
    p_adjust_method: str = "holm",
    correction: bool = True,
    alpha: float = 0.05,
) -> TestResult:
    """Which pairs of groups have different shares (after a chi-square test)?

    Parameters
    ----------
    successes, totals : list of counts per group
    method : {"marascuilo", "z-test"}
        "marascuilo" (Marascuilo, 1966) compares each difference with a
        critical range from the chi-square distribution, keeping the overall
        error rate at alpha (NIST/SEMATECH e-Handbook, section 7.4.7.4).
        "z-test" runs a two-proportion test for every pair and adjusts the
        p-values, as R's ``pairwise.prop.test``.
    """
    alpha = check_alpha(alpha)
    x = np.asarray(successes, dtype=float)
    n = np.asarray(totals, dtype=float)
    if x.shape != n.shape or x.ndim != 1 or x.size < 2 or np.any(x < 0) or np.any(x > n) or np.any(n <= 0):
        raise ValueError("Give successes and totals per group (same length, 0 <= successes <= totals).")
    names = [str(v) for v in names] if names is not None else [f"group {i + 1}" for i in range(x.size)]
    p = x / n
    k = x.size
    rows, raw = [], []
    if method == "marascuilo":
        crit = math.sqrt(stats.chi2.ppf(1 - alpha, k - 1))
        for i, j in combinations(range(k), 2):
            d = p[i] - p[j]
            r = crit * math.sqrt(p[i] * (1 - p[i]) / n[i] + p[j] * (1 - p[j]) / n[j])
            se = r / crit
            chi = (d / se) ** 2 if se > 0 else float("inf")
            pv = float(stats.chi2.sf(chi, k - 1))
            raw.append(pv)
            rows.append(
                {
                    "group1": names[i],
                    "group2": names[j],
                    "difference": d,
                    "critical_range": r,
                    "statistic": chi,
                    "p_adj": pv,
                }
            )
        table = pd.DataFrame(rows)
        _NAMES["marascuilo"] = ("Marascuilo procedure", "Prosedur Marascuilo")
        return _summary_result(table, "marascuilo", "chi-squared", names, alpha, 0.95, "proportions")
    if method != "z-test":
        raise ValueError("method must be 'marascuilo' or 'z-test'.")
    for i, j in combinations(range(k), 2):
        tab = np.array([[x[i], n[i] - x[i]], [x[j], n[j] - x[j]]])
        chi, pv, _, _ = stats.chi2_contingency(tab, correction=correction)
        raw.append(float(pv))
        rows.append(
            {"group1": names[i], "group2": names[j], "difference": p[i] - p[j], "statistic": float(chi)}
        )
    table = pd.DataFrame(rows)
    table["p_raw"] = raw
    table["p_adj"] = p_adjust(raw, p_adjust_method)
    _NAMES["z-test"] = ("Pairwise tests of two proportions", "Uji dua proporsi berpasangan")
    return _summary_result(
        table, "z-test", "chi-squared", names, alpha, 0.95, "proportions", None, p_adjust_method
    )
