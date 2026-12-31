"""Effect sizes and their confidence intervals for the group and nonparametric tests.

Each function says which R function it matches; the tests check the numbers.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

from ._twolang import EffectSize, size_word

D_CUTS = (0.2, 0.5, 0.8)  # Cohen (1988)
R_CUTS = (0.1, 0.3, 0.5)  # Cohen (1988)
ETA_CUTS = (0.01, 0.06, 0.14)  # Cohen (1988), Field (2013)
F_CUTS = (0.1, 0.25, 0.4)  # Cohen (1988)
W_CUTS = (0.1, 0.3, 0.5)  # Cohen's w; also used for Kendall's W


def hedges_j(df: float) -> float:
    """Exact small-sample correction for Cohen's d (Hedges, 1981)."""
    if df <= 1:
        return float("nan")
    return float(math.exp(math.lgamma(df / 2) - math.log(math.sqrt(df / 2)) - math.lgamma((df - 1) / 2)))


def _solve_ncp(fun, target: float, start: float, step: float) -> float:
    """The noncentrality where the decreasing function ``fun`` equals ``target``."""
    g = lambda ncp: fun(ncp) - target  # noqa: E731
    lo, hi = start - step, start + step
    while g(lo) < 0:
        lo -= step
        step *= 2
    while g(hi) > 0:
        hi += step
        step *= 2
    return float(optimize.brentq(g, lo, hi, xtol=1e-12, maxiter=500))


def t_ncp_ci(t: float, df: float, conf: float, alternative: str = "two-sided") -> tuple[float, float]:
    """Confidence interval for the noncentrality of a t statistic (as R's effectsize)."""
    if alternative == "two-sided":
        a = (1 - conf) / 2
        lo_t, hi_t = 1 - a, a
    elif alternative == "greater":
        lo_t, hi_t = conf, None
    else:
        lo_t, hi_t = None, 1 - conf
    f = lambda ncp: stats.nct.cdf(t, df, ncp)  # noqa: E731
    scale = max(1.0, abs(t))
    lo = -math.inf
    hi = math.inf
    if lo_t is not None:
        lo = _solve_ncp(f, lo_t, t, scale)
    if hi_t is not None:
        hi = _solve_ncp(f, hi_t, t, scale)
    return lo, hi


def cohens_d_one(x: np.ndarray, mu: float, conf: float, alternative: str) -> tuple[EffectSize, EffectSize]:
    """Cohen's d and Hedges' g for one sample (effectsize::cohens_d(x, mu=))."""
    n = x.size
    sd = float(np.std(x, ddof=1))
    d = (float(np.mean(x)) - mu) / sd if sd > 0 else float("nan")
    return _d_and_g(d, math.sqrt(1 / n), n - 1, conf, alternative, "Cohen's d")


def cohens_d_paired(diff: np.ndarray, conf: float, alternative: str) -> tuple[EffectSize, EffectSize]:
    """Cohen's d_z for paired data: mean difference over SD of differences."""
    n = diff.size
    sd = float(np.std(diff, ddof=1))
    d = float(np.mean(diff)) / sd if sd > 0 else float("nan")
    return _d_and_g(d, math.sqrt(1 / n), n - 1, conf, alternative, "Cohen's d_z")


def cohens_d_two(
    x: np.ndarray, y: np.ndarray, conf: float, alternative: str, pooled: bool = True
) -> tuple[EffectSize, EffectSize]:
    """Cohen's d and Hedges' g for two independent groups.

    ``pooled=True`` matches ``effectsize::cohens_d(x, y)``; ``pooled=False``
    matches ``effectsize::cohens_d(x, y, pooled_sd = FALSE)``, which divides by
    the root mean of the two variances and takes its interval from the Welch t.
    """
    n1, n2 = x.size, y.size
    v1, v2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = float(np.mean(x) - np.mean(y))
    if pooled:
        s = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
        d = diff / s if s > 0 else float("nan")
        return _d_and_g(d, math.sqrt(1 / n1 + 1 / n2), n1 + n2 - 2, conf, alternative, "Cohen's d")
    s = math.sqrt((v1 + v2) / 2)
    se = math.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    d = diff / s if s > 0 else float("nan")
    return _d_and_g(d, se / s if s > 0 else float("nan"), df, conf, alternative, "Cohen's d")


def _d_and_g(d, ratio, df, conf, alternative, name) -> tuple[EffectSize, EffectSize]:
    ci: tuple[float, float] | None = None
    if math.isfinite(d) and math.isfinite(ratio) and ratio > 0:
        t = d / ratio
        lo, hi = t_ncp_ci(t, df, conf, alternative)
        ci = (lo * ratio, hi * ratio)
    j = hedges_j(df)
    size = size_word(d, D_CUTS) if math.isfinite(d) else None
    es_d = EffectSize(name, d, ci, conf, size, name_id=name)
    g_ci = None if ci is None else (ci[0] * j, ci[1] * j)
    es_g = EffectSize("Hedges' g", d * j, g_ci, conf, size_word(d * j, D_CUTS) if math.isfinite(d) else None)
    return es_d, es_g


def f_ncp_ci(f: float, df1: float, df2: float, conf: float) -> tuple[float, float]:
    """Two-sided CI for the noncentrality of an F statistic."""
    a = (1 - conf) / 2
    fun = lambda ncp: stats.ncf.cdf(f, df1, df2, max(ncp, 0.0))  # noqa: E731
    if fun(0.0) < 1 - a:
        lo = 0.0
    else:
        lo = optimize.brentq(lambda n: fun(n) - (1 - a), 0.0, _upper(fun, 1 - a, f * df1))
    hi = 0.0 if fun(0.0) < a else optimize.brentq(lambda n: fun(n) - a, 0.0, _upper(fun, a, f * df1))
    return lo, hi


def _upper(fun, target, start):
    hi = max(10.0, start * 2 + 10)
    while fun(hi) > target:
        hi *= 2
    return hi


def partial_eta_squared(
    f: float, df1: float, df2: float, conf: float, name: str = "partial eta squared", name_id: str = ""
) -> EffectSize:
    """Partial eta squared from an F statistic, with the CI used by
    ``effectsize::F_to_eta2(f, df, df_error, alternative = "two.sided")``."""
    val = f * df1 / (f * df1 + df2)
    lo_n, hi_n = f_ncp_ci(f, df1, df2, conf)
    conv = lambda ncp: ncp / (ncp + df2)  # noqa: E731
    return EffectSize(
        name,
        val,
        (conv(lo_n), conv(hi_n)),
        conf,
        size_word(val, ETA_CUTS),
        name_id=name_id or "eta kuadrat parsial",
    )


def chisq_ncp_ci(chisq: float, df: float, conf: float) -> tuple[float, float]:
    a = (1 - conf) / 2
    fun = lambda ncp: stats.ncx2.cdf(chisq, df, max(ncp, 1e-12)) if ncp > 0 else stats.chi2.cdf(chisq, df)  # noqa: E731
    lo = (
        0.0
        if fun(0.0) < 1 - a
        else optimize.brentq(lambda n: fun(n) - (1 - a), 0.0, _upper(fun, 1 - a, chisq))
    )
    hi = 0.0 if fun(0.0) < a else optimize.brentq(lambda n: fun(n) - a, 0.0, _upper(fun, a, chisq))
    return lo, hi


def cramers_v(chisq: float, n: int, r: int, c: int, conf: float) -> EffectSize:
    """Cramer's V (not bias-corrected), as ``effectsize::cramers_v(adjust = FALSE,
    alternative = "two.sided")``. Equals phi for a 2 x 2 table."""
    m = min(r, c) - 1
    v = math.sqrt(chisq / (n * m)) if m > 0 and n > 0 else float("nan")
    lo, hi = chisq_ncp_ci(chisq, (r - 1) * (c - 1), conf)
    ci = (math.sqrt(lo / (n * m)), min(1.0, math.sqrt(hi / (n * m))))
    cuts = tuple(w / math.sqrt(m) for w in W_CUTS) if m > 0 else W_CUTS
    name = "phi" if m == 1 and r == 2 and c == 2 else "Cramer's V"
    return EffectSize(name, v, ci, conf, size_word(v, cuts), name_id=name)  # type: ignore[arg-type]


def fisher_z_ci(r: float, se: float, conf: float, alternative: str = "two-sided") -> tuple[float, float]:
    """CI on the Fisher z (atanh) scale, turned back into r."""
    z = math.atanh(max(min(r, 1 - 1e-15), -1 + 1e-15))
    if alternative == "two-sided":
        q = stats.norm.ppf(1 - (1 - conf) / 2)
        return math.tanh(z - q * se), math.tanh(z + q * se)
    q = stats.norm.ppf(conf)
    if alternative == "greater":
        return math.tanh(z - q * se), 1.0
    return -1.0, math.tanh(z + q * se)


def rank_biserial_two(x: np.ndarray, y: np.ndarray, conf: float, alternative: str) -> EffectSize:
    """Rank-biserial correlation for two independent groups (= Cliff's delta),
    as ``effectsize::rank_biserial(x, y)``: positive when x tends to be larger."""
    n1, n2 = x.size, y.size
    u = stats.mannwhitneyu(x, y, method="asymptotic").statistic
    r = 2 * u / (n1 * n2) - 1
    se = math.sqrt((n1 + n2 + 1) / (3 * n1 * n2))
    return EffectSize(
        "rank-biserial r",
        float(r),
        fisher_z_ci(float(r), se, conf, alternative),
        conf,
        size_word(r, R_CUTS),
        name_id="r rank-biserial",
    )


def rank_biserial_paired(d: np.ndarray, conf: float, alternative: str, mu: float = 0.0) -> EffectSize:
    """Matched-pairs rank-biserial correlation, as ``effectsize::rank_biserial(x, y, paired = TRUE)``
    (or for one sample against ``mu``). Zero differences are dropped."""
    d = d - mu
    d = d[d != 0]
    n = d.size
    if n == 0:
        return EffectSize("rank-biserial r", float("nan"), None, conf, None, name_id="r rank-biserial")
    ranks = stats.rankdata(np.abs(d))
    rpos = float(ranks[d > 0].sum())
    rneg = float(ranks[d < 0].sum())
    total = n * (n + 1) / 2
    r = (rpos - rneg) / total
    se = math.sqrt((2 * n**3 + 3 * n**2 + n) / 6) / total
    return EffectSize(
        "rank-biserial r",
        r,
        fisher_z_ci(r, se, conf, alternative),
        conf,
        size_word(r, R_CUTS),
        name_id="r rank-biserial",
    )


def bootstrap_ci(stat_fn, samples: list[np.ndarray], conf: float, n_boot: int = 2000, seed: int = 0):
    """Percentile bootstrap CI, resampling within each group."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        boot = [s[rng.integers(0, s.size, s.size)] for s in samples]
        try:
            v = stat_fn(boot)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot / 2:
        return None
    a = (1 - conf) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def bootstrap_rows_ci(stat_fn, matrix: np.ndarray, conf: float, n_boot: int = 2000, seed: int = 0):
    """Percentile bootstrap CI, resampling whole rows (blocks or subjects)."""
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    vals = []
    for _ in range(n_boot):
        m = matrix[rng.integers(0, n, n)]
        try:
            v = stat_fn(m)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot / 2:
        return None
    a = (1 - conf) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
