"""Multivariate normality: do several variables follow a bell shape together?

Added in 0.4.0. Methods such as MANOVA, discriminant analysis, CB-SEM with
maximum likelihood and factor analysis assume that the variables are jointly
bell-shaped, which is more than each one being bell-shaped on its own.

Each test matches the published example of R's ``MVN`` package (Korkmaz,
Goksuluk and Zararsiz, 2014) on the iris setosa data, and Mardia's test
also matches ``psych::mardia``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._compat import check_alpha
from ._result import Report, Result, p_phrase
from .guides import guide_for

_MAX_ROWS = 5000  # Mardia and Henze-Zirkler build n-by-n tables; this keeps memory near 1 GB at most


def _matrix(data: Any, min_vars: int = 2, min_rows: int | None = None) -> tuple[np.ndarray, list[str]]:
    """Clean numeric matrix (rows with any missing value dropped) and its column names."""
    df = pd.DataFrame(data)
    if df.shape[1] < min_vars:
        raise ValueError(
            f"Multivariate tests need at least {min_vars} variables (columns). For one variable, use "
            "pm.normality_tests(x)."
        )
    num = df.apply(pd.to_numeric, errors="coerce")
    bad = [str(c) for c in df.columns if num[c].isna().all()]
    if bad:
        raise ValueError(f"These columns are not numbers: {', '.join(bad)}.")
    x = num.dropna().to_numpy(dtype=float)
    n, p = x.shape
    need = max(p + 2, 8) if min_rows is None else min_rows
    if n < need:
        raise ValueError(f"Need at least {need} complete rows for {p} variables; got {n}.")
    if n > _MAX_ROWS:
        raise ValueError(
            f"Multivariate tests here take up to {_MAX_ROWS:,} rows; got {n:,}. Use a random sample."
        )
    if np.linalg.matrix_rank(x - x.mean(axis=0)) < p:
        raise ValueError(
            "One variable is an exact mix of the others (or does not vary), so the shape cannot be tested. "
            "Drop the repeated variable."
        )
    return x, [str(c) for c in df.columns]


def _mahalanobis(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centred data and the inverse of the covariance matrix with divisor n."""
    n = x.shape[0]
    xc = x - x.mean(axis=0)
    s_inv = np.linalg.inv(xc.T @ xc / n)
    return xc, s_inv


def _mv_result(
    key: str,
    name: str,
    checks: str,
    stat: float,
    stat_name: str,
    p: float,
    alpha: float,
    n: int,
    p_vars: int,
    details: dict[str, Any],
    extra_meaning: str = "",
) -> Result:
    found = p < alpha
    if found:
        verdict = f"The variables are not jointly bell-shaped ({p_phrase(p)}, below {alpha:g})."
        meaning = (
            "Methods that assume a joint bell shape, such as MANOVA, maximum likelihood SEM or factor analysis, "
            "may give p-values and fit numbers that are off." + extra_meaning
        )
        next_step = (
            "Run pm.normality_tests on each variable to find the one that strays, and look for outliers. Then "
            "use robust options, such as Satorra-Bentler corrections in SEM, Pillai's trace in MANOVA, or a "
            "bootstrap."
        )
    else:
        verdict = f"No clear sign that the variables depart from a joint bell shape ({p_phrase(p)}, not below {alpha:g})."
        meaning = "Methods that assume a joint bell shape are fine on this count. A small sample can hide a real departure."
        next_step = "No change needed for this issue."
    return Result(
        test=f"{name} test (multivariate normality)",
        checks=checks,
        statistic=float(stat),
        p_value=float(p),
        alpha=alpha,
        problem=found,
        verdict=verdict,
        meaning=meaning,
        next_step=next_step,
        guide=guide_for("normality"),
        details={"nobs": n, "nvars": p_vars, **details},
        statistic_name=stat_name,
        key=key,
        outcome="problem" if found else "ok",
        params={"p": p_phrase(p), "alpha": f"{alpha:g}"},
    )


def mardia(data: Any, alpha: float = 0.05) -> Report:
    """Mardia's tests of multivariate skewness and kurtosis.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One column per variable. Rows with a missing value are dropped.
    alpha : float, default 0.05

    Returns
    -------
    Report
        Two results: skewness (chi-square) and kurtosis (z).

    Notes
    -----
    Mardia (1970), with the covariance matrix divided by n, as in R's
    ``psych::mardia`` and ``MVN``. Below 20 rows the skewness test uses
    the small-sample correction, as ``MVN`` does; ``details`` holds both
    versions and Mardia's b1p and b2p.
    """
    alpha = check_alpha(alpha)
    x, _ = _matrix(data)
    n, p = x.shape
    xc, s_inv = _mahalanobis(x)
    d = xc @ s_inv @ xc.T
    b1p = float(np.sum(d**3) / n**2)
    b2p = float(np.sum(np.diag(d) ** 2) / n)
    df = p * (p + 1) * (p + 2) / 6
    k = (p + 1) * (n + 1) * (n + 3) / (n * ((n + 1) * (p + 1) - 6))
    skew = n * b1p / 6
    small = skew * k
    stat_skew = small if n < 20 else skew
    p_skew = float(stats.chi2.sf(stat_skew, df))
    kurt = (b2p - p * (p + 2)) * np.sqrt(n / (8 * p * (p + 2)))
    p_kurt = float(2 * stats.norm.sf(abs(kurt)))
    r1 = _mv_result(
        "mardia_skewness",
        "Mardia skewness",
        "Whether the variables lean to one side together (multivariate skew).",
        stat_skew,
        "chi-squared",
        p_skew,
        alpha,
        n,
        p,
        {"b1p": b1p, "df": df, "skew": skew, "small_sample_skew": small, "small_sample_used": n < 20},
    )
    r2 = _mv_result(
        "mardia_kurtosis",
        "Mardia kurtosis",
        f"Whether the joint tails are heavier or lighter than a bell shape's. For {p} variables a bell shape "
        f"scores {p * (p + 2)}.",
        kurt,
        "z",
        p_kurt,
        alpha,
        n,
        p,
        {"b2p": b2p, "expected_b2p": p * (p + 2)},
    )
    return Report(title=f"Mardia's tests ({n} rows, {p} variables)", results=[r1, r2], notes=[])


def henze_zirkler(data: Any, alpha: float = 0.05) -> Result:
    """Henze-Zirkler test of multivariate normality.

    Compares the shape of the data with a joint bell shape using a smooth
    distance. It is one of the best all-round multivariate tests.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One column per variable. Rows with a missing value are dropped.
    alpha : float, default 0.05

    Returns
    -------
    Result

    Notes
    -----
    Henze and Zirkler (1990), with the smoothing value and the log-normal
    p-value used by R's ``MVN`` (covariance divided by n).
    """
    alpha = check_alpha(alpha)
    x, _ = _matrix(data)
    n, p = x.shape
    xc, s_inv = _mahalanobis(x)
    g = xc @ s_inv @ xc.T
    dj = np.diag(g)
    djk = dj[:, None] + dj[None, :] - 2 * g  # squared distance between rows j and k
    b = 1 / np.sqrt(2) * ((2 * p + 1) / 4) ** (1 / (p + 4)) * n ** (1 / (p + 4))
    hz = n * (
        np.sum(np.exp(-(b**2) / 2 * djk)) / n**2
        - 2 * (1 + b**2) ** (-p / 2) * np.mean(np.exp(-(b**2) / (2 * (1 + b**2)) * dj))
        + (1 + 2 * b**2) ** (-p / 2)
    )
    wb = (1 + b**2) * (1 + 3 * b**2)
    a = 1 + 2 * b**2
    mu = 1 - a ** (-p / 2) * (1 + p * b**2 / a + p * (p + 2) * b**4 / (2 * a**2))
    si2 = (
        2 * (1 + 4 * b**2) ** (-p / 2)
        + 2 * a ** (-p) * (1 + 2 * p * b**4 / a**2 + 3 * p * (p + 2) * b**8 / (4 * a**4))
        - 4 * wb ** (-p / 2) * (1 + 3 * p * b**4 / (2 * wb) + p * (p + 2) * b**8 / (2 * wb**2))
    )
    pmu = np.log(np.sqrt(mu**4 / (si2 + mu**2)))
    psi = np.sqrt(np.log((si2 + mu**2) / mu**2))
    pval = float(stats.lognorm.sf(hz, s=psi, scale=np.exp(pmu)))
    return _mv_result(
        "henze_zirkler",
        "Henze-Zirkler",
        "Whether several variables together follow a bell shape, by comparing the data with a joint bell shape "
        "using a smooth distance.",
        hz,
        "HZ",
        pval,
        alpha,
        n,
        p,
        {"smoothing": float(b)},
    )


def royston(data: Any, alpha: float = 0.05) -> Result:
    """Royston's test of multivariate normality.

    Runs Shapiro-Wilk (or Shapiro-Francia for heavy-tailed variables) on
    each variable and joins the results, allowing for how the variables
    are linked.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One column per variable, 4 to 2,000 rows.
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details["w"]`` holds each variable's W.

    Notes
    -----
    Royston (1983, 1992), as in R's ``MVN``: Shapiro-Francia is used for a
    variable whose kurtosis is above 3, and the equivalent degrees of
    freedom allow for the correlations between variables.
    """
    alpha = check_alpha(alpha)
    x, names = _matrix(data, min_rows=5)
    n, p = x.shape
    if n > 2000:
        raise ValueError("Royston's test is for up to 2,000 rows. Use henze_zirkler() instead.")
    w = np.empty(p)
    for i in range(p):
        col = x[:, i]
        if stats.kurtosis(col, fisher=False) > 3:
            w[i] = _sf_w(col)
        else:
            w[i] = stats.shapiro(col).statistic
    if n <= 11:
        g = -2.273 + 0.459 * n
        m = 0.5440 - 0.39978 * n + 0.025054 * n**2 - 0.0006714 * n**3
        s = np.exp(1.3822 - 0.77857 * n + 0.062767 * n**2 - 0.0020322 * n**3)
        z = (-np.log(g - np.log(1 - w)) - m) / s
    else:
        ln = np.log(n)
        m = -1.5861 - 0.31082 * ln - 0.083751 * ln**2 + 0.0038915 * ln**3
        s = np.exp(-0.4803 - 0.082676 * ln + 0.0030302 * ln**2)
        z = (np.log(1 - w) - m) / s
    u, el = 0.715, 5
    v = 0.21364 + 0.015124 * np.log(n) ** 2 - 0.0018034 * np.log(n) ** 3
    c = np.corrcoef(x, rowvar=False)
    nc = c**el * (1 - u * (1 - c) ** u / v)
    mc = (nc.sum() - p) / (p**2 - p)
    edf = p / (1 + (p - 1) * mc)
    res = stats.norm.ppf(stats.norm.cdf(-z) / 2) ** 2
    h = float(edf * res.sum() / p)
    pval = float(stats.chi2.sf(h, edf))
    return _mv_result(
        "royston",
        "Royston",
        "Whether several variables together follow a bell shape, by joining a Shapiro-Wilk test of each one.",
        h,
        "H",
        pval,
        alpha,
        n,
        p,
        {"w": dict(zip(names, w.tolist(), strict=True)), "edf": float(edf)},
    )


def _sf_w(col: np.ndarray) -> float:
    """Shapiro-Francia W', as in :func:`plainmetrics.shapiro_francia` and R's ``nortest::sf.test``."""
    n = col.size
    m = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    return float(np.corrcoef(np.sort(col), m)[0, 1] ** 2)


def multivariate_normality(data: Any, alpha: float = 0.05) -> Report:
    """Run the multivariate normality tests at once and give one overall answer.

    Runs Mardia (skewness and kurtosis), Henze-Zirkler and Royston, skipping any that do not suit the data, and adds a note
    with the overall verdict.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One column per variable, for example the items or indicators of a
        planned SEM, MANOVA or factor analysis.
    alpha : float, default 0.05

    Returns
    -------
    Report
    """
    alpha = check_alpha(alpha)
    x, names = _matrix(data)
    n, p = x.shape
    frame = pd.DataFrame(x, columns=names)
    results: list[Result] = []
    notes: list[str] = []
    results += mardia(frame, alpha=alpha).results
    for label, fn in (("Henze-Zirkler", henze_zirkler), ("Royston", royston)):
        try:
            results.append(fn(frame, alpha=alpha))
        except ValueError as err:
            notes.append(f"{label} was skipped: {err}")
    k = sum(r.problem is True for r in results)
    total = len(results)
    if k == 0:
        overall = f"Overall: none of the {total} tests finds a clear departure from a joint bell shape."
    elif k == total:
        overall = f"Overall: all {total} tests agree that the variables are not jointly bell-shaped."
    else:
        overall = (
            f"Overall: {k} of {total} tests find a departure from a joint bell shape. Henze-Zirkler is the best "
            "all-round test; Mardia's kurtosis matters most for SEM."
        )
    notes.insert(0, overall)
    return Report(
        title=f"Multivariate normality checks ({n} rows, {p} variables)",
        results=results,
        notes=notes,
    )


__all__ = [
    "henze_zirkler",
    "mardia",
    "multivariate_normality",
    "royston",
]
