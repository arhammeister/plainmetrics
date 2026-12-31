"""Environmental monitoring: seasonal trends and values below a detection limit (added in 0.5.0).

For environmental, civil, chemical and public-health engineers. The plain
Mann-Kendall test with Sen's slope is ``pm.mann_kendall``; this module adds:

- :func:`seasonal_kendall`: trend test that compares each season only with itself
  (Hirsch, Slack & Smith, 1982), with the seasonal Sen slope;
- :func:`censored_stats`: mean, median and percentiles of data with "< detection
  limit" values, by the Kaplan-Meier method on flipped data (Helsel, 2012,
  *Statistics for Censored Environmental Data Using Minitab and R*), never by
  substituting half the limit.

Seasonal Kendall matches ``pymannkendall.seasonal_test``; the censored statistics
match R's ``survival::survfit`` on flipped data (the method of ``NADA::cenfit``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    problem,
    same_length,
)
from ._result import p_phrase

__all__ = ["censored_stats", "seasonal_kendall"]


def _mk_s(x: np.ndarray) -> tuple[float, float]:
    n = x.size
    s = 0.0
    for i in range(n - 1):
        s += float(np.sum(np.sign(x[i + 1 :] - x[i])))
    _, ties = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18
    return s, var


def seasonal_kendall(
    values: Any,
    season: Any,
    alpha: float = 0.05,
    unit: str = "season",
) -> FieldReport:
    """Seasonal Kendall trend test: is there a steady rise or fall once the seasonal pattern is set aside?

    Parameters
    ----------
    values : array-like
        Measurements in time order (for example monthly nitrate concentrations).
    season : array-like
        The season of each value (month 1-12, quarter, wet/dry...). Each season is
        compared only with itself, so the yearly cycle cannot fake a trend.
    alpha : float, default 0.05
    unit : str, default "season"
        Time step between two values of the same season, for the slope sentence
        (usually "year").

    Returns
    -------
    FieldReport
        ``.values``: ``S``, ``z``, ``p_value``, ``slope`` (seasonal Sen slope: the
        median of within-season slopes, per ``unit``) and ``tau``.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    x = numbers(values, "values", drop_missing=False)
    seas = np.asarray(season).ravel()
    if seas.size != x.size:
        same_length(values=x, season=np.zeros(seas.size))
    groups = pd.Series(x).groupby(pd.Series(seas), sort=True)
    s_tot, v_tot, d_tot = 0.0, 0.0, 0.0
    slopes: list[float] = []
    rows = []
    for key, g in groups:
        gx = g.to_numpy(float)
        if gx.size < 2:
            continue
        s, v = _mk_s(gx)
        s_tot += s
        v_tot += v
        d_tot += gx.size * (gx.size - 1) / 2
        i, j = np.triu_indices(gx.size, k=1)
        slopes.extend(((gx[j] - gx[i]) / (j - i)).tolist())
        rows.append({"season": key, "n": int(gx.size), "S": s})
    if not rows or v_tot == 0:
        raise problem(
            "Each season needs at least 2 values (and not all equal) for the seasonal Kendall test.",
            "Setiap musim memerlukan paling sedikit 2 nilai (dan tidak semuanya sama) untuk uji Kendall musiman.",
        )
    z = (s_tot - np.sign(s_tot)) / np.sqrt(v_tot) if s_tot != 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z)))
    slope = float(np.median(slopes))
    tau = s_tot / d_tot
    trend = p < alpha
    direction = ("rising", "naik") if s_tot > 0 else ("falling", "turun")
    lines = [
        line(
            "S = {s}, z = {z}, {p}: {verdict_en}.",
            "S = {s}, z = {z}, {p}: {verdict_id}.",
            s=fmt(s_tot, 0),
            z=fmt(z),
            p=p_phrase(p),
            verdict_en=f"a clear {direction[0]} trend" if trend else "no clear trend",
            verdict_id=f"tren {direction[1]} yang jelas" if trend else "tidak ada tren yang jelas",
        ),
        line(
            "Seasonal Sen slope: {sl} per {u} (the typical change in the same season from one {u} to the next).",
            "Kemiringan Sen musiman: {sl} per {u} (perubahan khas pada musim yang sama dari satu {u} ke berikutnya).",
            sl=fmt(slope),
            u=unit,
        ),
        line(
            "This test assumes the seasons do not trend in opposite directions; check the table of S by season.",
            "Uji ini menganggap musim-musim tidak bertren berlawanan arah; periksa tabel S per musim.",
        ),
    ]
    tab = pd.DataFrame(rows)
    return make_report(
        ("Seasonal Kendall trend test", "Uji tren Kendall musiman"),
        (
            "Looks for a steady rise or fall over the years by comparing January with January, February with February, and so on.",
            "Mencari kenaikan atau penurunan tetap dari tahun ke tahun dengan membandingkan Januari dengan Januari, Februari dengan Februari, dan seterusnya.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values={"S": s_tot, "var_S": v_tot, "z": float(z), "p_value": p, "slope": slope, "tau": float(tau), "trend": bool(trend)},
        tables={"seasons": tab},
    )


def _km_left(x: np.ndarray, detected: np.ndarray) -> tuple[pd.DataFrame, float, float]:
    """Kaplan-Meier for left-censored data by flipping: returns the table, mean and median."""
    flip = float(x.max()) + 1.0
    y = flip - x  # left-censored at L becomes right-censored at flip - L
    order = np.lexsort((~detected, y))  # at ties, events before censorings (survival convention)
    y, ev = y[order], detected[order]
    times = np.unique(y[ev])
    surv = 1.0
    rows = []
    for t in times:
        at_risk = int(np.sum(y >= t))
        d = int(np.sum((y == t) & ev))
        surv *= 1 - d / at_risk
        rows.append({"value": flip - t, "n_at_risk": at_risk, "n_detected": d, "share_below": surv})
    tab = pd.DataFrame(rows)  # share_below = F(value) on the original scale: P(X < value)
    # Mean on the flipped scale: area under the survival curve up to the largest flipped value
    # (R's survfit restricted mean, as used by NADA::cenfit).
    s_prev, t_prev, area = 1.0, 0.0, 0.0
    for t, s in zip(times, tab["share_below"], strict=True):
        area += s_prev * (t - t_prev)
        s_prev, t_prev = float(s), float(t)
    area += s_prev * (float(y.max()) - t_prev)
    mean = flip - area
    # Median as in R's survfit: the first time the curve reaches 0.5; if it sits exactly at 0.5,
    # the midpoint between that time and the next one.
    surv = tab["share_below"].to_numpy(float)
    median = float("nan")
    hit = np.nonzero(surv <= 0.5 + 1e-12)[0]
    if hit.size:
        k = int(hit[0])
        t_med = float(times[k])
        if abs(surv[k] - 0.5) < 1e-12 and k + 1 < times.size:
            t_med = (t_med + float(times[k + 1])) / 2
        median = float(flip - t_med)
    return tab, float(mean), median


def censored_stats(values: Any, detected: Any = None, limit_marker: str = "<") -> FieldReport:
    """Summary statistics for data with values below a detection limit ("< 0.5").

    Parameters
    ----------
    values : array-like
        Numbers, or text such as ``"<0.5"`` for values below the detection limit
        (then ``detected`` can be left out).
    detected : array-like of bool, optional
        True for a measured value, False when the value is only known to be below
        the number given (the detection limit). Several different limits are fine.
    limit_marker : str, default "<"
        The sign that marks a non-detect in text values.

    Returns
    -------
    FieldReport
        ``.values``: ``mean`` (Kaplan-Meier, restricted to the largest detected
        value), ``median``, ``n_censored``; ``.tables["km"]``: the share of values
        below each detected value.

    Notes
    -----
    Replacing non-detects with half the limit gives biased means and wrong
    spreads (Helsel, 2012), so it is not offered. The Kaplan-Meier mean is biased
    high when the smallest value is a non-detect; the report says so.
    """
    raw = pd.Series(np.asarray(values, dtype=object).ravel())
    if detected is None:
        text = raw.astype(str).str.strip()
        cens = text.str.startswith(limit_marker)
        nums = pd.to_numeric(text.str.lstrip(limit_marker).str.strip(), errors="coerce")
        if nums.isna().any():
            raise problem(
                f"Some values are neither numbers nor '{limit_marker}number'. Fix them first.",
                f"Beberapa nilai bukan angka atau '{limit_marker}angka'. Perbaiki terlebih dahulu.",
            )
        x = nums.to_numpy(float)
        det = ~cens.to_numpy(bool)
    else:
        x = numbers(raw, "values", drop_missing=False)
        det = np.asarray(detected, dtype=bool).ravel()
        same_length(values=x, detected=det)
    if x.size < 3:
        raise problem("Need at least 3 values.", "Perlu paling sedikit 3 nilai.")
    if det.sum() < 2:
        raise problem(
            "At least 2 values must be detected (measured) to estimate anything.",
            "Paling sedikit 2 nilai harus terdeteksi (terukur) untuk menaksir apa pun.",
        )
    n_c = int((~det).sum())
    tab, mean, median = _km_left(x, det)
    lowest_censored = bool(n_c > 0 and x[~det].min() <= x[det].min())
    lines = [
        line(
            "{nc} of {n} values ({pct}%) are below a detection limit.",
            "{nc} dari {n} nilai ({pct}%) berada di bawah batas deteksi.",
            nc=n_c,
            n=x.size,
            pct=fmt(100 * n_c / x.size, 0),
        ),
        line(
            "Kaplan-Meier mean = {m}, median = {md}.",
            "Rata-rata Kaplan-Meier = {m}, median = {md}.",
            m=fmt(mean),
            md=fmt(median),
        ),
    ]
    if lowest_censored:
        lines.append(
            line(
                "The smallest value is a non-detect, so the mean is an upper bound (true mean may be a little lower).",
                "Nilai terkecil adalah non-deteksi, sehingga rata-rata adalah batas atas (rata-rata sebenarnya mungkin sedikit lebih rendah).",
            )
        )
    if n_c / x.size > 0.5:
        lines.append(
            line(
                "More than half the values are non-detects: report the share above the limit and percentiles rather than the mean.",
                "Lebih dari separuh nilai adalah non-deteksi: laporkan bagian di atas batas dan persentil, bukan rata-rata.",
            )
        )
    return make_report(
        ("Statistics for values below a detection limit (Kaplan-Meier)", "Statistik untuk nilai di bawah batas deteksi (Kaplan-Meier)"),
        (
            "Uses what is known about every value, including 'less than' results, instead of guessing a number for them.",
            "Memakai apa yang diketahui tentang setiap nilai, termasuk hasil 'kurang dari', alih-alih menebak angkanya.",
        ),
        [Section(("Summary", "Ringkasan"), lines, tab)],
        values={"mean": mean, "median": median, "n": int(x.size), "n_censored": n_c, "mean_is_upper_bound": lowest_censored},
        tables={"km": tab},
    )
