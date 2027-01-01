"""Geochemistry and geochronology statistics (added in 0.5.0).

- :func:`anomaly_threshold`: background and anomaly thresholds by several rules
  (mean + 2 SD of logs, median + 2 MAD, Tukey's upper fence, percentiles), as
  compared in Reimann, Filzmoser & Garrett (2005), *Science of the Total
  Environment* 346, 1-16;
- :func:`pollution_indices`: geo-accumulation index Igeo (Muller, 1969) and
  enrichment factor, with their classes;
- :func:`point_count`: modal-analysis (point-counting) percentages with exact
  binomial intervals and the Van der Plas & Tobi (1965) 2-sigma error;
- :func:`weighted_mean`: inverse-variance weighted mean of ages (or any values)
  with the MSWD and its acceptable range (Wendt & Carl, 1991);
- :func:`york_fit`: straight line with errors in both x and y, optionally
  correlated (York et al., 2004), for isochrons.

Thresholds use R's default quantiles (type 7) and ``mad``; intervals match
``binom.test``; the York fit reproduces the Pearson-York test data solution
(slope -0.4805, intercept 5.4799) and agrees with SciPy's orthogonal distance
regression.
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
    positive_number,
    probability,
    problem,
    same_length,
)
from ._result import p_phrase

__all__ = ["anomaly_threshold", "point_count", "pollution_indices", "weighted_mean", "york_fit"]


def anomaly_threshold(values: Any, log: bool = True, unit: str = "") -> FieldReport:
    """Where does background end and an anomaly begin? Thresholds by five common rules.

    Parameters
    ----------
    values : array-like
        Concentrations of one element in soil, stream sediment, rock or water.
    log : bool, default True
        Work on log10 values (geochemical data are usually right-skewed).
    unit : str, optional
        For example "ppm".

    Returns
    -------
    FieldReport
        ``.tables["thresholds"]``: threshold and number of samples above it for
        each rule; ``.values`` has each threshold by name and ``flags`` (True for
        samples above the robust median + 2 MAD rule).
    """
    x = numbers(values, "values", min_n=10, positive=log)
    y = np.log10(x) if log else x

    def back(v: float) -> float:
        return float(10**v) if log else float(v)

    q1, med, q3 = np.quantile(y, [0.25, 0.5, 0.75])
    mad = 1.4826 * float(np.median(np.abs(y - med)))
    rules = {
        "mean + 2 sd": float(back(np.mean(y) + 2 * np.std(y, ddof=1))),
        "median + 2 mad": float(back(med + 2 * mad)),
        "tukey upper fence": float(back(q3 + 1.5 * (q3 - q1))),
        "95th percentile": float(np.quantile(x, 0.95)),
        "97.5th percentile": float(np.quantile(x, 0.975)),
    }
    tab = pd.DataFrame(
        {
            "rule": list(rules),
            "threshold": list(rules.values()),
            "n_above": [int(np.sum(x > t)) for t in rules.values()],
        }
    )
    flags = x > rules["median + 2 mad"]
    u = f" {unit}" if unit else ""
    lines = [
        line(
            "Background (median) = {m}{u}. The robust rule (median + 2 MAD{lg_en}) puts the threshold at {t}{u}: {k} of {n} samples are anomalous.",
            "Latar (median) = {m}{u}. Aturan kekar (median + 2 MAD{lg_id}) menempatkan ambang pada {t}{u}: {k} dari {n} sampel anomali.",
            m=fmt(float(back(med))),
            u=u,
            lg_en=" on logs" if log else "",
            lg_id=" pada log" if log else "",
            t=fmt(rules["median + 2 mad"]),
            k=int(flags.sum()),
            n=x.size,
        ),
        line(
            "Mean + 2 SD is pulled up by the anomalies themselves, so it often hides them; percentiles always flag a fixed share. Prefer the robust rules and check a probability plot.",
            "Rata-rata + 2 SD terangkat oleh anomali itu sendiri, sehingga sering menyembunyikannya; persentil selalu menandai bagian tetap. Utamakan aturan kekar dan periksa plot peluang.",
        ),
    ]

    def draw(ax: Any, **_: Any) -> None:
        xs = np.sort(x)
        pp = stats.norm.ppf((np.arange(1, xs.size + 1) - 0.5) / xs.size)
        ax.plot(xs, pp, "o", ms=3)
        if log:
            ax.set_xscale("log")
        for nm, t in rules.items():
            if "percentile" not in nm:
                ax.axvline(t, ls="--", lw=0.8, label=nm)
        ax.set_xlabel(f"Concentration{u}")
        ax.set_ylabel("Normal score (probability plot)")
        ax.legend(fontsize=7)

    return make_report(
        ("Geochemical anomaly thresholds", "Ambang anomali geokimia"),
        (
            "Separates ordinary background values from unusually high ones by several common rules.",
            "Memisahkan nilai latar biasa dari nilai yang luar biasa tinggi dengan beberapa aturan umum.",
        ),
        [Section(("Thresholds", "Ambang"), lines, tab)],
        values={
            **{k.replace(" ", "_").replace("+", "plus").replace(".", ""): v for k, v in rules.items()},
            "median": float(back(med)),
            "flags": flags,
        },
        tables={"thresholds": tab},
        plotter=draw,
    )


_IGEO = [
    (0, "unpolluted", "tidak tercemar"),
    (1, "unpolluted to moderately polluted", "tidak tercemar sampai tercemar sedang"),
    (2, "moderately polluted", "tercemar sedang"),
    (3, "moderately to strongly polluted", "tercemar sedang sampai berat"),
    (4, "strongly polluted", "tercemar berat"),
    (5, "strongly to extremely polluted", "tercemar berat sampai sangat berat"),
]


def _igeo_class(v: float) -> tuple[int, str, str]:
    for i, (upper, en, idn) in enumerate(_IGEO):
        if v <= upper:
            return i, en, idn
    return 6, "extremely polluted", "tercemar sangat berat"


def pollution_indices(
    concentration: Any,
    background: float,
    reference: Any = None,
    reference_background: float | None = None,
) -> FieldReport:
    """Geo-accumulation index (Igeo) and enrichment factor (EF) of a metal in sediment or soil.

    Parameters
    ----------
    concentration : array-like
        Measured concentration of the element in each sample.
    background : float
        Geochemical background of the element (for example average shale).
    reference, reference_background : optional
        A conservative reference element (Al, Fe, Sc...) in each sample and its
        background, to compute EF = (C / ref)_sample / (C / ref)_background.

    Returns
    -------
    FieldReport
        ``.tables["samples"]`` with Igeo = log2(C / (1.5 B)) and its Muller class
        (0-6), and EF where a reference is given.
    """
    c = numbers(concentration, "concentration", positive=True, drop_missing=False)
    b = positive_number(background, "background")
    igeo = np.log2(c / (1.5 * b))
    classes = [_igeo_class(float(v)) for v in igeo]
    tab = pd.DataFrame(
        {
            "concentration": c,
            "igeo": igeo,
            "igeo_class": [k[0] for k in classes],
            "description": [k[1] for k in classes],
        }
    )
    values: dict[str, Any] = {"igeo_mean": float(igeo.mean()), "igeo_max": float(igeo.max())}
    worst = _igeo_class(float(igeo.max()))
    lines = [
        line(
            "Igeo ranges from {lo} to {hi}; the worst sample is class {k}: {w_en}.",
            "Igeo berkisar dari {lo} sampai {hi}; sampel terburuk kelas {k}: {w_id}.",
            lo=fmt(float(igeo.min()), 2),
            hi=fmt(float(igeo.max()), 2),
            k=worst[0],
            w_en=worst[1],
            w_id=worst[2],
        )
    ]
    if reference is not None:
        r = numbers(reference, "reference", positive=True, drop_missing=False)
        same_length(concentration=c, reference=r)
        rb = positive_number(reference_background, "reference_background")
        ef = (c / r) / (b / rb)
        tab["enrichment_factor"] = ef
        values.update({"ef_mean": float(ef.mean()), "ef_max": float(ef.max())})
        lines.append(
            line(
                "Enrichment factor from {lo} to {hi}. Above about 1.5 suggests input from human activity rather than rock weathering.",
                "Faktor pengayaan dari {lo} sampai {hi}. Di atas sekitar 1,5 menunjukkan masukan dari kegiatan manusia, bukan pelapukan batuan.",
                lo=fmt(float(ef.min()), 2),
                hi=fmt(float(ef.max()), 2),
            )
        )
    lines.append(
        line(
            "Both indices depend on the background you choose; report its source (for example local pre-industrial sediment or average shale).",
            "Kedua indeks bergantung pada latar yang dipilih; laporkan sumbernya (misalnya sedimen pra-industri setempat atau rata-rata serpih).",
        )
    )
    return make_report(
        ("Pollution indices (Igeo and enrichment factor)", "Indeks pencemaran (Igeo dan faktor pengayaan)"),
        (
            "Compares each sample with natural background to grade how polluted it is.",
            "Membandingkan setiap sampel dengan latar alami untuk menilai tingkat pencemarannya.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values=values,
        tables={"samples": tab},
    )


def point_count(counts: Any, names: list[str] | None = None, level: float = 0.95) -> FieldReport:
    """Point-counting (modal analysis) percentages with their uncertainty.

    Returns each mineral's percentage with an exact binomial interval (as R's
    ``binom.test``) and the Van der Plas & Tobi (1965) 2-sigma error,
    2 sqrt(p (100 - p) / n).
    """
    if isinstance(counts, dict):
        names = list(counts)
        counts = list(counts.values())
    c = numbers(counts, "counts", nonnegative=True, drop_missing=False)
    level = probability(level, "level")
    n = int(c.sum())
    if n < 1:
        raise problem("No points were counted.", "Tidak ada titik yang dihitung.")
    labels = names or [f"mineral{i + 1}" for i in range(c.size)]
    a = 1 - level
    rows = []
    for nm, k in zip(labels, c.astype(int), strict=True):
        lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
        hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
        p = 100 * k / n
        rows.append(
            {
                "mineral": nm,
                "count": int(k),
                "percent": p,
                "lower": 100 * lo,
                "upper": 100 * hi,
                "two_sigma": 2 * np.sqrt(p * (100 - p) / n),
            }
        )
    tab = pd.DataFrame(rows)
    return make_report(
        ("Point-count percentages", "Persentase hitung titik"),
        (
            "Turns point counts into mineral percentages and says how precise each one is.",
            "Mengubah hitungan titik menjadi persentase mineral dan menyatakan ketelitian masing-masing.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "{n} points counted. A mineral at 20% is known to about +/- {e} percentage points (2 sigma). Count more points for tighter values (error falls with the square root of n).",
                        "{n} titik dihitung. Mineral 20% diketahui sekitar +/- {e} poin persen (2 sigma). Hitung lebih banyak titik untuk nilai lebih ketat (galat turun dengan akar n).",
                        n=n,
                        e=fmt(2 * np.sqrt(20 * 80 / n), 1),
                    )
                ],
                tab,
            )
        ],
        values={"n": n},
        tables={"percentages": tab},
    )


def weighted_mean(values: Any, errors: Any, sigma: int = 1, level: float = 0.95) -> FieldReport:
    """Inverse-variance weighted mean (for example of U-Pb or Ar-Ar ages) with the MSWD.

    Parameters
    ----------
    values : array-like
        Ages or other measurements.
    errors : array-like
        Their analytical uncertainties.
    sigma : {1, 2}, default 1
        Whether ``errors`` are 1-sigma or 2-sigma.
    level : float, default 0.95

    Returns
    -------
    FieldReport
        ``.values``: ``mean``, ``se`` (internal), ``mswd``, ``p_value`` (chi-square),
        ``mswd_range`` (Wendt & Carl 1991: 1 +/- 2 sqrt(2 / (n - 1))), and
        ``se_inflated`` = se x sqrt(MSWD) when MSWD > 1, plus the interval at
        ``level`` using Student's t when the scatter is too large.
    """
    v = numbers(values, "values", drop_missing=False)
    e = numbers(errors, "errors", positive=True, drop_missing=False)
    same_length(values=v, errors=e)
    if v.size < 2:
        raise problem("Need at least 2 values.", "Perlu paling sedikit 2 nilai.")
    if sigma not in (1, 2):
        raise problem("sigma must be 1 or 2.", "sigma harus 1 atau 2.")
    level = probability(level, "level")
    s = e / sigma
    w = 1 / s**2
    mean = float(np.sum(w * v) / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    df = v.size - 1
    mswd = float(np.sum(w * (v - mean) ** 2) / df)
    p = float(stats.chi2.sf(mswd * df, df))
    rng = 2 * np.sqrt(2 / df)
    se_inf = se * np.sqrt(max(mswd, 1.0))
    excess = p < 1 - level
    crit = float(stats.t.ppf(0.5 + level / 2, df)) if excess else float(stats.norm.ppf(0.5 + level / 2))
    half = crit * (se_inf if excess else se)
    ok = not excess
    lines = [
        line(
            "Weighted mean = {m} +/- {h} ({pct}%, n = {n}).",
            "Rata-rata tertimbang = {m} +/- {h} ({pct}%, n = {n}).",
            m=fmt(mean),
            h=fmt(half),
            pct=int(round(100 * level)),
            n=v.size,
        ),
        line(
            "MSWD = {w} ({p}); values within {lo} to {hi} are expected from the stated errors alone: {v_en}.",
            "MSWD = {w} ({p}); nilai antara {lo} sampai {hi} diharapkan dari galat yang dinyatakan saja: {v_id}.",
            w=fmt(mswd, 2),
            p=p_phrase(p),
            lo=fmt(max(0.0, 1 - rng), 2),
            hi=fmt(1 + rng, 2),
            v_en="the values agree within their errors"
            if ok
            else "there is more scatter than the errors explain (geological scatter or underestimated errors), so the range was widened by sqrt(MSWD) and Student's t",
            v_id="nilai-nilai sepakat dalam galatnya"
            if ok
            else "sebaran lebih besar dari yang dijelaskan galat (sebaran geologis atau galat terlalu kecil), sehingga rentang diperlebar dengan akar(MSWD) dan t Student",
        ),
    ]
    if mswd < max(0.0, 1 - rng):
        lines.append(
            line(
                "MSWD is unusually low: the errors may be overestimated.",
                "MSWD terlalu rendah: galat mungkin terlalu besar.",
            )
        )
    tab = pd.DataFrame({"value": v, "error_1s": s, "weight_share": w / w.sum(), "z": (v - mean) / s})
    return make_report(
        ("Weighted mean and MSWD", "Rata-rata tertimbang dan MSWD"),
        (
            "Averages measurements so that precise ones count more, and checks whether they agree within their errors.",
            "Merata-ratakan pengukuran sehingga yang teliti lebih berbobot, dan memeriksa apakah semuanya sepakat dalam galatnya.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values={
            "mean": mean,
            "se": se,
            "mswd": mswd,
            "p_value": p,
            "mswd_range": (float(max(0.0, 1 - rng)), float(1 + rng)),
            "se_inflated": se_inf,
            "half_width": half,
        },
        tables={"values": tab},
    )


def york_fit(x: Any, sx: Any, y: Any, sy: Any, r: Any = 0.0, max_iter: int = 200) -> FieldReport:
    """York regression: a straight line when both x and y have errors (for example an isochron).

    Parameters
    ----------
    x, y : array-like
    sx, sy : array-like
        1-sigma errors of x and y.
    r : float or array-like, default 0
        Correlation between the x and y errors of each point.

    Returns
    -------
    FieldReport
        ``.values``: ``slope``, ``intercept`` with standard errors (York et al.,
        2004, eqs. 13-14), ``mswd`` and ``p_value``. For a Rb-Sr or Sm-Nd isochron
        the age follows from the slope: t = ln(1 + slope) / lambda.
    """
    xx = numbers(x, "x", drop_missing=False)
    yy = numbers(y, "y", drop_missing=False)
    ex = numbers(sx, "sx", positive=True, drop_missing=False)
    ey = numbers(sy, "sy", positive=True, drop_missing=False)
    same_length(x=xx, y=yy, sx=ex, sy=ey)
    if xx.size < 3:
        raise problem(
            "A York fit needs at least 3 points.", "Pemasangan York memerlukan paling sedikit 3 titik."
        )
    rr = np.broadcast_to(np.asarray(r, dtype=float), xx.shape).astype(float)
    if np.any(np.abs(rr) >= 1):
        raise problem(
            "Error correlations r must be between -1 and 1.", "Korelasi galat r harus antara -1 dan 1."
        )
    wx, wy = 1 / ex**2, 1 / ey**2
    b = float(np.polyfit(xx, yy, 1)[0])
    for _ in range(int(max_iter)):
        alpha = np.sqrt(wx * wy)
        w = wx * wy / (wx + b**2 * wy - 2 * b * rr * alpha)
        xbar, ybar = np.sum(w * xx) / w.sum(), np.sum(w * yy) / w.sum()
        u, v = xx - xbar, yy - ybar
        beta = w * (u / wy + b * v / wx - (b * u + v) * rr / alpha)
        b_new = float(np.sum(w * beta * v) / np.sum(w * beta * u))
        if abs(b_new - b) < 1e-15 * max(1.0, abs(b)):
            b = b_new
            break
        b = b_new
    alpha = np.sqrt(wx * wy)
    w = wx * wy / (wx + b**2 * wy - 2 * b * rr * alpha)
    xbar, ybar = np.sum(w * xx) / w.sum(), np.sum(w * yy) / w.sum()
    u, v = xx - xbar, yy - ybar
    beta = w * (u / wy + b * v / wx - (b * u + v) * rr / alpha)
    a = float(ybar - b * xbar)
    xadj = xbar + beta
    xa = np.sum(w * xadj) / w.sum()
    sb = float(np.sqrt(1 / np.sum(w * (xadj - xa) ** 2)))
    sa = float(np.sqrt(1 / w.sum() + xa**2 * sb**2))
    df = xx.size - 2
    mswd = float(np.sum(w * (yy - b * xx - a) ** 2) / df)
    p = float(stats.chi2.sf(mswd * df, df))
    lines = [
        line(
            "Slope = {b} (se {sb}); intercept = {a} (se {sa}).",
            "Kemiringan = {b} (se {sb}); intersep = {a} (se {sa}).",
            b=fmt(b, 5),
            sb=fmt(sb, 5),
            a=fmt(a, 5),
            sa=fmt(sa, 5),
        ),
        line(
            "MSWD = {m} ({p}): {v_en}.",
            "MSWD = {m} ({p}): {v_id}.",
            m=fmt(mswd, 2),
            p=p_phrase(p),
            v_en="the points fit a line within their errors (an isochron)"
            if p >= 0.05
            else "more scatter than the errors explain (an errorchron): widen the errors by sqrt(MSWD) or look for disturbed samples",
            v_id="titik-titik cocok dengan garis dalam galatnya (isokron)"
            if p >= 0.05
            else "sebaran lebih besar dari galat (errorkron): perlebar galat dengan akar(MSWD) atau cari sampel terganggu",
        ),
    ]

    def draw(ax: Any, **_: Any) -> None:
        ax.errorbar(xx, yy, xerr=2 * ex, yerr=2 * ey, fmt="o", ms=3)
        g = np.linspace(xx.min(), xx.max(), 50)
        ax.plot(g, a + b * g, "-")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    return make_report(
        ("York regression (errors in x and y)", "Regresi York (galat pada x dan y)"),
        (
            "Fits a straight line that respects the measurement errors of both axes, as needed for isochrons.",
            "Memasang garis lurus yang memperhitungkan galat pengukuran kedua sumbu, seperti yang diperlukan isokron.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values={"slope": b, "intercept": a, "slope_se": sb, "intercept_se": sa, "mswd": mswd, "p_value": p},
        plotter=draw,
    )
