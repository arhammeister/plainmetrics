"""Directions: circular statistics for azimuths, palaeocurrents, joints, wind and wave directions (added in 0.5.0).

Ordinary means fail for directions (the mean of 350 and 10 degrees is 0, not 180).
These functions use vectors instead:

- :func:`circular_stats`: mean direction, mean resultant length, circular spread,
  Rayleigh test of uniformity, von Mises concentration, and a rose diagram;
- :func:`kuiper_test`: Kuiper's test of uniformity (any shape of departure);
- :func:`watson_williams`: do two or more groups share the same mean direction?

``axial=True`` handles lines with no arrow (fault strikes, fold axes, cross-bed
dip lines measured as 0-180): angles are doubled, analysed, then halved.
Numbers match R's ``circular`` package (``mean.circular``, ``rho.circular``,
``rayleigh.test``, ``mle.vonmises``, ``kuiper.test``, ``watson.williams.test``);
methods follow Fisher (1993), *Statistical Analysis of Circular Data*, and
Davis (2002), *Statistics and Data Analysis in Geology*, ch. 5.
"""

from __future__ import annotations

from collections.abc import Sequence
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
)
from ._result import p_phrase

__all__ = ["circular_stats", "kuiper_test", "watson_williams"]


def _radians(angles: Any, unit: str, axial: bool, name: str = "angles") -> np.ndarray:
    a = numbers(angles, name, min_n=2)
    u = str(unit).lower()
    if u.startswith("deg"):
        r = np.deg2rad(a)
    elif u.startswith("rad"):
        r = a.copy()
    else:
        raise problem("unit must be 'degrees' or 'radians'.", "unit harus 'degrees' atau 'radians'.")
    if axial:
        r = 2 * r
    return np.asarray(np.mod(r, 2 * np.pi))


def _back(theta: float, unit: str, axial: bool) -> float:
    t = theta / 2 if axial else theta
    period = np.pi if axial else 2 * np.pi
    t = float(np.mod(t, period))
    if np.isclose(t, period, rtol=0, atol=1e-12):
        t = 0.0
    return float(np.rad2deg(t)) if str(unit).lower().startswith("deg") else t


def _resultant(r: np.ndarray) -> tuple[float, float]:
    c, s = float(np.mean(np.cos(r))), float(np.mean(np.sin(r)))
    return float(np.arctan2(s, c)), float(np.hypot(c, s))


def _a1inv(x: float) -> float:
    """Inverse of A1(k) = I1(k)/I0(k) (Best & Fisher approximation, as circular::A1inv)."""
    if 0 <= x < 0.53:
        return 2 * x + x**3 + (5 * x**5) / 6
    if x < 0.85:
        return -0.4 + 1.39 * x + 0.43 / (1 - x)
    return 1 / (x**3 - 4 * x**2 + 3 * x)


def _rayleigh_p(n: int, rbar: float) -> float:
    """Rayleigh p-value as R's circular::rayleigh.test (Fisher 1993, eq. 4.18 corrected)."""
    z = n * rbar**2
    p = np.exp(-z) * (
        1 + (2 * z - z**2) / (4 * n) - (24 * z - 132 * z**2 + 76 * z**3 - 9 * z**4) / (288 * n**2)
    )
    return float(min(max(p, 0.0), 1.0))


def circular_stats(
    angles: Any,
    unit: str = "degrees",
    axial: bool = False,
    alpha: float = 0.05,
    bins: int = 18,
) -> FieldReport:
    """Mean direction, spread and a test of whether the directions have any preferred trend.

    Parameters
    ----------
    angles : array-like
        Directions, clockwise from north (azimuths), in degrees by default.
    unit : {"degrees", "radians"}
    axial : bool, default False
        True for lines without a sense (strikes, fold axes), measured 0-180.
    alpha : float, default 0.05
    bins : int, default 18
        Petals of the rose diagram (.plot()).

    Returns
    -------
    FieldReport
        ``.values``: ``mean_direction``, ``mean_resultant_length`` (R-bar, 0 =
        spread all round, 1 = all the same), ``circular_variance``,
        ``circular_sd`` (degrees), ``kappa`` (von Mises concentration, maximum
        likelihood), ``rayleigh_z`` and ``p_value``; with a 95% range for the mean
        when the data are concentrated enough.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    r = _radians(angles, unit, axial)
    n = r.size
    theta, rbar = _resultant(r)
    var = 1 - rbar
    sd = np.sqrt(-2 * np.log(rbar)) if rbar > 0 else float("inf")
    kappa = _a1inv(rbar)
    p = _rayleigh_p(n, rbar)
    uniform = p >= alpha
    period = 180.0 if axial else 360.0
    deg = str(unit).lower().startswith("deg")
    sd_out = float(np.rad2deg(sd / (2 if axial else 1))) if deg else float(sd / (2 if axial else 1))
    mean_out = _back(theta, unit, axial)
    values: dict[str, Any] = {
        "n": n,
        "mean_direction": mean_out,
        "mean_resultant_length": rbar,
        "circular_variance": var,
        "circular_sd": sd_out,
        "kappa": float(kappa),
        "rayleigh_z": n * rbar**2,
        "p_value": p,
    }
    # Confidence interval for the mean direction (Fisher 1993, eqs. 4.22-4.23), when R-bar is high enough.
    chi = float(stats.chi2.ppf(1 - alpha, 1))
    big_r = n * rbar
    half = None
    if rbar > 0 and rbar <= 0.9 and rbar > np.sqrt(chi / (2 * n)):
        half = np.arccos(np.sqrt(2 * n * (2 * big_r**2 - n * chi) / (4 * n - chi)) / big_r)
    elif rbar > 0.9:
        half = np.arccos(np.sqrt(n**2 - (n**2 - big_r**2) * np.exp(chi / n)) / big_r)
    if half is not None and np.isfinite(half):
        h = float(np.rad2deg(half / (2 if axial else 1))) if deg else float(half / (2 if axial else 1))
        values.update(
            {
                "ci_lower": (mean_out - h) % period if deg else mean_out - h,
                "ci_upper": (mean_out + h) % period if deg else mean_out + h,
                "ci_half_width": h,
            }
        )
    lines = [
        line(
            "Mean direction = {m}{u}; mean resultant length R-bar = {r} (0 = spread all round, 1 = all the same).",
            "Arah rata-rata = {m}{u}; panjang resultan rata-rata R-bar = {r} (0 = tersebar ke segala arah, 1 = semuanya sama).",
            m=fmt(mean_out, 1),
            u=" degrees" if deg else " radians",
            r=fmt(rbar),
        ),
        line(
            "Rayleigh test: Z = {z}, {p}: {v_en}.",
            "Uji Rayleigh: Z = {z}, {p}: {v_id}.",
            z=fmt(n * rbar**2),
            p=p_phrase(p),
            v_en="no clear preferred direction; the mean direction means little"
            if uniform
            else "the directions have a clear preferred trend",
            v_id="tidak ada arah dominan yang jelas; arah rata-rata kurang bermakna"
            if uniform
            else "arah-arah memiliki kecenderungan dominan yang jelas",
        ),
    ]
    if "ci_half_width" in values:
        lines.append(
            line(
                "The true mean direction is likely within +/- {h} of {m}.",
                "Arah rata-rata sebenarnya kemungkinan dalam +/- {h} dari {m}.",
                h=fmt(values["ci_half_width"], 1),
                m=fmt(mean_out, 1),
            )
        )
    lines.append(
        line(
            "Von Mises concentration kappa = {k}; circular standard deviation = {sd}. A rose diagram is drawn by .plot(); check for two or more peaks, which a single mean hides.",
            "Konsentrasi von Mises kappa = {k}; simpangan baku sirkular = {sd}. Diagram mawar digambar dengan .plot(); periksa adanya dua puncak atau lebih, yang tersembunyi oleh satu rata-rata.",
            k=fmt(float(kappa), 2),
            sd=fmt(sd_out, 1),
        )
    )
    raw = np.mod(r / (2 if axial else 1), np.pi if axial else 2 * np.pi)

    def draw(ax: Any, **_: Any) -> None:
        import matplotlib.pyplot as plt

        fig = ax.figure
        ax.remove()
        pax = fig.add_subplot(111, projection="polar")
        pax.set_theta_zero_location("N")
        pax.set_theta_direction(-1)
        edges = np.linspace(0, 2 * np.pi, int(bins) + 1)
        petals = np.concatenate([raw, raw + np.pi]) if axial else raw
        counts = np.histogram(np.mod(petals, 2 * np.pi), bins=edges)[0]
        pax.bar(edges[:-1], np.sqrt(counts), width=edges[1] - edges[0], align="edge", edgecolor="k")
        pax.set_title("Rose diagram (petal radius ~ sqrt(count))")
        plt.sca(pax)

    return make_report(
        (
            "Circular statistics" + (" (axial data)" if axial else ""),
            "Statistik sirkular" + (" (data aksial)" if axial else ""),
        ),
        (
            "Averages directions as arrows, so 350 and 10 degrees average to north, not south.",
            "Merata-ratakan arah sebagai panah, sehingga 350 dan 10 derajat rata-ratanya utara, bukan selatan.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values=values,
        plotter=draw,
    )


def _kuiper_p(v: float, n: int) -> float:
    """Asymptotic Kuiper p-value with Stephens' (1970) small-sample modification."""
    lam = v * (np.sqrt(n) + 0.155 + 0.24 / np.sqrt(n))
    if lam < 0.4:
        return 1.0
    j = np.arange(1, 101)
    p = float(np.sum(2 * (4 * j**2 * lam**2 - 1) * np.exp(-2 * j**2 * lam**2)))
    return float(min(max(p, 0.0), 1.0))


def kuiper_test(angles: Any, unit: str = "degrees", axial: bool = False, alpha: float = 0.05) -> FieldReport:
    """Kuiper's test: are the directions spread evenly round the circle?

    Unlike the Rayleigh test it also detects two or more opposite peaks.
    ``V_star`` (Stephens' modified statistic) matches R's
    ``circular::kuiper.test``, which gives only a table range for the p-value;
    the p-value here uses the asymptotic formula with Stephens' (1970)
    modification.
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    r = _radians(angles, unit, axial)
    n = r.size
    u = np.sort(r) / (2 * np.pi)
    i = np.arange(1, n + 1)
    d_plus = float(np.max(i / n - u))
    d_minus = float(np.max(u - (i - 1) / n))
    v = d_plus + d_minus
    p = _kuiper_p(v, n)
    vstar = v * (np.sqrt(n) + 0.155 + 0.24 / np.sqrt(n))
    even = p >= alpha
    return make_report(
        ("Kuiper test of uniformity", "Uji keseragaman Kuiper"),
        (
            "Compares the directions with an even spread round the circle, whatever shape the departure takes.",
            "Membandingkan arah dengan sebaran merata di sekeliling lingkaran, apa pun bentuk penyimpangannya.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "V = {v} (Stephens' V* = {vs}; above 1.75 is significant at 5%), {p}: {v_en}.",
                        "V = {v} (V* Stephens = {vs}; di atas 1,75 signifikan pada 5%), {p}: {v_id}.",
                        v=fmt(v),
                        vs=fmt(vstar),
                        p=p_phrase(p),
                        v_en="consistent with an even spread"
                        if even
                        else "the directions are not evenly spread",
                        v_id="sesuai dengan sebaran merata" if even else "arah-arah tidak tersebar merata",
                    )
                ],
            )
        ],
        values={"V": v, "V_star": vstar, "p_value": p, "n": n},
    )


def watson_williams(
    *groups: Any,
    unit: str = "degrees",
    axial: bool = False,
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> FieldReport:
    """Watson-Williams test: do two or more groups of directions share the same mean direction?

    The circular version of one-way ANOVA. It assumes von Mises shapes with the
    same concentration in every group, and works best when kappa is above about 2.
    Matches R's ``circular::watson.williams.test`` (F statistic with the Stephens
    correction factor).
    """
    from ._compat import check_alpha

    alpha = check_alpha(alpha)
    if len(groups) < 2:
        raise problem("Give at least two groups of directions.", "Berikan paling sedikit dua kelompok arah.")
    rs = [_radians(g, unit, axial, f"group {i + 1}") for i, g in enumerate(groups)]
    names = list(labels) if labels is not None else [f"group {i + 1}" for i in range(len(rs))]
    k = len(rs)
    ns = np.array([g.size for g in rs])
    n = int(ns.sum())
    rlens = np.array([np.hypot(np.sum(np.cos(g)), np.sum(np.sin(g))) for g in rs])
    allr = np.concatenate(rs)
    big_r = float(np.hypot(np.sum(np.cos(allr)), np.sum(np.sin(allr))))
    kappa = _a1inv(big_r / n)  # concentration of all the data together, as circular::WatsonWilliamsTestRad
    corr = 1 + 3 / (8 * kappa)
    f = corr * ((n - k) * (rlens.sum() - big_r)) / ((k - 1) * (n - rlens.sum()))
    p = float(stats.f.sf(f, k - 1, n - k))
    same = p >= alpha
    tab = pd.DataFrame(
        {
            "group": names,
            "n": ns,
            "mean_direction": [_back(_resultant(g)[0], unit, axial) for g in rs],
            "mean_resultant_length": rlens / ns,
        }
    )
    lines = [
        line(
            "F = {f} on {d1} and {d2} degrees of freedom, {p}: {v_en}.",
            "F = {f} dengan derajat bebas {d1} dan {d2}, {p}: {v_id}.",
            f=fmt(f),
            d1=k - 1,
            d2=n - k,
            p=p_phrase(p),
            v_en="no clear difference in mean direction" if same else "the mean directions differ",
            v_id="tidak ada perbedaan arah rata-rata yang jelas" if same else "arah rata-rata berbeda",
        ),
        line(
            "Pooled concentration kappa = {k}. Below about 2 the test is unreliable; use a rank-based test then.",
            "Konsentrasi gabungan kappa = {k}. Di bawah sekitar 2 uji ini kurang andal; pakai uji berbasis peringkat.",
            k=fmt(float(kappa), 2),
        ),
    ]
    return make_report(
        ("Watson-Williams test", "Uji Watson-Williams"),
        (
            "Compares the mean directions of two or more groups, like an ANOVA for angles.",
            "Membandingkan arah rata-rata dua kelompok atau lebih, seperti ANOVA untuk sudut.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values={"F": float(f), "p_value": p, "kappa": float(kappa), "df1": k - 1, "df2": n - k},
        tables={"groups": tab},
    )
