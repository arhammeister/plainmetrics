"""Orientations in 3-D: planes (strike/dip) and lines (trend/plunge) on a stereonet (added in 0.5.0).

For structural geologists, geotechnical and mining engineers (joints, faults,
bedding, foliation, lineations, fold axes):

- :func:`orientation_stats`: Fisher mean with its 95% cone (alpha95) and
  concentration k, the orientation tensor's eigenvalues and eigenvectors, Woodcock's
  shape (K) and strength (C) of the fabric, the best-fit girdle (for folded bedding
  its pole is the fold axis), and an equal-area (Schmidt) stereonet;
- :func:`plane_to_pole`, :func:`pole_to_plane`, :func:`to_vectors`: conversions.

Planes use the right-hand rule (dip to the right of the strike direction), or dip
direction with ``convention="dip_direction"``. Directions are clockwise from north;
plunges and dips are downward (lower hemisphere). Formulas follow Fisher, Lewis &
Embleton (1987), *Statistical Analysis of Spherical Data*, Woodcock (1977) and
Davis (2002), ch. 5; results match ``mplstereonet``'s ``fisher_stats`` and
``eigenvectors``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._field_core import (
    FieldReport,
    Section,
    choice,
    fmt,
    line,
    make_report,
    numbers,
    probability,
    problem,
    same_length,
)

__all__ = ["orientation_stats", "plane_to_pole", "pole_to_plane", "to_vectors"]


def to_vectors(trend: Any, plunge: Any) -> np.ndarray:
    """Unit vectors (north, east, down) of lines given by trend and plunge in degrees."""
    tr = np.deg2rad(numbers(trend, "trend", drop_missing=False))
    pl = np.deg2rad(numbers(plunge, "plunge", drop_missing=False))
    same_length(trend=tr, plunge=pl)
    return np.column_stack([np.cos(pl) * np.cos(tr), np.cos(pl) * np.sin(tr), np.sin(pl)])


def _to_trend_plunge(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.atleast_2d(v)
    v = np.where(v[:, [2]] < 0, -v, v)  # lower hemisphere
    plunge = np.rad2deg(np.arcsin(np.clip(v[:, 2] / np.linalg.norm(v, axis=1), -1, 1)))
    trend = np.mod(np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), 360)
    return trend, plunge


def plane_to_pole(strike: Any, dip: Any, convention: str = "strike") -> pd.DataFrame:
    """Pole (normal) to each plane, as trend and plunge.

    ``convention``: "strike" (right-hand-rule strike) or "dip_direction" (then the
    first argument is the dip direction).
    """
    convention = choice(convention, ("strike", "dip_direction"), "convention")
    s = numbers(strike, "strike", drop_missing=False)
    d = numbers(dip, "dip", drop_missing=False)
    same_length(strike=s, dip=d)
    if np.any((d < 0) | (d > 90)):
        raise problem("Dips must be between 0 and 90 degrees.", "Kemiringan harus antara 0 dan 90 derajat.")
    ddir = s + 90 if convention == "strike" else s
    return pd.DataFrame({"trend": np.mod(ddir + 180, 360), "plunge": 90 - d})


def pole_to_plane(trend: Any, plunge: Any) -> pd.DataFrame:
    """The plane (right-hand-rule strike, dip and dip direction) whose pole has this trend and plunge."""
    t = numbers(trend, "trend", drop_missing=False)
    p = numbers(plunge, "plunge", drop_missing=False)
    same_length(trend=t, plunge=p)
    ddir = np.mod(t + 180, 360)
    return pd.DataFrame({"strike": np.mod(ddir - 90, 360), "dip": 90 - p, "dip_direction": ddir})


def _project(trend: np.ndarray, plunge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-area (Schmidt) lower-hemisphere projection onto the unit circle (x east, y north)."""
    r = np.sqrt(2) * np.sin(np.deg2rad(90 - plunge) / 2)
    return r * np.sin(np.deg2rad(trend)), r * np.cos(np.deg2rad(trend))


def orientation_stats(
    a: Any,
    b: Any,
    kind: str = "planes",
    convention: str = "strike",
    level: float = 0.95,
) -> FieldReport:
    """Mean orientation, its 95% cone and the shape of the fabric for planes or lines.

    Parameters
    ----------
    a, b : array-like
        For planes: strike (right-hand rule) and dip, or dip direction and dip with
        ``convention="dip_direction"``. For lines: trend and plunge.
    kind : {"planes", "lines"}, default "planes"
        Planes are analysed through their poles.
    convention : {"strike", "dip_direction"}, default "strike"
    level : float, default 0.95
        Coverage of the cone of confidence around the mean.

    Returns
    -------
    FieldReport
        ``.values``: ``mean_trend``, ``mean_plunge`` (mean pole or line), and for
        planes ``mean_strike``/``mean_dip``; ``R`` (resultant length), ``k``
        (Fisher concentration), ``alpha95`` (cone half-angle, degrees),
        ``eigenvalues`` (S1 >= S2 >= S3, summing to 1), ``woodcock_K`` (above 1
        cluster, below 1 girdle), ``woodcock_C`` (strength), ``girdle_axis_trend``
        and ``girdle_axis_plunge`` (the pole of the best-fit great circle: the
        fold axis for poles to folded bedding).
    """
    kind = choice(kind, ("planes", "lines"), "kind")
    level = probability(level, "level")
    if kind == "planes":
        poles = plane_to_pole(a, b, convention)
        tr, pl = poles["trend"].to_numpy(), poles["plunge"].to_numpy()
    else:
        tr = numbers(a, "trend", drop_missing=False)
        pl = numbers(b, "plunge", drop_missing=False)
        same_length(trend=tr, plunge=pl)
        if np.any((pl < 0) | (pl > 90)):
            raise problem(
                "Plunges must be between 0 and 90 degrees.", "Penunjaman harus antara 0 dan 90 derajat."
            )
    n = tr.size
    if n < 3:
        raise problem("Need at least 3 measurements.", "Perlu paling sedikit 3 pengukuran.")
    v = to_vectors(tr, pl)
    # Fisher statistics (vectors kept in the lower hemisphere as measured).
    s = v.sum(axis=0)
    big_r = float(np.linalg.norm(s))
    mean_tr, mean_pl = (float(x[0]) for x in _to_trend_plunge(s))
    k = (n - 1) / (n - big_r) if n > big_r else float("inf")
    p = 1 - level
    cos_a = 1 - (n - big_r) / big_r * ((1 / p) ** (1 / (n - 1)) - 1)
    a95 = float(np.rad2deg(np.arccos(np.clip(cos_a, -1, 1))))
    # Orientation tensor (treats each line as axial, so it also works across the horizontal).
    t = v.T @ v / n
    w, vec = np.linalg.eigh(t)
    order = np.argsort(w)[::-1]
    w, vec = w[order], vec[:, order]
    e_tr, e_pl = _to_trend_plunge(vec.T)
    eps = 1e-12
    k_wood = (
        float(np.log((w[0] + eps) / (w[1] + eps)) / np.log((w[1] + eps) / (w[2] + eps)))
        if w[1] > w[2] + eps
        else float("inf")
    )
    c_wood = float(np.log((w[0] + eps) / (w[2] + eps)))
    eig = pd.DataFrame({"eigenvalue": w, "trend": e_tr, "plunge": e_pl}, index=["S1", "S2", "S3"])
    values: dict[str, Any] = {
        "n": n,
        "mean_trend": mean_tr,
        "mean_plunge": mean_pl,
        "R": big_r,
        "k": k,
        "alpha95": a95,
        "eigenvalues": w.tolist(),
        "woodcock_K": k_wood,
        "woodcock_C": c_wood,
        "girdle_axis_trend": float(e_tr[2]),
        "girdle_axis_plunge": float(e_pl[2]),
    }
    what = ("pole", "kutub") if kind == "planes" else ("line", "garis")
    lines = [
        line(
            "Mean {w_en}: trend {t}, plunge {p}; 95% cone (alpha95) = {a} degrees; Fisher k = {k}.",
            "{w_id} rata-rata: arah {t}, penunjaman {p}; kerucut 95% (alpha95) = {a} derajat; k Fisher = {k}.",
            w_en=what[0],
            w_id=what[1].capitalize(),
            t=fmt(mean_tr, 1),
            p=fmt(mean_pl, 1),
            a=fmt(a95, 1),
            k=fmt(k, 1),
        ),
    ]
    if kind == "planes":
        mp = pole_to_plane([mean_tr], [mean_pl]).iloc[0]
        values.update(
            {
                "mean_strike": float(mp["strike"]),
                "mean_dip": float(mp["dip"]),
                "mean_dip_direction": float(mp["dip_direction"]),
            }
        )
        lines.append(
            line(
                "Mean plane: strike {s} / dip {d} (right-hand rule), dipping toward {dd}.",
                "Bidang rata-rata: jurus {s} / kemiringan {d} (aturan tangan kanan), miring ke arah {dd}.",
                s=fmt(float(mp["strike"]), 0),
                d=fmt(float(mp["dip"]), 0),
                dd=fmt(float(mp["dip_direction"]), 0),
            )
        )
    shape = (
        ("a cluster (one main direction)", "kluster (satu arah utama)")
        if k_wood > 1
        else (
            "a girdle (spread along a great circle, as in folded layers)",
            "sabuk (tersebar sepanjang lingkaran besar, seperti lapisan terlipat)",
        )
    )
    lines += [
        line(
            "Eigenvalues {e1}, {e2}, {e3}; Woodcock K = {kk} and C = {cc}: the fabric is {s_en}.",
            "Nilai eigen {e1}, {e2}, {e3}; Woodcock K = {kk} dan C = {cc}: fabriknya berupa {s_id}.",
            e1=fmt(float(w[0])),
            e2=fmt(float(w[1])),
            e3=fmt(float(w[2])),
            kk=fmt(k_wood, 2),
            cc=fmt(c_wood, 2),
            s_en=shape[0],
            s_id=shape[1],
        ),
        line(
            "Best-fit great circle has its pole at trend {t}, plunge {p}"
            + (" (for poles to bedding this is the fold axis)." if kind == "planes" else "."),
            "Lingkaran besar terbaik berkutub pada arah {t}, penunjaman {p}"
            + (" (untuk kutub perlapisan ini adalah sumbu lipatan)." if kind == "planes" else "."),
            t=fmt(float(e_tr[2]), 1),
            p=fmt(float(e_pl[2]), 1),
        ),
    ]
    if k_wood <= 1 or a95 > 30:
        lines.append(
            line(
                "The Fisher mean assumes one cluster; with a girdle or a wide cone use the eigenvectors instead.",
                "Rata-rata Fisher menganggap satu kluster; untuk sabuk atau kerucut lebar pakai vektor eigen.",
            )
        )

    def draw(ax: Any, **_: Any) -> None:
        th = np.linspace(0, 2 * np.pi, 361)
        ax.plot(np.cos(th), np.sin(th), "k-", lw=1)
        x, y = _project(tr, pl)
        ax.plot(x, y, "o", ms=4, label="poles" if kind == "planes" else "lines")
        mx, my = _project(np.array([mean_tr]), np.array([mean_pl]))
        ax.plot(mx, my, "r*", ms=12, label="Fisher mean")
        # great circle normal to the girdle axis
        ax_v = vec[:, 2]
        u1 = np.cross(ax_v, [0, 0, 1.0]) if abs(ax_v[2]) < 0.999 else np.array([1.0, 0, 0])
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(ax_v, u1)
        pts = np.array([np.cos(a_) * u1 + np.sin(a_) * u2 for a_ in np.linspace(0, np.pi, 181)])
        gt, gp = _to_trend_plunge(pts)
        gx, gy = _project(gt, gp)
        ax.plot(gx, gy, "g--", lw=1, label="best-fit great circle")
        ax.text(0, 1.04, "N", ha="center")
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.legend(loc="lower left", fontsize=8)

    return make_report(
        (
            "Orientation statistics (" + kind + ")",
            "Statistik orientasi (" + ("bidang" if kind == "planes" else "garis") + ")",
        ),
        (
            "Finds the average orientation of planes or lines in 3-D, how tightly they cluster, and whether they spread along a great circle.",
            "Mencari orientasi rata-rata bidang atau garis dalam 3-D, seberapa rapat pengelompokannya, dan apakah tersebar sepanjang lingkaran besar.",
        ),
        [
            Section(("Result", "Hasil"), lines, eig),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Look at the stereonet with .plot(). Split the data into sets (for example joint sets) if you see more than one cluster, then analyse each set.",
                        "Lihat stereonet dengan .plot(). Pisahkan data menjadi set (misalnya set kekar) jika terlihat lebih dari satu kluster, lalu analisis setiap set.",
                    )
                ],
            ),
        ],
        values=values,
        tables={"eigen": eig, "data": pd.DataFrame({"trend": tr, "plunge": pl})},
        plotter=draw,
    )
