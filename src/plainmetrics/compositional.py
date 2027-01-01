"""Compositional data: percentages that add up to 100 (added in 0.5.0).

Rock and mineral compositions, oxide analyses, grain-size fractions, sediment
provenance counts and soil textures carry only relative information, so ordinary
correlations and means can mislead. Following Aitchison (1986), *The Statistical
Analysis of Compositional Data*, and Pawlowsky-Glahn, Egozcue & Tolosana-Delgado
(2015), *Modeling and Analysis of Compositional Data*:

- :func:`closure`, :func:`clr`, :func:`alr`, :func:`ilr`: log-ratio transforms (ilr
  uses pivot coordinates); :func:`ilr_inverse`;
- :func:`compositional_summary`: geometric-mean centre, variation matrix, total
  variance and a CoDa PCA (clr biplot);
- :func:`ternary`: ternary-diagram coordinates and plot (QFL, soil texture...);
- :func:`folk_sandstone`: Folk (1974) sandstone class from quartz, feldspar and rock
  fragments.

Transforms match ``composition_stats`` (scikit-bio's ``clr``, ``alr``, ``ilr`` with
the pivot basis).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    problem,
)

__all__ = [
    "alr",
    "closure",
    "clr",
    "compositional_summary",
    "folk_sandstone",
    "ilr",
    "ilr_inverse",
    "ternary",
]


def _parts(
    data: Any, columns: Sequence[str] | None = None, zeros: str = "error"
) -> tuple[np.ndarray, list[str], Any]:
    if isinstance(data, pd.DataFrame):
        cols = (
            list(columns)
            if columns is not None
            else [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
        )
        if len(cols) < 2:
            raise problem(
                "A composition needs at least 2 numeric parts (columns).",
                "Komposisi memerlukan paling sedikit 2 bagian (kolom) numerik.",
            )
        x = data[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        index = data.index
    else:
        x = np.atleast_2d(np.asarray(data, dtype=float))
        cols = [f"part{i + 1}" for i in range(x.shape[1])] if columns is None else list(columns)
        index = None
    if np.isnan(x).any() or np.isinf(x).any():
        raise problem(
            "The composition has missing or infinite values.",
            "Komposisi memiliki nilai kosong atau tak hingga.",
        )
    if (x < 0).any():
        raise problem("Parts of a composition cannot be negative.", "Bagian komposisi tidak boleh negatif.")
    if (x.sum(axis=1) <= 0).any():
        raise problem(
            "Each row needs at least one part above 0.",
            "Setiap baris memerlukan paling sedikit satu bagian di atas 0.",
        )
    if (x == 0).any() and zeros != "keep":
        if zeros == "replace":
            # Multiplicative replacement (Martin-Fernandez et al., 2003) with delta = 0.65 x smallest positive.
            delta = 0.65 * float(np.min(x[x > 0]))
            rows = x.sum(axis=1, keepdims=True)
            nz = (x == 0).sum(axis=1, keepdims=True)
            x = np.where(x == 0, delta, x * (1 - nz * delta / rows))
        else:
            raise problem(
                "Log-ratios need every part above 0. Replace zeros first (zeros='replace' uses multiplicative replacement) or merge rare parts.",
                "Log-rasio memerlukan setiap bagian di atas 0. Ganti nol terlebih dahulu (zeros='replace' memakai penggantian multiplikatif) atau gabungkan bagian yang jarang.",
            )
    return x, cols, index


def closure(data: Any, total: float = 1.0) -> Any:
    """Rescale every row to add up to ``total`` (1, or 100 for percentages)."""
    x, cols, index = _parts(data, zeros="keep")
    out = total * x / x.sum(axis=1, keepdims=True)
    return pd.DataFrame(out, columns=cols, index=index) if isinstance(data, pd.DataFrame) else out


def clr(data: Any, zeros: str = "error") -> Any:
    """Centred log-ratio: log of each part over the geometric mean of its row."""
    x, cols, index = _parts(data, zeros=zeros)
    lx = np.log(x)
    out = lx - lx.mean(axis=1, keepdims=True)
    return (
        pd.DataFrame(out, columns=[f"clr_{c}" for c in cols], index=index)
        if isinstance(data, pd.DataFrame)
        else out
    )


def alr(data: Any, denominator: int | str = -1, zeros: str = "error") -> Any:
    """Additive log-ratio: log of each part over one chosen part (the last by default)."""
    x, cols, index = _parts(data, zeros=zeros)
    j = cols.index(denominator) if isinstance(denominator, str) else int(denominator) % len(cols)
    out = np.log(np.delete(x, j, axis=1) / x[:, [j]])
    names = [f"alr_{c}_{cols[j]}" for i, c in enumerate(cols) if i != j]
    return pd.DataFrame(out, columns=names, index=index) if isinstance(data, pd.DataFrame) else out


def _pivot_basis(d: int) -> np.ndarray:
    """Orthonormal basis V (d x (d-1)) so that ilr = clr @ V gives pivot coordinates."""
    v = np.zeros((d, d - 1))
    for i in range(d - 1):
        k = d - i - 1  # number of parts after the pivot
        v[i, i] = np.sqrt(k / (k + 1))
        v[i + 1 :, i] = -1 / np.sqrt(k * (k + 1))
    return v


def ilr(data: Any, zeros: str = "error") -> Any:
    """Isometric log-ratio (pivot coordinates): z_i = sqrt((D-i)/(D-i+1)) ln(x_i / gmean(x_{i+1..D})).

    The coordinates are orthonormal, so ordinary statistics (means, regression,
    PCA, distances) can be used on them.
    """
    x, cols, index = _parts(data, zeros=zeros)
    lx = np.log(x)
    out = (lx - lx.mean(axis=1, keepdims=True)) @ _pivot_basis(len(cols))
    names = [f"ilr{i + 1}_{cols[i]}" for i in range(len(cols) - 1)]
    return pd.DataFrame(out, columns=names, index=index) if isinstance(data, pd.DataFrame) else out


def ilr_inverse(coords: Any, parts: Sequence[str] | None = None, total: float = 1.0) -> Any:
    """Back from pivot ilr coordinates to a composition adding up to ``total``."""
    z = np.atleast_2d(np.asarray(coords, dtype=float))
    d = z.shape[1] + 1
    e = np.exp(z @ _pivot_basis(d).T)
    out = total * e / e.sum(axis=1, keepdims=True)
    if parts is not None or isinstance(coords, pd.DataFrame):
        return pd.DataFrame(
            out, columns=list(parts) if parts is not None else [f"part{i + 1}" for i in range(d)]
        )
    return out


def compositional_summary(
    data: Any, columns: Sequence[str] | None = None, zeros: str = "error"
) -> FieldReport:
    """Centre, spread and principal components of compositions, the log-ratio way.

    Returns
    -------
    FieldReport
        ``.tables["centre"]``: closed geometric mean of each part (the right
        "average composition"); ``.tables["variation"]``: variance of log(x_i/x_j)
        for every pair (near 0 = the two parts rise and fall together);
        ``.tables["pca"]``: CoDa PCA of the clr values (loadings and variance
        shares); ``.values["total_variance"]``.
    """
    x, cols, _ = _parts(data, columns, zeros)
    n, d = x.shape
    if n < 3:
        raise problem("Need at least 3 compositions.", "Perlu paling sedikit 3 komposisi.")
    g = np.exp(np.log(x).mean(axis=0))
    centre = pd.DataFrame(
        {
            "centre_percent": 100 * g / g.sum(),
            "arithmetic_mean_percent": 100 * (x / x.sum(axis=1, keepdims=True)).mean(axis=0),
        },
        index=cols,
    )
    lx = np.log(x)
    var = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            var[i, j] = np.var(lx[:, i] - lx[:, j], ddof=1)
    vtab = pd.DataFrame(var, index=cols, columns=cols)
    total_var = float(var.sum() / (2 * d))
    c = lx - lx.mean(axis=1, keepdims=True)
    c = c - c.mean(axis=0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    ev = s**2 / (n - 1)
    share = ev / ev.sum()
    k = max(1, d - 1)
    pca = pd.DataFrame(vt[:k].T, index=cols, columns=[f"PC{i + 1}" for i in range(k)])
    shares = pd.DataFrame(
        {"variance": ev[:k], "share": share[:k], "cumulative": np.cumsum(share[:k])}, index=pca.columns
    )
    i_min = np.unravel_index(np.argmin(var + np.eye(d) * 1e9), var.shape)
    scores = c @ vt[:2].T

    def draw(ax: Any, **_: Any) -> None:
        ax.scatter(scores[:, 0], scores[:, 1], s=10, alpha=0.7)
        sc = float(np.abs(scores).max()) / max(float(np.abs(vt[:2]).max()), 1e-12)
        for i, nm in enumerate(cols):
            ax.arrow(0, 0, sc * vt[0, i], sc * vt[1, i], color="red", head_width=0.02 * sc)
            ax.text(1.08 * sc * vt[0, i], 1.08 * sc * vt[1, i], nm, color="red")
        ax.set_xlabel(f"PC1 ({fmt(100 * share[0], 0)}%)")
        ax.set_ylabel(f"PC2 ({fmt(100 * share[1], 0)}%)" if d > 2 else "")
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)

    lines = [
        line(
            "The average composition is the closed geometric mean (first column), not the plain average of percentages.",
            "Komposisi rata-rata adalah rata-rata geometrik yang ditutup (kolom pertama), bukan rata-rata biasa persentase.",
        ),
        line(
            "Total variance = {tv}. The parts that move most together are {a} and {b} (smallest log-ratio variance, {v}).",
            "Varians total = {tv}. Bagian yang paling bergerak bersama adalah {a} dan {b} (varians log-rasio terkecil, {v}).",
            tv=fmt(total_var),
            a=cols[i_min[0]],
            b=cols[i_min[1]],
            v=fmt(float(var[i_min])),
        ),
        line(
            "PC1 explains {p1}% of the log-ratio variance; .plot() draws the clr biplot (arrows close together = parts in constant ratio).",
            "PC1 menjelaskan {p1}% varians log-rasio; .plot() menggambar biplot clr (panah berdekatan = bagian dengan rasio tetap).",
            p1=fmt(100 * float(share[0]), 0),
        ),
    ]
    return make_report(
        ("Compositional data summary (log-ratio)", "Ringkasan data komposisional (log-rasio)"),
        (
            "Summarises compositions that add up to 100% with log-ratios, which avoids the false correlations of raw percentages.",
            "Merangkum komposisi yang berjumlah 100% dengan log-rasio, yang menghindari korelasi palsu dari persentase mentah.",
        ),
        [
            Section(("Centre", "Pusat"), lines, centre),
            Section(("Principal components (clr)", "Komponen utama (clr)"), [], pca),
        ],
        values={"total_variance": total_var, "pca_shares": share.tolist()},
        tables={"centre": centre, "variation": vtab, "pca": pca, "pca_variance": shares},
        plotter=draw,
    )


def ternary(
    data: Any, columns: Sequence[str] | None = None, labels: Sequence[str] | None = None
) -> FieldReport:
    """Ternary diagram of three parts (each row closed to 100%).

    Returns ``.tables["coordinates"]`` with the closed percentages and the x, y
    position in an equilateral triangle (first part at the top, second bottom
    left, third bottom right), and draws the diagram with ``.plot()``.
    """
    x, cols, _ = _parts(data, columns, zeros="keep")
    if x.shape[1] != 3:
        raise problem("A ternary diagram needs exactly 3 parts.", "Diagram terner memerlukan tepat 3 bagian.")
    p = 100 * x / x.sum(axis=1, keepdims=True)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    xx = 0.5 * (2 * c + a) / 100
    yy = np.sqrt(3) / 2 * a / 100
    names = list(labels) if labels is not None else cols
    tab = pd.DataFrame({names[0]: a, names[1]: b, names[2]: c, "x": xx, "y": yy})
    gm = np.exp(np.log(np.maximum(p, 1e-12)).mean(axis=0))
    centre = 100 * gm / gm.sum()

    def draw(ax: Any, **_: Any) -> None:
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], "k-")
        for f in (0.2, 0.4, 0.6, 0.8):
            ax.plot([f / 2, 1 - f / 2], [f * np.sqrt(3) / 2] * 2, color="grey", lw=0.4)
        ax.scatter(xx, yy, s=12)
        ax.text(0.5, np.sqrt(3) / 2 + 0.03, names[0], ha="center")
        ax.text(-0.03, -0.04, names[1], ha="right")
        ax.text(1.03, -0.04, names[2], ha="left")
        ax.set_aspect("equal")
        ax.set_axis_off()

    return make_report(
        ("Ternary diagram", "Diagram terner"),
        (
            "Places each three-part composition inside a triangle; each corner is 100% of one part.",
            "Menempatkan setiap komposisi tiga bagian di dalam segitiga; setiap sudut adalah 100% satu bagian.",
        ),
        [
            Section(
                ("Coordinates", "Koordinat"),
                [
                    line(
                        "{n} samples. Average position: {a}% {na}, {b}% {nb}, {c}% {nc} (closed geometric mean).",
                        "{n} sampel. Posisi rata-rata: {a}% {na}, {b}% {nb}, {c}% {nc} (rata-rata geometrik tertutup).",
                        n=len(tab),
                        a=fmt(float(centre[0]), 1),
                        b=fmt(float(centre[1]), 1),
                        c=fmt(float(centre[2]), 1),
                        na=names[0],
                        nb=names[1],
                        nc=names[2],
                    )
                ],
                tab.head(10),
            )
        ],
        values={"n": len(tab)},
        tables={"coordinates": tab},
        plotter=draw,
    )


def folk_sandstone(quartz: Any, feldspar: Any, rock_fragments: Any) -> FieldReport:
    """Folk (1974) sandstone classification from quartz (Q), feldspar (F) and rock fragments (R).

    Rules (percent of Q + F + R): Q >= 95 quartzarenite; 75 <= Q < 95 subarkose
    (F > R) or sublitharenite; Q < 75: by F / (F + R): above 0.75 arkose, 0.5-0.75
    lithic arkose, 0.25-0.5 feldspathic litharenite, below 0.25 litharenite.
    """
    from ._field_core import numbers, same_length

    q = numbers(quartz, "quartz", nonnegative=True, drop_missing=False)
    f = numbers(feldspar, "feldspar", nonnegative=True, drop_missing=False)
    r = numbers(rock_fragments, "rock_fragments", nonnegative=True, drop_missing=False)
    same_length(quartz=q, feldspar=f, rock_fragments=r)
    tot = q + f + r
    if np.any(tot <= 0):
        raise problem(
            "Each sample needs some quartz, feldspar or rock fragments.",
            "Setiap sampel memerlukan kuarsa, feldspar, atau fragmen batuan.",
        )
    qp = 100 * q / tot
    ratio = np.divide(f, f + r, out=np.full_like(f, 0.5), where=(f + r) > 0)
    names = []
    for qq, rr, ff, rf in zip(qp, ratio, f, r, strict=True):
        if qq >= 95:
            names.append("quartzarenite")
        elif qq >= 75:
            names.append("subarkose" if ff > rf else "sublitharenite")
        elif rr > 0.75:
            names.append("arkose")
        elif rr > 0.5:
            names.append("lithic arkose")
        elif rr > 0.25:
            names.append("feldspathic litharenite")
        else:
            names.append("litharenite")
    tab = pd.DataFrame({"Q": qp, "F": 100 * f / tot, "R": 100 * r / tot, "class": names})
    counts = tab["class"].value_counts()
    return make_report(
        ("Folk sandstone classification", "Klasifikasi batupasir Folk"),
        (
            "Names each sandstone from its share of quartz, feldspar and rock fragments (Folk, 1974).",
            "Menamai setiap batupasir dari bagian kuarsa, feldspar, dan fragmen batuan (Folk, 1974).",
        ),
        [
            Section(
                ("Classes", "Kelas"),
                [
                    line(
                        "Most common class: {c} ({k} of {n} samples).",
                        "Kelas paling umum: {c} ({k} dari {n} sampel).",
                        c=counts.index[0],
                        k=int(counts.iloc[0]),
                        n=len(tab),
                    ),
                    line(
                        "Plot the samples on a QFR triangle with pm.ternary(...).",
                        "Gambarkan sampel pada segitiga QFR dengan pm.ternary(...).",
                    ),
                ],
                counts.rename_axis("class").reset_index(name="n"),
            )
        ],
        values={"classes": names},
        tables={"samples": tab, "counts": counts.rename_axis("class").reset_index(name="n")},
    )
