"""Geophysics: gravity and magnetics, resistivity soundings and seismic travel times (added in 0.5.0).

Gravity and magnetics (Telford, Geldart & Sheriff, 1990, *Applied Geophysics*;
Blakely, 1995, *Potential Theory in Gravity and Magnetic Applications*):

- :func:`regional_residual`: remove a polynomial regional trend to reveal local anomalies;
- :func:`upward_continuation`: the field as it would be measured higher up (FFT);
- :func:`spectral_depth`: depth to sources from the radially averaged power spectrum
  (Spector & Grant, 1970);
- :func:`euler_deconvolution`: source positions from a profile by Euler's equation
  (Thompson, 1982), with a chosen structural index.

Electrical resistivity (Kearey, Brooks & Hill, 2002, *An Introduction to Geophysical
Exploration*):

- :func:`apparent_resistivity`: from voltage and current for Wenner, Schlumberger,
  dipole-dipole, pole-pole and pole-dipole arrays;
- :func:`resistivity_sounding`: two-layer interpretation of a vertical electrical
  sounding (image-series solution).

Seismic:

- :func:`refraction`: velocities and depth to the refractor from first-arrival
  times (two layers, horizontal interface);
- :func:`locate_event`: earthquake or microseismic location by Geiger's method in a
  uniform velocity model, with uncertainties.

Event triggers (STA/LTA), spectra, filters and wavelets are in ``pm.spectral``;
inversion with regularisation in ``pm.linear_inversion``; IDW vs kriging in
``pm.compare_interpolators``. Checks use closed-form fields (point and line sources),
the limits of the two-layer solution and exact synthetic data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._field_core import (
    FieldReport,
    Section,
    choice,
    fmt,
    line,
    make_report,
    numbers,
    positive_number,
    problem,
    same_length,
)

__all__ = [
    "apparent_resistivity",
    "euler_deconvolution",
    "locate_event",
    "refraction",
    "regional_residual",
    "resistivity_sounding",
    "spectral_depth",
    "upward_continuation",
]


# --------------------------------------------------------------------------------------------------
# Gravity and magnetics
# --------------------------------------------------------------------------------------------------


def regional_residual(x: Any, y: Any, field: Any, degree: int = 1) -> FieldReport:
    """Split a gravity or magnetic field into a smooth regional trend and the local residual.

    Fits a polynomial surface of ``degree`` (1 = plane, 2 = bowl) in x and y by
    least squares; the residual (field minus trend) shows local bodies.
    """
    xs = numbers(x, "x", drop_missing=False)
    ys = numbers(y, "y", drop_missing=False)
    f = numbers(field, "field", drop_missing=False)
    same_length(x=xs, y=ys, field=f)
    degree = int(degree)
    if not 0 <= degree <= 4:
        raise problem("degree must be between 0 and 4.", "degree harus antara 0 dan 4.")
    xc, yc = (xs - xs.mean()) / max(np.ptp(xs), 1e-12), (ys - ys.mean()) / max(np.ptp(ys), 1e-12)
    cols = [xc**i * yc**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    a = np.column_stack(cols)
    if f.size <= a.shape[1]:
        raise problem("Too few stations for this degree.", "Stasiun terlalu sedikit untuk derajat ini.")
    coef, *_ = np.linalg.lstsq(a, f, rcond=None)
    trend = a @ coef
    resid = f - trend
    share = float(1 - np.var(resid) / np.var(f)) if np.var(f) > 0 else 0.0
    tab = pd.DataFrame({"x": xs, "y": ys, "field": f, "regional": trend, "residual": resid})

    def draw(ax: Any, **_: Any) -> None:
        sc = ax.scatter(xs, ys, c=resid, cmap="RdBu_r", s=20)
        ax.figure.colorbar(sc, ax=ax, label="residual")
        ax.set_aspect("equal", adjustable="datalim")

    return make_report(
        ("Regional-residual separation", "Pemisahan regional-residual"),
        (
            "Removes the broad trend from the field so that anomalies from shallow, local bodies stand out.",
            "Menghapus tren luas dari medan sehingga anomali dari benda dangkal dan setempat terlihat jelas.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "A degree-{d} surface explains {pct}% of the variation; the residual ranges from {lo} to {hi}.",
                        "Permukaan derajat {d} menjelaskan {pct}% variasi; residual berkisar dari {lo} sampai {hi}.",
                        d=degree,
                        pct=fmt(100 * share, 0),
                        lo=fmt(float(resid.min())),
                        hi=fmt(float(resid.max())),
                    ),
                    line(
                        "A higher degree removes more, including parts of real anomalies; keep it as low as the geology allows.",
                        "Derajat lebih tinggi membuang lebih banyak, termasuk bagian anomali nyata; pertahankan serendah yang diizinkan geologi.",
                    ),
                ],
            )
        ],
        values={"regional_share": share, "coefficients": coef},
        tables={"stations": tab},
        plotter=draw,
    )


def _wavenumbers(ny: int, nx: int, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    kxx, kyy = np.meshgrid(kx, ky)
    return kxx, kyy, np.hypot(kxx, kyy)


def _grid(field: Any) -> np.ndarray:
    g = np.asarray(field, dtype=float)
    if g.ndim != 2 or min(g.shape) < 8:
        raise problem(
            "Give a 2-D grid of at least 8 x 8 values (rows = y, columns = x).",
            "Berikan grid 2-D paling sedikit 8 x 8 nilai (baris = y, kolom = x).",
        )
    if not np.all(np.isfinite(g)):
        raise problem(
            "The grid has missing values; fill gaps (for example with pm.krige) first.",
            "Grid memiliki nilai kosong; isi celah (misalnya dengan pm.krige) terlebih dahulu.",
        )
    return g


def upward_continuation(
    field: Any, spacing: float | tuple[float, float], height: float, pad: bool = True
) -> FieldReport:
    """Upward continuation of a gridded gravity or magnetic field: what it would look like ``height`` higher.

    Multiplies the spectrum by exp(-|k| h) (Blakely, 1995, eq. 12.4). Shallow,
    short-wavelength anomalies fade; deep ones remain. ``spacing`` is the grid step
    (or (dy, dx)); ``height`` uses the same unit.
    """
    g = _grid(field)
    dy, dx = (
        (float(spacing), float(spacing)) if np.isscalar(spacing) else (float(spacing[0]), float(spacing[1]))
    )  # type: ignore[index]
    positive_number(dx, "spacing")
    positive_number(dy, "spacing")
    h = positive_number(height, "height", allow_zero=True)
    mean = float(g.mean())
    work = g - mean
    ny, nx = g.shape
    if pad:
        work = np.pad(work, ((ny // 2, ny // 2), (nx // 2, nx // 2)), mode="reflect")
    _, _, k = _wavenumbers(work.shape[0], work.shape[1], dy, dx)
    up = np.real(np.fft.ifft2(np.fft.fft2(work) * np.exp(-k * h)))
    if pad:
        up = up[ny // 2 : ny // 2 + ny, nx // 2 : nx // 2 + nx]
    up = up + mean

    def draw(ax: Any, **_: Any) -> None:
        im = ax.imshow(up, origin="lower", cmap="viridis")
        ax.figure.colorbar(im, ax=ax)
        ax.set_title(f"Upward continued by {fmt(h)}")

    return make_report(
        ("Upward continuation", "Kelanjutan ke atas"),
        (
            "Recalculates the field as if measured higher above the ground, which smooths out shallow noise.",
            "Menghitung ulang medan seolah diukur lebih tinggi dari permukaan, yang menghaluskan gangguan dangkal.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "Continued {h} upward: the range shrank from {a} to {b}.",
                        "Dilanjutkan {h} ke atas: rentang menyusut dari {a} menjadi {b}.",
                        h=fmt(h),
                        a=fmt(float(np.ptp(g))),
                        b=fmt(float(np.ptp(up))),
                    ),
                    line(
                        "Edges of the grid are less reliable; the grid was mirrored at the edges to reduce this.",
                        "Tepi grid kurang andal; grid dicerminkan di tepi untuk mengurangi hal ini.",
                    ),
                ],
            )
        ],
        values={"grid": up, "height": h},
        plotter=draw,
    )


def spectral_depth(
    field: Any, spacing: float, k_range: tuple[float, float] | None = None, n_bins: int = 30
) -> FieldReport:
    """Depth to the top of sources from the slope of the radially averaged power spectrum.

    For an ensemble of sources at depth h, ln P(k) falls as -2 h k (Spector &
    Grant, 1970), with k in radians per unit length. ``k_range`` picks the straight
    part of the spectrum to fit (default: the lower half of the wavenumbers, above
    the numerical noise floor).
    """
    g = _grid(field)
    dx = positive_number(spacing, "spacing")
    work = (g - g.mean()) * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    p = np.abs(np.fft.fft2(work)) ** 2
    _, _, k = _wavenumbers(g.shape[0], g.shape[1], dx, dx)
    kmax = float(k.max())
    edges = np.linspace(0, kmax, int(n_bins) + 1)
    idx = np.digitize(k.ravel(), edges) - 1
    kr, pr = [], []
    for i in range(int(n_bins)):
        sel = idx == i
        if sel.any():
            kr.append(float(k.ravel()[sel].mean()))
            pr.append(float(p.ravel()[sel].mean()))
    kr_a, pr_a = np.array(kr), np.array(pr)
    lo, hi = (edges[1], kmax / 2) if k_range is None else (float(k_range[0]), float(k_range[1]))
    # Leave out the rounding-noise floor (power below 1e-10 of the peak), where the line flattens.
    m = (kr_a >= lo) & (kr_a <= hi) & (pr_a > 1e-10 * pr_a.max())
    if m.sum() < 3:
        raise problem(
            "Too few spectrum points in k_range; widen it.",
            "Titik spektrum dalam k_range terlalu sedikit; perlebar.",
        )
    fit = stats.linregress(kr_a[m], np.log(pr_a[m]))
    depth = -fit.slope / 2
    tab = pd.DataFrame({"k": kr_a, "power": pr_a, "ln_power": np.log(np.maximum(pr_a, 1e-300)), "used": m})

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(kr_a, np.log(np.maximum(pr_a, 1e-300)), "o", ms=3)
        ax.plot(kr_a[m], fit.intercept + fit.slope * kr_a[m], "r-", label=f"depth = {fmt(depth)}")
        ax.set_xlabel("Wavenumber k (rad per unit length)")
        ax.set_ylabel("ln power")
        ax.legend()

    return make_report(
        ("Spectral depth estimate", "Taksiran kedalaman spektral"),
        (
            "Estimates how deep the sources are from how fast the field's power falls at short wavelengths.",
            "Menaksir kedalaman sumber dari seberapa cepat daya medan turun pada panjang gelombang pendek.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "Depth to the top of the sources = {d} (same unit as the spacing), from the slope {s}.",
                        "Kedalaman puncak sumber = {d} (satuan sama dengan spasi), dari kemiringan {s}.",
                        d=fmt(float(depth)),
                        s=fmt(float(fit.slope)),
                    ),
                    line(
                        "Check .plot(): the fitted part should look straight. Several straight parts mean several source depths; fit each with k_range.",
                        "Periksa .plot(): bagian yang dipasang harus tampak lurus. Beberapa bagian lurus berarti beberapa kedalaman sumber; pasang masing-masing dengan k_range.",
                    ),
                ],
            )
        ],
        values={"depth": float(depth), "slope": float(fit.slope), "r_squared": float(fit.rvalue**2)},
        tables={"spectrum": tab},
        plotter=draw,
    )


def euler_deconvolution(
    x: Any,
    field: Any,
    vertical_gradient: Any = None,
    structural_index: float = 1.0,
    window: int = 10,
    height: float = 0.0,
) -> FieldReport:
    """Euler deconvolution of a profile: where are the sources, and how deep?

    Solves (x - x0) dT/dx + (z - z0) dT/dz = -N (T - B) in moving windows
    (Thompson, 1982; here along a profile, z positive down).

    Parameters
    ----------
    x : array-like
        Equally spaced positions along the profile.
    field : array-like
        The anomaly (gravity or magnetic) at each position.
    vertical_gradient : array-like, optional
        Measured dT/dz (z down); if not given it is computed from the profile
        in the wavenumber domain (exact for 2-D sources, edges less reliable).
    structural_index : float, default 1
        N: 0 contact, 1 dyke or sill edge (magnetics), 2 horizontal cylinder
        (pipe), 3 sphere (magnetics). For gravity use N - 1.
    window : int, default 10
        Points per window.
    height : float, default 0
        Height of the measurements above the reference level.

    Returns
    -------
    FieldReport
        ``.tables["solutions"]`` (x0, depth, background, fit quality per window)
        and ``.values``: the median position and depth of the best solutions.
    """
    xs = numbers(x, "x", drop_missing=False)
    t = numbers(field, "field", drop_missing=False)
    same_length(x=xs, field=t)
    if xs.size < max(int(window), 8) or np.any(np.diff(xs) <= 0):
        raise problem(
            "Need increasing, equally spaced positions and more points than the window.",
            "Perlu posisi yang naik dan berjarak sama, serta titik lebih banyak dari jendela.",
        )
    dx = float(np.mean(np.diff(xs)))
    dtdx = np.gradient(t, dx)
    if vertical_gradient is None:
        # Vertical derivative (z down) of a 2-D potential field: multiply the spectrum by |k|
        # (Blakely, 1995, eq. 12.5); the profile is mirrored first to soften edge effects.
        n = t.size
        ext = np.concatenate([t[::-1], t, t[::-1]]) - t.mean()
        k = 2 * np.pi * np.abs(np.fft.fftfreq(ext.size, d=dx))
        dtdz = np.real(np.fft.ifft(np.fft.fft(ext) * k))[n : 2 * n]
    else:
        dtdz = numbers(vertical_gradient, "vertical_gradient", drop_missing=False)
        same_length(x=xs, vertical_gradient=dtdz)
    nidx = float(structural_index)
    w = int(window)
    rows = []
    for i in range(0, xs.size - w + 1):
        sl = slice(i, i + w)
        a = np.column_stack([dtdx[sl], dtdz[sl], nidx * np.ones(w)])
        b = xs[sl] * dtdx[sl] + (-height) * dtdz[sl] + nidx * t[sl]
        try:
            sol, res, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        except np.linalg.LinAlgError:  # pragma: no cover
            continue
        if rank < 3:
            continue
        pred = a @ sol
        r2 = 1 - float(np.sum((b - pred) ** 2) / max(np.sum((b - b.mean()) ** 2), 1e-300))
        rows.append(
            {
                "window_centre": float(xs[sl].mean()),
                "x0": float(sol[0]),
                "depth": float(sol[1]),
                "background": float(sol[2]),
                "r_squared": r2,
            }
        )
    tab = pd.DataFrame(rows)
    if tab.empty:
        raise problem(
            "No window could be solved; check the profile.",
            "Tidak ada jendela yang dapat diselesaikan; periksa profil.",
        )
    good = tab[
        (tab["r_squared"] > 0.9) & (tab["depth"] > 0) & (tab["x0"] >= xs.min()) & (tab["x0"] <= xs.max())
    ]
    best = good if len(good) else tab
    x0, z0 = float(best["x0"].median()), float(best["depth"].median())

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(good["x0"], good["depth"], "o", ms=4)
        ax.invert_yaxis()
        ax.set_xlabel("Position")
        ax.set_ylabel("Depth")
        ax.set_title(f"Euler solutions (N = {fmt(nidx, 1)})")

    return make_report(
        ("Euler deconvolution (profile)", "Dekonvolusi Euler (profil)"),
        (
            "Uses how the anomaly and its gradients change along a profile to locate the edges and depths of buried bodies.",
            "Memakai perubahan anomali dan gradiennya sepanjang profil untuk menemukan tepi dan kedalaman benda terkubur.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "{k} of {n} windows gave well-fitting solutions; their median position is {x0} at depth {z0}.",
                        "{k} dari {n} jendela memberi solusi yang cocok; median posisinya {x0} pada kedalaman {z0}.",
                        k=len(good),
                        n=len(tab),
                        x0=fmt(x0),
                        z0=fmt(z0),
                    ),
                    line(
                        "Depths scale with the structural index: try a few values of N and keep the one whose solutions cluster tightly.",
                        "Kedalaman bergantung pada indeks struktur: coba beberapa nilai N dan pakai yang solusinya paling rapat.",
                    ),
                ],
                good.head(10) if len(good) else tab.head(10),
            )
        ],
        values={"x0": x0, "depth": z0, "n_good": len(good)},
        tables={"solutions": tab},
        plotter=draw,
    )


# --------------------------------------------------------------------------------------------------
# Resistivity
# --------------------------------------------------------------------------------------------------


def apparent_resistivity(
    voltage: Any,
    current: Any,
    array: str,
    a: Any,
    n: Any = None,
    mn: Any = None,
) -> FieldReport:
    """Apparent resistivity rho_a = K V / I for common electrode arrays.

    Parameters
    ----------
    voltage, current : array-like
        Measured potential difference (V) and current (A).
    array : {"wenner", "schlumberger", "dipole-dipole", "pole-pole", "pole-dipole"}
    a : array-like
        Wenner: electrode spacing a. Schlumberger: half current-electrode spacing
        AB/2. Dipole-dipole and pole-dipole: dipole length a. Pole-pole: spacing a.
    n : array-like, optional
        Dipole separation factor for dipole-dipole and pole-dipole.
    mn : array-like, optional
        Schlumberger potential-electrode spacing MN (full length).

    Geometric factors (Telford et al., 1990): Wenner 2 pi a; Schlumberger
    pi (L^2 - l^2) / (2 l) with L = AB/2, l = MN/2; dipole-dipole pi a n (n+1)(n+2);
    pole-pole 2 pi a; pole-dipole 2 pi a n (n+1).
    """
    array = choice(array, ("wenner", "schlumberger", "dipole-dipole", "pole-pole", "pole-dipole"), "array")
    v = numbers(voltage, "voltage", drop_missing=False)
    i = numbers(current, "current", positive=True, drop_missing=False)
    aa = numbers(a, "a", positive=True, drop_missing=False)
    same_length(voltage=v, current=i, a=aa)
    if array == "wenner" or array == "pole-pole":
        k = 2 * np.pi * aa
    elif array == "schlumberger":
        if mn is None:
            raise problem(
                "Schlumberger needs mn= (the potential-electrode spacing).",
                "Schlumberger memerlukan mn= (jarak elektroda potensial).",
            )
        l_half = numbers(mn, "mn", positive=True, drop_missing=False) / 2
        same_length(a=aa, mn=l_half)
        if np.any(l_half >= aa):
            raise problem("MN/2 must be smaller than AB/2.", "MN/2 harus lebih kecil dari AB/2.")
        k = np.pi * (aa**2 - l_half**2) / (2 * l_half)
    else:
        if n is None:
            raise problem(
                f"{array} needs n= (the separation factor).", f"{array} memerlukan n= (faktor pemisahan)."
            )
        nn = numbers(n, "n", positive=True, drop_missing=False)
        same_length(a=aa, n=nn)
        k = (
            np.pi * aa * nn * (nn + 1) * (nn + 2)
            if array == "dipole-dipole"
            else 2 * np.pi * aa * nn * (nn + 1)
        )
    rho = k * v / i
    tab = pd.DataFrame({"a": aa, "K": k, "voltage": v, "current": i, "apparent_resistivity": rho})
    return make_report(
        ("Apparent resistivity", "Resistivitas semu"),
        (
            "Converts each voltage-current reading into the resistivity a uniform ground would need to give it.",
            "Mengubah setiap pembacaan tegangan-arus menjadi resistivitas yang diperlukan tanah seragam untuk memberikannya.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "{arr} array: apparent resistivity from {lo} to {hi} ohm-m.",
                        "Konfigurasi {arr}: resistivitas semu dari {lo} sampai {hi} ohm-m.",
                        arr=array,
                        lo=fmt(float(rho.min())),
                        hi=fmt(float(rho.max())),
                    ),
                    line(
                        "Large K values amplify small voltage errors; check readings with tiny voltages. Interpret a sounding with pm.resistivity_sounding.",
                        "Nilai K besar memperbesar galat tegangan kecil; periksa pembacaan dengan tegangan sangat kecil. Tafsirkan sounding dengan pm.resistivity_sounding.",
                    ),
                ],
                tab,
            )
        ],
        values={"apparent_resistivity": rho, "K": k},
        tables={"readings": tab},
    )


def _two_layer(
    spacing: np.ndarray, rho1: float, rho2: float, h: float, array: str, terms: int = 200
) -> np.ndarray:
    kref = (rho2 - rho1) / (rho2 + rho1)
    nn = np.arange(1, terms + 1)[:, None]
    if array == "wenner":
        a = spacing[None, :]
        s = np.sum(
            kref**nn * (1 / np.sqrt(1 + (2 * nn * h / a) ** 2) - 1 / np.sqrt(4 + (2 * nn * h / a) ** 2)),
            axis=0,
        )
        return np.asarray(rho1 * (1 + 4 * s))
    big_l = spacing[None, :]
    s = np.sum(kref**nn * big_l**3 / (big_l**2 + (2 * nn * h) ** 2) ** 1.5, axis=0)
    return np.asarray(rho1 * (1 + 2 * s))


def resistivity_sounding(spacing: Any, apparent: Any, array: str = "schlumberger") -> FieldReport:
    """Two-layer interpretation of a vertical electrical sounding (VES).

    Parameters
    ----------
    spacing : array-like
        Wenner a, or Schlumberger AB/2 (ideal small MN), for each reading.
    apparent : array-like
        Apparent resistivity at each spacing (ohm-m).
    array : {"schlumberger", "wenner"}

    Returns
    -------
    FieldReport
        ``.values``: ``rho1`` (top layer), ``rho2`` (half-space), ``thickness`` of
        the top layer, ``rms_percent`` misfit. Uses the exact image-series
        solution for two horizontal layers, fitted on log resistivity. Models with
        three or more layers move to 0.6.0.
    """
    array = choice(array, ("schlumberger", "wenner"), "array")
    s = numbers(spacing, "spacing", positive=True, drop_missing=False)
    ra = numbers(apparent, "apparent", positive=True, drop_missing=False)
    same_length(spacing=s, apparent=ra)
    if s.size < 5:
        raise problem(
            "A sounding needs at least 5 readings.", "Sounding memerlukan paling sedikit 5 pembacaan."
        )
    order = np.argsort(s)
    s, ra = s[order], ra[order]

    def resid(th: np.ndarray) -> np.ndarray:
        r1, r2, hh = np.exp(th)
        return np.asarray(np.log(_two_layer(s, r1, r2, hh, array)) - np.log(ra))

    best = None
    for hfrac in (0.1, 0.3, 1.0, 3.0):
        start = np.log([ra[0], ra[-1], hfrac * float(np.median(s))])
        res = optimize.least_squares(resid, start, method="lm", xtol=1e-12, ftol=1e-12)
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None  # noqa: S101
    r1, r2, hh = (float(v) for v in np.exp(best.x))
    rms = float(100 * np.sqrt(np.mean((np.exp(resid(best.x)) - 1) ** 2)))
    fitted = _two_layer(s, r1, r2, hh, array)
    tab = pd.DataFrame({"spacing": s, "apparent": ra, "model": fitted})

    def draw(ax: Any, **_: Any) -> None:
        ax.loglog(s, ra, "o", label="measured")
        g = np.geomspace(s.min(), s.max(), 100)
        ax.loglog(g, _two_layer(g, r1, r2, hh, array), "-", label="two-layer model")
        ax.set_xlabel("AB/2" if array == "schlumberger" else "a")
        ax.set_ylabel("Apparent resistivity (ohm-m)")
        ax.legend()

    lines = [
        line(
            "Top layer {r1} ohm-m and {h} thick, over {r2} ohm-m; misfit {rms}%.",
            "Lapisan atas {r1} ohm-m setebal {h}, di atas {r2} ohm-m; ketidakcocokan {rms}%.",
            r1=fmt(r1),
            h=fmt(hh),
            r2=fmt(r2),
            rms=fmt(rms, 1),
        ),
        line(
            "A misfit above about 5% suggests more than two layers. Different layer models can fit equally well (equivalence): use a borehole to anchor one value.",
            "Ketidakcocokan di atas sekitar 5% menunjukkan lebih dari dua lapisan. Model lapisan berbeda dapat sama cocoknya (ekuivalensi): gunakan lubang bor untuk menetapkan satu nilai.",
        ),
    ]
    return make_report(
        ("Vertical electrical sounding (two layers)", "Sounding listrik vertikal (dua lapisan)"),
        (
            "Fits a two-layer earth to resistivity readings taken with growing electrode spacings.",
            "Memasang bumi dua lapisan pada pembacaan resistivitas dengan jarak elektroda yang makin besar.",
        ),
        [Section(("Result", "Hasil"), lines, tab)],
        values={"rho1": r1, "rho2": r2, "thickness": hh, "rms_percent": rms},
        tables={"fit": tab},
        plotter=draw,
    )


# --------------------------------------------------------------------------------------------------
# Seismic
# --------------------------------------------------------------------------------------------------


def refraction(offset: Any, time: Any, crossover: float | None = None) -> FieldReport:
    """Seismic refraction, two layers: velocities and depth to the refractor.

    Fits a line to the direct arrivals (slope 1/v1) and one to the head waves
    (slope 1/v2, intercept ti). Depth h = ti v1 v2 / (2 sqrt(v2^2 - v1^2))
    (Kearey et al., 2002, eq. 5.14).

    Parameters
    ----------
    offset : array-like
        Source-geophone distances (m).
    time : array-like
        First-arrival times (s).
    crossover : float, optional
        Offset where head waves overtake the direct wave; found automatically by
        the best two-line split when not given.
    """
    x = numbers(offset, "offset", nonnegative=True, drop_missing=False)
    t = numbers(time, "time", nonnegative=True, drop_missing=False)
    same_length(offset=x, time=t)
    order = np.argsort(x)
    x, t = x[order], t[order]
    if x.size < 6:
        raise problem(
            "Need at least 6 first arrivals (3 on each line).",
            "Perlu paling sedikit 6 waktu tiba pertama (3 pada setiap garis).",
        )

    def split_fit(k: int) -> tuple[float, Any, Any]:
        f1 = stats.linregress(x[:k], t[:k])
        f2 = stats.linregress(x[k:], t[k:])
        sse = float(
            np.sum((t[:k] - (f1.intercept + f1.slope * x[:k])) ** 2)
            + np.sum((t[k:] - (f2.intercept + f2.slope * x[k:])) ** 2)
        )
        return sse, f1, f2

    if crossover is None:
        cands = [(split_fit(k), k) for k in range(3, x.size - 2)]
        valid = [(c, k) for c, k in cands if c[1].slope > 1.01 * c[2].slope > 0]
        if not valid:
            raise problem(
                "No split gives a slower direct wave and a faster refracted wave; check the picks or give crossover=.",
                "Tidak ada pembagian yang memberi gelombang langsung lebih lambat dan gelombang bias lebih cepat; periksa picking atau berikan crossover=.",
            )
        (_, f1, f2), k = min(valid, key=lambda ck: ck[0][0])
    else:
        k = int(np.searchsorted(x, float(crossover)))
        if k < 2 or x.size - k < 2:
            raise problem(
                "crossover leaves too few points on one line.",
                "crossover menyisakan terlalu sedikit titik pada satu garis.",
            )
        _, f1, f2 = split_fit(k)
    v1, v2 = 1 / f1.slope, 1 / f2.slope
    ti = float(f2.intercept)
    if v2 <= 1.01 * v1 or ti <= 0:
        raise problem(
            "The refracted wave is not faster than the direct wave; check the picks.",
            "Gelombang bias tidak lebih cepat dari gelombang langsung; periksa picking.",
        )
    h = ti * v1 * v2 / (2 * np.sqrt(v2**2 - v1**2))
    xc = (ti - f1.intercept) / (f1.slope - f2.slope)

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(x, t, "o")
        g = np.linspace(0, x.max(), 50)
        ax.plot(g, f1.intercept + f1.slope * g, "-", label=f"v1 = {fmt(v1, 0)}")
        ax.plot(g, f2.intercept + f2.slope * g, "-", label=f"v2 = {fmt(v2, 0)}")
        ax.set_xlabel("Offset")
        ax.set_ylabel("Time")
        ax.legend()

    return make_report(
        ("Seismic refraction (two layers)", "Refraksi seismik (dua lapisan)"),
        (
            "Reads the speed of the top layer and the layer below, and the depth between them, from first-arrival times.",
            "Membaca kecepatan lapisan atas dan lapisan di bawahnya, serta kedalaman di antaranya, dari waktu tiba pertama.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "v1 = {v1}, v2 = {v2} (offset/time units); depth to the refractor = {h}; crossover at {xc}.",
                        "v1 = {v1}, v2 = {v2} (satuan jarak/waktu); kedalaman ke pembias = {h}; titik potong pada {xc}.",
                        v1=fmt(float(v1), 0),
                        v2=fmt(float(v2), 0),
                        h=fmt(float(h)),
                        xc=fmt(float(xc)),
                    ),
                    line(
                        "This assumes a flat interface. Shoot from both ends (forward and reverse) to detect dip.",
                        "Ini menganggap bidang batas datar. Tembak dari kedua ujung (maju dan balik) untuk mendeteksi kemiringan.",
                    ),
                ],
            )
        ],
        values={
            "v1": float(v1),
            "v2": float(v2),
            "depth": float(h),
            "intercept_time": ti,
            "crossover": float(xc),
            "n_direct": k,
        },
        plotter=draw,
    )


def locate_event(
    stations: Any, arrivals: Any, velocity: float, start: Any = None, sigma: float | None = None
) -> FieldReport:
    """Locate an earthquake (or a microseismic or acoustic event) from arrival times: Geiger's method.

    Parameters
    ----------
    stations : 2-D array (n x 3)
        Station x, y and z (z positive down, same length unit as the velocity).
    arrivals : array-like (n)
        Arrival time at each station.
    velocity : float
        Uniform wave speed.
    start : (x, y, z, t0), optional
        Starting guess; default the station centroid at the mean station depth + 1
        unit, and the earliest arrival.
    sigma : float, optional
        Arrival-time error; default from the residuals.

    Returns
    -------
    FieldReport
        ``.values``: ``x``, ``y``, ``z``, ``t0`` with standard errors and the RMS
        residual. Needs at least 4 stations (5 or more to judge the fit).
    """
    st = np.atleast_2d(np.asarray(stations, dtype=float))
    if st.shape[1] != 3 or not np.all(np.isfinite(st)):
        raise problem("stations must be rows of (x, y, z).", "stations harus baris (x, y, z).")
    ta = numbers(arrivals, "arrivals", drop_missing=False)
    if ta.size != st.shape[0]:
        raise problem("Give one arrival time per station.", "Berikan satu waktu tiba per stasiun.")
    if ta.size < 4:
        raise problem(
            "At least 4 stations are needed to find x, y, z and the origin time.",
            "Paling sedikit 4 stasiun diperlukan untuk mencari x, y, z, dan waktu asal.",
        )
    v = positive_number(velocity, "velocity")
    p0 = (
        np.array([*st.mean(axis=0)[:2], st[:, 2].mean() + 1.0, ta.min() - 0.1])
        if start is None
        else np.asarray(start, dtype=float)
    )

    def resid(p: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(st - p[:3], axis=1)
        return np.asarray(ta - (p[3] + d / v))

    res = optimize.least_squares(resid, p0, method="lm", xtol=1e-14, ftol=1e-14)
    p = res.x
    r = resid(p)
    dof = ta.size - 4
    s2 = float(sigma) ** 2 if sigma is not None else (float(np.sum(r**2) / dof) if dof > 0 else float("nan"))
    jac = res.jac
    try:
        cov = s2 * np.linalg.inv(jac.T @ jac)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        se = np.full(4, np.nan)
    rms = float(np.sqrt(np.mean(r**2)))
    tab = pd.DataFrame({"x": st[:, 0], "y": st[:, 1], "z": st[:, 2], "arrival": ta, "residual": r})
    return make_report(
        ("Event location (Geiger's method)", "Lokasi kejadian (metode Geiger)"),
        (
            "Finds the place and time of an event whose waves best explain the arrival times at all stations.",
            "Mencari tempat dan waktu kejadian yang gelombangnya paling menjelaskan waktu tiba di semua stasiun.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                [
                    line(
                        "Location x = {x} (se {sx}), y = {y} (se {sy}), depth z = {z} (se {sz}); origin time {t0}. RMS residual {rms}.",
                        "Lokasi x = {x} (se {sx}), y = {y} (se {sy}), kedalaman z = {z} (se {sz}); waktu asal {t0}. Residual RMS {rms}.",
                        x=fmt(float(p[0])),
                        sx=fmt(float(se[0])),
                        y=fmt(float(p[1])),
                        sy=fmt(float(se[1])),
                        z=fmt(float(p[2])),
                        sz=fmt(float(se[2])),
                        t0=fmt(float(p[3])),
                        rms=fmt(rms),
                    ),
                    line(
                        "Depth is usually the least certain part; stations surrounding the event and one close to it help most. A real velocity model with layers moves to 0.6.0.",
                        "Kedalaman biasanya bagian paling tidak pasti; stasiun yang mengelilingi kejadian dan satu yang dekat paling membantu. Model kecepatan berlapis masuk 0.6.0.",
                    ),
                ],
                tab,
            )
        ],
        values={
            "x": float(p[0]),
            "y": float(p[1]),
            "z": float(p[2]),
            "t0": float(p[3]),
            "x_se": float(se[0]),
            "y_se": float(se[1]),
            "z_se": float(se[2]),
            "t0_se": float(se[3]),
            "rms": rms,
        },
        tables={"stations": tab},
    )
