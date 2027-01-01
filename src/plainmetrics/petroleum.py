"""Petroleum and reservoir statistics: decline curves, well logs and permeability (added in 0.5.0).

- :func:`decline_curve`: Arps exponential, hyperbolic and harmonic decline fits, with
  remaining reserves (EUR) to an economic limit;
- :func:`well_log`: shale volume, porosity (density or sonic) and water saturation
  (Archie) for each depth, with net pay;
- :func:`archie`, :func:`porosity_density`, :func:`porosity_sonic`, :func:`shale_volume`:
  the single formulas, for your own columns;
- :func:`permeability_stats`: averages, Dykstra-Parsons coefficient and Lorenz
  coefficient, and the porosity-permeability line.

Formulas follow Arps (1945), Archie (1942), Wyllie et al. (1956), Larionov (1969),
Dykstra & Parsons (1950) and Lake & Jensen (1991), as given in Ahmed (2019),
*Reservoir Engineering Handbook*, and Asquith & Krygowski (2004), *Basic Well Log
Analysis*. Electrofacies clustering uses the package's k-means (``pm.kmeans`` on the
log columns).
"""

from __future__ import annotations

from collections.abc import Callable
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
    trapezoid,
)

__all__ = [
    "archie",
    "decline_curve",
    "permeability_stats",
    "porosity_density",
    "porosity_sonic",
    "shale_volume",
    "well_log",
]


# --------------------------------------------------------------------------------------------------
# Decline curves
# --------------------------------------------------------------------------------------------------


def _rate(t: np.ndarray, qi: float, d: float, b: float) -> np.ndarray:
    if b < 1e-6:
        return np.asarray(qi * np.exp(-d * t))
    return np.asarray(qi / (1 + b * d * t) ** (1 / b))


def _rate_exponential(t: np.ndarray, qi: float, d: float) -> np.ndarray:
    return _rate(t, qi, d, 0.0)


def _rate_harmonic(t: np.ndarray, qi: float, d: float) -> np.ndarray:
    return _rate(t, qi, d, 1.0)


def _cum(t: np.ndarray | float, qi: float, d: float, b: float) -> np.ndarray:
    """Cumulative production from 0 to t (Arps closed forms)."""
    tt = np.asarray(t, dtype=float)
    q = _rate(tt, qi, d, b)
    if b < 1e-6:
        return np.asarray((qi - q) / d)
    if abs(b - 1) < 1e-6:
        return np.asarray(qi / d * np.log(qi / q))
    return np.asarray(qi**b / ((1 - b) * d) * (qi ** (1 - b) - q ** (1 - b)))


def _time_to(qlim: float, qi: float, d: float, b: float) -> float:
    if qlim >= qi:
        return 0.0
    if b < 1e-6:
        return float(np.log(qi / qlim) / d)
    return float(((qi / qlim) ** b - 1) / (b * d))


def decline_curve(
    time: Any,
    rate: Any,
    model: str = "auto",
    economic_limit: float | None = None,
    produced: float | None = None,
    unit_time: str = "month",
    unit_rate: str = "bbl/day",
) -> FieldReport:
    """Arps decline-curve analysis: fit how a well's rate falls and forecast what is left.

    Parameters
    ----------
    time : array-like
        Time since the start of the decline, in months (or days, years: say so with
        ``unit_time``). Use only the declining part of the history.
    rate : array-like
        Production rate at each time (oil, gas or water), above 0.
    model : {"auto", "exponential", "hyperbolic", "harmonic"}, default "auto"
        "auto" fits all three and keeps the one with the smallest error.
        Hyperbolic b is kept between 0 and 2.
    economic_limit : float, optional
        The rate below which the well no longer pays. Default 5% of the first rate.
    produced : float, optional
        Volume already produced before ``time = 0``, added to the EUR.
    unit_time, unit_rate : str
        Labels for the sentences. The rate is assumed per day when ``unit_time`` is
        "month"; volumes are rate x time unit, so convert to one consistent unit
        first (for example rate per month with time in months).

    Returns
    -------
    FieldReport
        ``.values``: ``qi``, ``Di`` (initial decline per time unit), ``b``,
        ``model``, ``time_to_limit``, ``remaining`` and ``eur``;
        ``.tables["forecast"]`` gives rate and cumulative volume over time.
    """
    t = numbers(time, "time", drop_missing=False)
    q = numbers(rate, "rate", positive=True, drop_missing=False)
    same_length(time=t, rate=q)
    if t.size < 4:
        raise problem(
            "Decline curves need at least 4 points.", "Kurva penurunan memerlukan paling sedikit 4 titik."
        )
    if np.any(np.diff(t) <= 0):
        raise problem(
            "time must increase from row to row.", "time harus terus bertambah dari baris ke baris."
        )
    model = choice(model, ("auto", "exponential", "hyperbolic", "harmonic"), "model")
    t0 = t - t[0]
    slope = -np.polyfit(t0, np.log(q), 1)[0]
    d0 = max(float(slope), 1e-6)
    q0 = float(q[0])
    fits: dict[str, tuple[float, float, float, float]] = {}
    tried = ("exponential", "hyperbolic", "harmonic") if model == "auto" else (model,)
    for m in tried:
        f: Callable[..., np.ndarray]
        if m == "exponential":
            f = _rate_exponential
            p0, lo, hi = [q0, d0], [0, 1e-9], [np.inf, np.inf]
        elif m == "harmonic":
            f = _rate_harmonic
            p0, lo, hi = [q0, d0], [0, 1e-9], [np.inf, np.inf]
        else:
            f = _rate
            p0, lo, hi = [q0, d0, 0.5], [0, 1e-9, 1e-6], [np.inf, np.inf, 2.0]
        try:
            popt, _ = optimize.curve_fit(f, t0, q, p0=p0, bounds=(lo, hi), maxfev=20000)
        except RuntimeError:  # pragma: no cover - rare; the other models still fit
            continue
        b = {"exponential": 0.0, "harmonic": 1.0}.get(m, float(popt[2]) if len(popt) > 2 else 0.0)
        sse = float(np.sum((q - f(t0, *popt)) ** 2))
        fits[m] = (float(popt[0]), float(popt[1]), b, sse)
    best = min(fits, key=lambda m: fits[m][3])
    qi, di, b, sse = fits[best]
    qlim = 0.05 * qi if economic_limit is None else positive_number(economic_limit, "economic_limit")
    if b >= 1 and qlim <= 0:  # pragma: no cover - qlim is always above 0
        qlim = 1e-9
    t_lim = _time_to(qlim, qi, di, b)
    now = float(t0[-1])
    cum_now = float(_cum(now, qi, di, b))
    eur_decline = float(_cum(t_lim, qi, di, b))
    remaining = max(eur_decline - cum_now, 0.0)
    eur = eur_decline + (float(produced) if produced is not None else 0.0)
    grid = np.linspace(0, max(t_lim, now) if np.isfinite(t_lim) else now * 3, 60)
    fc = pd.DataFrame(
        {"time": grid + t[0], "rate": _rate(grid, qi, di, b), "cumulative": _cum(grid, qi, di, b)}
    )
    comp = pd.DataFrame(
        [{"model": m, "qi": v[0], "Di": v[1], "b": v[2], "sse": v[3]} for m, v in fits.items()]
    )
    r2 = 1 - sse / float(np.sum((q - q.mean()) ** 2))

    def draw(ax: Any, **_: Any) -> None:
        ax.semilogy(t, q, "o", label="data")
        ax.semilogy(fc["time"], fc["rate"], "-", label=f"{best} (b = {fmt(b, 2)})")
        ax.axhline(qlim, ls="--", color="grey", label="economic limit")
        ax.set_xlabel(f"Time ({unit_time})")
        ax.set_ylabel(f"Rate ({unit_rate})")
        ax.legend()

    lines = [
        line(
            "Best fit: {m} decline, b = {b}, starting rate {qi} {ur}, initial decline {d}% per {ut} (R-squared {r2}).",
            "Kecocokan terbaik: penurunan {m}, b = {b}, laju awal {qi} {ur}, penurunan awal {d}% per {ut} (R-kuadrat {r2}).",
            m=best,
            b=fmt(b, 2),
            qi=fmt(qi),
            ur=unit_rate,
            d=fmt(100 * di, 1),
            ut=unit_time,
            r2=fmt(r2),
        ),
        line(
            "The rate reaches the economic limit ({ql} {ur}) after {tl} {ut}s from the start of the decline.",
            "Laju mencapai batas ekonomis ({ql} {ur}) setelah {tl} {ut} sejak awal penurunan.",
            ql=fmt(qlim),
            ur=unit_rate,
            tl=fmt(t_lim, 1),
            ut=unit_time,
        ),
        line(
            "Remaining volume to that limit: {rem}; estimated ultimate recovery (EUR): {eur} (rate x {ut} units).",
            "Volume tersisa sampai batas itu: {rem}; perkiraan perolehan akhir (EUR): {eur} (satuan laju x {ut}).",
            rem=fmt(remaining),
            eur=fmt(eur),
            ut=unit_time,
        ),
    ]
    if b > 1:
        lines.append(
            line(
                "b above 1 often comes from early, transient flow; forecasts with it can be too optimistic. Many engineers switch to exponential later (a 'terminal decline').",
                "b di atas 1 sering berasal dari aliran transien awal; ramalan dengannya bisa terlalu optimis. Banyak insinyur beralih ke eksponensial kemudian ('penurunan akhir').",
            )
        )
    return make_report(
        ("Arps decline-curve analysis", "Analisis kurva penurunan Arps"),
        (
            "Fits the falling production rate with Arps' curves and forecasts how much is left to produce.",
            "Memasang laju produksi yang menurun dengan kurva Arps dan meramalkan berapa yang masih dapat diproduksi.",
        ),
        [
            Section(("Fit and forecast", "Kecocokan dan ramalan"), lines, comp),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Check .plot(): recent points matter most. Refit when operations change (workover, choke change).",
                        "Periksa .plot(): titik terbaru paling penting. Pasang ulang bila operasi berubah (workover, perubahan choke).",
                    )
                ],
            ),
        ],
        values={
            "model": best,
            "qi": qi,
            "Di": di,
            "b": b,
            "economic_limit": qlim,
            "time_to_limit": t_lim,
            "remaining": remaining,
            "eur": eur,
            "r_squared": r2,
        },
        tables={"models": comp, "forecast": fc},
        plotter=draw,
    )


# --------------------------------------------------------------------------------------------------
# Petrophysics
# --------------------------------------------------------------------------------------------------


def porosity_density(rhob: Any, matrix: float = 2.65, fluid: float = 1.0) -> np.ndarray:
    """Porosity from the bulk density log: (matrix - rhob) / (matrix - fluid).

    ``matrix`` 2.65 g/cc is sandstone (quartz); use 2.71 for limestone and 2.87 for
    dolomite. ``fluid`` 1.0 is fresh mud filtrate (1.1 for salty mud).
    """
    r = numbers(rhob, "rhob", drop_missing=False)
    m, f = positive_number(matrix, "matrix"), positive_number(fluid, "fluid")
    if m <= f:
        raise problem(
            "The matrix density must be above the fluid density.",
            "Densitas matriks harus di atas densitas fluida.",
        )
    return np.asarray((m - r) / (m - f))


def porosity_sonic(dt: Any, matrix: float = 55.5, fluid: float = 189.0) -> np.ndarray:
    """Porosity from the sonic log by the Wyllie time-average rule: (dt - matrix) / (fluid - matrix).

    Times in microseconds per foot: matrix 55.5 for sandstone, 47.5 limestone,
    43.5 dolomite; fluid 189 for fresh mud filtrate.
    """
    d = numbers(dt, "dt", drop_missing=False)
    m, f = positive_number(matrix, "matrix"), positive_number(fluid, "fluid")
    if f <= m:
        raise problem(
            "The fluid travel time must be above the matrix travel time.",
            "Waktu tempuh fluida harus di atas waktu tempuh matriks.",
        )
    return np.asarray((d - m) / (f - m))


def shale_volume(
    gr: Any, clean: float | None = None, shale: float | None = None, method: str = "linear"
) -> np.ndarray:
    """Shale volume from the gamma-ray log.

    The gamma-ray index I = (GR - clean) / (shale - clean); ``clean`` and ``shale``
    default to the 5th and 95th percentiles of the log. ``method``: "linear"
    (Vsh = I), "larionov_tertiary" (0.083 (2^(3.7 I) - 1), young rocks) or
    "larionov_older" (0.33 (2^(2 I) - 1)). Results are kept between 0 and 1.
    """
    g = numbers(gr, "gr", drop_missing=False)
    method = choice(method, ("linear", "larionov_tertiary", "larionov_older"), "method")
    lo = float(np.nanpercentile(g, 5)) if clean is None else float(clean)
    hi = float(np.nanpercentile(g, 95)) if shale is None else float(shale)
    if hi <= lo:
        raise problem(
            "The shale gamma-ray value must be above the clean value.",
            "Nilai gamma-ray serpih harus di atas nilai bersih.",
        )
    i = np.clip((g - lo) / (hi - lo), 0, 1)
    if method == "larionov_tertiary":
        v = 0.083 * (2 ** (3.7 * i) - 1)
    elif method == "larionov_older":
        v = 0.33 * (2 ** (2 * i) - 1)
    else:
        v = i
    return np.asarray(np.clip(v, 0, 1))


def archie(rt: Any, porosity: Any, rw: float, a: float = 1.0, m: float = 2.0, n: float = 2.0) -> np.ndarray:
    """Water saturation by Archie's law: Sw = (a Rw / (phi^m Rt))^(1/n), kept between 0 and 1.

    ``rt``: true resistivity (ohm-m); ``porosity``: as a fraction; ``rw``: formation
    water resistivity at formation temperature. a = 1, m = 2, n = 2 are the usual
    defaults (Humble: a = 0.62, m = 2.15 for sands). Archie's law is for clean
    (shale-free) rock.
    """
    r = numbers(rt, "rt", positive=True, drop_missing=False)
    phi = numbers(porosity, "porosity", drop_missing=False)
    same_length(rt=r, porosity=phi)
    rw = positive_number(rw, "rw")
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = (positive_number(a, "a") * rw / (np.clip(phi, 1e-6, 1) ** positive_number(m, "m") * r)) ** (
            1 / positive_number(n, "n")
        )
    return np.asarray(np.clip(sw, 0, 1))


def well_log(
    data: pd.DataFrame,
    depth: str = "depth",
    gr: str | None = "gr",
    rhob: str | None = "rhob",
    dt: str | None = None,
    rt: str | None = "rt",
    rw: float = 0.05,
    matrix: str = "sandstone",
    cutoffs: dict[str, float] | None = None,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> FieldReport:
    """One call from raw well logs to shale volume, porosity, water saturation and net pay.

    Parameters
    ----------
    data : DataFrame
        One row per depth, with the log columns named below.
    depth, gr, rhob, dt, rt : str
        Column names. Give ``rhob`` (density) or ``dt`` (sonic) for porosity;
        set the other to None.
    rw : float, default 0.05
        Formation water resistivity (ohm-m) at formation temperature.
    matrix : {"sandstone", "limestone", "dolomite"}, default "sandstone"
    cutoffs : dict, optional
        Pay cut-offs, default ``{"vsh": 0.4, "porosity": 0.08, "sw": 0.6}``.
    a, m, n : float
        Archie constants.

    Returns
    -------
    FieldReport
        ``.tables["log"]`` adds columns vsh, porosity, sw, bvw (bulk volume water)
        and pay; ``.values`` has net pay thickness, net-to-gross and averages over
        the pay.
    """
    if not isinstance(data, pd.DataFrame):
        raise problem(
            "well_log needs a table (DataFrame) of logs.", "well_log memerlukan tabel (DataFrame) log."
        )
    from ._hints import did_you_mean

    for col in [c for c in (depth, gr, rhob, dt, rt) if c is not None]:
        if col not in data.columns:
            raise problem(
                f"There is no column {col!r}.{did_you_mean(col, data.columns)}",
                f"Tidak ada kolom {col!r}.{did_you_mean(col, data.columns)}",
            )
    if rhob is None and dt is None:
        raise problem(
            "Give rhob= (density) or dt= (sonic) for porosity.",
            "Berikan rhob= (densitas) atau dt= (sonik) untuk porositas.",
        )
    if rt is None:
        raise problem(
            "Water saturation needs the resistivity log rt=.", "Saturasi air memerlukan log resistivitas rt=."
        )
    matrix = choice(matrix, ("sandstone", "limestone", "dolomite"), "matrix")
    cut = {"vsh": 0.4, "porosity": 0.08, "sw": 0.6, **(cutoffs or {})}
    d = data.copy()
    dep = numbers(d[depth], "depth", drop_missing=False)
    if np.any(np.diff(dep) <= 0):
        raise problem(
            "depth must increase from row to row.", "depth harus terus bertambah dari baris ke baris."
        )
    out = pd.DataFrame({"depth": dep})
    out["vsh"] = shale_volume(d[gr]) if gr is not None else 0.0
    if rhob is not None:
        rho_ma = {"sandstone": 2.65, "limestone": 2.71, "dolomite": 2.87}[matrix]
        phi = porosity_density(d[rhob], rho_ma)
        how = ("density", "densitas")
    else:
        dt_ma = {"sandstone": 55.5, "limestone": 47.5, "dolomite": 43.5}[matrix]
        phi = porosity_sonic(d[dt], dt_ma)
        how = ("sonic", "sonik")
    out["porosity"] = np.clip(phi, 0, 0.5)
    out["sw"] = archie(d[rt], out["porosity"], rw, a, m, n)
    out["bvw"] = out["porosity"] * out["sw"]
    out["pay"] = (out["vsh"] <= cut["vsh"]) & (out["porosity"] >= cut["porosity"]) & (out["sw"] <= cut["sw"])
    step = np.diff(dep, append=dep[-1] + (dep[-1] - dep[-2] if dep.size > 1 else 1.0))
    net = float(np.sum(step[out["pay"].to_numpy()]))
    gross = float(np.sum(step))
    pay = out[out["pay"]]
    avg_phi = (
        float(np.average(pay["porosity"], weights=step[out["pay"].to_numpy()])) if len(pay) else float("nan")
    )
    avg_sw = float(np.average(pay["sw"], weights=step[out["pay"].to_numpy()])) if len(pay) else float("nan")

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(out["porosity"], out["depth"], label="porosity")
        ax.plot(out["sw"], out["depth"], label="Sw")
        ax.plot(out["vsh"], out["depth"], label="Vsh")
        ax.fill_betweenx(out["depth"], 0, 1, where=out["pay"], color="green", alpha=0.15, label="pay")
        ax.invert_yaxis()
        ax.set_xlabel("Fraction")
        ax.set_ylabel("Depth")
        ax.legend()

    lines = [
        line(
            "Porosity from the {h_en} log ({mat}); water saturation from Archie (a = {a}, m = {m}, n = {n}, Rw = {rw}).",
            "Porositas dari log {h_id} ({mat}); saturasi air dari Archie (a = {a}, m = {m}, n = {n}, Rw = {rw}).",
            h_en=how[0],
            h_id=how[1],
            mat=matrix,
            a=fmt(a, 2),
            m=fmt(m, 2),
            n=fmt(n, 2),
            rw=fmt(rw),
        ),
        line(
            "Net pay = {net} of {gross} depth units (net-to-gross {ntg}%), with average porosity {phi} and water saturation {sw}.",
            "Net pay = {net} dari {gross} satuan kedalaman (net-to-gross {ntg}%), dengan porositas rata-rata {phi} dan saturasi air {sw}.",
            net=fmt(net),
            gross=fmt(gross),
            ntg=fmt(100 * net / gross, 1) if gross else "0",
            phi=fmt(avg_phi),
            sw=fmt(avg_sw),
        ),
        line(
            "Pay cut-offs: Vsh <= {v}, porosity >= {p}, Sw <= {s}. Archie ignores shale, so Sw in shaly zones is too high: use a shaly-sand equation there.",
            "Batas pay: Vsh <= {v}, porositas >= {p}, Sw <= {s}. Archie mengabaikan serpih, sehingga Sw di zona berserpih terlalu tinggi: pakai persamaan pasir berserpih di sana.",
            v=fmt(cut["vsh"], 2),
            p=fmt(cut["porosity"], 2),
            s=fmt(cut["sw"], 2),
        ),
    ]
    return make_report(
        ("Well-log interpretation", "Interpretasi log sumur"),
        (
            "Turns gamma-ray, density or sonic, and resistivity logs into shale volume, porosity, water saturation and net pay.",
            "Mengubah log gamma-ray, densitas atau sonik, dan resistivitas menjadi volume serpih, porositas, saturasi air, dan net pay.",
        ),
        [
            Section(("Summary", "Ringkasan"), lines),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Check Rw from a water zone (Pickett plot) and the cut-offs against core data. Group similar depths into electrofacies with pm.kmeans on the log columns.",
                        "Periksa Rw dari zona air (plot Pickett) dan batas pay terhadap data inti. Kelompokkan kedalaman yang mirip menjadi elektrofasies dengan pm.kmeans pada kolom log.",
                    )
                ],
            ),
        ],
        values={
            "net_pay": net,
            "gross": gross,
            "net_to_gross": net / gross if gross else 0.0,
            "mean_porosity_pay": avg_phi,
            "mean_sw_pay": avg_sw,
        },
        tables={"log": out},
        plotter=draw,
    )


def permeability_stats(permeability: Any, thickness: Any = None, porosity: Any = None) -> FieldReport:
    """Permeability averages and heterogeneity: Dykstra-Parsons and Lorenz coefficients.

    Parameters
    ----------
    permeability : array-like
        Core or log permeabilities (mD), above 0.
    thickness : array-like, optional
        Thickness of each sample's layer (default all equal).
    porosity : array-like, optional
        Porosity of each sample; adds the line log10(k) = a + b * porosity.

    Returns
    -------
    FieldReport
        ``.values``: ``arithmetic``, ``geometric`` and ``harmonic`` means (layers
        in parallel, random and in series), ``dykstra_parsons`` (V, 0 =
        uniform, 1 = extremely varied; from the log-normal fit, (k50 - k84.1)/k50),
        ``lorenz`` and, with porosity, ``slope`` and ``intercept``.
    """
    k = numbers(permeability, "permeability", min_n=3, positive=True, drop_missing=False)
    h = (
        np.ones_like(k)
        if thickness is None
        else numbers(thickness, "thickness", positive=True, drop_missing=False)
    )
    same_length(permeability=k, thickness=h)
    w = h / h.sum()
    arith = float(np.sum(w * k))
    geo = float(np.exp(np.sum(w * np.log(k))))
    harm = float(1 / np.sum(w / k))
    lnk = np.log(k)
    sd_ln = float(np.sqrt(np.sum(w * (lnk - np.sum(w * lnk)) ** 2) * k.size / (k.size - 1)))
    vdp = float(1 - np.exp(-sd_ln))
    # Lorenz: sort by k/phi (or k) descending, cumulative flow capacity vs storage.
    phi = (
        np.ones_like(k)
        if porosity is None
        else numbers(porosity, "porosity", positive=True, drop_missing=False)
    )
    same_length(permeability=k, porosity=phi)
    order = np.argsort(-(k / phi))
    kh = np.cumsum((k * h)[order])
    ph = np.cumsum((phi * h)[order])
    fx = np.concatenate([[0], ph / ph[-1]])
    fy = np.concatenate([[0], kh / kh[-1]])
    lorenz = float((trapezoid(fy, fx) - 0.5) / 0.5)
    values: dict[str, Any] = {
        "arithmetic": arith,
        "geometric": geo,
        "harmonic": harm,
        "dykstra_parsons": vdp,
        "lorenz": lorenz,
        "sd_ln_k": sd_ln,
    }
    lines = [
        line(
            "Arithmetic mean {a} mD (flow along layers), geometric {g} mD (random mix), harmonic {hm} mD (flow across layers).",
            "Rata-rata aritmetik {a} mD (aliran sepanjang lapisan), geometrik {g} mD (campuran acak), harmonik {hm} mD (aliran memotong lapisan).",
            a=fmt(arith),
            g=fmt(geo),
            hm=fmt(harm),
        ),
        line(
            "Dykstra-Parsons V = {v} and Lorenz coefficient = {lc}: {word_en}.",
            "Dykstra-Parsons V = {v} dan koefisien Lorenz = {lc}: {word_id}.",
            v=fmt(vdp, 2),
            lc=fmt(lorenz, 2),
            word_en="fairly uniform"
            if vdp < 0.5
            else ("varied" if vdp < 0.75 else "very varied: expect early water breakthrough in a waterflood"),
            word_id="cukup seragam"
            if vdp < 0.5
            else (
                "bervariasi"
                if vdp < 0.75
                else "sangat bervariasi: perkirakan air menerobos lebih awal pada injeksi air"
            ),
        ),
    ]
    tables: dict[str, pd.DataFrame] = {"lorenz": pd.DataFrame({"storage": fx, "flow_capacity": fy})}
    if porosity is not None:
        fit = stats.linregress(phi, np.log10(k))
        values.update(
            {"intercept": float(fit.intercept), "slope": float(fit.slope), "r_squared": float(fit.rvalue**2)}
        )
        lines.append(
            line(
                "log10(k) = {a} + {b} x porosity (R-squared {r2}). Use it to estimate permeability from log porosity where there is no core.",
                "log10(k) = {a} + {b} x porositas (R-kuadrat {r2}). Pakai untuk menaksir permeabilitas dari porositas log bila tidak ada inti.",
                a=fmt(float(fit.intercept)),
                b=fmt(float(fit.slope)),
                r2=fmt(float(fit.rvalue**2)),
            )
        )

    def draw(ax: Any, **_: Any) -> None:
        ax.plot(fx, fy, "-o", ms=3)
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("Fraction of storage (porosity x thickness)")
        ax.set_ylabel("Fraction of flow capacity (k x thickness)")

    return make_report(
        ("Permeability statistics", "Statistik permeabilitas"),
        (
            "Summarises permeability with the right average for each flow direction and measures how uneven it is.",
            "Merangkum permeabilitas dengan rata-rata yang tepat untuk setiap arah aliran dan mengukur seberapa tidak merata.",
        ),
        [Section(("Averages and heterogeneity", "Rata-rata dan heterogenitas"), lines)],
        values=values,
        tables=tables,
        plotter=draw,
    )
