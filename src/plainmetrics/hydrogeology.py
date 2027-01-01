"""Hydrogeology: pumping tests and water chemistry (added in 0.5.0).

- :func:`pumping_test`: aquifer transmissivity T and storativity S from drawdown in an
  observation well, by the Theis (1935) curve and the Cooper-Jacob (1946) straight
  line;
- :func:`theis_drawdown`: drawdown predicted by the Theis solution (well function
  W(u) = E1(u));
- :func:`water_chemistry`: milliequivalents, ion-balance error, Piper-diagram
  percentages and the water type (hydrochemical facies), with a Piper plot.

Hydraulic-conductivity averages and heterogeneity use ``pm.permeability_stats``.
Formulas follow Kruseman & de Ridder (1994), *Analysis and Evaluation of Pumping Test
Data*, Fetter (2018), *Applied Hydrogeology*, and Piper (1944); W(u) reproduces the
standard table (W(0.01) = 4.0379, W(1) = 0.2194).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special

from ._field_core import (
    FieldReport,
    Section,
    fmt,
    line,
    make_report,
    numbers,
    positive_number,
    problem,
    same_length,
)

__all__ = ["pumping_test", "theis_drawdown", "water_chemistry"]


def theis_drawdown(
    time: Any, rate: float, distance: float, transmissivity: float, storativity: float
) -> np.ndarray:
    """Theis drawdown s = Q / (4 pi T) W(u), u = r^2 S / (4 T t), with W(u) = E1(u).

    Use consistent units (for example m, m3/day, days, m2/day).
    """
    t = numbers(time, "time", positive=True, drop_missing=False)
    q = positive_number(rate, "rate")
    r = positive_number(distance, "distance")
    tt = positive_number(transmissivity, "transmissivity")
    s = positive_number(storativity, "storativity")
    u = r**2 * s / (4 * tt * t)
    return np.asarray(q / (4 * np.pi * tt) * special.exp1(u))


def pumping_test(
    time: Any,
    drawdown: Any,
    rate: float,
    distance: float,
    method: str = "both",
    unit_length: str = "m",
    unit_time: str = "day",
) -> FieldReport:
    """Transmissivity and storativity from a constant-rate pumping test.

    Parameters
    ----------
    time : array-like
        Time since pumping started at each reading (above 0).
    drawdown : array-like
        Drawdown in the observation well at each time.
    rate : float
        Pumping rate Q (volume per time, same units as T x length).
    distance : float
        Distance r from the pumped well to the observation well.
    method : {"both", "theis", "cooper-jacob"}, default "both"
    unit_length, unit_time : str
        Labels only. Use consistent units throughout.

    Returns
    -------
    FieldReport
        ``.values``: ``T_theis``, ``S_theis`` (non-linear least squares on the
        Theis curve) and ``T_cj``, ``S_cj`` (straight line through the late data,
        where u < 0.05), with ``K``-style notes. Both assume a confined, uniform
        aquifer of infinite extent and a fully penetrating well.
    """
    from ._field_core import choice

    method = choice(method, ("both", "theis", "cooper-jacob"), "method")
    t = numbers(time, "time", positive=True, drop_missing=False)
    s = numbers(drawdown, "drawdown", drop_missing=False)
    same_length(time=t, drawdown=s)
    q = positive_number(rate, "rate")
    r = positive_number(distance, "distance")
    if t.size < 4:
        raise problem("Need at least 4 readings.", "Perlu paling sedikit 4 pembacaan.")
    keep = s > 0
    t, s = t[keep], s[keep]
    values: dict[str, Any] = {}
    lines = []
    # Cooper-Jacob on the late part (start with the second half of the record, then check u).
    tcj, scj = t[t.size // 2 :], s[s.size // 2 :]
    slope, inter = np.polyfit(np.log10(tcj), scj, 1)
    t_cj = 2.302585 * q / (4 * np.pi * slope) if slope > 0 else float("nan")
    t0 = 10 ** (-inter / slope) if slope > 0 else float("nan")
    s_cj = 2.25 * t_cj * t0 / r**2
    u_check = r**2 * s_cj / (4 * t_cj * tcj.min()) if np.isfinite(t_cj) else float("nan")
    values.update({"T_cj": float(t_cj), "S_cj": float(s_cj), "u_first_late_point": float(u_check)})

    def model(tt: np.ndarray, log_t: float, log_s: float) -> np.ndarray:
        tr, st = 10**log_t, 10**log_s
        return np.asarray(q / (4 * np.pi * tr) * special.exp1(r**2 * st / (4 * tr * tt)))

    start = [
        np.log10(t_cj) if np.isfinite(t_cj) and t_cj > 0 else 0.0,
        np.log10(s_cj) if np.isfinite(s_cj) and s_cj > 0 else -4.0,
    ]
    try:
        popt, pcov = optimize.curve_fit(model, t, s, p0=start, maxfev=20000)
        t_th, s_th = float(10 ** popt[0]), float(10 ** popt[1])
        rmse = float(np.sqrt(np.mean((s - model(t, *popt)) ** 2)))
        se_log = np.sqrt(np.diag(pcov))
    except RuntimeError:  # pragma: no cover - Theis fits converge for real test data
        t_th, s_th, rmse, se_log = float("nan"), float("nan"), float("nan"), np.array([np.nan, np.nan])
    values.update(
        {
            "T_theis": t_th,
            "S_theis": s_th,
            "rmse_theis": rmse,
            "se_log10_T": float(se_log[0]),
            "se_log10_S": float(se_log[1]),
        }
    )
    lu, ut = unit_length, unit_time
    if method in ("both", "theis"):
        lines.append(
            line(
                "Theis curve: T = {t} {l}2/{ut}, S = {s} (typical misfit {e} {l}).",
                "Kurva Theis: T = {t} {l}2/{ut}, S = {s} (ketidakcocokan khas {e} {l}).",
                t=fmt(t_th),
                l=lu,
                ut=ut,
                s=fmt(s_th),
                e=fmt(rmse),
            )
        )
    if method in ("both", "cooper-jacob"):
        lines.append(
            line(
                "Cooper-Jacob straight line (late data): T = {t} {l}2/{ut}, S = {s}; drawdown rises {ds} {l} per tenfold time.",
                "Garis lurus Cooper-Jacob (data akhir): T = {t} {l}2/{ut}, S = {s}; penurunan naik {ds} {l} per sepuluh kali waktu.",
                t=fmt(t_cj),
                l=lu,
                ut=ut,
                s=fmt(s_cj),
                ds=fmt(slope),
            )
        )
        if np.isfinite(u_check) and u_check > 0.05:
            lines.append(
                line(
                    "u = {u} at the first late point is above 0.05, so the straight line is not yet valid there; trust the Theis values more.",
                    "u = {u} pada titik akhir pertama di atas 0,05, sehingga garis lurus belum berlaku; lebih percayai nilai Theis.",
                    u=fmt(u_check),
                )
            )
    lines.append(
        line(
            "S below about 0.005 points to a confined aquifer; 0.01-0.3 to an unconfined one (then use a delayed-yield method). Divide T by the aquifer thickness to get K.",
            "S di bawah sekitar 0,005 menunjukkan akuifer tertekan; 0,01-0,3 akuifer bebas (gunakan metode delayed-yield). Bagi T dengan tebal akuifer untuk mendapat K.",
        )
    )

    def draw(ax: Any, **_: Any) -> None:
        ax.semilogx(t, s, "o", label="measured")
        g = np.geomspace(t.min(), t.max(), 100)
        if np.isfinite(t_th):
            ax.semilogx(
                g, q / (4 * np.pi * t_th) * special.exp1(r**2 * s_th / (4 * t_th * g)), "-", label="Theis fit"
            )
        ax.semilogx(g, slope * np.log10(g) + inter, "--", label="Cooper-Jacob line")
        ax.set_xlabel(f"Time ({ut})")
        ax.set_ylabel(f"Drawdown ({lu})")
        ax.legend()

    return make_report(
        ("Pumping test analysis", "Analisis uji pemompaan"),
        (
            "Reads how easily water moves through the aquifer (T) and how much it stores (S) from how the water level falls during pumping.",
            "Membaca seberapa mudah air bergerak dalam akuifer (T) dan berapa banyak yang disimpan (S) dari penurunan muka air saat pemompaan.",
        ),
        [Section(("Result", "Hasil"), lines)],
        values=values,
        tables={"data": pd.DataFrame({"time": t, "drawdown": s})},
        plotter=draw,
    )


# Equivalent weights (g per equivalent) of the major ions.
_EQ = {
    "ca": 40.078 / 2,
    "mg": 24.305 / 2,
    "na": 22.990,
    "k": 39.098,
    "hco3": 61.017,
    "co3": 60.009 / 2,
    "cl": 35.453,
    "so4": 96.06 / 2,
}


def water_chemistry(data: pd.DataFrame, unit: str = "mg/L") -> FieldReport:
    """Ion balance, Piper-diagram percentages and water type of water samples.

    Parameters
    ----------
    data : DataFrame
        Columns (any case) Ca, Mg, Na, K, HCO3, CO3, Cl, SO4; CO3 and K may be
        missing (taken as 0).
    unit : {"mg/L", "meq/L"}, default "mg/L"

    Returns
    -------
    FieldReport
        ``.tables["samples"]``: meq/L of each ion, the charge-balance error
        (%; within +/- 5% is acceptable), the Piper percentages of cations
        (Ca, Mg, Na+K) and anions (HCO3+CO3, SO4, Cl), and the water type (for
        example "Ca-HCO3").
    """
    if not isinstance(data, pd.DataFrame):
        raise problem(
            "water_chemistry needs a table (DataFrame).", "water_chemistry memerlukan tabel (DataFrame)."
        )
    from ._field_core import choice

    unit = choice(unit, ("mg/l", "meq/l"), "unit")
    cols = {c.lower().replace(" ", ""): c for c in data.columns}
    meq = pd.DataFrame(index=data.index)
    for ion, eq in _EQ.items():
        if ion in cols:
            v = pd.to_numeric(data[cols[ion]], errors="coerce").to_numpy(float)
            if np.any(v < 0):
                raise problem(f"{ion} cannot be negative.", f"{ion} tidak boleh negatif.")
            meq[ion] = v / eq if unit == "mg/l" else v
        elif ion in ("co3", "k"):
            meq[ion] = 0.0
        else:
            raise problem(
                f"Missing column {ion.upper()}. Needed: Ca, Mg, Na, HCO3, Cl, SO4 (K and CO3 optional).",
                f"Kolom {ion.upper()} tidak ada. Diperlukan: Ca, Mg, Na, HCO3, Cl, SO4 (K dan CO3 boleh tidak ada).",
            )
    if meq.isna().any().any():
        raise problem(
            "Some ion values are missing or not numbers.", "Sebagian nilai ion kosong atau bukan angka."
        )
    cat = meq[["ca", "mg", "na", "k"]].sum(axis=1)
    an = meq[["hco3", "co3", "cl", "so4"]].sum(axis=1)
    cbe = 100 * (cat - an) / (cat + an)
    out = meq.copy()
    out["charge_balance_error"] = cbe
    out["Ca%"] = 100 * meq["ca"] / cat
    out["Mg%"] = 100 * meq["mg"] / cat
    out["Na+K%"] = 100 * (meq["na"] + meq["k"]) / cat
    out["HCO3+CO3%"] = 100 * (meq["hco3"] + meq["co3"]) / an
    out["SO4%"] = 100 * meq["so4"] / an
    out["Cl%"] = 100 * meq["cl"] / an
    cat_names = np.array(["Ca", "Mg", "Na"])
    an_names = np.array(["HCO3", "SO4", "Cl"])
    ci = out[["Ca%", "Mg%", "Na+K%"]].to_numpy()
    ai = out[["HCO3+CO3%", "SO4%", "Cl%"]].to_numpy()

    def label(p: np.ndarray, names: np.ndarray) -> str:
        top = int(np.argmax(p))
        return str(names[top]) if p[top] >= 50 else "mixed"

    out["water_type"] = [
        f"{label(c_, cat_names)}-{label(a_, an_names)}" for c_, a_ in zip(ci, ai, strict=True)
    ]
    bad = int(np.sum(np.abs(cbe) > 5))
    common = out["water_type"].value_counts()

    def draw(ax: Any, **_: Any) -> None:
        h = np.sqrt(3) / 2

        def tri(x0: float, pts_a: np.ndarray, pts_c: np.ndarray, marker: str) -> None:
            ax.plot([x0, x0 + 1, x0 + 0.5, x0], [0, 0, h, 0], "k-", lw=0.8)
            ax.plot(x0 + (pts_c + pts_a / 2) / 100, h * pts_a / 100, marker, ms=4)

        # cation triangle (left): bottom-left Ca, bottom-right Na+K, top Mg
        tri(0.0, out["Mg%"].to_numpy(), out["Na+K%"].to_numpy(), "o")
        # anion triangle (right): bottom-left HCO3, bottom-right Cl, top SO4
        tri(1.2, out["SO4%"].to_numpy(), out["Cl%"].to_numpy(), "s")
        ax.text(0.0, -0.08, "Ca", ha="center")
        ax.text(1.0, -0.08, "Na+K", ha="center")
        ax.text(0.5, h + 0.03, "Mg", ha="center")
        ax.text(1.2, -0.08, "HCO3", ha="center")
        ax.text(2.2, -0.08, "Cl", ha="center")
        ax.text(1.7, h + 0.03, "SO4", ha="center")
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title("Piper triangles (cations left, anions right)")

    lines = [
        line(
            "{n} samples; most common water type: {w} ({k}).",
            "{n} sampel; tipe air paling umum: {w} ({k}).",
            n=len(out),
            w=common.index[0],
            k=int(common.iloc[0]),
        ),
        line(
            "{b} sample(s) have a charge-balance error beyond +/- 5%: check those analyses (a missing ion or a lab error).",
            "{b} sampel memiliki galat keseimbangan muatan di luar +/- 5%: periksa analisisnya (ion yang hilang atau galat laboratorium).",
            b=bad,
        ),
    ]
    return make_report(
        ("Water chemistry (Piper, ion balance)", "Kimia air (Piper, keseimbangan ion)"),
        (
            "Converts major ions to milliequivalents, checks the analysis balances, and names each water type.",
            "Mengubah ion utama menjadi miliekuivalen, memeriksa keseimbangan analisis, dan menamai tipe setiap air.",
        ),
        [
            Section(
                ("Result", "Hasil"),
                lines,
                out[
                    ["charge_balance_error", "Ca%", "Mg%", "Na+K%", "HCO3+CO3%", "SO4%", "Cl%", "water_type"]
                ].head(10),
            )
        ],
        values={"n_bad_balance": bad, "types": common.to_dict()},
        tables={"samples": out},
        plotter=draw,
    )
