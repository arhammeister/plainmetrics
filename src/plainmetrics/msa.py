"""Measurement system analysis: gage R&R, bias and linearity (added in 0.5.0).

Before trusting any measurement, check the measuring system itself. A gage
R&R study splits the variation in the measurements into the part-to-part
variation you want to see and the measuring error you do not want:
repeatability (the same person measuring the same part again) and
reproducibility (different people measuring the same part).

- :func:`gage_rr` - crossed gage R&R by the ANOVA method (AIAG MSA manual,
  4th ed., 2010; Montgomery, 2019, sec. 8.7). The ANOVA table matches R's
  ``aov(y ~ part * operator)`` and the variance components follow the AIAG
  formulas used by Minitab and R's ``SixSigma::ss.rr``.
- :func:`gage_linearity` - bias at each reference value and how it changes
  across the range (AIAG gage linearity study).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, fmt, ops_check, ops_report, positive
from ._result import Result

__all__ = ["gage_rr", "gage_linearity"]

add_labels({"% study variation": "% variasi studi", "slope": "kemiringan"})


def _col(data: pd.DataFrame, name: str) -> pd.Series:
    if name not in data.columns:
        raise KeyError(f"No column called {name!r}. The columns are: {', '.join(map(str, data.columns))}.")
    return data[name]


def gage_rr(
    data: pd.DataFrame,
    part: str,
    operator: str,
    measurement: str,
    tolerance: float | None = None,
    interaction_alpha: float = 0.25,
    study_k: float = 6.0,
) -> OpsReport:
    """Crossed gage R&R study by the ANOVA method.

    Every operator measures every part the same number of times (at least
    twice).

    Parameters
    ----------
    data : DataFrame
        One row per measurement.
    part, operator, measurement : str
        Column names.
    tolerance : float, optional
        Width of the specification (USL - LSL), to report % of tolerance.
    interaction_alpha : float, default 0.25
        If the part x operator interaction has a p-value above this, it is
        pooled into repeatability (the AIAG and Minitab convention).
    study_k : float, default 6
        Number of standard deviations in the "study variation" (6, or 5.15
        in older manuals).

    Returns
    -------
    OpsReport
        ``tables["anova"]``, ``tables["components"]`` (variance, % contribution,
        % study variation and % tolerance) and ``values`` with "grr_percent",
        "ndc" (number of distinct categories) and each variance component.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one row per measurement.")
    y = pd.to_numeric(_col(data, measurement), errors="coerce")
    if y.isna().any():
        raise ValueError(f"{measurement!r} has missing or non-numeric values.")
    pa = _col(data, part).astype(str)
    op = _col(data, operator).astype(str)
    cells = pd.crosstab(pa, op)
    p, o = cells.shape
    if p < 2 or o < 2:
        raise ValueError(
            "A gage R&R study needs at least 2 parts and 2 operators (10 parts and 3 operators is usual)."
        )
    if cells.to_numpy().min() != cells.to_numpy().max():
        raise ValueError(
            "Every operator must measure every part the same number of times; the counts per part and operator differ."
        )
    r = int(cells.to_numpy()[0, 0])
    if r < 2:
        raise ValueError("Each operator must measure each part at least twice, to see repeatability.")
    tol = None if tolerance is None else positive(tolerance, "tolerance")

    df = pd.DataFrame({"y": y.to_numpy(dtype=float), "p": pa.to_numpy(), "o": op.to_numpy()})
    grand = df["y"].mean()
    mp = df.groupby("p")["y"].mean()
    mo = df.groupby("o")["y"].mean()
    mpo = df.groupby(["p", "o"])["y"].mean()
    ss_p = o * r * float(((mp - grand) ** 2).sum())
    ss_o = p * r * float(((mo - grand) ** 2).sum())
    cell_dev = (
        mpo.to_numpy()
        - mp.reindex(mpo.index.get_level_values(0)).to_numpy()
        - mo.reindex(mpo.index.get_level_values(1)).to_numpy()
        + grand
    )
    ss_po = r * float((cell_dev**2).sum())
    ss_t = float(((df["y"] - grand) ** 2).sum())
    ss_e = ss_t - ss_p - ss_o - ss_po
    df_p, df_o, df_po, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e
    f_po = ms_po / ms_e if ms_e > 0 else np.inf
    p_po = float(stats.f.sf(f_po, df_po, df_e))
    pooled = p_po > interaction_alpha
    if pooled:
        df_e2 = df_po + df_e
        ms_e2 = (ss_po + ss_e) / df_e2
        f_p, f_o = ms_p / ms_e2, ms_o / ms_e2
        anova = pd.DataFrame(
            {
                "source": ["part", "operator", "repeatability", "total"],
                "df": [df_p, df_o, df_e2, p * o * r - 1],
                "ss": [ss_p, ss_o, ss_po + ss_e, ss_t],
                "ms": [ms_p, ms_o, ms_e2, np.nan],
                "F": [f_p, f_o, np.nan, np.nan],
                "p_value": [stats.f.sf(f_p, df_p, df_e2), stats.f.sf(f_o, df_o, df_e2), np.nan, np.nan],
            }
        )
        v_rep = ms_e2
        v_po = 0.0
        v_o = max(0.0, (ms_o - ms_e2) / (p * r))
        v_p = max(0.0, (ms_p - ms_e2) / (o * r))
    else:
        f_p, f_o = ms_p / ms_po, ms_o / ms_po
        anova = pd.DataFrame(
            {
                "source": ["part", "operator", "part x operator", "repeatability", "total"],
                "df": [df_p, df_o, df_po, df_e, p * o * r - 1],
                "ss": [ss_p, ss_o, ss_po, ss_e, ss_t],
                "ms": [ms_p, ms_o, ms_po, ms_e, np.nan],
                "F": [f_p, f_o, f_po, np.nan, np.nan],
                "p_value": [stats.f.sf(f_p, df_p, df_po), stats.f.sf(f_o, df_o, df_po), p_po, np.nan, np.nan],
            }
        )
        v_rep = ms_e
        v_po = max(0.0, (ms_po - ms_e) / r)
        v_o = max(0.0, (ms_o - ms_po) / (p * r))
        v_p = max(0.0, (ms_p - ms_po) / (o * r))
    v_repro = v_o + v_po
    v_grr = v_rep + v_repro
    v_tot = v_grr + v_p
    if v_tot == 0:
        raise ValueError("All measurements are identical, so there is no variation to study.")
    comp_names = [
        "total gage R&R",
        "repeatability",
        "reproducibility",
        "operator",
        "part x operator",
        "part-to-part",
        "total",
    ]
    var = [v_grr, v_rep, v_repro, v_o, v_po, v_p, v_tot]
    comp = pd.DataFrame({"source": comp_names, "variance": var})
    if pooled:
        comp = comp[comp["source"] != "part x operator"].reset_index(drop=True)
    comp["percent_contribution"] = 100 * comp["variance"] / v_tot
    comp["std_dev"] = np.sqrt(comp["variance"])
    comp["study_var"] = study_k * comp["std_dev"]
    comp["percent_study_var"] = 100 * comp["std_dev"] / np.sqrt(v_tot)
    if tol is not None:
        comp["percent_tolerance"] = 100 * comp["study_var"] / tol
    grr_pct = float(100 * np.sqrt(v_grr / v_tot))
    ndc = int(np.floor(np.sqrt(2) * np.sqrt(v_p) / np.sqrt(v_grr))) if v_grr > 0 else 999
    grr_tol = float(100 * study_k * np.sqrt(v_grr) / tol) if tol is not None else None

    lines = [
        M(
            "{p} parts x {o} operators x {r} repeats. Measuring error (gage R&R) is {g}% of the total study variation.",
            "{p} part x {o} operator x {r} ulangan. Kesalahan pengukuran (gage R&R) adalah {g}% dari total variasi studi.",
            p=p,
            o=o,
            r=r,
            g=fmt(grr_pct, 1),
        ),
        M(
            "Repeatability (the gage) is {rep}% and reproducibility (the people) is {rpd}% of the study variation.",
            "Repeatability (alat ukur) {rep}% dan reproducibility (orang) {rpd}% dari variasi studi.",
            rep=fmt(100 * np.sqrt(v_rep / v_tot), 1),
            rpd=fmt(100 * np.sqrt(v_repro / v_tot), 1),
        ),
        M(
            "Number of distinct categories: {ndc} (5 or more means the gage can tell parts apart well).",
            "Jumlah kategori berbeda (ndc): {ndc} (5 atau lebih berarti alat ukur bisa membedakan part dengan baik).",
            ndc=ndc,
        ),
    ]
    if grr_tol is not None:
        lines.append(
            M(
                "Gage R&R uses {t}% of the tolerance.",
                "Gage R&R memakai {t}% dari toleransi.",
                t=fmt(grr_tol, 1),
            )
        )
    lines.append(
        M(
            "The part x operator interaction (p = {pv}) was pooled into repeatability."
            if pooled
            else "The part x operator interaction is kept (p = {pv}): operators measure some parts differently.",
            "Interaksi part x operator (p = {pv}) digabung ke repeatability."
            if pooled
            else "Interaksi part x operator dipertahankan (p = {pv}): operator mengukur beberapa part secara berbeda.",
            pv=fmt(p_po, 3),
        )
    )
    bigger = "repeatability" if v_rep >= v_repro else "reproducibility"
    check = _grr_check(grr_pct, ndc, bigger)
    ids = {
        "source": "sumber",
        "variance": "varians",
        "percent_contribution": "persen_kontribusi",
        "std_dev": "simpangan_baku",
        "study_var": "variasi_studi",
        "percent_study_var": "persen_variasi_studi",
        "percent_tolerance": "persen_toleransi",
    }

    def plot(ax: Any, language: str) -> None:
        show = comp[
            comp["source"].isin(["total gage R&R", "repeatability", "reproducibility", "part-to-part"])
        ]
        ax.bar(show["source"], show["percent_study_var"], color="#1f4e79")
        ax.axhline(10, color="#047857", linestyle="--")
        ax.axhline(30, color="#dc2626", linestyle="--")
        ax.set_ylabel("% variasi studi" if language == "id" else "% study variation")
        ax.set_title("Komponen variasi" if language == "id" else "Components of variation")

    return ops_report(
        method=("Gage R&R study (ANOVA method)", "Studi gage R&R (metode ANOVA)"),
        about=(
            "Checks whether the measuring system is good enough: how much of the variation you see comes from the gage "
            "and the people measuring, rather than from the parts.",
            "Memeriksa apakah sistem pengukuran cukup baik: berapa banyak variasi yang terlihat berasal dari alat ukur "
            "dan orang yang mengukur, bukan dari part.",
        ),
        sections=[
            Section(("Gage R&R", "Gage R&R"), list(lines), table=comp, table_id_columns=ids, digits=4),
            Section(
                ("ANOVA table", "Tabel ANOVA"),
                [],
                table=anova,
                table_id_columns={"source": "sumber"},
                digits=5,
            ),
        ],
        values={
            "grr_percent": grr_pct,
            "grr_tolerance_percent": grr_tol,
            "ndc": ndc,
            "var_repeatability": v_rep,
            "var_reproducibility": v_repro,
            "var_operator": v_o,
            "var_interaction": v_po,
            "var_part": v_p,
            "var_total": v_tot,
            "interaction_pooled": pooled,
            "interaction_p": p_po,
        },
        tables={"anova": anova, "components": comp},
        results=[check],
        plotter=plot,
    )


def _grr_check(pct: float, ndc: int, bigger: str) -> Result:
    if pct < 10:
        verdict = M(
            "Acceptable: gage R&R is {g}% (under 10%).",
            "Dapat diterima: gage R&R {g}% (di bawah 10%).",
            g=fmt(pct, 1),
        )
        problem: bool | None = False
        outcome = "acceptable"
    elif pct <= 30:
        verdict = M(
            "Marginal: gage R&R is {g}% (10% to 30%).",
            "Marginal: gage R&R {g}% (10% sampai 30%).",
            g=fmt(pct, 1),
        )
        problem = None
        outcome = "marginal"
    else:
        verdict = M(
            "Not acceptable: gage R&R is {g}% (over 30%).",
            "Tidak dapat diterima: gage R&R {g}% (di atas 30%).",
            g=fmt(pct, 1),
        )
        problem = True
        outcome = "unacceptable"
    fix = (
        M(
            "Most error comes from the gage itself (repeatability): service, calibrate or replace it, or fix how parts are held.",
            "Sebagian besar kesalahan berasal dari alat ukur (repeatability): servis, kalibrasi atau ganti alat, atau perbaiki cara memegang part.",
        )
        if bigger == "repeatability"
        else M(
            "Most error comes from the people (reproducibility): train the operators and write one clear measuring method.",
            "Sebagian besar kesalahan berasal dari orang (reproducibility): latih operator dan tulis satu cara mengukur yang jelas.",
        )
    )
    return ops_check(
        key="gage_rr",
        name=M("Is the measuring system good enough?", "Apakah sistem pengukuran cukup baik?"),
        checks=M(
            "Gage R&R as a share of the total study variation (AIAG: under 10% good, 10-30% marginal, over 30% not "
            "acceptable) and the number of distinct categories (5 or more).",
            "Gage R&R sebagai bagian dari total variasi studi (AIAG: di bawah 10% baik, 10-30% marginal, di atas 30% "
            "tidak dapat diterima) dan jumlah kategori berbeda (5 atau lebih).",
        ),
        verdict=verdict,
        meaning=M(
            "The gage sees real differences between parts; measurement error is small.",
            "Alat ukur melihat perbedaan nyata antarpart; kesalahan pengukuran kecil.",
        )
        if problem is False
        else M(
            "Part of what looks like process variation is really measuring error, so charts and capability numbers are blurred.",
            "Sebagian dari yang tampak sebagai variasi proses sebenarnya kesalahan pengukuran, sehingga peta kendali dan kapabilitas menjadi kabur.",
        ),
        next_step=M(
            "Use this gage for control charts and capability studies (ndc = {ndc}).",
            "Pakai alat ukur ini untuk peta kendali dan studi kapabilitas (ndc = {ndc}).",
            ndc=ndc,
        )
        if problem is False
        else fix,
        statistic=pct,
        problem=problem,
        statistic_name="% study variation",
        outcome=outcome,
        details={"ndc": ndc},
    )


def gage_linearity(
    data: pd.DataFrame, reference: str, measurement: str, process_variation: float | None = None
) -> OpsReport:
    """Gage bias and linearity study.

    Parts with known reference values, spread across the operating range, are
    each measured several times.

    Parameters
    ----------
    data : DataFrame
        One row per measurement.
    reference, measurement : str
        Columns with the true (reference) value and the measured value.
    process_variation : float, optional
        The process variation (6 sigma), to report linearity and bias as a %.

    Returns
    -------
    OpsReport
        ``tables["bias"]`` (average bias and t-test per reference value) and
        ``values`` with "slope", "intercept", "slope_p" and "average_bias".
        The regression of bias on the reference value matches R's ``lm(bias ~ reference)``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    ref = pd.to_numeric(_col(data, reference), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(_col(data, measurement), errors="coerce").to_numpy(dtype=float)
    if np.isnan(ref).any() or np.isnan(y).any():
        raise ValueError("The reference and measurement columns must be all numbers, with no gaps.")
    if np.unique(ref).size < 2:
        raise ValueError(
            "A linearity study needs parts with at least 2 different reference values (5 is usual)."
        )
    bias = y - ref
    lr = stats.linregress(ref, bias)
    rows = []
    for v in np.unique(ref):
        b = bias[ref == v]
        t_p = float(stats.ttest_1samp(b, 0).pvalue) if b.size > 1 and b.std() > 0 else np.nan
        rows.append({"reference": v, "n": b.size, "average_bias": b.mean(), "p_value": t_p})
    tab = pd.DataFrame(rows)
    avg = float(bias.mean())
    t_all = stats.ttest_1samp(bias, 0)
    pv = None if process_variation is None else positive(process_variation, "process_variation")
    lines = [
        M(
            "Average bias {b} (p = {pb}); bias changes by {s} for each unit of the reference value (p = {ps}).",
            "Rata-rata bias {b} (p = {pb}); bias berubah {s} untuk setiap satuan nilai referensi (p = {ps}).",
            b=fmt(avg, 4),
            pb=fmt(float(t_all.pvalue), 3),
            s=fmt(float(lr.slope), 4),
            ps=fmt(float(lr.pvalue), 3),
        )
    ]
    if pv is not None:
        lines.append(
            M(
                "Linearity is {l}% and bias {b}% of the process variation.",
                "Linearitas {l}% dan bias {b}% dari variasi proses.",
                l=fmt(100 * abs(lr.slope), 2),
                b=fmt(100 * abs(avg) / pv, 2),
            )
        )
    linear_ok = lr.pvalue >= 0.05
    check = ops_check(
        key="gage_linearity",
        name=M(
            "Is the gage equally accurate across its range?",
            "Apakah alat ukur sama akurat di seluruh rentangnya?",
        ),
        checks=M(
            "Whether the bias (measured minus reference) changes with the size of the part (slope of bias on reference).",
            "Apakah bias (hasil ukur dikurangi referensi) berubah mengikuti ukuran part (kemiringan bias terhadap referensi).",
        ),
        verdict=M(
            "Yes, the bias does not change clearly across the range.",
            "Ya, bias tidak berubah secara jelas di sepanjang rentang.",
        )
        if linear_ok
        else M("No, the bias changes across the range.", "Tidak, bias berubah di sepanjang rentang."),
        meaning=M(
            "One correction (or none) works for the whole range.",
            "Satu koreksi (atau tanpa koreksi) berlaku untuk seluruh rentang.",
        )
        if linear_ok
        else M(
            "The gage reads too high at one end and too low at the other.",
            "Alat ukur membaca terlalu tinggi di satu ujung dan terlalu rendah di ujung lain.",
        ),
        next_step=M(
            "Check the average bias: if it is clearly not zero, recalibrate the zero point.",
            "Periksa rata-rata bias: bila jelas tidak nol, kalibrasi ulang titik nol.",
        )
        if linear_ok
        else M(
            "Recalibrate the gage at several points across its range, or use it only in the range where the bias is small.",
            "Kalibrasi ulang alat di beberapa titik di sepanjang rentang, atau pakai hanya di rentang dengan bias kecil.",
        ),
        statistic=float(lr.slope),
        p_value=float(lr.pvalue),
        alpha=0.05,
        problem=not linear_ok,
        statistic_name="slope",
        outcome="linear" if linear_ok else "nonlinear",
    )
    return ops_report(
        method=("Gage bias and linearity study", "Studi bias dan linearitas alat ukur"),
        about=(
            "Checks whether the gage reads the true value on average (bias) and whether that holds for small and large parts alike (linearity).",
            "Memeriksa apakah alat ukur rata-rata membaca nilai sebenarnya (bias) dan apakah itu berlaku untuk part kecil maupun besar (linearitas).",
        ),
        sections=[
            Section(
                ("Bias and linearity", "Bias dan linearitas"),
                list(lines),
                table=tab,
                table_id_columns={"reference": "referensi", "average_bias": "rata_rata_bias"},
                digits=4,
            )
        ],
        values={
            "slope": float(lr.slope),
            "intercept": float(lr.intercept),
            "slope_p": float(lr.pvalue),
            "average_bias": avg,
            "average_bias_p": float(t_all.pvalue),
            "r_squared": float(lr.rvalue**2),
        },
        tables={"bias": tab},
        results=[check],
    )
