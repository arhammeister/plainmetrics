"""Laboratory and calibration statistics (added in 0.5.0).

- :func:`calibration_curve` - straight-line calibration with inverse prediction
  (the concentration of an unknown sample, with its interval), LOD and LOQ.
- :func:`lod_loq` - limits of detection and quantitation from blanks or a calibration line.
- :func:`bland_altman` - agreement between two measuring methods (bias and limits of agreement).
- :func:`deming_regression` and :func:`passing_bablok` - method comparison when both
  methods have measuring error.
- :func:`grubbs` - Grubbs' test for one outlier.
- :func:`recovery` - spike recovery (accuracy) of an analytical method.
- :func:`uncertainty` - measurement uncertainty budget by the GUM law of propagation,
  with an optional Monte Carlo check (GUM Supplement 1).

References: Miller & Miller, *Statistics and Chemometrics for Analytical
Chemistry* (7th ed., 2018); ICH Q2(R2) (2023) for LOD/LOQ; Bland & Altman
(1986, 1999); Linnet (1993) and Cornbleet & Gochman (1979) for Deming
regression; Passing & Bablok (1983); Grubbs (1969); JCGM 100:2008 (GUM) and
JCGM 101:2008. Formulas match R's ``mcr::mcreg`` (Deming with jackknife and
Passing-Bablok point estimates) and ``outliers::grubbs.test`` (two-sided).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, fmt, numbers, ops_check, ops_report, positive, probability
from ._result import Result

__all__ = [
    "calibration_curve",
    "lod_loq",
    "bland_altman",
    "deming_regression",
    "passing_bablok",
    "grubbs",
    "recovery",
    "uncertainty_budget",
]

add_labels({"G": "G", "bias": "bias", "mean recovery %": "rata-rata recovery %"})


def _pair(x: Any, y: Any, nx: str, ny: str, min_size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    a = numbers(x, nx, min_size=min_size)
    b = numbers(y, ny, min_size=min_size)
    if a.size != b.size:
        raise ValueError(f"{nx} and {ny} must have the same number of values ({a.size} and {b.size}).")
    return a, b


# ---------------------------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------------------------


def calibration_curve(
    concentration: Any,
    response: Any,
    unknown: Any = None,
    replicates: int = 1,
    confidence: float = 0.95,
) -> OpsReport:
    """Straight-line calibration y = a + b x, with the concentration of unknown samples.

    Parameters
    ----------
    concentration, response : list
        Standards' known concentrations and their instrument responses.
    unknown : float or list, optional
        Responses of unknown samples. Each gets a concentration and interval.
    replicates : int, default 1
        Number of readings averaged for each unknown (m).
    confidence : float, default 0.95

    Notes
    -----
    Inverse prediction x0 = (y0 - a) / b with standard error
    (s / b) sqrt(1 / m + 1 / n + (y0 - ybar)^2 / (b^2 Sxx)) (Miller & Miller, 2018,
    eq. 5.9). LOD = 3.3 s / b and LOQ = 10 s / b from the residual standard
    deviation s (ICH Q2).
    """
    x, y = _pair(concentration, response, "concentration", "response")
    if np.ptp(x) == 0:
        raise ValueError("The standards need at least 2 different concentrations.")
    n = x.size
    lr = stats.linregress(x, y)
    a, b = float(lr.intercept), float(lr.slope)
    if b == 0:
        raise ValueError("The response does not change with concentration (slope 0).")
    resid = y - (a + b * x)
    s = float(np.sqrt((resid**2).sum() / (n - 2))) if n > 2 else float("nan")
    sxx = float(((x - x.mean()) ** 2).sum())
    conf = probability(confidence, "confidence")
    t = float(stats.t.ppf(1 - (1 - conf) / 2, n - 2)) if n > 2 else float("nan")
    m = int(positive(replicates, "replicates"))
    rows = []
    if unknown is not None:
        for y0 in np.atleast_1d(numbers(unknown, "unknown")):
            x0 = (y0 - a) / b
            se = abs(s / b) * np.sqrt(1 / m + 1 / n + (y0 - y.mean()) ** 2 / (b**2 * sxx))
            rows.append(
                {
                    "response": y0,
                    "concentration": x0,
                    "se": se,
                    "ci_low": x0 - t * se,
                    "ci_high": x0 + t * se,
                    "outside_range": not (x.min() <= x0 <= x.max()),
                }
            )
    tab = pd.DataFrame(
        rows, columns=["response", "concentration", "se", "ci_low", "ci_high", "outside_range"]
    )
    lod, loq = 3.3 * s / abs(b), 10 * s / abs(b)
    r2 = float(lr.rvalue**2)
    lines = [
        M(
            "Calibration line: response = {a} + {b} x concentration (R-squared {r2}, {n} standards).",
            "Garis kalibrasi: respons = {a} + {b} x konsentrasi (R-kuadrat {r2}, {n} standar).",
            a=fmt(a, 5),
            b=fmt(b, 5),
            r2=fmt(r2, 5),
            n=n,
        ),
        M(
            "Limit of detection {lod} and limit of quantitation {loq} (3.3 and 10 times the residual standard deviation over the slope).",
            "Batas deteksi {lod} dan batas kuantitasi {loq} (3,3 dan 10 kali simpangan baku residual dibagi kemiringan).",
            lod=fmt(lod, 4),
            loq=fmt(loq, 4),
        ),
    ]
    if len(tab):
        lines.append(
            M(
                "First unknown: concentration {c} ({p}% interval {l} to {u}).",
                "Sampel pertama: konsentrasi {c} (selang {p}% {l} sampai {u}).",
                c=fmt(float(tab["concentration"].iloc[0]), 4),
                p=fmt(100 * conf, 0),
                l=fmt(float(tab["ci_low"].iloc[0]), 4),
                u=fmt(float(tab["ci_high"].iloc[0]), 4),
            )
        )
        if tab["outside_range"].any():
            lines.append(
                M(
                    "Some unknowns fall outside the range of the standards: dilute them or add standards; do not extrapolate.",
                    "Sebagian sampel berada di luar rentang standar: encerkan atau tambah standar; jangan mengekstrapolasi.",
                )
            )
    results: list[Result] = []
    if n >= 4:
        results.append(_linearity_check(x, resid))

    def plot(ax: Any, language: str) -> None:
        ax.plot(x, y, "o", color="#1f4e79")
        g = np.linspace(x.min(), x.max(), 50)
        ax.plot(g, a + b * g, color="#b45309")
        ax.set_xlabel("Konsentrasi" if language == "id" else "Concentration")
        ax.set_ylabel("Respons" if language == "id" else "Response")
        ax.set_title("Kurva kalibrasi" if language == "id" else "Calibration curve")

    return ops_report(
        method=("Calibration curve", "Kurva kalibrasi"),
        about=(
            "Fits the straight line from standards and reads the concentration of unknown samples from it.",
            "Membuat garis lurus dari standar lalu membaca konsentrasi sampel yang tidak diketahui darinya.",
        ),
        sections=[
            Section(
                ("Calibration", "Kalibrasi"),
                list(lines),
                table=tab if len(tab) else None,
                table_id_columns={
                    "response": "respons",
                    "concentration": "konsentrasi",
                    "ci_low": "sk_bawah",
                    "ci_high": "sk_atas",
                    "outside_range": "di_luar_rentang",
                },
                digits=5,
            )
        ],
        values={
            "intercept": a,
            "slope": b,
            "r_squared": r2,
            "residual_sd": s,
            "lod": lod,
            "loq": loq,
            "unknowns": tab["concentration"].tolist(),
        },
        tables={"unknowns": tab},
        results=results,
        plotter=plot,
    )


def _linearity_check(x: np.ndarray, resid: np.ndarray) -> Result:
    """Is a straight line enough? Compare with a quadratic term (F test)."""
    X1 = np.column_stack([np.ones_like(x), x])
    y = resid + 0.0
    X2 = np.column_stack([X1, (x - x.mean()) ** 2])
    rss1 = float(((y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]) ** 2).sum())
    rss2 = float(((y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]) ** 2).sum())
    df2 = x.size - 3
    f = (rss1 - rss2) / (rss2 / df2) if rss2 > 0 else 0.0
    p = float(stats.f.sf(f, 1, df2))
    ok = p >= 0.05
    return ops_check(
        key="calibration_linearity",
        name=M("Is the calibration a straight line?", "Apakah kalibrasi berupa garis lurus?"),
        checks=M(
            "Whether adding a curve (a squared term) fits the standards clearly better.",
            "Apakah menambah lengkungan (suku kuadrat) jelas lebih cocok dengan standar.",
        ),
        verdict=M("Yes, a straight line is enough.", "Ya, garis lurus sudah cukup.")
        if ok
        else M("No, the response curves.", "Tidak, respons melengkung."),
        meaning=M(
            "The linear calibration can be trusted in this range.",
            "Kalibrasi linear dapat dipercaya di rentang ini.",
        )
        if ok
        else M(
            "A straight line gives biased results, mostly at the ends of the range.",
            "Garis lurus memberi hasil bias, terutama di ujung rentang.",
        ),
        next_step=M("Use the line.", "Gunakan garis ini.")
        if ok
        else M(
            "Narrow the range of standards, or fit a quadratic calibration.",
            "Persempit rentang standar, atau gunakan kalibrasi kuadratik.",
        ),
        statistic=f,
        p_value=p,
        alpha=0.05,
        problem=not ok,
        statistic_name="F",
        outcome="linear" if ok else "curved",
    )


def lod_loq(
    blanks: Any = None,
    concentration: Any = None,
    response: Any = None,
    k_lod: float = 3.0,
    k_loq: float = 10.0,
) -> OpsReport:
    """Limit of detection (LOD) and limit of quantitation (LOQ).

    From blanks (in concentration units): LOD = mean + 3 sd, LOQ = mean + 10 sd.
    From a calibration line: LOD = 3.3 s / slope, LOQ = 10 s / slope (ICH Q2), where
    s is the residual standard deviation.
    """
    if blanks is not None:
        b = numbers(blanks, "blanks", min_size=3)
        mu, sd = float(b.mean()), float(b.std(ddof=1))
        lod, loq = mu + positive(k_lod, "k_lod") * sd, mu + positive(k_loq, "k_loq") * sd
        how = M(
            "from {n} blank measurements (mean {m}, standard deviation {s})",
            "dari {n} pengukuran blanko (rata-rata {m}, simpangan baku {s})",
            n=b.size,
            m=fmt(mu, 4),
            s=fmt(sd, 4),
        )
    elif concentration is not None and response is not None:
        cal = calibration_curve(concentration, response)
        lod, loq = cal.values["lod"], cal.values["loq"]
        how = M(
            "from the calibration line (residual standard deviation over the slope)",
            "dari garis kalibrasi (simpangan baku residual dibagi kemiringan)",
        )
    else:
        raise ValueError("Give blanks=[...], or concentration=[...] and response=[...] from a calibration.")
    lines = [
        M(
            "LOD {lod} and LOQ {loq}, {how}.",
            "LOD {lod} dan LOQ {loq}, {how}.",
            lod=fmt(lod, 4),
            loq=fmt(loq, 4),
            how=how,
        ),
        M(
            "Report results below the LOD as 'not detected', and between LOD and LOQ as 'detected, not quantified'.",
            "Laporkan hasil di bawah LOD sebagai 'tidak terdeteksi', dan antara LOD dan LOQ sebagai 'terdeteksi, tidak terkuantifikasi'.",
        ),
    ]
    return ops_report(
        method=("Limits of detection and quantitation", "Batas deteksi dan kuantitasi"),
        about=(
            "The smallest amount a method can detect and the smallest it can measure reliably.",
            "Jumlah terkecil yang dapat dideteksi metode dan jumlah terkecil yang dapat diukur dengan andal.",
        ),
        sections=[Section(("Limits", "Batas"), list(lines))],
        values={"lod": lod, "loq": loq},
    )


# ---------------------------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------------------------


def bland_altman(
    method1: Any, method2: Any, limit: float | None = None, confidence: float = 0.95
) -> OpsReport:
    """Bland-Altman agreement between two methods that measure the same thing.

    Parameters
    ----------
    method1, method2 : list
        Paired measurements of the same samples.
    limit : float, optional
        The largest difference that would still be acceptable in practice.

    Notes
    -----
    Bias = mean(method1 - method2); limits of agreement bias +/- 1.96 sd; their
    standard errors sqrt(3 sd^2 / n) and the bias's sd / sqrt(n) (Bland & Altman,
    1986, 1999). Proportional bias: regression of the differences on the means.
    """
    a, b = _pair(method1, method2, "method1", "method2")
    d = a - b
    mean = (a + b) / 2
    n = d.size
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    z = 1.959964
    lo, hi = bias - z * sd, bias + z * sd
    conf = probability(confidence, "confidence")
    t = float(stats.t.ppf(1 - (1 - conf) / 2, n - 1))
    se_b, se_l = sd / np.sqrt(n), np.sqrt(3 * sd**2 / n)
    tt = stats.ttest_1samp(d, 0)
    lr = stats.linregress(mean, d)
    tab = pd.DataFrame(
        {
            "measure": ["bias", "lower limit", "upper limit"],
            "value": [bias, lo, hi],
            "ci_low": [bias - t * se_b, lo - t * se_l, hi - t * se_l],
            "ci_high": [bias + t * se_b, lo + t * se_l, hi + t * se_l],
        }
    )
    lines = [
        M(
            "On average method 1 reads {b} {hl} than method 2 (p = {p}). 95% of differences lie between {lo} and {hi}.",
            "Rata-rata metode 1 membaca {b} {hl} dari metode 2 (p = {p}). 95% selisih berada antara {lo} dan {hi}.",
            b=fmt(abs(bias), 4),
            hl=M("higher", "lebih tinggi") if bias >= 0 else M("lower", "lebih rendah"),
            p=fmt(float(tt.pvalue), 3),
            lo=fmt(lo, 4),
            hi=fmt(hi, 4),
        ),
        M(
            "Differences {change} with the size of the measurement (slope {s}, p = {p}).",
            "Selisih {change} mengikuti besarnya pengukuran (kemiringan {s}, p = {p}).",
            change=M("change", "berubah")
            if lr.pvalue < 0.05
            else M("do not change clearly", "tidak berubah secara jelas"),
            s=fmt(float(lr.slope), 4),
            p=fmt(float(lr.pvalue), 3),
        ),
    ]
    results: list[Result] = []
    if limit is not None:
        lim = positive(limit, "limit")
        ok = max(abs(lo), abs(hi)) <= lim
        results.append(
            ops_check(
                key="bland_altman",
                name=M("Do the two methods agree well enough?", "Apakah kedua metode cukup sesuai?"),
                checks=M(
                    "Whether the limits of agreement stay within +/-{l}.",
                    "Apakah batas kesesuaian tetap dalam +/-{l}.",
                    l=fmt(lim, 4),
                ),
                verdict=M("Yes.", "Ya.")
                if ok
                else M("No, the limits go beyond +/-{l}.", "Tidak, batasnya melewati +/-{l}.", l=fmt(lim, 4)),
                meaning=M("The methods can replace each other.", "Kedua metode dapat saling menggantikan.")
                if ok
                else M(
                    "For some samples the methods differ more than is acceptable.",
                    "Untuk sebagian sampel, perbedaan metode melebihi batas yang dapat diterima.",
                ),
                next_step=M("Use either method.", "Gunakan salah satu metode.")
                if ok
                else M(
                    "Do not swap the methods; find the cause (bias or noise) first.",
                    "Jangan menukar metode; cari penyebabnya (bias atau derau) lebih dulu.",
                ),
                statistic=max(abs(lo), abs(hi)),
                problem=not ok,
                statistic_name="bias",
                outcome="agree" if ok else "disagree",
            )
        )

    def plot(ax: Any, language: str) -> None:
        ax.plot(mean, d, "o", color="#1f4e79")
        for v, ls in ((bias, "-"), (lo, "--"), (hi, "--")):
            ax.axhline(v, color="#b45309", linestyle=ls)
        ax.set_xlabel("Rata-rata dua metode" if language == "id" else "Mean of the two methods")
        ax.set_ylabel("Selisih" if language == "id" else "Difference")
        ax.set_title("Plot Bland-Altman" if language == "id" else "Bland-Altman plot")

    return ops_report(
        method=("Bland-Altman agreement", "Kesesuaian Bland-Altman"),
        about=(
            "Shows how far apart two measuring methods can be for the same sample.",
            "Menunjukkan seberapa jauh dua metode pengukuran bisa berbeda untuk sampel yang sama.",
        ),
        sections=[
            Section(
                ("Agreement", "Kesesuaian"),
                list(lines),
                table=tab,
                table_id_columns={"measure": "ukuran", "value": "nilai"},
                digits=4,
            )
        ],
        values={
            "bias": bias,
            "sd": sd,
            "lower": lo,
            "upper": hi,
            "bias_p": float(tt.pvalue),
            "proportional_slope": float(lr.slope),
            "proportional_p": float(lr.pvalue),
        },
        tables={"agreement": tab},
        results=results,
        plotter=plot,
    )


def _deming_fit(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, float]:
    mx, my = x.mean(), y.mean()
    sxx = float(((x - mx) ** 2).sum())
    syy = float(((y - my) ** 2).sum())
    sxy = float(((x - mx) * (y - my)).sum())
    if sxy == 0:
        raise ValueError("The two methods are not related (covariance 0).")
    b = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    return float(my - b * mx), float(b)


def _comparison_report(
    method: tuple[str, str],
    about: tuple[str, str],
    a: float,
    b: float,
    ci_a: tuple[float, float],
    ci_b: tuple[float, float],
    extra: dict[str, Any],
) -> OpsReport:
    same_slope = ci_b[0] <= 1 <= ci_b[1]
    same_int = ci_a[0] <= 0 <= ci_a[1]
    tab = pd.DataFrame(
        {
            "term": ["intercept", "slope"],
            "estimate": [a, b],
            "ci_low": [ci_a[0], ci_b[0]],
            "ci_high": [ci_a[1], ci_b[1]],
        }
    )
    lines = [
        M("Method 2 = {a} + {b} x method 1.", "Metode 2 = {a} + {b} x metode 1.", a=fmt(a, 4), b=fmt(b, 4)),
        M(
            "Slope interval {l} to {u}: {txt}.",
            "Selang kemiringan {l} sampai {u}: {txt}.",
            l=fmt(ci_b[0], 4),
            u=fmt(ci_b[1], 4),
            txt=M("contains 1, no proportional difference", "memuat 1, tidak ada perbedaan proporsional")
            if same_slope
            else M("excludes 1, a proportional difference", "tidak memuat 1, ada perbedaan proporsional"),
        ),
        M(
            "Intercept interval {l} to {u}: {txt}.",
            "Selang intersep {l} sampai {u}: {txt}.",
            l=fmt(ci_a[0], 4),
            u=fmt(ci_a[1], 4),
            txt=M("contains 0, no constant difference", "memuat 0, tidak ada perbedaan konstan")
            if same_int
            else M("excludes 0, a constant difference", "tidak memuat 0, ada perbedaan konstan"),
        ),
    ]
    ok = same_slope and same_int
    check = ops_check(
        key="method_comparison",
        name=M("Do the two methods give the same results?", "Apakah kedua metode memberi hasil yang sama?"),
        checks=M(
            "Whether the slope interval contains 1 and the intercept interval contains 0.",
            "Apakah selang kemiringan memuat 1 dan selang intersep memuat 0.",
        ),
        verdict=M(
            "Yes, no constant or proportional difference.",
            "Ya, tidak ada perbedaan konstan maupun proporsional.",
        )
        if ok
        else M("No, the methods differ.", "Tidak, kedua metode berbeda."),
        meaning=M(
            "The methods are interchangeable within the measured range.",
            "Kedua metode dapat saling menggantikan dalam rentang yang diukur.",
        )
        if ok
        else M(
            "One method reads systematically higher or lower, by a constant or a proportion.",
            "Satu metode membaca lebih tinggi atau lebih rendah secara sistematis, secara konstan atau proporsional.",
        ),
        next_step=M(
            "Also look at the scatter with pm.bland_altman(...).",
            "Lihat juga sebarannya dengan pm.bland_altman(...).",
        )
        if ok
        else M(
            "Correct with the fitted line, or recalibrate one method.",
            "Koreksi dengan garis ini, atau kalibrasi ulang salah satu metode.",
        ),
        statistic=b,
        problem=not ok,
        statistic_name="slope",
        outcome="same" if ok else "different",
    )
    return ops_report(
        method=method,
        about=about,
        sections=[
            Section(
                ("Method comparison", "Perbandingan metode"),
                list(lines),
                table=tab,
                table_id_columns={"term": "suku", "estimate": "estimasi"},
                digits=4,
            )
        ],
        values={"intercept": a, "slope": b, "intercept_ci": ci_a, "slope_ci": ci_b, **extra},
        tables={"coefficients": tab},
        results=[check],
    )


def deming_regression(
    method1: Any, method2: Any, error_ratio: float = 1.0, confidence: float = 0.95
) -> OpsReport:
    """Deming regression for comparing two methods that both have measuring error.

    Parameters
    ----------
    error_ratio : float, default 1
        Ratio of the error variances, var(method 2 error) / var(method 1 error).
        1 gives orthogonal regression.

    Notes
    -----
    Slope b = (Syy - l Sxx + sqrt((Syy - l Sxx)^2 + 4 l Sxy^2)) / (2 Sxy) with
    l = error_ratio; intervals from the jackknife (Linnet, 1993), as
    ``mcr::mcreg(method.reg = "Deming", method.ci = "jackknife")``.
    """
    x, y = _pair(method1, method2, "method1", "method2")
    lam = positive(error_ratio, "error_ratio")
    a, b = _deming_fit(x, y, lam)
    n = x.size
    jack = np.array([_deming_fit(np.delete(x, i), np.delete(y, i), lam) for i in range(n)])
    pseudo = n * np.array([a, b]) - (n - 1) * jack
    est = pseudo.mean(axis=0)
    se = pseudo.std(axis=0, ddof=1) / np.sqrt(n)
    t = float(stats.t.ppf(1 - (1 - probability(confidence, "confidence")) / 2, n - 1))
    ci_a = (a - t * float(se[0]), a + t * float(se[0]))
    ci_b = (b - t * float(se[1]), b + t * float(se[1]))
    return _comparison_report(
        ("Deming regression", "Regresi Deming"),
        (
            "Compares two methods when both have measuring error (ordinary regression assumes only one does).",
            "Membandingkan dua metode bila keduanya memiliki kesalahan ukur (regresi biasa menganggap hanya satu).",
        ),
        a,
        b,
        ci_a,
        ci_b,
        {"se_intercept": float(se[0]), "se_slope": float(se[1]), "jackknife_estimates": est.tolist()},
    )


def passing_bablok(method1: Any, method2: Any, confidence: float = 0.95) -> OpsReport:
    """Passing-Bablok regression: a robust, rank-based method comparison (Passing & Bablok, 1983).

    The slope is the shifted median of all pairwise slopes; the intercept is the
    median of y - b x; the slope interval uses the ranks
    (N -/+ z sqrt(n (n - 1) (2n + 5) / 18)) / 2.
    """
    x, y = _pair(method1, method2, "method1", "method2")
    n = x.size
    if n > 5000:
        raise ValueError("Passing-Bablok compares every pair; use at most 5,000 samples.")
    i, j = np.triu_indices(n, 1)
    dx, dy = x[j] - x[i], y[j] - y[i]
    keep = ~((dx == 0) & (dy == 0))
    dx, dy = dx[keep], dy[keep]
    with np.errstate(divide="ignore"):
        s = np.where(dx == 0, np.sign(dy) * np.inf, dy / np.where(dx == 0, 1, dx))
    s = s[s != -1]
    s = np.sort(s)
    N = s.size
    if N < 2:
        raise ValueError("Too few distinct pairs to compute Passing-Bablok regression.")
    K = int((s < -1).sum())
    b = float(s[(N + 1) // 2 + K - 1]) if N % 2 else float(0.5 * (s[N // 2 + K - 1] + s[N // 2 + K]))
    z = float(stats.norm.isf((1 - probability(confidence, "confidence")) / 2))
    C = z * np.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    M1 = int(np.round((N - C) / 2))
    M2 = N - M1 + 1
    lo_b = float(s[max(M1 + K - 1, 0)])
    hi_b = float(s[min(M2 + K - 1, N - 1)])
    a = float(np.median(y - b * x))
    ci_a = (float(np.median(y - hi_b * x)), float(np.median(y - lo_b * x)))
    tau = stats.kendalltau(x, y)
    rep = _comparison_report(
        ("Passing-Bablok regression", "Regresi Passing-Bablok"),
        (
            "A method comparison that is not thrown off by outliers and makes no assumption about the error distribution.",
            "Perbandingan metode yang tidak terganggu pencilan dan tanpa asumsi distribusi kesalahan.",
        ),
        a,
        b,
        ci_a,
        (lo_b, hi_b),
        {"kendall_tau": float(tau.statistic), "kendall_p": float(tau.pvalue)},
    )
    if tau.pvalue >= 0.05:
        rep.sections[0].lines.append(
            M(
                "The two methods are not clearly correlated (Kendall p = {p}); Passing-Bablok needs a clear positive relation.",
                "Kedua metode tidak jelas berkorelasi (Kendall p = {p}); Passing-Bablok membutuhkan hubungan positif yang jelas.",
                p=fmt(float(tau.pvalue), 3),
            )
        )
    return rep


# ---------------------------------------------------------------------------------------------
# Outliers, recovery and uncertainty
# ---------------------------------------------------------------------------------------------


def grubbs(values: Any, alpha: float = 0.05) -> OpsReport:
    """Grubbs' test: is the most extreme value an outlier? (normal data, one outlier at a time)

    Notes
    -----
    G = max |x - mean| / sd. Two-sided p-value min(1, 2n P(T > t)) with
    t = sqrt(n (n - 2) G^2 / ((n - 1)^2 - n G^2)) on n - 2 degrees of freedom,
    as ``outliers::grubbs.test(x, two.sided = TRUE)``; critical value
    (n - 1) / sqrt(n) sqrt(t^2 / (n - 2 + t^2)) with t at alpha / (2n) (Grubbs, 1969).
    """
    x = numbers(values, "values", min_size=3)
    n = x.size
    sd = float(x.std(ddof=1))
    if sd == 0:
        raise ValueError("All values are the same; there is nothing to test.")
    dev = np.abs(x - x.mean())
    k = int(np.argmax(dev))
    G = float(dev[k] / sd)
    inner = (n - 1) ** 2 - n * G**2
    t_stat = np.sqrt(n * (n - 2) * G**2 / inner) if inner > 0 else np.inf
    p = float(min(1.0, 2 * n * stats.t.sf(t_stat, n - 2))) if n > 2 else 1.0
    a = probability(alpha, "alpha")
    tc = float(stats.t.isf(a / (2 * n), n - 2))
    gcrit = (n - 1) / np.sqrt(n) * np.sqrt(tc**2 / (n - 2 + tc**2))
    out = p < a
    check = ops_check(
        key="grubbs",
        name=M("Is the most extreme value an outlier?", "Apakah nilai paling ekstrem adalah pencilan?"),
        checks=M(
            "Grubbs' test on the value {v} (G = {g}, critical {c}).",
            "Uji Grubbs pada nilai {v} (G = {g}, kritis {c}).",
            v=fmt(float(x[k]), 4),
            g=fmt(G, 3),
            c=fmt(gcrit, 3),
        ),
        verdict=M("Yes, {v} is an outlier.", "Ya, {v} adalah pencilan.", v=fmt(float(x[k]), 4))
        if out
        else M("No clear outlier.", "Tidak ada pencilan yang jelas."),
        meaning=M(
            "This value is too far from the others to be ordinary scatter.",
            "Nilai ini terlalu jauh dari yang lain untuk dianggap sebaran biasa.",
        )
        if out
        else M(
            "The extreme value fits the scatter of the rest.",
            "Nilai ekstrem itu masih sesuai dengan sebaran data lain.",
        ),
        next_step=M(
            "Check the lab record for a mistake before removing it; never remove a value only because the test says so.",
            "Periksa catatan lab untuk mencari kesalahan sebelum membuangnya; jangan membuang nilai hanya karena hasil uji.",
        )
        if out
        else M("Keep all values.", "Pertahankan semua nilai."),
        statistic=G,
        p_value=p,
        alpha=a,
        problem=out,
        statistic_name="G",
        outcome="outlier" if out else "no_outlier",
    )
    return ops_report(
        method=("Grubbs' outlier test", "Uji pencilan Grubbs"),
        about=(
            "Tests whether the most extreme value is too far from the rest.",
            "Menguji apakah nilai paling ekstrem terlalu jauh dari yang lain.",
        ),
        sections=[
            Section(
                ("Outlier", "Pencilan"),
                [
                    M(
                        "Most extreme value: {v} (position {i}).",
                        "Nilai paling ekstrem: {v} (posisi {i}).",
                        v=fmt(float(x[k]), 4),
                        i=k + 1,
                    )
                ],
            )
        ],
        values={"G": G, "p_value": p, "critical_G": float(gcrit), "suspect": float(x[k]), "position": k + 1},
        results=[check],
    )


def recovery(
    measured: Any,
    spiked: Any,
    base: Any = 0.0,
    low: float = 80.0,
    high: float = 120.0,
    confidence: float = 0.95,
) -> OpsReport:
    """Spike recovery: how much of a known added amount the method finds.

    Recovery % = (measured - base) / spiked x 100 for each sample; the mean with
    its t interval is compared with the acceptance range (80-120% by default;
    AOAC (2016) Appendix F gives ranges by concentration level).
    """
    m = numbers(measured, "measured", min_size=2)
    s = np.broadcast_to(numbers(spiked, "spiked", strictly_positive=True), m.shape)
    b = np.broadcast_to(numbers(base, "base"), m.shape)
    r = (m - b) / s * 100
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    t = float(stats.t.ppf(1 - (1 - probability(confidence, "confidence")) / 2, r.size - 1))
    lo, hi = mean - t * sd / np.sqrt(r.size), mean + t * sd / np.sqrt(r.size)
    ok = low <= mean <= high
    check = ops_check(
        key="recovery",
        name=M("Is the recovery acceptable?", "Apakah recovery dapat diterima?"),
        checks=M(
            "Whether mean recovery lies in {l}-{h}%.",
            "Apakah rata-rata recovery berada di {l}-{h}%.",
            l=fmt(low, 0),
            h=fmt(high, 0),
        ),
        verdict=M("Yes, mean recovery {r}%.", "Ya, rata-rata recovery {r}%.", r=fmt(mean, 1))
        if ok
        else M("No, mean recovery {r}%.", "Tidak, rata-rata recovery {r}%.", r=fmt(mean, 1)),
        meaning=M(
            "The method finds the added amount accurately.",
            "Metode menemukan jumlah yang ditambahkan dengan akurat.",
        )
        if ok
        else M(
            "The method loses or overcounts part of the analyte.",
            "Metode kehilangan atau menghitung lebih sebagian analit.",
        ),
        next_step=M("Report the recovery with the validation.", "Laporkan recovery bersama validasi.")
        if ok
        else M(
            "Look for losses in extraction or interference from the sample matrix.",
            "Cari kehilangan saat ekstraksi atau gangguan dari matriks sampel.",
        ),
        statistic=mean,
        problem=not ok,
        statistic_name="mean recovery %",
        outcome="acceptable" if ok else "not_acceptable",
    )
    return ops_report(
        method=("Spike recovery", "Uji perolehan kembali (recovery)"),
        about=(
            "Checks accuracy by adding a known amount and seeing how much the method finds.",
            "Memeriksa akurasi dengan menambahkan jumlah yang diketahui lalu melihat berapa yang ditemukan metode.",
        ),
        sections=[
            Section(
                ("Recovery", "Recovery"),
                [
                    M(
                        "Mean recovery {r}% ({c}% CI {l} to {u}), RSD {rsd}%.",
                        "Rata-rata recovery {r}% (SK {c}% {l} sampai {u}), RSD {rsd}%.",
                        r=fmt(mean, 2),
                        c=fmt(100 * confidence, 0),
                        l=fmt(lo, 2),
                        u=fmt(hi, 2),
                        rsd=fmt(100 * sd / mean if mean else float("nan"), 2),
                    )
                ],
            )
        ],
        values={
            "mean_recovery": mean,
            "ci": (lo, hi),
            "recoveries": r.tolist(),
            "rsd": 100 * sd / mean if mean else float("nan"),
        },
        results=[check],
    )


def uncertainty_budget(
    model: Callable[..., Any],
    values: Mapping[str, float],
    uncertainties: Mapping[str, float],
    coverage_k: float = 2.0,
    monte_carlo: int = 0,
    seed: int | None = 12345,
) -> OpsReport:
    """Measurement uncertainty budget by the GUM law of propagation of uncertainty.

    For uncertain inputs given as distributions, sampling designs and sensitivity indices,
    see :func:`plainmetrics.propagate` and :func:`plainmetrics.sobol_indices`.

    Parameters
    ----------
    model : function
        The measurement equation, for example ``lambda m, v: m / v`` for a concentration.
    values : dict
        Best estimate of each input.
    uncertainties : dict
        Standard uncertainty of each input (inputs left out have none).
    coverage_k : float, default 2
        Coverage factor for the expanded uncertainty (about 95%).
    monte_carlo : int, default 0
        If above 0, also propagate by that many Monte Carlo draws with normal
        inputs (GUM Supplement 1) as a check.

    Notes
    -----
    u_c^2 = sum (c_i u_i)^2 with sensitivity coefficients c_i = df/dx_i taken
    by central differences (inputs assumed independent; JCGM 100:2008, eq. 10).
    """
    if not callable(model):
        raise TypeError("model must be the measurement equation as a function.")
    vals = {str(k): float(v) for k, v in values.items()}
    for k in uncertainties:
        if str(k) not in vals:
            raise ValueError(f"Input {k!r} has an uncertainty but no value.")
    y0 = float(model(**vals))
    rows = []
    for k, v in vals.items():
        u = positive(uncertainties.get(k, 0.0), f"uncertainty of {k}", allow_zero=True)
        h = max(abs(v), 1.0) * 1e-6
        up, dn = dict(vals), dict(vals)
        up[k], dn[k] = v + h, v - h
        c = (float(model(**up)) - float(model(**dn))) / (2 * h)
        rows.append(
            {"input": k, "value": v, "standard_uncertainty": u, "sensitivity": c, "contribution": abs(c) * u}
        )
    tab = pd.DataFrame(rows)
    uc = float(np.sqrt((tab["contribution"] ** 2).sum()))
    tab["share_of_variance"] = tab["contribution"] ** 2 / uc**2 if uc > 0 else 0.0
    tab = tab.sort_values("share_of_variance", ascending=False).reset_index(drop=True)
    k_ = positive(coverage_k, "coverage_k")
    lines = [
        M(
            "Result {y} with combined standard uncertainty {u}; expanded uncertainty U = {U} (k = {k}).",
            "Hasil {y} dengan ketidakpastian baku gabungan {u}; ketidakpastian diperluas U = {U} (k = {k}).",
            y=fmt(y0, 6),
            u=fmt(uc, 6),
            U=fmt(k_ * uc, 6),
            k=fmt(k_, 2),
        ),
        M(
            "Biggest contributor: {i} ({p}% of the variance). Improving it shrinks the uncertainty most.",
            "Penyumbang terbesar: {i} ({p}% dari varians). Memperbaikinya paling mengecilkan ketidakpastian.",
            i=str(tab["input"].iloc[0]),
            p=fmt(100 * float(tab["share_of_variance"].iloc[0]), 1),
        ),
    ]
    mc_u = None
    if monte_carlo:
        from .simulation import monte_carlo as mc

        rep = mc(
            model,
            {k: ("normal", v, float(uncertainties.get(k, 0.0))) for k, v in vals.items()},
            n=int(monte_carlo),
            seed=seed,
        )
        mc_u = float(rep.values["sd"])
        lines.append(
            M(
                "Monte Carlo check ({n} draws): standard uncertainty {u}{warn}.",
                "Pemeriksaan Monte Carlo ({n} sampel): ketidakpastian baku {u}{warn}.",
                n=f"{int(monte_carlo):,}",
                u=fmt(mc_u, 6),
                warn=M(
                    " - clearly different, so the model is too curved for the simple formula",
                    " - jelas berbeda, jadi model terlalu melengkung untuk rumus sederhana",
                )
                if uc > 0 and abs(mc_u - uc) / uc > 0.1
                else "",
            )
        )
    return ops_report(
        method=("Measurement uncertainty (GUM)", "Ketidakpastian pengukuran (GUM)"),
        about=(
            "Combines the uncertainty of every input into the uncertainty of the result, and shows which input matters most.",
            "Menggabungkan ketidakpastian setiap input menjadi ketidakpastian hasil, dan menunjukkan input mana yang paling berpengaruh.",
        ),
        sections=[
            Section(
                ("Uncertainty budget", "Anggaran ketidakpastian"),
                list(lines),
                table=tab,
                table_id_columns={
                    "input": "input",
                    "value": "nilai",
                    "standard_uncertainty": "ketidakpastian_baku",
                    "sensitivity": "koef_sensitivitas",
                    "contribution": "kontribusi",
                    "share_of_variance": "porsi_varians",
                },
                digits=6,
            )
        ],
        values={
            "result": y0,
            "combined_uncertainty": uc,
            "expanded_uncertainty": k_ * uc,
            "monte_carlo_uncertainty": mc_u,
        },
        tables={"budget": tab},
    )
