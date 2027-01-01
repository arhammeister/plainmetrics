"""Fatigue: S-N curves, rainflow counting and Miner's rule (added in 0.5.0).

For mechanical, civil (bridges, offshore), aerospace and materials engineers:

- :func:`sn_curve`: Basquin S-N line fitted to test results (log cycles on log stress,
  as ASTM E739), with life at any stress and the fatigue strength at 10^6/10^7 cycles;
- :func:`rainflow`: counts stress cycles in a load history (ASTM E1049 rainflow);
- :func:`miner`: Palmgren-Miner cumulative damage and remaining life.

Weibull analysis of strength or life uses the reliability module of the engineering
part (``pm.weibull``). Rainflow counts match the ``rainflow`` Python package and the
ASTM E1049-85 worked example; the S-N fit matches R's ``lm(log10(N) ~ log10(S))``.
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
    problem,
    same_length,
)

__all__ = ["SNCurve", "miner", "rainflow", "sn_curve"]


class SNCurve:
    """A fitted Basquin line: log10(N) = c + m log10(S), with its standard errors."""

    def __init__(
        self, c: float, m: float, cov: np.ndarray, s2: float, df: int, xbar: float, sxx: float, n: int
    ) -> None:
        self.c, self.m, self.cov, self.s2, self.df = c, m, cov, s2, df
        self.xbar, self.sxx, self.n = xbar, sxx, n

    def life(self, stress: Any) -> np.ndarray:
        """Median cycles to failure at each stress amplitude."""
        s = numbers(stress, "stress", positive=True, drop_missing=False)
        return np.asarray(10 ** (self.c + self.m * np.log10(s)))

    def strength(self, cycles: float) -> float:
        """Stress amplitude that gives median life ``cycles``."""
        return float(10 ** ((np.log10(positive_number(cycles, "cycles")) - self.c) / self.m))

    def life_band(self, stress: float, level: float = 0.95) -> tuple[float, float]:
        """Prediction range for the life of one new specimen at ``stress``."""
        x = np.log10(positive_number(stress, "stress"))
        se = np.sqrt(self.s2 * (1 + 1 / self.n + (x - self.xbar) ** 2 / self.sxx))
        t = float(stats.t.ppf(0.5 + level / 2, self.df))
        mid = self.c + self.m * x
        return float(10 ** (mid - t * se)), float(10 ** (mid + t * se))


def sn_curve(stress: Any, cycles: Any, runout: Any = None, level: float = 0.95) -> FieldReport:
    """Fit a Basquin S-N curve, S = A N^b, to fatigue test results.

    Parameters
    ----------
    stress : array-like
        Stress amplitude (or range) of each test, above 0 (MPa, ksi...).
    cycles : array-like
        Cycles to failure of each test.
    runout : array-like of bool, optional
        True for tests stopped without failure (run-outs). They are left out of
        the fit (a censored fit moves to 0.6.0) and listed.
    level : float, default 0.95
        Coverage of the prediction range.

    Returns
    -------
    FieldReport
        ``.values``: ``A``, ``b`` (Basquin exponent), ``slope_k`` (= -1/b, the
        S-N slope used in design codes), ``strength_1e6``, ``strength_1e7``;
        ``.fitted`` is an :class:`SNCurve` with ``.life(stress)``.
    """
    s = numbers(stress, "stress", positive=True, drop_missing=False)
    n = numbers(cycles, "cycles", positive=True, drop_missing=False)
    same_length(stress=s, cycles=n)
    ro = np.zeros(s.size, bool) if runout is None else np.asarray(runout, dtype=bool)
    if ro.size != s.size:
        raise problem(
            "runout must have one True/False per test.", "runout harus berisi satu True/False per pengujian."
        )
    x, y = np.log10(s[~ro]), np.log10(n[~ro])
    if x.size < 3 or np.ptp(x) == 0:
        raise problem(
            "An S-N curve needs at least 3 failed tests at two or more stress levels.",
            "Kurva S-N memerlukan paling sedikit 3 pengujian gagal pada dua atau lebih tingkat tegangan.",
        )
    fit = stats.linregress(x, y)
    k = x.size
    resid = y - (fit.intercept + fit.slope * x)
    s2 = float(np.sum(resid**2) / (k - 2)) if k > 2 else float("nan")
    sxx = float(np.sum((x - x.mean()) ** 2))
    cov = s2 * np.array([[1 / k + x.mean() ** 2 / sxx, -x.mean() / sxx], [-x.mean() / sxx, 1 / sxx]])
    curve = SNCurve(float(fit.intercept), float(fit.slope), cov, s2, k - 2, float(x.mean()), sxx, k)
    if curve.m >= 0:
        raise problem(
            "Life does not fall as stress rises in these data; check that stress and cycles are not swapped.",
            "Umur tidak turun saat tegangan naik pada data ini; periksa apakah tegangan dan siklus tertukar.",
        )
    b = 1 / curve.m
    a_coef = 10 ** (-curve.c / curve.m)
    s6, s7 = curve.strength(1e6), curve.strength(1e7)
    params = pd.DataFrame(
        {"estimate": [curve.c, curve.m], "se": np.sqrt(np.diag(cov))},
        index=["intercept (log10 N)", "slope (log10 N per log10 S)"],
    )

    def draw(ax: Any, **_: Any) -> None:
        ax.loglog(n[~ro], s[~ro], "o", label="failed")
        if ro.any():
            ax.loglog(n[ro], s[ro], ">", label="run-out")
        ss = np.geomspace(s.min() * 0.8, s.max() * 1.2, 50)
        ax.loglog(curve.life(ss), ss, "-", label="Basquin fit")
        ax.set_xlabel("Cycles to failure")
        ax.set_ylabel("Stress amplitude")
        ax.legend()

    lines = [
        line(
            "S = {a} x N^{b}: each tenfold increase in life lowers the allowed stress by a factor of {f}.",
            "S = {a} x N^{b}: setiap kenaikan umur sepuluh kali menurunkan tegangan izin dengan faktor {f}.",
            a=fmt(a_coef),
            b=fmt(b),
            f=fmt(10 ** (-b), 2),
        ),
        line(
            "S-N slope k = {k} (design codes often use 3 for welded steel). Fatigue strength: {s6} at 1 million cycles, {s7} at 10 million.",
            "Kemiringan S-N k = {k} (kode desain sering memakai 3 untuk baja las). Kekuatan lelah: {s6} pada 1 juta siklus, {s7} pada 10 juta.",
            k=fmt(-1 / b, 2),
            s6=fmt(s6),
            s7=fmt(s7),
        ),
        line(
            "Scatter of log life: standard deviation {sd}. Design curves usually sit two standard deviations below the median line.",
            "Sebaran log umur: simpangan baku {sd}. Kurva desain biasanya dua simpangan baku di bawah garis median.",
            sd=fmt(float(np.sqrt(s2))),
        ),
    ]
    if ro.any():
        lines.append(
            line(
                "{r} run-out(s) were left out of the fit, so the curve is slightly conservative at low stress.",
                "{r} run-out tidak dipakai dalam pemasangan, sehingga kurva sedikit konservatif pada tegangan rendah.",
                r=int(ro.sum()),
            )
        )
    return make_report(
        ("S-N curve (Basquin)", "Kurva S-N (Basquin)"),
        (
            "Fits a straight line through stress and life on log-log paper, so you can read the life at any stress.",
            "Memasang garis lurus melalui tegangan dan umur pada skala log-log, sehingga umur pada tegangan berapa pun dapat dibaca.",
        ),
        [Section(("The curve", "Kurva"), lines, params)],
        values={
            "A": float(a_coef),
            "b": float(b),
            "slope_k": float(-1 / b),
            "strength_1e6": s6,
            "strength_1e7": s7,
            "sd_log_life": float(np.sqrt(s2)),
            "r_squared": float(fit.rvalue**2),
        },
        tables={"parameters": params},
        fitted=curve,
        plotter=draw,
    )


def _turning_points(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    keep = d != 0
    x2 = np.concatenate([[x[0]], x[1:][keep]])
    if x2.size < 3:
        return x2
    d2 = np.diff(x2)
    turn = np.nonzero(np.sign(d2[1:]) != np.sign(d2[:-1]))[0] + 1
    return np.concatenate([[x2[0]], x2[turn], [x2[-1]]])


def _rainflow_cycles(x: np.ndarray) -> list[tuple[float, float, float]]:
    """(range, mean, count) per ASTM E1049-85 section 5.4.4 (three-point method)."""
    out: list[tuple[float, float, float]] = []
    stack: list[float] = []
    for p in _turning_points(x):
        stack.append(float(p))
        while len(stack) >= 3:
            xr = abs(stack[-1] - stack[-2])
            yr = abs(stack[-2] - stack[-3])
            if xr < yr:
                break
            if len(stack) == 3:
                out.append((yr, (stack[-2] + stack[-3]) / 2, 0.5))
                stack.pop(0)
            else:
                out.append((yr, (stack[-2] + stack[-3]) / 2, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for i in range(len(stack) - 1):
        out.append((abs(stack[i + 1] - stack[i]), (stack[i + 1] + stack[i]) / 2, 0.5))
    return out


def rainflow(history: Any, bins: int | None = None) -> FieldReport:
    """Rainflow counting (ASTM E1049): turn an irregular load or stress history into counted cycles.

    Parameters
    ----------
    history : array-like
        Load, stress or strain readings in time order.
    bins : int, optional
        Group the cycles into this many equal range classes (a histogram for
        :func:`miner`). By default every distinct range is listed.

    Returns
    -------
    FieldReport
        ``.tables["cycles"]``: range, mean and count (0.5 for half cycles) of
        every cycle; ``.tables["histogram"]`` with ``bins``. Use the ranges (or
        half of them, as amplitudes) with :func:`miner`.
    """
    x = numbers(history, "history", min_n=3, drop_missing=False)
    cyc = pd.DataFrame(_rainflow_cycles(x), columns=["range", "mean", "count"])
    cyc = cyc[cyc["range"] > 0].reset_index(drop=True)
    if cyc.empty:
        raise problem(
            "The history has no ups and downs, so there are no cycles.",
            "Riwayat beban tidak naik turun, sehingga tidak ada siklus.",
        )
    summary = (
        cyc.groupby("range", as_index=False)["count"]
        .sum()
        .sort_values("range", ascending=False, ignore_index=True)
    )
    tables = {"cycles": cyc, "by_range": summary}
    if bins is not None:
        nb = int(bins)
        if nb < 1:
            raise problem("bins must be at least 1.", "bins harus paling sedikit 1.")
        edges = np.linspace(0, float(cyc["range"].max()), nb + 1)
        idx = np.clip(np.digitize(cyc["range"], edges[1:-1], right=True), 0, nb - 1)
        hist = pd.DataFrame(
            {
                "range_from": edges[:-1],
                "range_to": edges[1:],
                "range_mid": (edges[:-1] + edges[1:]) / 2,
                "count": np.bincount(idx, weights=cyc["count"], minlength=nb),
            }
        )
        tables["histogram"] = hist
    total = float(cyc["count"].sum())
    big = summary.iloc[0]

    def draw(ax: Any, **_: Any) -> None:
        ax.bar(summary["range"].astype(str), summary["count"]) if len(summary) <= 30 else ax.hist(
            cyc["range"], weights=cyc["count"], bins=30
        )
        ax.set_xlabel("Cycle range")
        ax.set_ylabel("Count")

    return make_report(
        ("Rainflow cycle counting", "Penghitungan siklus rainflow"),
        (
            "Pairs the peaks and valleys of a load history into closed cycles, the way fatigue damage builds up.",
            "Memasangkan puncak dan lembah riwayat beban menjadi siklus tertutup, sesuai cara kerusakan lelah terbentuk.",
        ),
        [
            Section(
                ("Cycles", "Siklus"),
                [
                    line(
                        "{c} cycles counted (half cycles count as 0.5). The largest range is {r}, seen {k} time(s).",
                        "{c} siklus terhitung (setengah siklus dihitung 0,5). Rentang terbesar adalah {r}, terjadi {k} kali.",
                        c=fmt(total, 1),
                        r=fmt(float(big["range"])),
                        k=fmt(float(big["count"]), 1),
                    ),
                    line(
                        "Large ranges do most of the damage. Next, add up the damage with pm.miner(ranges, counts, curve).",
                        "Rentang besar menyebabkan sebagian besar kerusakan. Berikutnya, jumlahkan kerusakan dengan pm.miner(rentang, jumlah, kurva).",
                    ),
                ],
                summary.head(15),
            )
        ],
        values={"n_cycles": total, "max_range": float(cyc["range"].max())},
        tables=tables,
        plotter=draw,
    )


def miner(stress: Any, counts: Any, curve: Any, repeats_per_year: float | None = None) -> FieldReport:
    """Palmgren-Miner rule: add up the fatigue damage D = sum(n_i / N_i).

    Parameters
    ----------
    stress : array-like
        Stress amplitude of each block (for example from :func:`rainflow`; use the
        same measure, amplitude or range, as the S-N curve).
    counts : array-like
        Number of cycles at each stress in one load history (one "block").
    curve : FieldReport from :func:`sn_curve`, SNCurve, or (A, b)
        The S-N curve: life N = (S / A)^(1/b).
    repeats_per_year : float, optional
        How many times the load history happens in a year, to give a life in years.

    Returns
    -------
    FieldReport
        ``.values``: ``damage`` per block, ``blocks_to_failure`` (1 / D) and
        ``years`` (with ``repeats_per_year``). Failure is expected when D reaches 1;
        many codes use 0.5 or less for safety.
    """
    s = numbers(stress, "stress", positive=True, drop_missing=False)
    c = numbers(counts, "counts", nonnegative=True, drop_missing=False)
    same_length(stress=s, counts=c)
    if isinstance(curve, FieldReport) and isinstance(curve.fitted, SNCurve):
        life = curve.fitted.life(s)
    elif isinstance(curve, SNCurve):
        life = curve.life(s)
    elif isinstance(curve, (tuple, list)) and len(curve) == 2:
        a_coef, b = float(curve[0]), float(curve[1])
        if a_coef <= 0 or b >= 0:
            raise problem(
                "Give the S-N curve as (A, b) with A above 0 and b below 0.",
                "Berikan kurva S-N sebagai (A, b) dengan A di atas 0 dan b di bawah 0.",
            )
        life = (s / a_coef) ** (1 / b)
    else:
        raise problem(
            "curve must be the result of pm.sn_curve or a pair (A, b) for S = A N^b.",
            "curve harus hasil pm.sn_curve atau pasangan (A, b) untuk S = A N^b.",
        )
    dmg = c / life
    table = pd.DataFrame({"stress": s, "cycles": c, "life": life, "damage": dmg})
    table["share"] = table["damage"] / table["damage"].sum() if table["damage"].sum() > 0 else 0.0
    d = float(dmg.sum())
    blocks = 1 / d if d > 0 else float("inf")
    values: dict[str, Any] = {"damage": d, "blocks_to_failure": blocks}
    lines = [
        line(
            "Damage per load history D = {d}; failure is expected after about {b} repeats (when D reaches 1).",
            "Kerusakan per riwayat beban D = {d}; kegagalan diperkirakan setelah sekitar {b} pengulangan (saat D mencapai 1).",
            d=fmt(d),
            b=fmt(blocks, 0),
        ),
        line(
            "The highest stress level gives {pct}% of the damage.",
            "Tingkat tegangan tertinggi memberi {pct}% kerusakan.",
            pct=fmt(100 * float(table.loc[table["stress"].idxmax(), "share"]), 0),
        ),
    ]
    if repeats_per_year is not None:
        yrs = blocks / positive_number(repeats_per_year, "repeats_per_year")
        values["years"] = yrs
        lines.append(
            line("That is about {y} years of service.", "Itu sekitar {y} tahun pemakaian.", y=fmt(yrs, 1))
        )
    lines.append(
        line(
            "Miner's rule ignores the order of loads; real lives often scatter between D = 0.3 and 3. Use a damage limit below 1 for design.",
            "Aturan Miner mengabaikan urutan beban; umur nyata sering tersebar antara D = 0,3 dan 3. Pakai batas kerusakan di bawah 1 untuk desain.",
        )
    )
    return make_report(
        ("Cumulative fatigue damage (Miner's rule)", "Kerusakan lelah kumulatif (aturan Miner)"),
        (
            "Adds up the share of life used by each stress level to estimate when fatigue failure will happen.",
            "Menjumlahkan bagian umur yang terpakai oleh setiap tingkat tegangan untuk memperkirakan kapan kegagalan lelah terjadi.",
        ),
        [Section(("Damage", "Kerusakan"), lines, table)],
        values=values,
        tables={"damage": table},
    )
