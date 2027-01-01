"""Extreme values: floods, storms, peak loads and record temperatures (added in 0.5.0).

Built once and shared by the civil, environmental, hydrology, mechanical, space and
geoscience modules:

- :func:`fit_gev`, :func:`fit_gumbel`: the largest value of each year (or each block);
- :func:`fit_gpd`: every value above a high threshold ("peaks over threshold");
- :func:`return_levels`: how big the 10-, 50- or 100-year event is, with a range;
- :func:`flood_frequency`: one call from annual peak flows to a design-flood table
  (GEV, Gumbel or log-Pearson type III);
- :func:`idf_curves`: rainfall intensity-duration-frequency curves;
- :func:`plotting_positions`, :func:`mean_excess`, :func:`gumbel_frequency_factor`.

Every fit is maximum likelihood and matches R's ``evd::fgev`` and ``evd::fpot``
(estimates and standard errors); the Port Pirie sea levels reproduce Coles (2001),
*An Introduction to Statistical Modeling of Extreme Values*, Example 3.4.1.
Ranges are normal-approximation (delta method) intervals, as in Coles (2001) §3.3.3.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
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
    probability,
    problem,
)

__all__ = [
    "ExtremeFit",
    "fit_gev",
    "fit_gpd",
    "fit_gumbel",
    "flood_frequency",
    "gumbel_frequency_factor",
    "idf_curves",
    "mean_excess",
    "plotting_positions",
    "return_levels",
]

_XI0 = 1e-8
DEFAULT_PERIODS = (2, 5, 10, 25, 50, 100)


@dataclass
class ExtremeFit:
    """A fitted extreme-value distribution (the ``.fitted`` object of the reports).

    Attributes
    ----------
    kind : {"gev", "gumbel", "gpd"}
    params : dict
        ``loc``, ``scale``, ``shape`` (GEV/Gumbel) or ``threshold``, ``scale``, ``shape`` (GPD).
    cov : ndarray
        Covariance of the estimated parameters (loc/scale/shape order, or scale/shape for GPD).
    n : int
        Number of values used in the fit.
    loglik : float
    rate : float
        GPD only: share of all values above the threshold.
    per_year : float
        GPD only: values per year (or block), to turn a share into years.
    n_total : int
        GPD only: all values, above and below the threshold.
    """

    kind: str
    params: dict[str, float]
    cov: np.ndarray
    n: int
    loglik: float
    rate: float = 1.0
    per_year: float = 1.0
    n_total: int = 0


# --------------------------------------------------------------------------------------------------
# Likelihoods
# --------------------------------------------------------------------------------------------------


def _gev_nll(theta: np.ndarray, x: np.ndarray) -> float:
    mu, sigma, xi = float(theta[0]), float(theta[1]), float(theta[2])
    if sigma <= 0:
        return np.inf
    z = (x - mu) / sigma
    if abs(xi) < _XI0:
        return float(x.size * np.log(sigma) + np.sum(z) + np.sum(np.exp(-z)))
    t = 1 + xi * z
    if np.any(t <= 0):
        return np.inf
    return float(x.size * np.log(sigma) + (1 + 1 / xi) * np.sum(np.log(t)) + np.sum(t ** (-1 / xi)))


def _gumbel_nll(theta: np.ndarray, x: np.ndarray) -> float:
    return _gev_nll(np.array([theta[0], theta[1], 0.0]), x)


def _gpd_nll(theta: np.ndarray, y: np.ndarray) -> float:
    sigma, xi = float(theta[0]), float(theta[1])
    if sigma <= 0:
        return np.inf
    if abs(xi) < _XI0:
        return float(y.size * np.log(sigma) + np.sum(y) / sigma)
    t = 1 + xi * y / sigma
    if np.any(t <= 0):
        return np.inf
    return float(y.size * np.log(sigma) + (1 + 1 / xi) * np.sum(np.log(t)))


def _hessian(f: Any, theta: np.ndarray) -> np.ndarray:
    """Numerical Hessian by central differences with steps scaled to each parameter."""
    k = theta.size
    h = 1e-4 * np.maximum(np.abs(theta), 1e-2)
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h[i]
            ej[j] = h[j]
            v = (f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej) + f(theta - ei - ej)) / (
                4 * h[i] * h[j]
            )
            out[i, j] = out[j, i] = v
    return out


def _minimise(f: Any, start: np.ndarray) -> np.ndarray:
    res = optimize.minimize(
        f, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000}
    )
    res2 = optimize.minimize(f, res.x, method="BFGS", options={"gtol": 1e-9})
    best = res2.x if np.isfinite(res2.fun) and res2.fun <= res.fun else res.x
    return np.asarray(best, dtype=float)


def _cov(f: Any, theta: np.ndarray) -> np.ndarray:
    hess = _hessian(f, theta)
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov = np.full_like(hess, np.nan)
    if np.any(np.diag(cov) < 0):
        cov = np.full_like(hess, np.nan)
    return cov


def _gev_fit(x: np.ndarray, gumbel: bool) -> ExtremeFit:
    sd = float(np.std(x, ddof=1))
    if sd == 0:
        raise problem(
            "All the values are the same, so no extreme-value curve can be fitted.",
            "Semua nilai sama, sehingga kurva nilai ekstrem tidak dapat dipasang.",
        )
    scale0 = sd * np.sqrt(6) / np.pi
    loc0 = float(np.mean(x)) - 0.5772156649 * scale0
    if gumbel:

        def f2(t: np.ndarray) -> float:
            return _gumbel_nll(t, x)

        theta = _minimise(f2, np.array([loc0, scale0]))
        cov = _cov(f2, theta)
        return ExtremeFit(
            "gumbel", {"loc": theta[0], "scale": theta[1], "shape": 0.0}, cov, x.size, -f2(theta)
        )

    def f3(t: np.ndarray) -> float:
        return _gev_nll(t, x)

    starts = [np.array([loc0, scale0, s]) for s in (0.1, -0.1, 0.01)]
    fits = [_minimise(f3, s) for s in starts]
    theta = min(fits, key=f3)
    cov = _cov(f3, theta)
    return ExtremeFit("gev", {"loc": theta[0], "scale": theta[1], "shape": theta[2]}, cov, x.size, -f3(theta))


# --------------------------------------------------------------------------------------------------
# Return levels
# --------------------------------------------------------------------------------------------------


def _return_level(fit: ExtremeFit, period: float, rate_uncertainty: bool = True) -> tuple[float, float]:
    """Return level and its standard error (delta method)."""
    p = fit.params
    if fit.kind in ("gev", "gumbel"):
        y = -np.log(1 - 1 / period)
        mu, sigma, xi = p["loc"], p["scale"], p["shape"]
        if fit.kind == "gumbel" or abs(xi) < _XI0:
            z = mu - sigma * np.log(y)
            grad = np.array([1.0, -np.log(y)]) if fit.kind == "gumbel" else np.array([1.0, -np.log(y), 0.0])
        else:
            z = mu - sigma / xi * (1 - y ** (-xi))
            grad = np.array(
                [
                    1.0,
                    -(1 - y ** (-xi)) / xi,
                    sigma / xi**2 * (1 - y ** (-xi)) - sigma / xi * y ** (-xi) * np.log(y),
                ]
            )
        var = float(grad @ fit.cov @ grad)
        return float(z), float(np.sqrt(var)) if var >= 0 else float("nan")
    # GPD (Coles 2001, eq. 4.13-4.15): m = number of values in `period` years.
    u, sigma, xi, zeta = p["threshold"], p["scale"], p["shape"], fit.rate
    m = period * fit.per_year
    if abs(xi) < _XI0:
        z = u + sigma * np.log(m * zeta)
        d_sigma, d_xi = np.log(m * zeta), 0.0
        d_zeta = sigma / zeta
    else:
        z = u + sigma / xi * ((m * zeta) ** xi - 1)
        d_sigma = ((m * zeta) ** xi - 1) / xi
        d_xi = -sigma / xi**2 * ((m * zeta) ** xi - 1) + sigma / xi * (m * zeta) ** xi * np.log(m * zeta)
        d_zeta = sigma * m**xi * zeta ** (xi - 1)
    cov = np.zeros((3, 3))
    cov[1:, 1:] = fit.cov
    if rate_uncertainty:
        cov[0, 0] = zeta * (1 - zeta) / max(fit.n_total, 1)
    grad = np.array([d_zeta, d_sigma, d_xi])
    var = float(grad @ cov @ grad)
    return float(z), float(np.sqrt(var)) if var >= 0 else float("nan")


def _level_table(
    fit: ExtremeFit, periods: Sequence[float], level: float, rate_uncertainty: bool = True
) -> pd.DataFrame:
    zcrit = float(stats.norm.ppf(0.5 + level / 2))
    rows = []
    for t in periods:
        z, se = _return_level(fit, float(t), rate_uncertainty)
        rows.append(
            {
                "return_period": float(t),
                "chance_per_year": 1 / float(t),
                "level": z,
                "se": se,
                "lower": z - zcrit * se,
                "upper": z + zcrit * se,
            }
        )
    return pd.DataFrame(rows)


def _check_periods(periods: Sequence[float] | float) -> list[float]:
    vals = [float(periods)] if isinstance(periods, (int, float)) else [float(t) for t in periods]
    if not vals or any(not np.isfinite(t) or t <= 1 for t in vals):
        raise problem(
            "Return periods must be numbers above 1 (in years), for example (10, 50, 100).",
            "Periode ulang harus berupa angka di atas 1 (dalam tahun), misalnya (10, 50, 100).",
        )
    return vals


# --------------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------------

_KIND = {
    "gev": ("Generalised extreme value (GEV) fit", "Pemasangan distribusi nilai ekstrem umum (GEV)"),
    "gumbel": ("Gumbel (extreme value type I) fit", "Pemasangan distribusi Gumbel (nilai ekstrem tipe I)"),
    "gpd": (
        "Peaks over threshold (generalised Pareto) fit",
        "Puncak di atas ambang (distribusi Pareto umum)",
    ),
}


def _shape_lines(fit: ExtremeFit) -> list[Any]:
    xi = fit.params["shape"]
    se = float(np.sqrt(fit.cov[-1, -1])) if fit.kind != "gumbel" else 0.0
    if fit.kind == "gumbel":
        return [
            line(
                "The Gumbel curve assumes the tail is neither capped nor extra heavy (shape = 0).",
                "Kurva Gumbel menganggap ekor distribusi tidak terbatas dan tidak terlalu berat (bentuk = 0).",
            )
        ]
    out = [
        line(
            "Shape = {xi} (standard error {se}).",
            "Bentuk = {xi} (galat baku {se}).",
            xi=fmt(xi),
            se=fmt(se),
        )
    ]
    if np.isfinite(se) and abs(xi) < 1.96 * se:
        out.append(
            line(
                "The shape is close enough to 0 that a simpler Gumbel curve would also fit; compare both.",
                "Bentuknya cukup dekat dengan 0 sehingga kurva Gumbel yang lebih sederhana juga cocok; bandingkan keduanya.",
            )
        )
    elif xi > 0:
        out.append(
            line(
                "The shape is above 0: a heavy tail. Very large events are more likely than a bell curve suggests.",
                "Bentuk di atas 0: ekor berat. Kejadian sangat besar lebih mungkin terjadi daripada perkiraan kurva lonceng.",
            )
        )
    else:
        out.append(
            line(
                "The shape is below 0: the tail has an upper limit, near {cap}.",
                "Bentuk di bawah 0: ekor memiliki batas atas, sekitar {cap}.",
                cap=fmt(_upper_limit(fit)),
            )
        )
    return out


def _upper_limit(fit: ExtremeFit) -> float:
    p = fit.params
    if fit.kind == "gpd":
        return p["threshold"] - p["scale"] / p["shape"]
    return p["loc"] - p["scale"] / p["shape"]


def _cdf(fit: ExtremeFit, x: np.ndarray) -> np.ndarray:
    p = fit.params
    if fit.kind == "gpd":
        return np.asarray(stats.genpareto.cdf(x, c=p["shape"], loc=p["threshold"], scale=p["scale"]))
    return np.asarray(stats.genextreme.cdf(x, c=-p["shape"], loc=p["loc"], scale=p["scale"]))


def _fit_check(fit: ExtremeFit, x: np.ndarray) -> Any:
    """Anderson-Darling style check of the fit, as a probability-plot correlation."""
    from ._methods_core import bi_result

    xs = np.sort(x)
    probs = (np.arange(1, xs.size + 1) - 0.44) / (xs.size + 0.12)  # Gringorten
    fitted = _cdf(fit, xs)
    r = float(np.corrcoef(probs, fitted)[0, 1])
    ks = stats.kstest(xs, lambda v: _cdf(fit, np.asarray(v)))
    bad = bool(ks.pvalue < 0.05)
    return bi_result(
        key="extreme_fit_check",
        outcome="problem" if bad else "ok",
        test=("How well the curve fits", "Seberapa cocok kurvanya"),
        checks=(
            "Whether the fitted curve follows the data, by the largest gap between them (Kolmogorov-Smirnov).",
            "Apakah kurva mengikuti data, dari selisih terbesar antara keduanya (Kolmogorov-Smirnov).",
        ),
        verdict=(
            ("The curve does not follow the data well.", "Kurva kurang mengikuti data.")
            if bad
            else ("The curve follows the data well.", "Kurva mengikuti data dengan baik.")
        ),
        meaning=(
            (
                "Design values read from this curve may be off. The p-value is only a rough guide, because the curve was fitted to the same data.",
                "Nilai rancangan dari kurva ini bisa meleset. Nilai p hanya panduan kasar, karena kurva dipasang pada data yang sama.",
            )
            if bad
            else (
                "No sign that the curve is wrong for these values. The p-value is only a rough guide, because the curve was fitted to the same data.",
                "Tidak ada tanda kurva keliru untuk nilai-nilai ini. Nilai p hanya panduan kasar, karena kurva dipasang pada data yang sama.",
            )
        ),
        next_step=(
            (
                "Plot it with .plot(), try another curve, and check for a change over time (pm.mann_kendall).",
                "Gambarkan dengan .plot(), coba kurva lain, dan periksa perubahan dari waktu ke waktu (pm.mann_kendall).",
            )
            if bad
            else (
                "Look at the picture with .plot() before you use the design values.",
                "Lihat gambarnya dengan .plot() sebelum memakai nilai rancangan.",
            )
        ),
        problem=bad,
        statistic=float(ks.statistic),
        p_value=float(ks.pvalue),
        alpha=0.05,
        statistic_name="D",
        details={"probability_plot_r": r},
    )


def _plot_fit(fit: ExtremeFit, x: np.ndarray, table: pd.DataFrame) -> Any:
    def draw(ax: Any, **_: Any) -> None:
        xs = np.sort(x)
        if fit.kind == "gpd":
            n_tot = max(fit.n_total, xs.size)
            emp = (np.arange(1, xs.size + 1) - 0.44) / (xs.size + 0.12)
            years = 1 / ((1 - emp) * xs.size / n_tot * fit.per_year)
        else:
            emp = (np.arange(1, xs.size + 1) - 0.44) / (xs.size + 0.12)
            years = 1 / (1 - emp)
        ax.semilogx(years, xs, "o", label="data")
        ax.semilogx(table["return_period"], table["level"], "-", label="fitted")
        ax.fill_between(table["return_period"], table["lower"], table["upper"], alpha=0.2, label="95% range")
        ax.set_xlabel("Return period (years)")
        ax.set_ylabel("Level")
        ax.legend()

    return draw


def _report(
    fit: ExtremeFit,
    x: np.ndarray,
    periods: Sequence[float],
    level: float,
    unit: str,
    rate_uncertainty: bool = True,
) -> FieldReport:
    table = _level_table(fit, periods, level, rate_uncertainty)
    dense = _level_table(
        fit, np.unique(np.geomspace(1.01, max(max(periods), 100) * 2, 60)).tolist(), level, rate_uncertainty
    )
    u = f" {unit}" if unit else ""
    p = fit.params
    names = {"gev": ["loc", "scale", "shape"], "gumbel": ["loc", "scale"], "gpd": ["scale", "shape"]}[
        fit.kind
    ]
    ses = np.sqrt(np.diag(fit.cov))
    ptab = pd.DataFrame({"estimate": [p[k] for k in names], "se": list(ses)}, index=names)
    pct = int(round(level * 100))
    lines = []
    for _, row in table.iterrows():
        lines.append(
            line(
                "{T}-year event (a {chance}% chance in any year): {z}{u} (likely between {lo} and {hi}).",
                "Kejadian {T} tahunan (peluang {chance}% per tahun): {z}{u} (kemungkinan antara {lo} dan {hi}).",
                T=fmt(row["return_period"], 0),
                chance=fmt(100 * row["chance_per_year"], 1),
                z=fmt(row["level"]),
                u=u,
                lo=fmt(row["lower"]),
                hi=fmt(row["upper"]),
            )
        )
    if fit.kind == "gpd":
        about = (
            "Uses every value above a high threshold, so it learns from more storms than one per year.",
            "Memakai setiap nilai di atas ambang tinggi, sehingga belajar dari lebih banyak kejadian daripada satu per tahun.",
        )
        first = line(
            "{k} of {n} values ({pct}%) are above the threshold {u0}; they are used to fit the curve.",
            "{k} dari {n} nilai ({pct}%) berada di atas ambang {u0}; nilai-nilai ini dipakai untuk memasang kurva.",
            k=fit.n,
            n=fit.n_total,
            pct=fmt(100 * fit.rate, 1),
            u0=fmt(p["threshold"]),
        )
    else:
        about = (
            "Fits a curve to the largest value of each year, then reads off how big a rare event can be.",
            "Memasang kurva pada nilai terbesar setiap tahun, lalu membaca seberapa besar kejadian langka.",
        )
        first = line(
            "{n} yearly maxima were used. A longer record gives narrower ranges.",
            "{n} nilai maksimum tahunan dipakai. Catatan yang lebih panjang memberi rentang yang lebih sempit.",
            n=fit.n,
        )
    sections = [
        Section(("What was fitted", "Apa yang dipasang"), [first, *_shape_lines(fit)], ptab),
        Section(
            ("Design values", "Nilai rancangan"),
            [
                *lines,
                line(
                    "The ranges are {pct}% intervals. Beyond about twice the record length they are guesses: say so in your report.",
                    "Rentang adalah interval {pct}%. Di luar sekitar dua kali panjang catatan, nilainya hanya dugaan: sebutkan hal ini dalam laporan.",
                    pct=pct,
                ),
            ],
            table,
        ),
        Section(
            ("What to do next", "Langkah berikutnya"),
            [
                line(
                    "Look at .plot(): the dots should follow the line. Use the upper end of the range for safety-critical designs.",
                    "Lihat .plot(): titik-titik harus mengikuti garis. Pakai batas atas rentang untuk rancangan yang menyangkut keselamatan.",
                )
            ],
        ),
    ]
    values: dict[str, Any] = {k: p[k] for k in p}
    values.update({"n": fit.n, "loglik": fit.loglik})
    for _, row in table.iterrows():
        values[f"level_{fmt(row['return_period'], 0)}"] = float(row["level"])
    data = x if fit.kind != "gpd" else x[x > p["threshold"]]
    return make_report(
        _KIND[fit.kind],
        about,
        sections,
        values=values,
        tables={"parameters": ptab, "return_levels": table},
        results=[_fit_check(fit, data)],
        fitted=fit,
        plotter=_plot_fit(fit, data, dense),
    )


# --------------------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------------------


def fit_gev(
    maxima: Any,
    return_periods: Sequence[float] = DEFAULT_PERIODS,
    level: float = 0.95,
    unit: str = "",
) -> FieldReport:
    """Fit a generalised extreme value (GEV) curve to yearly (or block) maxima.

    Parameters
    ----------
    maxima : array-like
        The largest value of each year, for example the highest flood flow or the
        hottest day. At least 10 values; 30 or more is better.
    return_periods : sequence of float, default (2, 5, 10, 25, 50, 100)
        Years for the design-value table.
    level : float, default 0.95
        Coverage of the ranges.
    unit : str, optional
        Unit shown in the sentences, for example ``"m3/s"``.

    Returns
    -------
    FieldReport
        ``.values`` has ``loc``, ``scale``, ``shape`` and ``level_<T>``;
        ``.tables["return_levels"]`` has the design values with ranges.

    Notes
    -----
    Maximum likelihood with standard errors from the observed information, as
    R's ``evd::fgev``. The shape uses the climate/hydrology sign (above 0 = heavy
    tail), which is minus SciPy's ``c``.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> rep = pm.fit_gev(annual_peaks, unit="m3/s")       # doctest: +SKIP
    >>> rep.values["level_100"]                            # doctest: +SKIP
    """
    x = numbers(maxima, "maxima", min_n=10)
    level = probability(level, "level")
    periods = _check_periods(return_periods)
    return _report(_gev_fit(x, gumbel=False), x, periods, level, unit)


def fit_gumbel(
    maxima: Any,
    return_periods: Sequence[float] = DEFAULT_PERIODS,
    level: float = 0.95,
    unit: str = "",
) -> FieldReport:
    """Fit a Gumbel (extreme value type I) curve to yearly maxima, by maximum likelihood.

    The Gumbel curve is the GEV with shape fixed at 0. It is common in hydrology
    and wind engineering. Same parameters and output as :func:`fit_gev`; matches
    ``evd::fgev(x, shape = 0)``.
    """
    x = numbers(maxima, "maxima", min_n=5)
    level = probability(level, "level")
    periods = _check_periods(return_periods)
    return _report(_gev_fit(x, gumbel=True), x, periods, level, unit)


def fit_gpd(
    values: Any,
    threshold: float,
    per_year: float = 365.25,
    return_periods: Sequence[float] = DEFAULT_PERIODS,
    level: float = 0.95,
    unit: str = "",
    rate_uncertainty: bool = True,
) -> FieldReport:
    """Peaks over threshold: fit a generalised Pareto curve to every value above ``threshold``.

    Parameters
    ----------
    values : array-like
        All the measurements, for example every daily rainfall total. Keep peaks
        apart in time (one per storm) so they are roughly independent.
    threshold : float
        Only values above this are used. Pick it where :func:`mean_excess`
        starts to run in a straight line; often near the 90th-98th percentile.
    per_year : float, default 365.25
        Number of measurements per year (365.25 for daily data, 12 for monthly).
    return_periods, level, unit
        As in :func:`fit_gev`.
    rate_uncertainty : bool, default True
        Include the uncertainty in how often the threshold is passed in the
        ranges (Coles 2001, §4.3.3). False matches R's ``evd::fpot``.
    """
    x = numbers(values, "values", min_n=10)
    u = float(threshold)
    per_year = positive_number(per_year, "per_year")
    level = probability(level, "level")
    periods = _check_periods(return_periods)
    y = x[x > u] - u
    if y.size < 10:
        raise problem(
            f"Only {y.size} values are above the threshold {fmt(u)}; at least 10 are needed. Use a lower threshold.",
            f"Hanya {y.size} nilai di atas ambang {fmt(u)}; perlu paling sedikit 10. Pakai ambang yang lebih rendah.",
        )

    def f(t: np.ndarray) -> float:
        return _gpd_nll(t, y)

    start = [np.array([float(np.mean(y)), s]) for s in (0.1, -0.1, 0.01)]
    theta = min((_minimise(f, s) for s in start), key=f)
    fit = ExtremeFit(
        "gpd",
        {"threshold": u, "scale": theta[0], "shape": theta[1]},
        _cov(f, theta),
        int(y.size),
        -f(theta),
        rate=y.size / x.size,
        per_year=per_year,
        n_total=int(x.size),
    )
    return _report(fit, x, periods, level, unit, rate_uncertainty)


def return_levels(
    fit: FieldReport | ExtremeFit,
    return_periods: Sequence[float] | float = DEFAULT_PERIODS,
    level: float = 0.95,
) -> pd.DataFrame:
    """Design values for any return periods from a fitted extreme-value curve.

    Returns a table with ``return_period``, ``chance_per_year``, ``level``,
    ``se``, ``lower`` and ``upper`` (normal-approximation range).
    """
    model = fit.fitted if isinstance(fit, FieldReport) else fit
    if not isinstance(model, ExtremeFit):
        raise problem(
            "return_levels needs the result of fit_gev, fit_gumbel or fit_gpd.",
            "return_levels memerlukan hasil fit_gev, fit_gumbel, atau fit_gpd.",
        )
    return _level_table(model, _check_periods(return_periods), probability(level, "level"))


def plotting_positions(values: Any, method: str = "weibull") -> pd.DataFrame:
    """Sort values from largest to smallest and give each an exceedance chance and return period.

    ``method``: "weibull" (m/(n+1), the usual choice in hydrology), "gringorten"
    ((m-0.44)/(n+0.12), best for Gumbel/GEV), "cunnane" ((m-0.4)/(n+0.2)) or
    "hazen" ((m-0.5)/n). Here m is the rank, 1 for the largest.
    """
    x = numbers(values, "values", min_n=2)
    method = choice(method, ("weibull", "gringorten", "cunnane", "hazen"), "method")
    a = {"weibull": 0.0, "gringorten": 0.44, "cunnane": 0.4, "hazen": 0.5}[method]
    xs = np.sort(x)[::-1]
    n = xs.size
    m = np.arange(1, n + 1)
    p = (m - a) / (n + 1 - 2 * a)
    return pd.DataFrame({"rank": m, "value": xs, "exceedance": p, "return_period": 1 / p})


def mean_excess(values: Any, thresholds: Sequence[float] | None = None) -> pd.DataFrame:
    """Mean excess over a range of thresholds, to choose the threshold for :func:`fit_gpd`.

    Above a good threshold the mean excess runs in a roughly straight line.
    Returns ``threshold``, ``mean_excess``, ``n_above`` and a 95% range.
    """
    x = numbers(values, "values", min_n=10)
    ts = (
        np.quantile(x, np.linspace(0.5, 0.98, 25))
        if thresholds is None
        else numbers(thresholds, "thresholds")
    )
    rows = []
    for u in ts:
        y = x[x > u] - u
        if y.size < 2:
            continue
        m, s = float(np.mean(y)), float(np.std(y, ddof=1))
        half = 1.96 * s / np.sqrt(y.size)
        rows.append(
            {
                "threshold": float(u),
                "mean_excess": m,
                "n_above": int(y.size),
                "lower": m - half,
                "upper": m + half,
            }
        )
    return pd.DataFrame(rows)


def gumbel_frequency_factor(return_period: float | Sequence[float]) -> np.ndarray | float:
    """Gumbel frequency factor K_T, so the T-year value is mean + K_T x standard deviation.

    K_T = -(sqrt(6)/pi) (0.5772 + ln(ln(T/(T-1)))) (Chow, Maidment & Mays, 1988,
    *Applied Hydrology*, eq. 12.3.8); K_100 = 3.137.
    """
    t = np.asarray(
        _check_periods(return_period if not isinstance(return_period, (int, float)) else [return_period])
    )
    k = -np.sqrt(6) / np.pi * (0.5772 + np.log(np.log(t / (t - 1))))
    return float(k[0]) if isinstance(return_period, (int, float)) else k


def _lp3_table(
    x: np.ndarray, periods: Sequence[float], level: float
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Log-Pearson type III by moments of log10 values (no regional skew or outlier tests)."""
    y = np.log10(x)
    n = y.size
    mean, sd = float(np.mean(y)), float(np.std(y, ddof=1))
    g = float(n * np.sum((y - mean) ** 3) / ((n - 1) * (n - 2) * sd**3))
    rows = []
    zcrit = float(stats.norm.ppf(0.5 + level / 2))
    for t in periods:
        k = float(stats.pearson3.ppf(1 - 1 / t, g))
        q = 10 ** (mean + k * sd)
        # Approximate standard error of the log quantile (Kite 1977 / Bulletin 17B simplified).
        se_log = sd * np.sqrt((1 + k**2 / 2) / n)
        rows.append(
            {
                "return_period": float(t),
                "chance_per_year": 1 / float(t),
                "level": q,
                "se": float(q * np.log(10) * se_log),
                "lower": 10 ** (mean + k * sd - zcrit * se_log),
                "upper": 10 ** (mean + k * sd + zcrit * se_log),
            }
        )
    return pd.DataFrame(rows), {"mean_log10": mean, "sd_log10": sd, "skew_log10": g}


def flood_frequency(
    peaks: Any,
    method: str = "gev",
    return_periods: Sequence[float] = DEFAULT_PERIODS,
    level: float = 0.95,
    unit: str = "m3/s",
) -> FieldReport:
    """One call from annual peak flows (or rainfall, wind, waves) to a design-value table.

    Parameters
    ----------
    peaks : array-like
        The largest value of each year.
    method : {"gev", "gumbel", "lp3"}, default "gev"
        "lp3" is log-Pearson type III fitted by the moments of the log10 values
        (the US Bulletin 17B starting point, without regional skew or low-outlier
        tests); its ranges use a simple large-sample formula.
    return_periods, level, unit
        As in :func:`fit_gev`.
    """
    method = choice(method, ("gev", "gumbel", "lp3"), "method")
    if method == "gev":
        return fit_gev(peaks, return_periods, level, unit)
    if method == "gumbel":
        return fit_gumbel(peaks, return_periods, level, unit)
    x = numbers(peaks, "peaks", min_n=10, positive=True)
    level = probability(level, "level")
    periods = _check_periods(return_periods)
    table, mom = _lp3_table(x, periods, level)
    u = f" {unit}" if unit else ""
    lines = [
        line(
            "{T}-year flood: {q}{u} (likely between {lo} and {hi}).",
            "Banjir {T} tahunan: {q}{u} (kemungkinan antara {lo} dan {hi}).",
            T=fmt(r["return_period"], 0),
            q=fmt(r["level"]),
            u=u,
            lo=fmt(r["lower"]),
            hi=fmt(r["upper"]),
        )
        for _, r in table.iterrows()
    ]
    ptab = pd.DataFrame({"estimate": list(mom.values())}, index=list(mom))

    def draw(ax: Any, **_: Any) -> None:
        pp = plotting_positions(x, "weibull")
        ax.semilogx(pp["return_period"], pp["value"], "o", label="data")
        ax.semilogx(table["return_period"], table["level"], "-", label="log-Pearson III")
        ax.set_xlabel("Return period (years)")
        ax.set_ylabel(f"Peak{u}")
        ax.legend()

    values: dict[str, Any] = dict(mom)
    values["n"] = int(x.size)
    for _, r in table.iterrows():
        values[f"level_{fmt(r['return_period'], 0)}"] = float(r["level"])
    return make_report(
        ("Flood frequency: log-Pearson type III", "Frekuensi banjir: log-Pearson tipe III"),
        (
            "Fits a skewed curve to the logarithms of the yearly peaks, the usual US method for design floods.",
            "Memasang kurva miring pada logaritma puncak tahunan, metode baku di AS untuk banjir rancangan.",
        ),
        [
            Section(
                ("What was fitted", "Apa yang dipasang"),
                [
                    line(
                        "{n} yearly peaks. Skew of the log values = {g}.",
                        "{n} puncak tahunan. Kemencengan nilai log = {g}.",
                        n=x.size,
                        g=fmt(mom["skew_log10"]),
                    ),
                    line(
                        "This uses the station skew only; official studies also weigh a regional skew and test for low outliers.",
                        "Ini hanya memakai kemencengan stasiun; kajian resmi juga menimbang kemencengan regional dan menguji pencilan rendah.",
                    ),
                ],
                ptab,
            ),
            Section(("Design floods", "Banjir rancangan"), lines, table),
            Section(
                ("What to do next", "Langkah berikutnya"),
                [
                    line(
                        "Compare with method='gev' and look at .plot(). If they differ a lot, report both and explain your choice.",
                        "Bandingkan dengan method='gev' dan lihat .plot(). Jika sangat berbeda, laporkan keduanya dan jelaskan pilihan Anda.",
                    )
                ],
            ),
        ],
        values=values,
        tables={"parameters": ptab, "return_levels": table},
        plotter=draw,
    )


def _sherman(d: np.ndarray, c: float, b: float, e: float) -> np.ndarray:
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):  # the optimiser may try d + b < 0
        return np.asarray(c / (d + b) ** e)


def idf_curves(
    data: pd.DataFrame,
    return_periods: Sequence[float] = (2, 5, 10, 25, 50, 100),
    depth: bool = False,
    unit: str = "mm/h",
) -> FieldReport:
    """Rainfall intensity-duration-frequency (IDF) curves from yearly maxima.

    Parameters
    ----------
    data : DataFrame
        One row per year and one column per storm duration in **minutes** (for
        example columns 5, 10, 15, 30, 60, 120). Values are the year's largest
        intensity for that duration (or depth, with ``depth=True``).
    return_periods : sequence of float
    depth : bool, default False
        True when the values are depths (mm); they are turned into intensities
        (mm/h) by dividing by the duration in hours.
    unit : str, default "mm/h"

    Returns
    -------
    FieldReport
        ``.tables["intensity"]``: intensity for each duration (rows) and return
        period (columns), from a Gumbel fit by moments per duration (Chow et al.,
        1988, §14.2). ``.tables["formula"]``: for each return period, the curve
        i = c / (d + b)^e (d in minutes) fitted by least squares.
    """
    if not isinstance(data, pd.DataFrame) or data.shape[1] < 3:
        raise problem(
            "idf_curves needs a table with one column per duration in minutes (at least 3 durations).",
            "idf_curves memerlukan tabel dengan satu kolom per durasi dalam menit (paling sedikit 3 durasi).",
        )
    try:
        durations = np.array([float(c) for c in data.columns])
    except (TypeError, ValueError) as exc:
        raise problem(
            "The column names must be durations in minutes, for example 5, 10, 30, 60.",
            "Nama kolom harus durasi dalam menit, misalnya 5, 10, 30, 60.",
        ) from exc
    if np.any(durations <= 0) or len(set(durations)) != durations.size:
        raise problem("Durations must be different numbers above 0.", "Durasi harus angka berbeda di atas 0.")
    periods = _check_periods(return_periods)
    k = np.asarray(gumbel_frequency_factor(periods))
    inten = np.zeros((durations.size, len(periods)))
    for j, col in enumerate(data.columns):
        v = numbers(data[col], f"duration {col}", min_n=5, positive=True)
        if depth:
            v = v / (durations[j] / 60)
        inten[j] = np.mean(v) + k * np.std(v, ddof=1)
    itab = pd.DataFrame(
        inten, index=pd.Index(durations, name="duration_min"), columns=[f"T{fmt(t, 0)}" for t in periods]
    )
    forms = []
    for j, t in enumerate(periods):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optimize.OptimizeWarning)
                popt, _ = optimize.curve_fit(
                    _sherman,
                    durations,
                    inten[:, j],
                    p0=[float(inten[0, j] * (durations[0] + 10) ** 0.8), 10.0, 0.8],
                    maxfev=20000,
                )
            fitted = _sherman(durations, *popt)
            r2 = 1 - np.sum((inten[:, j] - fitted) ** 2) / np.sum((inten[:, j] - inten[:, j].mean()) ** 2)
            forms.append({"return_period": t, "c": popt[0], "b": popt[1], "e": popt[2], "r_squared": r2})
        except RuntimeError:  # pragma: no cover - the formula almost always fits
            forms.append({"return_period": t, "c": np.nan, "b": np.nan, "e": np.nan, "r_squared": np.nan})
    ftab = pd.DataFrame(forms)

    def draw(ax: Any, **_: Any) -> None:
        dd = np.linspace(durations.min(), durations.max(), 100)
        for j, t in enumerate(periods):
            ax.plot(durations, inten[:, j], "o")
            f = ftab.iloc[j]
            if np.isfinite(f["c"]):
                ax.plot(dd, _sherman(dd, f["c"], f["b"], f["e"]), "-", label=f"{fmt(t, 0)}-year")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Duration (minutes)")
        ax.set_ylabel(f"Intensity ({unit})")
        ax.legend()

    ex = ftab.iloc[len(ftab) // 2]
    return make_report(
        ("Intensity-duration-frequency (IDF) curves", "Kurva intensitas-durasi-frekuensi (IDF)"),
        (
            "Shows how hard it rains for each storm length and return period, the input for drain and culvert design.",
            "Menunjukkan seberapa deras hujan untuk setiap lama hujan dan periode ulang, bahan rancangan saluran dan gorong-gorong.",
        ),
        [
            Section(
                ("Intensity table", "Tabel intensitas"),
                [
                    line(
                        "Each duration was fitted with a Gumbel curve by moments, using {n} years.",
                        "Setiap durasi dipasang dengan kurva Gumbel metode momen, memakai {n} tahun.",
                        n=len(data),
                    ),
                    line(
                        "Short storms are more intense than long ones; rare storms more than common ones.",
                        "Hujan singkat lebih deras daripada hujan lama; hujan langka lebih deras daripada yang umum.",
                    ),
                ],
                itab,
            ),
            Section(
                ("Formula for each curve", "Rumus untuk setiap kurva"),
                [
                    line(
                        "i = c / (d + b)^e with d in minutes. For the {T}-year curve: c = {c}, b = {b}, e = {e}.",
                        "i = c / (d + b)^e dengan d dalam menit. Untuk kurva {T} tahunan: c = {c}, b = {b}, e = {e}.",
                        T=fmt(ex["return_period"], 0),
                        c=fmt(ex["c"]),
                        b=fmt(ex["b"]),
                        e=fmt(ex["e"]),
                    ),
                    line(
                        "Use the formula only inside the durations you measured.",
                        "Pakai rumus hanya di dalam rentang durasi yang diukur.",
                    ),
                ],
                ftab,
            ),
        ],
        values={"durations": durations.tolist(), "return_periods": list(periods)},
        tables={"intensity": itab, "formula": ftab},
        plotter=draw,
    )
