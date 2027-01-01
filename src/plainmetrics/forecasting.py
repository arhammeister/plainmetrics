"""Demand forecasting for operations and logistics (added in 0.5.0).

- :func:`forecast` - one call for the textbook methods: naive, moving average,
  weighted moving average, simple exponential smoothing, Holt (trend),
  Holt-Winters (trend + season), Croston (intermittent demand) and a linear
  trend line. It reports the forecast, the fitted values and the accuracy.
- :func:`forecast_accuracy` - MAD (MAE), MSE, RMSE, MAPE, bias and the tracking
  signal for any forecast.

Methods follow Heizer, Render & Munson, *Operations Management* (13th ed.,
2020), ch. 4, and Hyndman & Athanasopoulos, *Forecasting: Principles and
Practice* (3rd ed., 2021). With the same smoothing constants the results match
R's ``stats::HoltWinters`` (Holt and Holt-Winters), ``forecast::ses(initial =
"simple")`` and ``forecast::croston``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._bilingual import add_labels
from ._msgresult import M
from ._ops_core import OpsReport, Section, check_choice, fmt, numbers, ops_check, ops_report
from ._result import Result

__all__ = ["forecast", "forecast_accuracy"]

add_labels({"tracking signal": "tracking signal"})

_METHODS = ("auto", "naive", "moving_average", "weighted", "ses", "holt", "holt_winters", "croston", "trend")

_NAMES = {
    "naive": ("Naive forecast", "Peramalan naif"),
    "moving_average": ("Moving average", "Rata-rata bergerak"),
    "weighted": ("Weighted moving average", "Rata-rata bergerak tertimbang"),
    "ses": ("Simple exponential smoothing", "Pemulusan eksponensial sederhana"),
    "holt": (
        "Holt's trend method (double exponential smoothing)",
        "Metode tren Holt (pemulusan eksponensial ganda)",
    ),
    "holt_winters": ("Holt-Winters seasonal method", "Metode musiman Holt-Winters"),
    "croston": ("Croston's method (intermittent demand)", "Metode Croston (permintaan tidak teratur)"),
    "trend": ("Linear trend projection", "Proyeksi tren linear"),
}


def _smoothing(v: float | None, name: str) -> float | None:
    if v is None:
        return None
    f = float(v)
    if not 0 < f <= 1:
        raise ValueError(f"{name} must be above 0 and at most 1; got {v!r}.")
    return f


# ---------------------------------------------------------------------------------------------
# The methods: each returns one-step-ahead fitted values (NaN where none) and the forecasts.
# ---------------------------------------------------------------------------------------------


def _naive(y: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fit = np.full(y.size, np.nan)
    fit[1:] = y[:-1]
    return fit, np.repeat(y[-1], h), {}


def _moving(y: np.ndarray, h: int, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    k = w.size
    if y.size <= k:
        raise ValueError(f"A window of {k} needs more than {k} values; got {y.size}.")
    fit = np.full(y.size, np.nan)
    for t in range(k, y.size):
        fit[t] = float(np.dot(w, y[t - k : t]))
    nxt = float(np.dot(w, y[-k:]))
    return fit, np.repeat(nxt, h), {"window": k, "weights": w.tolist()}


def _ses_path(y: np.ndarray, a: float) -> tuple[np.ndarray, float]:
    fit = np.empty(y.size)
    level = y[0]
    for t in range(y.size):
        fit[t] = level
        level = a * y[t] + (1 - a) * level
    return fit, float(level)


def _ses(y: np.ndarray, h: int, a: float | None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if a is None:
        res = optimize.minimize_scalar(
            lambda v: float(np.sum((y[1:] - _ses_path(y, v)[0][1:]) ** 2)),
            bounds=(1e-4, 1.0),
            method="bounded",
        )
        a = float(res.x)
    fit, level = _ses_path(y, a)
    fit[0] = np.nan
    return fit, np.repeat(level, h), {"alpha": a}


def _holt_path(y: np.ndarray, a: float, b: float) -> tuple[np.ndarray, float, float]:
    """stats::HoltWinters(gamma = FALSE): level starts at y[2], trend at y[2] - y[1]; fitted from t = 3."""
    fit = np.full(y.size, np.nan)
    level, trend = y[1], y[1] - y[0]
    for t in range(2, y.size):
        fit[t] = level + trend
        new = a * y[t] + (1 - a) * (level + trend)
        trend = b * (new - level) + (1 - b) * trend
        level = new
    return fit, float(level), float(trend)


def _holt(
    y: np.ndarray, h: int, a: float | None, b: float | None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if y.size < 4:
        raise ValueError("Holt's method needs at least 4 values.")
    if a is None or b is None:

        def sse(v: np.ndarray) -> float:
            fit = _holt_path(y, a if a is not None else v[0], b if b is not None else v[1])[0]
            return float(np.nansum((y - fit) ** 2))

        res = optimize.minimize(sse, np.array([0.3, 0.1]), method="L-BFGS-B", bounds=[(1e-4, 1), (1e-4, 1)])
        a = a if a is not None else float(res.x[0])
        b = b if b is not None else float(res.x[1])
    fit, level, trend = _holt_path(y, a, b)
    return fit, level + trend * np.arange(1, h + 1), {"alpha": a, "beta": b, "level": level, "trend": trend}


def _decompose_start(y: np.ndarray, m: int, mult: bool) -> tuple[float, float, np.ndarray]:
    """Starting level, trend and seasonal figure as in stats::HoltWinters (decompose of the first 2 seasons)."""
    x = y[: 2 * m]
    f = np.r_[0.5, np.ones(m - 1), 0.5] / m if m % 2 == 0 else np.ones(m) / m
    half = f.size // 2
    trend = np.full(x.size, np.nan)
    for t in range(half, x.size - half):
        trend[t] = float(np.dot(f, x[t - half : t + half + 1]))
    detr = x / trend if mult else x - trend
    fig = np.array([np.nanmean(detr[i::m]) for i in range(m)])
    fig = fig / fig.mean() if mult else fig - fig.mean()
    dat = trend[~np.isnan(trend)]
    idx = np.arange(1, dat.size + 1)
    slope, intercept = np.polyfit(idx, dat, 1)
    return float(intercept), float(slope), fig


def _hw_path(
    y: np.ndarray, m: int, a: float, b: float, g: float, mult: bool
) -> tuple[np.ndarray, float, float, np.ndarray]:
    level, trend, s0 = _decompose_start(y, m, mult)
    season = list(s0)
    fit = np.full(y.size, np.nan)
    for t in range(m, y.size):
        st = season[t - m]
        fit[t] = (level + trend) * st if mult else level + trend + st
        new = a * (y[t] / st if mult else y[t] - st) + (1 - a) * (level + trend)
        trend = b * (new - level) + (1 - b) * trend
        level = new
        season.append(g * (y[t] / level if mult else y[t] - level) + (1 - g) * st)
    return fit, float(level), float(trend), np.array(season[-m:])


def _hw(
    y: np.ndarray, h: int, m: int | None, a: float | None, b: float | None, g: float | None, seasonal: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if m is None or isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 2:
        raise ValueError(
            "Holt-Winters needs season=... the number of periods in one season (4 for quarters, 12 for months)."
        )
    m = int(m)
    if y.size < 2 * m + 2:
        raise ValueError(f"Holt-Winters with season={m} needs at least {2 * m + 2} values; got {y.size}.")
    mult = check_choice(seasonal, "seasonal", ("additive", "multiplicative")) == "multiplicative"
    if mult and (y <= 0).any():
        raise ValueError("Multiplicative seasons need all values above 0. Use seasonal='additive'.")
    fixed = [a, b, g]
    if None in fixed:
        free = [i for i, v in enumerate(fixed) if v is None]

        def sse(v: np.ndarray) -> float:
            p = list(fixed)
            for j, i in enumerate(free):
                p[i] = v[j]
            fit = _hw_path(y, m, float(p[0]), float(p[1]), float(p[2]), mult)[0]  # type: ignore[arg-type]
            return float(np.nansum((y - fit) ** 2))

        start = np.array([0.3, 0.1, 0.1])[free]
        res = optimize.minimize(sse, start, method="L-BFGS-B", bounds=[(1e-4, 1)] * len(free))
        for j, i in enumerate(free):
            fixed[i] = float(res.x[j])
    a2, b2, g2 = (float(v) for v in fixed)  # type: ignore[arg-type]
    fit, level, trend, season = _hw_path(y, m, a2, b2, g2, mult)
    steps = np.arange(1, h + 1)
    s_idx = (steps - 1) % m
    fc = (level + steps * trend) * season[s_idx] if mult else level + steps * trend + season[s_idx]
    return (
        fit,
        fc,
        {
            "alpha": a2,
            "beta": b2,
            "gamma": g2,
            "season": m,
            "seasonal": "multiplicative" if mult else "additive",
        },
    )


def _croston(y: np.ndarray, h: int, a: float | None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Croston (1972) as forecast::croston: SES of demand sizes and of intervals, started at their first values."""
    a = 0.1 if a is None else a
    if (y < 0).any():
        raise ValueError("Demand cannot be negative.")
    nz = np.flatnonzero(y > 0)
    if nz.size < 2:
        raise ValueError("Croston's method needs at least 2 periods with demand.")
    sizes = y[nz]
    gaps = np.diff(np.r_[-1, nz]).astype(float)
    z, p = sizes[0], gaps[0]
    fit = np.full(y.size, np.nan)
    k = 0
    for t in range(int(nz[0]) + 1, y.size):
        fit[t] = z / p
        if y[t] > 0:
            k += 1
            z = a * sizes[k] + (1 - a) * z
            p = a * gaps[k] + (1 - a) * p
    return fit, np.repeat(z / p, h), {"alpha": a, "size": float(z), "interval": float(p)}


def _trend(y: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    t = np.arange(1, y.size + 1)
    slope, intercept = np.polyfit(t, y, 1)
    fit = intercept + slope * t
    fc = intercept + slope * np.arange(y.size + 1, y.size + h + 1)
    return fit, fc, {"intercept": float(intercept), "slope": float(slope)}


# ---------------------------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------------------------


def _accuracy(actual: np.ndarray, fit: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(fit)
    e = actual[ok] - fit[ok]
    if e.size == 0:
        raise ValueError("There are no periods with both an actual value and a forecast.")
    mad = float(np.mean(np.abs(e)))
    nz = actual[ok] != 0
    mape = float(100 * np.mean(np.abs(e[nz] / actual[ok][nz]))) if nz.any() else float("nan")
    rsfe = float(e.sum())
    return {
        "n": float(e.size),
        "mad": mad,
        "mse": float(np.mean(e**2)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mape": mape,
        "bias": float(e.mean()),
        "rsfe": rsfe,
        "tracking_signal": rsfe / mad if mad > 0 else 0.0,
    }


def _accuracy_check(acc: dict[str, float], limit: float) -> Result:
    ts = acc["tracking_signal"]
    ok = abs(ts) <= limit
    return ops_check(
        key="tracking_signal",
        name=M("Is the forecast unbiased?", "Apakah peramalan tidak bias?"),
        checks=M(
            "The tracking signal: the running sum of errors divided by the MAD. Inside +/-{l} is fine.",
            "Tracking signal: jumlah kumulatif kesalahan dibagi MAD. Di dalam +/-{l} masih baik.",
            l=fmt(limit, 0),
        ),
        verdict=M("Yes, the tracking signal is {t}.", "Ya, tracking signal = {t}.", t=fmt(ts, 2))
        if ok
        else M(
            "No, the tracking signal is {t}: the forecast is too {way}.",
            "Tidak, tracking signal = {t}: peramalan terlalu {way}.",
            t=fmt(ts, 2),
            way=M("low", "rendah") if ts > 0 else M("high", "tinggi"),
        ),
        meaning=M(
            "Over- and under-forecasts balance out.",
            "Kelebihan dan kekurangan ramalan saling mengimbangi.",
        )
        if ok
        else M(
            "The errors keep pointing the same way, so the method misses something (a trend, a season or a change in demand).",
            "Kesalahan terus mengarah ke sisi yang sama, jadi metode melewatkan sesuatu (tren, musim atau perubahan permintaan).",
        ),
        next_step=M(
            "Keep the method and watch the tracking signal each period.",
            "Pertahankan metode dan pantau tracking signal setiap periode.",
        )
        if ok
        else M(
            "Try a method with a trend (method='holt') or a season (method='holt_winters'), or a larger smoothing constant.",
            "Coba metode dengan tren (method='holt') atau musim (method='holt_winters'), atau konstanta pemulusan yang lebih besar.",
        ),
        statistic=ts,
        problem=not ok,
        statistic_name="tracking signal",
        outcome="unbiased" if ok else "biased",
    )


def forecast_accuracy(actual: Any, predicted: Any, limit: float = 4.0) -> OpsReport:
    """Accuracy of any forecast: MAD, MSE, RMSE, MAPE, bias and tracking signal.

    Parameters
    ----------
    actual, predicted : list or array
        Actual values and the forecasts made for the same periods. Missing
        forecasts (NaN) are skipped.
    limit : float, default 4
        Tracking signal limit (Heizer et al. use +/-4 MADs).

    Notes
    -----
    Error = actual - forecast. MAD = mean |error|; MAPE = mean |error / actual|
    x 100 (periods with actual 0 are skipped); bias = mean error; tracking
    signal = sum of errors / MAD.
    """
    y = numbers(actual, "actual")
    f = numbers(predicted, "predicted", allow_nan=True)
    if y.size != f.size:
        raise ValueError(f"actual has {y.size} values but predicted has {f.size}.")
    acc = _accuracy(y, f)
    tab = pd.DataFrame({"measure": list(acc), "value": list(acc.values())})
    lines = [
        M(
            "On average the forecast is off by {mad} (MAD), or {mape}% (MAPE); RMSE {rmse}.",
            "Rata-rata ramalan meleset {mad} (MAD), atau {mape}% (MAPE); RMSE {rmse}.",
            mad=fmt(acc["mad"], 3),
            mape=fmt(acc["mape"], 2),
            rmse=fmt(acc["rmse"], 3),
        )
    ]
    return ops_report(
        method=("Forecast accuracy", "Akurasi peramalan"),
        about=(
            "How close the forecasts were to what really happened.",
            "Seberapa dekat ramalan dengan kenyataan.",
        ),
        sections=[
            Section(
                ("Accuracy", "Akurasi"),
                list(lines),
                table=tab,
                table_id_columns={"measure": "ukuran", "value": "nilai"},
                digits=4,
            )
        ],
        values=acc,
        tables={"accuracy": tab},
        results=[_accuracy_check(acc, float(limit))],
    )


# ---------------------------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------------------------


def _run(
    y: np.ndarray,
    how: str,
    h: int,
    window: int,
    weights: Sequence[float] | None,
    alpha: float | None,
    beta: float | None,
    gamma: float | None,
    season: int | None,
    seasonal: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if how == "naive":
        return _naive(y, h)
    if how == "moving_average":
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError("window must be a whole number of periods, 1 or more.")
        return _moving(y, h, np.ones(int(window)) / int(window))
    if how == "weighted":
        if weights is None:
            raise ValueError(
                "A weighted moving average needs weights=..., oldest first, for example [1, 2, 3]."
            )
        w = numbers(weights, "weights", nonnegative=True)
        if w.sum() == 0:
            raise ValueError("The weights cannot all be zero.")
        return _moving(y, h, w / w.sum())
    if how == "ses":
        return _ses(y, h, alpha)
    if how == "holt":
        return _holt(y, h, alpha, beta)
    if how == "holt_winters":
        return _hw(y, h, season, alpha, beta, gamma, seasonal)
    if how == "croston":
        return _croston(y, h, alpha)
    return _trend(y, h)


def forecast(
    series: Any,
    method: str = "auto",
    horizon: int = 1,
    window: int = 3,
    weights: Sequence[float] | None = None,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    season: int | None = None,
    seasonal: str = "additive",
    value: str | None = None,
) -> OpsReport:
    """Forecast demand in one call.

    Parameters
    ----------
    series : list, Series or DataFrame
        Past demand, oldest first, one value per period.
    method : str, default "auto"
        "naive", "moving_average", "weighted", "ses", "holt",
        "holt_winters", "croston", "trend", or "auto" (tries the methods that
        fit the data and keeps the one with the lowest MAD).
    horizon : int, default 1
        How many periods ahead to forecast.
    window : int, default 3
        Periods in a moving average.
    weights : list, optional
        Weights for a weighted moving average, oldest first.
    alpha, beta, gamma : float, optional
        Smoothing constants for level, trend and season (0 to 1). Left empty,
        they are chosen to make the squared one-step errors smallest.
    season : int, optional
        Periods per season for Holt-Winters (4 quarters, 12 months, 7 days).
    seasonal : {"additive", "multiplicative"}
    value : str, optional
        Column to use when ``series`` is a DataFrame.

    Returns
    -------
    OpsReport
        ``values`` has "forecast" (list), "method", the smoothing constants and
        the accuracy measures; ``tables["fitted"]`` has every period's actual,
        forecast and error; ``tables["comparison"]`` (auto) compares methods.
    """
    if isinstance(series, pd.DataFrame):
        if value is None:
            num = series.select_dtypes("number")
            if num.shape[1] != 1:
                raise ValueError("Name the demand column with value='...'.")
            series = num.iloc[:, 0]
        else:
            if value not in series.columns:
                raise KeyError(f"No column called {value!r}.")
            series = series[value]
    y = numbers(series, "series", min_size=3)
    how = check_choice(method, "method", _METHODS)
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= 1000:
        raise ValueError("horizon must be a whole number from 1 to 1000.")
    h = int(horizon)
    a, b, g = _smoothing(alpha, "alpha"), _smoothing(beta, "beta"), _smoothing(gamma, "gamma")
    comparison = None
    if how == "auto":
        candidates = ["naive", "moving_average", "ses", "trend"]
        if y.size >= 6:
            candidates.append("holt")
        if season is not None and y.size >= 2 * int(season) + 2:
            candidates.append("holt_winters")
        if (y == 0).mean() >= 0.3 and (y > 0).sum() >= 2:
            candidates.append("croston")
        fits: dict[str, np.ndarray] = {}
        for c in candidates:
            try:
                fits[c] = _run(y, c, h, window, weights, a, b, g, season, seasonal)[0]
            except ValueError:
                continue
        # Compare every method on the same periods (those where all of them have a forecast).
        common = np.logical_and.reduce([~np.isnan(v) for v in fits.values()])
        rows = []
        for c, fit_c in fits.items():
            acc_c = _accuracy(y, np.where(common, fit_c, np.nan))
            rows.append(
                {
                    "method": c,
                    "mad": acc_c["mad"],
                    "mape": acc_c["mape"],
                    "rmse": acc_c["rmse"],
                    "n": acc_c["n"],
                }
            )
        comparison = pd.DataFrame(rows).sort_values("mad").reset_index(drop=True)
        how = str(comparison["method"].iloc[0])
    fit, fc, params = _run(y, how, h, window, weights, a, b, g, season, seasonal)
    acc = _accuracy(y, fit)
    fitted = pd.DataFrame(
        {"period": np.arange(1, y.size + 1), "actual": y, "forecast": fit, "error": y - fit}
    )
    ahead = pd.DataFrame({"period": np.arange(y.size + 1, y.size + h + 1), "forecast": fc})
    lines = [
        M(
            "Forecast for the next period: {f}.",
            "Ramalan untuk periode berikutnya: {f}.",
            f=fmt(float(fc[0]), 2),
        ),
        M(
            "Past accuracy: off by {mad} on average (MAD), {mape}% (MAPE).",
            "Akurasi masa lalu: rata-rata meleset {mad} (MAD), {mape}% (MAPE).",
            mad=fmt(acc["mad"], 2),
            mape=fmt(acc["mape"], 1),
        ),
    ]
    consts = {k: v for k, v in params.items() if k in ("alpha", "beta", "gamma")}
    if consts:
        lines.append(
            M(
                "Smoothing constants: {c}.",
                "Konstanta pemulusan: {c}.",
                c=", ".join(f"{k} = {fmt(v, 3)}" for k, v in consts.items()),
            )
        )
    if comparison is not None:
        lines.append(
            M(
                "Chosen automatically: it had the lowest MAD of the {k} methods tried.",
                "Dipilih otomatis: MAD-nya paling rendah dari {k} metode yang dicoba.",
                k=len(comparison),
            )
        )
    sections = [
        Section(
            ("Forecast", "Ramalan"),
            list(lines),
            table=ahead,
            table_id_columns={"period": "periode", "forecast": "ramalan"},
            digits=3,
        )
    ]
    if comparison is not None:
        sections.append(
            Section(
                ("Methods compared", "Perbandingan metode"),
                [],
                table=comparison,
                table_id_columns={"method": "metode"},
                digits=3,
            )
        )
    tables = {"fitted": fitted, "forecast": ahead}
    if comparison is not None:
        tables["comparison"] = comparison

    def plot(ax: Any, language: str) -> None:
        ax.plot(
            fitted["period"], fitted["actual"], marker="o", label="aktual" if language == "id" else "actual"
        )
        ax.plot(
            fitted["period"],
            fitted["forecast"],
            linestyle="--",
            label="ramalan" if language == "id" else "forecast",
        )
        ax.plot(ahead["period"], ahead["forecast"], marker="s", color="#b45309")
        ax.legend()
        ax.set_title(_NAMES[how][1 if language == "id" else 0])

    values = {"forecast": fc.tolist(), "method": how, **params, **acc}
    return ops_report(
        method=_NAMES[how],
        about=(
            "Uses past demand to forecast the next periods, and shows how accurate the method has been.",
            "Memakai permintaan masa lalu untuk meramal periode berikutnya, dan menunjukkan seberapa akurat metode itu.",
        ),
        sections=sections,
        values=values,
        tables=tables,
        results=[_accuracy_check(acc, 4.0)],
        plotter=plot,
    )
