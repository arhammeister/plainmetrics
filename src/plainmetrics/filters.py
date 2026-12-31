"""Time series filters that split a series into parts, explained in plain words (added in 0.4.0).

Each function returns a :class:`FilterResult`: the parts as a DataFrame
(``.frame``), and an explanation of what the filter keeps, what it removes,
when to use it and what to watch out for, in English or Bahasa Indonesia.

Trend and cycle:
    :func:`hp_filter` (Hodrick-Prescott, two-sided or one-sided),
    :func:`hamilton_filter` (Hamilton, 2018), :func:`bk_filter`
    (Baxter-King), :func:`cf_filter` (Christiano-Fitzgerald),
    :func:`butterworth` (band-pass), :func:`beveridge_nelson`.
Seasons:
    :func:`stl` (STL), :func:`classical_decompose` (moving averages).
Smoothing:
    :func:`moving_average`, :func:`exp_smoothing` (simple, Holt,
    Holt-Winters), :func:`ets` (error-trend-season state space models).
State space and the Kalman filter:
    :func:`kalman` (local level, local linear trend, seasonal and cycle
    components, filtered and smoothed).

Models fitted with statsmodels' ``UnobservedComponents``,
``ExponentialSmoothing`` and ``ETSModel`` can also be read with
:func:`plainmetrics.explain`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from html import escape
from typing import Any

import numpy as np
import pandas as pd

from . import _config
from ._advice_core import Msg
from ._ext import ci_msg, coef, num, num_id, report
from ._model_report import ModelReport
from ._result import WIDTH, Result

M = Msg

#: Smoothing values for the Hodrick-Prescott filter by data frequency (Ravn and Uhlig, 2002).
HP_LAMBDA = {"annual": 6.25, "quarterly": 1600.0, "monthly": 129600.0}
_PERIODS = {"annual": 1, "quarterly": 4, "monthly": 12}


@dataclass
class FilterResult:
    """The parts a filter splits a series into, with a plain-language explanation.

    Attributes
    ----------
    method : str
        The filter's name.
    frame : pandas.DataFrame
        One column per part ("observed", and for example "trend", "cycle",
        "seasonal", "remainder", "smoothed"). Rows the filter cannot fill
        (for example the ends lost by Baxter-King) are NaN.
    params : dict
        The settings used.
    keeps, removes, when, caution : Msg
        What the filter keeps and removes, when to use it, and what to watch.
    summary_lines : list of Msg
        Numbers about the result, for example the size of the cycle.
    """

    method: str
    frame: pd.DataFrame
    params: dict[str, Any]
    keeps: Msg
    removes: Msg
    when: Msg
    caution: Msg
    method_id: str = ""
    summary_lines: list[Msg] = field(default_factory=list)

    def __getitem__(self, name: str) -> pd.Series:
        return self.frame[name]

    @property
    def trend(self) -> pd.Series | None:
        """The smooth part: the "trend" column, or "level" (Kalman) or "smoothed" (moving average, smoothing)."""
        for col in ("trend", "level", "smoothed"):
            if col in self.frame:
                return self.frame[col]
        return None

    @property
    def cycle(self) -> pd.Series | None:
        return self.frame.get("cycle", None)

    def explain(self, language: str | None = None) -> str:
        import textwrap

        language = _config.check_language(language or _config.language)
        labels = (
            {
                "keeps": "Keeps",
                "removes": "Removes",
                "when": "Use it when",
                "caution": "Watch out",
                "numbers": "What it found",
            }
            if language == "en"
            else {
                "keeps": "Yang dipertahankan",
                "removes": "Yang dibuang",
                "when": "Pakai bila",
                "caution": "Perhatikan",
                "numbers": "Temuannya",
            }
        )
        name = self.method if language == "en" or not self.method_id else self.method_id
        out = [name, ""]
        for key in ("keeps", "removes", "when", "caution"):
            text = getattr(self, key).render(language)
            prefix = f"{labels[key]}: "
            out.append(
                textwrap.fill(text, width=WIDTH, initial_indent=prefix, subsequent_indent=" " * len(prefix))
            )
        if self.summary_lines:
            out.append(f"{labels['numbers']}:")
            for line in self.summary_lines:
                out.append(
                    textwrap.fill(
                        f"- {line.render(language)}",
                        width=WIDTH,
                        initial_indent="  ",
                        subsequent_indent="    ",
                    )
                )
        return "\n".join(out)

    def to_frame(self) -> pd.DataFrame:
        """The parts as a DataFrame (a copy)."""
        return self.frame.copy()

    def plot(self, ax=None):
        """Plot every part in its own panel (needs matplotlib)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:  # pragma: no cover - matplotlib is an optional extra
            raise ImportError("plot() needs matplotlib: pip install 'plainmetrics[plots]'.") from err
        cols = list(self.frame.columns)
        if ax is None:
            fig, axes = plt.subplots(len(cols), 1, sharex=True, figsize=(8, 1.8 * len(cols)))
        else:
            axes = ax
            fig = np.atleast_1d(axes)[0].figure
        for a, c in zip(np.atleast_1d(axes), cols, strict=False):
            a.plot(self.frame.index, self.frame[c])
            a.set_ylabel(c)
        np.atleast_1d(axes)[0].set_title(self.method)
        return fig

    def __str__(self) -> str:
        return self.explain()

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left;padding-right:8px'>{escape(k)}</th><td>{escape(getattr(self, k).render('en'))}</td></tr>"
            for k in ("keeps", "removes", "when", "caution")
        )
        nums = "".join(f"<li>{escape(x.render('en'))}</li>" for x in self.summary_lines)
        return f"<div><strong>{escape(self.method)}</strong><table>{rows}</table><ul>{nums}</ul></div>"


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _series(x, name: str = "x", min_n: int = 10) -> pd.Series:
    """A clean float Series; missing values are refused so the parts stay aligned with the input."""
    s = x.copy() if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float).ravel())
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if s.isna().any():
        raise ValueError(
            f"{name} has missing values; fill or drop them first so the parts line up with the dates."
        )
    if not np.all(np.isfinite(s.to_numpy())):
        raise ValueError(f"{name} has infinite values.")
    if s.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} values; got {s.size}.")
    return s


def _freq_of(s: pd.Series, freq: str | None) -> str | None:
    if freq is not None:
        if freq not in _PERIODS:
            raise ValueError(f"freq must be one of {sorted(_PERIODS)}; got {freq!r}.")
        return freq
    inferred = None
    if isinstance(s.index, pd.DatetimeIndex) and len(s.index) > 2:
        inferred = pd.infer_freq(s.index)
    elif isinstance(s.index, pd.PeriodIndex):
        inferred = s.index.freqstr
    if not inferred:
        return None
    code = inferred.upper()
    if code.startswith(("Q", "BQ")):
        return "quarterly"
    if code.startswith(("M", "BM", "MS")):
        return "monthly"
    if code.startswith(("A", "Y", "BA", "BY")):
        return "annual"
    return None


def _cycle_lines(cycle: pd.Series) -> list[Msg]:
    c = cycle.dropna()
    if c.empty:
        return []
    sd = float(c.std(ddof=1)) if c.size > 1 else 0.0
    last = float(c.iloc[-1])
    where = ("above", "di atas") if last >= 0 else ("below", "di bawah")
    return [
        M(
            "The cycle has a typical size (standard deviation) of {s} and lies between {lo} and {hi}.",
            "Siklus berukuran umum (simpangan baku) {si} dan berada antara {loi} dan {hii}.",
            s=num(sd),
            si=num_id(sd),
            lo=num(c.min()),
            hi=num(c.max()),
            loi=num_id(c.min()),
            hii=num_id(c.max()),
        ),
        M(
            "At the last period the series is {v} {w} its trend.",
            "Pada periode terakhir deret berada {vi} {wi} trennya.",
            v=num(abs(last)),
            vi=num_id(abs(last)),
            w=where[0],
            wi=where[1],
        ),
    ]


def _second_diff_matrix(n: int):
    from scipy import sparse

    return sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))


def _hp_trend(y: np.ndarray, lamb: float) -> np.ndarray:
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = y.size
    if n < 3:
        return y.copy()
    d = _second_diff_matrix(n)
    a = sparse.eye(n, format="csc") + lamb * (d.T @ d)
    return np.asarray(spsolve(a.tocsc(), y), dtype=float)


# ---------------------------------------------------------------------------------------------
# Trend and cycle filters
# ---------------------------------------------------------------------------------------------


def hp_filter(x, lamb: float | None = None, one_sided: bool = False, freq: str | None = None) -> FilterResult:
    """Hodrick-Prescott filter: a smooth trend plus a cycle around it.

    Parameters
    ----------
    x : array-like or Series
    lamb : float, optional
        How smooth the trend is. Defaults to 1600 for quarterly data, 129600
        for monthly and 6.25 for annual (Ravn and Uhlig, 2002), taken from
        ``freq`` or the Series' date index; otherwise 1600.
    one_sided : bool, default False
        True gives the one-sided filter: the trend at each date uses only the
        data up to that date (Stock and Watson, 1999), so it can be used for
        real-time analysis and forecasting without peeking at the future.
    freq : {"annual", "quarterly", "monthly"}, optional

    Returns
    -------
    FilterResult
        Columns "observed", "trend" and "cycle".
    """
    s = _series(x)
    f = _freq_of(s, freq)
    if lamb is None:
        lamb = HP_LAMBDA.get(f or "quarterly", 1600.0)
    lamb = float(lamb)
    if lamb <= 0:
        raise ValueError("lamb must be positive.")
    y = s.to_numpy(dtype=float)
    if one_sided:
        trend = np.array([_hp_trend(y[: t + 1], lamb)[-1] for t in range(y.size)])
    else:
        trend = _hp_trend(y, lamb)
    frame = pd.DataFrame({"observed": y, "trend": trend, "cycle": y - trend}, index=s.index)
    name = "Hodrick-Prescott filter (one-sided)" if one_sided else "Hodrick-Prescott filter"
    return FilterResult(
        method=name,
        method_id="Filter Hodrick-Prescott (satu sisi)" if one_sided else "Filter Hodrick-Prescott",
        frame=frame,
        params={"lamb": lamb, "one_sided": one_sided, "freq": f},
        keeps=M(
            "A smooth trend that bends slowly, and the cycle: how far the series sits above or below that trend.",
            "Tren halus yang melengkung perlahan, dan siklus: seberapa jauh deret berada di atas atau di bawah tren.",
        ),
        removes=M(
            "Nothing is thrown away: trend plus cycle add back up to the series. Short wiggles and seasons stay in "
            "the cycle, so remove seasons first.",
            "Tidak ada yang dibuang: tren ditambah siklus kembali menjadi deret semula. Goyangan pendek dan musim "
            "tetap ada di siklus, jadi hilangkan musim dulu.",
        ),
        when=M(
            "You want a business-cycle gap (for example output gap) and your field expects the HP filter. Use the "
            "one-sided version for forecasting or anything that must not use future data.",
            "Anda butuh selisih siklus bisnis (misalnya output gap) dan bidang Anda biasa memakai filter HP. Pakai "
            "versi satu sisi untuk prediksi atau apa pun yang tidak boleh memakai data masa depan.",
        ),
        caution=M(
            "The two-sided trend uses future data, so its last few years change as new data arrive. It can also "
            "create cycles that are not there (Hamilton, 2018); compare with hamilton_filter().",
            "Tren dua sisi memakai data masa depan, jadi beberapa tahun terakhirnya berubah saat data baru datang. "
            "Filter ini juga bisa menciptakan siklus yang sebenarnya tidak ada (Hamilton, 2018); bandingkan dengan "
            "hamilton_filter().",
        ),
        summary_lines=[
            M(
                "Smoothing value lambda = {l}.",
                "Nilai penghalusan lambda = {li}.",
                l=num(lamb),
                li=num_id(lamb),
            )
        ]
        + _cycle_lines(frame["cycle"]),
    )


def hamilton_filter(x, h: int | None = None, p: int = 4, freq: str | None = None) -> FilterResult:
    """Hamilton (2018) regression filter: the cycle is what could not be forecast h periods ahead.

    Regresses ``y[t + h]`` on a constant and ``y[t], ..., y[t - p + 1]``. The
    fitted value is the trend and the residual the cycle.

    Parameters
    ----------
    x : array-like or Series
    h : int, optional
        How far ahead, in periods. Hamilton suggests two years: 8 for
        quarterly data (the default), 24 for monthly, 2 for annual.
    p : int, default 4
        How many recent values to use.
    freq : {"annual", "quarterly", "monthly"}, optional
    """
    s = _series(x)
    f = _freq_of(s, freq)
    if h is None:
        h = 2 * _PERIODS.get(f or "quarterly", 4)
    h, p = int(h), int(p)
    if h < 1 or p < 1:
        raise ValueError("h and p must be at least 1.")
    y = s.to_numpy(dtype=float)
    n = y.size
    if n < h + p + 10:
        raise ValueError(f"the series needs at least h + p + 10 = {h + p + 10} values; got {n}.")
    t_idx = np.arange(p - 1, n - h)
    X = np.column_stack([np.ones(t_idx.size)] + [y[t_idx - j] for j in range(p)])
    target = y[t_idx + h]
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    fitted = X @ beta
    trend = np.full(n, np.nan)
    cycle = np.full(n, np.nan)
    trend[t_idx + h] = fitted
    cycle[t_idx + h] = target - fitted
    frame = pd.DataFrame({"observed": y, "trend": trend, "cycle": cycle}, index=s.index)
    return FilterResult(
        method="Hamilton regression filter",
        method_id="Filter regresi Hamilton",
        frame=frame,
        params={"h": h, "p": p, "coefficients": [float(b) for b in beta]},
        keeps=M(
            "The cycle as the part of the series that could not be forecast {h} periods earlier from its own recent "
            "values, and the forecast as the trend.",
            "Siklus sebagai bagian deret yang tidak bisa diprediksi {h} periode sebelumnya dari nilai-nilai terbarunya, "
            "dan prediksi itu sebagai tren.",
            h=h,
        ),
        removes=M(
            "The slow-moving part that recent history already predicts, including a unit root if the series wanders.",
            "Bagian yang bergerak lambat yang sudah diprediksi oleh sejarah terbaru, termasuk unit root bila deret "
            "mengembara.",
        ),
        when=M(
            "You want a business cycle without the known problems of the HP filter: it uses no future data at the "
            "end and does not invent cycles.",
            "Anda ingin siklus bisnis tanpa masalah yang dikenal pada filter HP: filter ini tidak memakai data masa "
            "depan di ujung dan tidak menciptakan siklus palsu.",
        ),
        caution=M(
            "The first h + p - 1 = {k} periods have no trend or cycle. The cycle is rougher than the HP cycle.",
            "{k} periode pertama (h + p - 1) tidak punya tren atau siklus. Siklusnya lebih kasar daripada siklus HP.",
            k=h + p - 1,
        ),
        summary_lines=_cycle_lines(frame["cycle"]),
    )


def _band_text(low: float, high: float) -> tuple[Msg, Msg]:
    keeps = M(
        "The cycle: movements that take between {lo} and {hi} periods to repeat (for quarterly data, 6 to 32 is "
        "the usual business-cycle band of 1.5 to 8 years).",
        "Siklus: gerakan yang berulang dalam {lo} sampai {hi} periode (untuk data kuartalan, 6 sampai 32 adalah "
        "pita siklus bisnis biasa, 1,5 sampai 8 tahun).",
        lo=num(low, 0),
        hi=num(high, 0),
    )
    removes = M(
        "Slower movements (the trend, longer than {hi} periods) and faster ones (noise and seasons, shorter than "
        "{lo} periods).",
        "Gerakan yang lebih lambat (tren, lebih dari {hi} periode) dan yang lebih cepat (derau dan musim, kurang dari "
        "{lo} periode).",
        lo=num(low, 0),
        hi=num(high, 0),
    )
    return keeps, removes


def bk_filter(x, low: float = 6, high: float = 32, K: int = 12) -> FilterResult:
    """Baxter-King band-pass filter: keeps cycles between ``low`` and ``high`` periods long.

    A symmetric moving average with ``2K + 1`` weights that sum to zero, so it
    also removes a linear trend (Baxter and King, 1999). The first and last
    ``K`` periods are lost.
    """
    from statsmodels.tsa.filters.bk_filter import bkfilter

    low, high, K = float(low), float(high), int(K)
    if not 2 <= low < high:
        raise ValueError("need 2 <= low < high (in periods).")
    s = _series(x, min_n=2 * K + 3)
    y = s.to_numpy(dtype=float)
    cyc = np.asarray(bkfilter(y, low=low, high=high, K=K), dtype=float).ravel()
    cycle = np.full(y.size, np.nan)
    cycle[K : y.size - K] = cyc
    frame = pd.DataFrame({"observed": y, "trend": y - cycle, "cycle": cycle}, index=s.index)
    keeps, removes = _band_text(low, high)
    return FilterResult(
        method="Baxter-King band-pass filter",
        method_id="Filter band-pass Baxter-King",
        frame=frame,
        params={"low": low, "high": high, "K": K},
        keeps=keeps,
        removes=removes,
        when=M(
            "You want only the business-cycle band and can lose {k} periods at each end; common in macroeconomics.",
            "Anda hanya butuh pita siklus bisnis dan rela kehilangan {k} periode di tiap ujung; umum di makroekonomi.",
            k=K,
        ),
        caution=M(
            "The last {k} periods are missing, so it cannot tell you about the latest cycle. Here 'trend' is everything "
            "outside the band (trend plus noise).",
            "{k} periode terakhir hilang, jadi filter ini tidak bisa menunjukkan siklus terbaru. Di sini 'trend' adalah "
            "semua di luar pita (tren ditambah derau).",
            k=K,
        ),
        summary_lines=_cycle_lines(frame["cycle"]),
    )


def cf_filter(x, low: float = 6, high: float = 32, drift: bool = True) -> FilterResult:
    """Christiano-Fitzgerald (2003) band-pass filter: like Baxter-King but keeps every period.

    It uses a different, asymmetric set of weights at each date, which is
    best when the series wanders (a random walk), and it loses no data.
    """
    from statsmodels.tsa.filters.cf_filter import cffilter

    low, high = float(low), float(high)
    if not 2 <= low < high:
        raise ValueError("need 2 <= low < high (in periods).")
    s = _series(x)
    y = s.to_numpy(dtype=float)
    cyc, trend = cffilter(y, low=low, high=high, drift=drift)
    frame = pd.DataFrame(
        {
            "observed": y,
            "trend": np.asarray(trend, dtype=float).ravel(),
            "cycle": np.asarray(cyc, dtype=float).ravel(),
        },
        index=s.index,
    )
    keeps, removes = _band_text(low, high)
    return FilterResult(
        method="Christiano-Fitzgerald band-pass filter",
        method_id="Filter band-pass Christiano-Fitzgerald",
        frame=frame,
        params={"low": low, "high": high, "drift": drift},
        keeps=keeps,
        removes=removes,
        when=M(
            "You want the business-cycle band right up to the latest period, for a series that wanders.",
            "Anda ingin pita siklus bisnis sampai periode terakhir, untuk deret yang mengembara.",
        ),
        caution=M(
            "The weights change from date to date, so the cycle near the ends is less reliable and changes as new "
            "data arrive.",
            "Bobotnya berubah dari tanggal ke tanggal, jadi siklus di dekat ujung kurang andal dan berubah saat data "
            "baru datang.",
        ),
        summary_lines=_cycle_lines(frame["cycle"]),
    )


def butterworth(x, low: float = 6, high: float = 32, order: int = 4) -> FilterResult:
    """Butterworth band-pass filter, run forwards and backwards so it does not shift the timing.

    Parameters
    ----------
    x : array-like or Series
    low, high : float
        Shortest and longest cycle to keep, in periods.
    order : int, default 4
        Steepness of the cut-off; higher is sharper but can ring at the ends.
    """
    from scipy.signal import butter, sosfiltfilt

    low, high, order = float(low), float(high), int(order)
    if not 2 <= low < high:
        raise ValueError("need 2 <= low < high (in periods).")
    if order < 1:
        raise ValueError("order must be at least 1.")
    s = _series(x, min_n=3 * (2 * order + 1) + 1)
    y = s.to_numpy(dtype=float)
    # Frequencies as a share of the Nyquist frequency (a cycle of 2 periods).
    sos = butter(order, [2.0 / high, 2.0 / low], btype="bandpass", output="sos")
    cyc = sosfiltfilt(sos, y - y.mean())
    frame = pd.DataFrame({"observed": y, "trend": y - cyc, "cycle": cyc}, index=s.index)
    keeps, removes = _band_text(low, high)
    return FilterResult(
        method="Butterworth band-pass filter",
        method_id="Filter band-pass Butterworth",
        frame=frame,
        params={"low": low, "high": high, "order": order},
        keeps=keeps,
        removes=removes,
        when=M(
            "You want a sharp, engineering-style band-pass that keeps every period, for example for long or high "
            "frequency data.",
            "Anda ingin band-pass yang tajam ala teknik yang mempertahankan semua periode, misalnya untuk data panjang "
            "atau berfrekuensi tinggi.",
        ),
        caution=M(
            "Running forwards and backwards uses future data, and the ends can wobble (ringing). Remove a strong trend "
            "first if the series wanders a lot.",
            "Menjalankan maju dan mundur memakai data masa depan, dan ujungnya bisa bergoyang (ringing). Hilangkan tren "
            "yang kuat dulu bila deret sangat mengembara.",
        ),
        summary_lines=_cycle_lines(frame["cycle"]),
    )


def beveridge_nelson(x, p: int = 2) -> FilterResult:
    """Beveridge-Nelson (1981) decomposition: trend = today's value plus all the growth still expected.

    Fits an AR(p) by OLS to the demeaned changes of the series and uses the
    state space formula of Morley (2002): cycle_t = -e1' F (I - F)^-1 X_t,
    where F is the AR companion matrix and X_t holds the latest demeaned
    changes. The trend is a random walk; the cycle is the temporary part.

    Parameters
    ----------
    x : array-like or Series
        The series in levels (often 100 times its log).
    p : int, default 2
        AR order for the changes.
    """
    p = int(p)
    if p < 1:
        raise ValueError("p must be at least 1.")
    s = _series(x, min_n=3 * p + 10)
    y = s.to_numpy(dtype=float)
    dy = np.diff(y)
    mu = float(dy.mean())
    z = dy - mu
    m = z.size
    X = np.column_stack([z[p - 1 - j : m - 1 - j] for j in range(p)])
    phi, *_ = np.linalg.lstsq(X, z[p:], rcond=None)
    F = np.zeros((p, p))
    F[0, :] = phi
    if p > 1:
        F[1:, :-1] = np.eye(p - 1)
    roots = np.abs(np.linalg.eigvals(F))
    if roots.size and roots.max() >= 1:
        raise ValueError("the AR model for the changes is not stable; try a smaller p.")
    K = F @ np.linalg.inv(np.eye(p) - F)
    cycle = np.full(y.size, np.nan)
    for t in range(p - 1, m):
        state = z[t - np.arange(p)]
        cycle[t + 1] = -float(K[0] @ state)
    frame = pd.DataFrame({"observed": y, "trend": y - cycle, "cycle": cycle}, index=s.index)
    return FilterResult(
        method="Beveridge-Nelson decomposition",
        method_id="Dekomposisi Beveridge-Nelson",
        frame=frame,
        params={"p": p, "ar_coefficients": [float(v) for v in phi], "mean_growth": mu},
        keeps=M(
            "A trend that is where the series would end up once all expected short-run growth has played out, and "
            "the cycle as the gap to that level.",
            "Tren berupa tingkat yang akan dicapai deret setelah semua pertumbuhan jangka pendek yang diharapkan "
            "selesai, dan siklus sebagai selisih terhadap tingkat itu.",
        ),
        removes=M(
            "Nothing: trend plus cycle add back up to the series. The trend itself moves with every permanent shock.",
            "Tidak ada: tren ditambah siklus kembali menjadi deret semula. Trennya sendiri bergerak dengan setiap "
            "guncangan permanen.",
        ),
        when=M(
            "The series wanders (has a unit root) and you want a trend that uses no future data and has a clear "
            "forecasting meaning.",
            "Deret mengembara (memiliki unit root) dan Anda ingin tren yang tidak memakai data masa depan dan punya "
            "makna prediksi yang jelas.",
        ),
        caution=M(
            "The cycle is often small and noisy and depends on the AR order; compare p = 1, 2 and 4.",
            "Siklusnya sering kecil dan berisik serta bergantung pada orde AR; bandingkan p = 1, 2 dan 4.",
        ),
        summary_lines=_cycle_lines(frame["cycle"]),
    )


# ---------------------------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------------------------


def _period(s: pd.Series, period: int | None) -> int:
    if period is None:
        f = _freq_of(s, None)
        period = _PERIODS.get(f or "", 0)
    if not period or int(period) < 2:
        raise ValueError("give the number of periods in a season, for example period=12 for monthly data.")
    return int(period)


def _season_lines(seasonal: pd.Series, period: int, multiplicative: bool = False) -> list[Msg]:
    sea = seasonal.dropna().to_numpy()[:period]
    if sea.size < period:
        return []
    hi, lo = int(np.argmax(sea)), int(np.argmin(sea))
    if multiplicative:
        return [
            M(
                "The highest season is position {h} of each cycle ({hv} times the trend), the lowest position {l} "
                "({lv} times).",
                "Musim tertinggi adalah posisi {h} di setiap siklus ({hvi} kali tren), terendah posisi {l} ({lvi} kali).",
                h=hi + 1,
                l=lo + 1,
                hv=num(sea[hi]),
                lv=num(sea[lo]),
                hvi=num_id(sea[hi]),
                lvi=num_id(sea[lo]),
            )
        ]
    return [
        M(
            "The highest season is position {h} of each cycle ({hv} above the trend), the lowest position {l} ({lv}).",
            "Musim tertinggi adalah posisi {h} di setiap siklus ({hvi} di atas tren), terendah posisi {l} ({lvi}).",
            h=hi + 1,
            l=lo + 1,
            hv=num(sea[hi]),
            lv=num(sea[lo]),
            hvi=num_id(sea[hi]),
            lvi=num_id(sea[lo]),
        )
    ]


def stl(x, period: int | None = None, seasonal: int = 7, robust: bool = False) -> FilterResult:
    """STL: seasonal and trend decomposition using local smoothing (Cleveland et al., 1990).

    Parameters
    ----------
    x : array-like or Series
    period : int, optional
        Periods per season (12 for monthly, 4 for quarterly); taken from the
        date index when it can be.
    seasonal : int, default 7
        Odd smoothing window for the seasonal part; larger keeps the seasons
        more stable over the years.
    robust : bool, default False
        True stops a few odd values from bending the trend and seasons.
    """
    from statsmodels.tsa.seasonal import STL

    s = _series(x)
    per = _period(s, period)
    if s.size < 2 * per:
        raise ValueError(f"STL needs at least two full seasons ({2 * per} values); got {s.size}.")
    if seasonal < 3 or seasonal % 2 == 0:
        raise ValueError("seasonal must be an odd number of at least 3.")
    # Inner and outer loop counts as in R's stl() and Cleveland et al. (1990): 2 and 0, or 1 and 15 when robust.
    res = STL(s.to_numpy(dtype=float), period=per, seasonal=int(seasonal), robust=robust).fit(
        inner_iter=1 if robust else 2, outer_iter=15 if robust else 0
    )
    frame = pd.DataFrame(
        {
            "observed": s.to_numpy(dtype=float),
            "trend": res.trend,
            "seasonal": res.seasonal,
            "remainder": res.resid,
        },
        index=s.index,
    )
    var_r = float(np.var(res.resid))
    strength = (
        max(0.0, 1 - var_r / float(np.var(res.resid + res.seasonal)))
        if np.var(res.resid + res.seasonal)
        else 0.0
    )
    return FilterResult(
        method="STL decomposition (seasonal and trend by local smoothing)",
        method_id="Dekomposisi STL (musim dan tren dengan penghalusan lokal)",
        frame=frame,
        params={"period": per, "seasonal": int(seasonal), "robust": robust},
        keeps=M(
            "Three parts that add up to the series: a smooth trend, a seasonal pattern that may change slowly over "
            "the years, and the remainder.",
            "Tiga bagian yang menjumlah menjadi deret: tren halus, pola musiman yang bisa berubah perlahan dari tahun "
            "ke tahun, dan sisa.",
        ),
        removes=M(
            "Nothing is thrown away. To seasonally adjust, use observed minus seasonal.",
            "Tidak ada yang dibuang. Untuk penyesuaian musiman, pakai observed dikurangi seasonal.",
        ),
        when=M(
            "You want to see or remove the seasons in monthly, quarterly or daily data, and the seasons may shift over "
            "time. Use robust=True if there are a few strange values. For multiplying seasons, take the log first.",
            "Anda ingin melihat atau menghilangkan musim pada data bulanan, kuartalan atau harian, dan musim bisa "
            "bergeser dari waktu ke waktu. Pakai robust=True bila ada beberapa nilai aneh. Untuk musim yang "
            "mengalikan, ambil log dulu.",
        ),
        caution=M(
            "It does not adjust for trading days or holidays such as Eid or Easter; official statistics use X-13 or "
            "TRAMO-SEATS for that.",
            "Metode ini tidak menyesuaikan hari kerja atau hari libur seperti Lebaran atau Paskah; statistik resmi "
            "memakai X-13 atau TRAMO-SEATS untuk itu.",
        ),
        summary_lines=_season_lines(frame["seasonal"], per)
        + [
            M(
                "Seasonal strength {s} on a 0 to 1 scale (Wang, Smith and Hyndman, 2006); above 0.64 is usually called "
                "strong.",
                "Kekuatan musim {si} pada skala 0 sampai 1 (Wang, Smith dan Hyndman, 2006); di atas 0,64 biasanya "
                "disebut kuat.",
                s=num(strength),
                si=num_id(strength),
            )
        ],
    )


def classical_decompose(x, period: int | None = None, multiplicative: bool = False) -> FilterResult:
    """Classical decomposition with centred moving averages (as R's ``decompose``).

    Parameters
    ----------
    x : array-like or Series
    period : int, optional
    multiplicative : bool, default False
        True when the seasonal swings grow with the level (series = trend x
        seasonal x remainder); False when they stay the same size (sum).
    """
    from statsmodels.tsa.seasonal import seasonal_decompose

    s = _series(x)
    per = _period(s, period)
    if s.size < 2 * per:
        raise ValueError(f"needs at least two full seasons ({2 * per} values); got {s.size}.")
    y = s.to_numpy(dtype=float)
    if multiplicative and np.any(y <= 0):
        raise ValueError("a multiplicative decomposition needs all values above zero.")
    res = seasonal_decompose(y, period=per, model="multiplicative" if multiplicative else "additive")
    frame = pd.DataFrame(
        {"observed": y, "trend": res.trend, "seasonal": res.seasonal, "remainder": res.resid}, index=s.index
    )
    half = per // 2
    return FilterResult(
        method="Classical decomposition (" + ("multiplicative" if multiplicative else "additive") + ")",
        method_id="Dekomposisi klasik (" + ("multiplikatif" if multiplicative else "aditif") + ")",
        frame=frame,
        params={"period": per, "multiplicative": multiplicative},
        keeps=M(
            "A trend from a centred moving average over one full season, the same seasonal pattern every year, and the "
            "remainder.",
            "Tren dari rata-rata bergerak terpusat selama satu musim penuh, pola musiman yang sama setiap tahun, dan "
            "sisa.",
        ),
        removes=M(
            "Nothing, but the trend is missing for the first and last {h} periods.",
            "Tidak ada, tetapi tren hilang untuk {h} periode pertama dan terakhir.",
            h=half,
        ),
        when=M(
            "You want a simple, textbook decomposition to teach or to check a first idea.",
            "Anda ingin dekomposisi sederhana ala buku teks untuk mengajar atau memeriksa gagasan awal.",
        ),
        caution=M(
            "It assumes the seasons never change and lets odd values bend everything; STL (stl()) is usually better.",
            "Metode ini menganggap musim tidak pernah berubah dan membiarkan nilai aneh membengkokkan semuanya; STL "
            "(stl()) biasanya lebih baik.",
        ),
        summary_lines=_season_lines(frame["seasonal"], per, multiplicative),
    )


# ---------------------------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------------------------


def moving_average(x, window: int, centered: bool = True) -> FilterResult:
    """Simple moving average: the mean of ``window`` neighbouring values.

    ``centered=True`` averages around each date (as R's ``filter(sides = 2)``);
    ``False`` averages the current and past values only (a trailing average).
    """
    window = int(window)
    if window < 2:
        raise ValueError("window must be at least 2.")
    s = _series(x, min_n=window + 1)
    y = s.to_numpy(dtype=float)
    sm_ = pd.Series(y).rolling(window, center=centered).mean().to_numpy()
    frame = pd.DataFrame({"observed": y, "smoothed": sm_, "remainder": y - sm_}, index=s.index)
    return FilterResult(
        method=f"Moving average ({window} periods, {'centred' if centered else 'trailing'})",
        method_id=f"Rata-rata bergerak ({window} periode, {'terpusat' if centered else 'ke belakang'})",
        frame=frame,
        params={"window": window, "centered": centered},
        keeps=M(
            "The general level, with wiggles shorter than about {w} periods smoothed away.",
            "Tingkat umum, dengan goyangan yang lebih pendek dari sekitar {w} periode dihaluskan.",
            w=window,
        ),
        removes=M(
            "Short-run noise. A window equal to the season length (for example 12 months) also removes the seasons.",
            "Derau jangka pendek. Jendela sepanjang musim (misalnya 12 bulan) juga menghilangkan musim.",
        ),
        when=M(
            "You want a quick, easy-to-explain smooth line for a chart."
            + (" A trailing average uses no future data, so it suits dashboards." if not centered else ""),
            "Anda ingin garis halus yang cepat dan mudah dijelaskan untuk grafik."
            + (
                " Rata-rata ke belakang tidak memakai data masa depan, jadi cocok untuk dasbor."
                if not centered
                else ""
            ),
        ),
        caution=M(
            "Values at the ends are missing, and a trailing average lags behind turning points.",
            "Nilai di ujung hilang, dan rata-rata ke belakang tertinggal di titik balik.",
        ),
    )


def _es_texts(trend: bool, seasonal: bool) -> tuple[str, str, Msg, Msg, Msg, Msg]:
    if seasonal:
        name, name_id = "Holt-Winters exponential smoothing", "Exponential smoothing Holt-Winters"
        keeps = M(
            "A level, a trend and a seasonal pattern, each updated a little every period.",
            "Tingkat, tren dan pola musiman, masing-masing diperbarui sedikit setiap periode.",
        )
        when = M(
            "The series has a trend and regular seasons and you want simple, strong forecasts.",
            "Deret punya tren dan musim yang teratur dan Anda ingin prediksi yang sederhana dan kuat.",
        )
    elif trend:
        name, name_id = "Holt's linear trend smoothing", "Penghalusan tren linear Holt"
        keeps = M(
            "A level and a trend (slope), each updated a little every period.",
            "Tingkat dan tren (kemiringan), masing-masing diperbarui sedikit setiap periode.",
        )
        when = M("The series has a trend but no seasons.", "Deret punya tren tetapi tidak punya musim.")
    else:
        name, name_id = "Simple exponential smoothing", "Exponential smoothing sederhana"
        keeps = M(
            "A level that is updated a little every period: recent values count more than old ones.",
            "Tingkat yang diperbarui sedikit setiap periode: nilai terbaru lebih berbobot daripada nilai lama.",
        )
        when = M(
            "The series has no clear trend or seasons and you want a short-run forecast.",
            "Deret tidak punya tren atau musim yang jelas dan Anda ingin prediksi jangka pendek.",
        )
    removes = M("Random noise from period to period.", "Derau acak dari periode ke periode.")
    caution = M(
        "It is a forecasting method, not a test: it says nothing about causes, and its intervals assume the "
        "pattern continues.",
        "Ini metode prediksi, bukan uji: tidak mengatakan apa pun tentang sebab, dan selangnya menganggap pola "
        "berlanjut.",
    )
    return name, name_id, keeps, removes, when, caution


def exp_smoothing(
    x,
    trend: str | None = None,
    seasonal: str | None = None,
    period: int | None = None,
    damped: bool = False,
    **fit_kwargs,
) -> FilterResult:
    """Exponential smoothing: simple, Holt (trend) or Holt-Winters (trend and seasons).

    A thin wrapper around statsmodels' ``ExponentialSmoothing``; the fitted
    model is in ``result.params["model"]`` and can be passed to
    :func:`plainmetrics.explain`.

    Parameters
    ----------
    x : array-like or Series
    trend : {None, "add", "mul"}
    seasonal : {None, "add", "mul"}
    period : int, optional
        Periods per season, needed when ``seasonal`` is set.
    damped : bool, default False
        Let the trend flatten out over the forecast horizon.
    **fit_kwargs
        Passed to ``.fit()``, for example ``smoothing_level=0.3``.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    for name, val in (("trend", trend), ("seasonal", seasonal)):
        if val not in (None, "add", "mul"):
            raise ValueError(f"{name} must be None, 'add' or 'mul'; got {val!r}.")
    if damped and trend is None:
        raise ValueError("damped=True needs a trend.")
    s = _series(x)
    per = _period(s, period) if seasonal else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            s.to_numpy(dtype=float), trend=trend, seasonal=seasonal, seasonal_periods=per, damped_trend=damped
        ).fit(**fit_kwargs)
    name, name_id, keeps, removes, when, caution = _es_texts(trend is not None, seasonal is not None)
    frame = pd.DataFrame(
        {"observed": s.to_numpy(dtype=float), "smoothed": model.fittedvalues, "remainder": model.resid},
        index=s.index,
    )
    a = float(model.params["smoothing_level"])
    lines = [
        M(
            "Smoothing level alpha = {a}: close to 1 follows the latest value, close to 0 averages over a long past.",
            "Penghalusan tingkat alpha = {ai}: mendekati 1 mengikuti nilai terbaru, mendekati 0 merata-rata masa lalu "
            "yang panjang.",
            a=num(a),
            ai=num_id(a),
        )
    ]
    return FilterResult(
        method=name,
        method_id=name_id,
        frame=frame,
        params={"trend": trend, "seasonal": seasonal, "period": per, "damped": damped, "model": model},
        keeps=keeps,
        removes=removes,
        when=when,
        caution=caution,
        summary_lines=lines,
    )


def ets(
    x,
    error: str = "add",
    trend: str | None = None,
    seasonal: str | None = None,
    period: int | None = None,
    damped: bool = False,
) -> FilterResult:
    """ETS (error, trend, season) state space model, which gives exponential smoothing proper forecast intervals.

    A wrapper around statsmodels' ``ETSModel``; the fitted model is in
    ``result.params["model"]`` and can be passed to :func:`plainmetrics.explain`.
    """
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    if error not in ("add", "mul"):
        raise ValueError("error must be 'add' or 'mul'.")
    for name, val in (("trend", trend), ("seasonal", seasonal)):
        if val not in (None, "add", "mul"):
            raise ValueError(f"{name} must be None, 'add' or 'mul'; got {val!r}.")
    s = _series(x)
    per = _period(s, period) if seasonal else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            s.to_numpy(dtype=float),
            error=error,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=per,
            damped_trend=damped,
        ).fit(disp=False)
    name, name_id, keeps, removes, when, caution = _es_texts(trend is not None, seasonal is not None)
    code = f"ETS({error[0].upper()},{(trend or 'n')[0].upper()}{'d' if damped else ''},{(seasonal or 'n')[0].upper()})"
    frame = pd.DataFrame(
        {"observed": s.to_numpy(dtype=float), "smoothed": model.fittedvalues, "remainder": model.resid},
        index=s.index,
    )
    return FilterResult(
        method=f"{code} state space model ({name.lower()})",
        method_id=f"Model state space {code} ({name_id.lower()})",
        frame=frame,
        params={
            "error": error,
            "trend": trend,
            "seasonal": seasonal,
            "period": per,
            "damped": damped,
            "model": model,
        },
        keeps=keeps,
        removes=removes,
        when=when,
        caution=caution,
        summary_lines=[
            M(
                "AIC = {a}, BIC = {b}; compare ETS models fitted to the same data, lower is better.",
                "AIC = {ai}, BIC = {bi}; bandingkan model ETS pada data yang sama, lebih rendah lebih baik.",
                a=num(model.aic),
                b=num(model.bic),
                ai=num_id(model.aic),
                bi=num_id(model.bic),
            )
        ],
    )


# ---------------------------------------------------------------------------------------------
# Kalman filter: unobserved components
# ---------------------------------------------------------------------------------------------

_LEVELS = {
    "local level": "llevel",
    "local linear trend": "lltrend",
    "smooth trend": "strend",
    "random walk": "rwalk",
    "random walk with drift": "rwdrift",
    "deterministic trend": "dtrend",
}


def kalman(
    x, level: str = "local level", seasonal: int | None = None, cycle: bool = False, smoothed: bool = True
) -> FilterResult:
    """Kalman filter and smoother for an unobserved components (structural time series) model.

    Parameters
    ----------
    x : array-like or Series
    level : str, default "local level"
        "local level" (a level that wanders), "local linear trend" (a level
        and a slope that both wander), "smooth trend", "random walk",
        "random walk with drift" or "deterministic trend".
    seasonal : int, optional
        Periods per season, to add a seasonal component.
    cycle : bool, default False
        Add a stochastic cycle.
    smoothed : bool, default True
        True uses all the data for each date (the Kalman smoother); False uses
        only the data up to each date (the Kalman filter), for real-time use.

    Returns
    -------
    FilterResult
        Columns "observed", "level" (plus "slope", "seasonal", "cycle" when
        modelled) and "remainder". ``params["model"]`` holds the fitted
        statsmodels model, which :func:`plainmetrics.explain` reads.
    """
    from statsmodels.tsa.statespace.structural import UnobservedComponents

    if level not in _LEVELS:
        raise ValueError(f"level must be one of {sorted(_LEVELS)}; got {level!r}.")
    s = _series(x)
    if seasonal is not None and int(seasonal) < 2:
        raise ValueError("seasonal must be at least 2 periods.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uc = UnobservedComponents(
            s.to_numpy(dtype=float),
            level=_LEVELS[level],
            seasonal=seasonal,
            cycle=cycle,
            stochastic_cycle=cycle,
            damped_cycle=cycle,
            use_exact_diffuse=True,
        )
        # The likelihood is often flat, so the default optimizer can stop early; polish with Nelder-Mead and BFGS.
        first = uc.fit(disp=False)
        polished = uc.fit(start_params=first.params, method="nm", maxiter=5000, disp=False)
        model = uc.fit(start_params=polished.params, method="bfgs", maxiter=1000, gtol=1e-10, disp=False)
    kind = "smoothed" if smoothed else "filtered"
    cols: dict[str, Any] = {"observed": s.to_numpy(dtype=float)}
    comp_level = getattr(model, "level", None)
    if comp_level is not None:
        cols["level"] = np.asarray(comp_level[kind], dtype=float)
    trend = getattr(model, "trend", None)
    if trend is not None and level in ("local linear trend", "smooth trend"):
        cols["slope"] = np.asarray(trend[kind], dtype=float)
    if seasonal is not None:
        cols["seasonal"] = np.asarray(model.seasonal[kind], dtype=float)
    if cycle:
        cols["cycle"] = np.asarray(model.cycle[kind], dtype=float)
    fitted = sum(np.asarray(v) for k, v in cols.items() if k in ("level", "seasonal", "cycle"))
    cols["remainder"] = cols["observed"] - fitted
    frame = pd.DataFrame(cols, index=s.index)
    signal = model.params
    names = list(model.model.param_names)
    lines = []
    if "sigma2.irregular" in names and "sigma2.level" in names:
        irr = float(signal[names.index("sigma2.irregular")])
        lev = float(signal[names.index("sigma2.level")])
        q = lev / irr if irr > 0 else float("inf")
        lines.append(
            M(
                "Signal-to-noise ratio q = {q} (level variance / noise variance): small q means a steady level hidden in "
                "noise, large q a level that moves with almost every value.",
                "Rasio sinyal terhadap derau q = {qi} (varians level / varians derau): q kecil berarti level stabil yang "
                "tersembunyi dalam derau, q besar berarti level yang bergerak hampir di setiap nilai.",
                q=num(q),
                qi=num_id(q),
            )
        )
    lines.append(
        M(
            "Log-likelihood = {l}, AIC = {a}.",
            "Log-likelihood = {li}, AIC = {ai}.",
            l=num(model.llf),
            a=num(model.aic),
            li=num_id(model.llf),
            ai=num_id(model.aic),
        )
    )
    return FilterResult(
        method=f"Kalman {'smoother' if smoothed else 'filter'}: {level} model"
        + (f" with {seasonal}-period seasons" if seasonal else "")
        + (" and a cycle" if cycle else ""),
        method_id=f"{'Kalman smoother' if smoothed else 'Filter Kalman'}: model {level}"
        + (f" dengan musim {seasonal} periode" if seasonal else "")
        + (" dan siklus" if cycle else ""),
        frame=frame,
        params={"level": level, "seasonal": seasonal, "cycle": cycle, "smoothed": smoothed, "model": model},
        keeps=M(
            "The hidden level (and slope, seasons or cycle if asked) behind the noisy data, with the model deciding "
            "how much each new value should move it.",
            "Level tersembunyi (dan kemiringan, musim atau siklus bila diminta) di balik data yang berisik, dengan model "
            "yang menentukan seberapa besar setiap nilai baru menggesernya.",
        ),
        removes=M(
            "Measurement noise: the part of each value that is a one-off.",
            "Derau pengukuran: bagian dari setiap nilai yang hanya sekali terjadi.",
        ),
        when=M(
            "You want a trend whose smoothness is estimated from the data rather than chosen by you, with missing "
            "values or real-time updates handled naturally. Use smoothed=False for real-time estimates.",
            "Anda ingin tren yang kehalusannya diestimasi dari data, bukan dipilih sendiri, dengan nilai hilang atau "
            "pembaruan waktu nyata yang tertangani secara alami. Pakai smoothed=False untuk estimasi waktu nyata.",
        ),
        caution=M(
            "The smoothed path uses future data. With short series the variances are hard to pin down, so check that "
            "the level looks sensible on a plot.",
            "Jalur smoothed memakai data masa depan. Pada deret pendek, varians sulit dipastikan, jadi periksa di "
            "grafik bahwa levelnya masuk akal.",
        ),
        summary_lines=lines,
    )


# ---------------------------------------------------------------------------------------------
# explain() readers for state space and smoothing models
# ---------------------------------------------------------------------------------------------


def kind_of(model) -> str | None:
    inner = type(getattr(model, "model", None)).__name__
    if inner == "UnobservedComponents":
        return "unobserved_components"
    if inner == "ExponentialSmoothing" or type(model).__name__ == "HoltWintersResults":
        return "exp_smoothing"
    if inner == "ETSModel":
        return "ets"
    return None


def _params_named(model) -> pd.Series:
    p = model.params
    if isinstance(p, pd.Series):
        return p
    names = getattr(model.model, "param_names", None) or [f"x{i}" for i in range(np.size(p))]
    return pd.Series(np.asarray(p, dtype=float).ravel(), index=list(names))


def explain_uc(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a statsmodels UnobservedComponents fit (Kalman filter)."""
    params = _params_named(model)
    try:
        ci = pd.DataFrame(np.asarray(model.conf_int(alpha=alpha), dtype=float), index=params.index)
    except Exception:  # noqa: BLE001
        ci = pd.DataFrame(np.nan, index=params.index, columns=[0, 1])
    pvals = _params_named_values(model, getattr(model, "pvalues", None), params.index)
    coefs = []
    words = {
        "sigma2.irregular": (
            "the noise around the level (one-off surprises)",
            "derau di sekitar level (kejutan sekali terjadi)",
        ),
        "sigma2.level": (
            "how much the level moves each period",
            "seberapa besar level bergerak setiap periode",
        ),
        "sigma2.trend": (
            "how much the slope moves each period",
            "seberapa besar kemiringan bergerak setiap periode",
        ),
        "sigma2.seasonal": (
            "how much the seasons change each period",
            "seberapa besar musim berubah setiap periode",
        ),
        "sigma2.cycle": ("the size of the cycle's shocks", "ukuran guncangan siklus"),
    }
    for name in params.index:
        n = str(name)
        b = float(params[name])
        if n in words:
            sent = M(
                "{n}: variance of {w} = {b}, so a typical move is about {s}{c}.",
                "{n}: varians {wi} = {bi}, jadi gerakan umumnya sekitar {si}{c}.",
                n=n,
                w=words[n][0],
                wi=words[n][1],
                b=num(b),
                bi=num_id(b),
                s=num(np.sqrt(max(b, 0))),
                si=num_id(np.sqrt(max(b, 0))),
                c=ci_msg(ci.loc[name, 0], ci.loc[name, 1], alpha),
            )
        elif n.startswith("frequency.cycle"):
            per = 2 * np.pi / b if b > 0 else float("inf")
            sent = M(
                "{n}: the cycle repeats about every {p} periods{c}.",
                "{n}: siklus berulang sekitar setiap {pi} periode{c}.",
                n=n,
                p=num(per, 1),
                pi=num_id(per, 1),
                c=ci_msg(ci.loc[name, 0], ci.loc[name, 1], alpha),
            )
        elif n.startswith("damping.cycle"):
            sent = M(
                "{n}: each period the cycle keeps {b} of its size, so it fades out{c}.",
                "{n}: setiap periode siklus mempertahankan {bi} ukurannya, jadi memudar{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=ci_msg(ci.loc[name, 0], ci.loc[name, 1], alpha),
            )
        else:
            sent = M(
                "{n}: {b}{c}.",
                "{n}: {bi}{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                c=ci_msg(ci.loc[name, 0], ci.loc[name, 1], alpha),
            )
        coefs.append(coef(n, b, ci.loc[name, 0], ci.loc[name, 1], pvals.get(name), alpha, sent))
    spec = getattr(model.model, "trend_specification", "") or ""
    about = M(
        "An unobserved components (structural time series) model splits the series into parts you cannot see "
        "directly, such as a level, a slope, seasons and noise, and the Kalman filter tracks them over time. The "
        "variances below say how fast each part moves.",
        "Model unobserved components (deret waktu struktural) membagi deret menjadi bagian yang tidak terlihat "
        "langsung, seperti level, kemiringan, musim dan derau, dan filter Kalman melacaknya dari waktu ke waktu. "
        "Varians di bawah menunjukkan seberapa cepat setiap bagian bergerak.",
    )
    reading = M(
        "A variance of zero means that part does not move at all (for example a fixed slope). Compare each variance "
        "with the noise variance.",
        "Varians nol berarti bagian itu sama sekali tidak bergerak (misalnya kemiringan tetap). Bandingkan setiap "
        "varians dengan varians derau.",
    )
    fit = [
        M(
            "Log-likelihood = {l}, AIC = {a}, BIC = {b}.",
            "Log-likelihood = {li}, AIC = {ai}, BIC = {bi}.",
            l=num(model.llf),
            a=num(model.aic),
            b=num(model.bic),
            li=num_id(model.llf),
            ai=num_id(model.aic),
            bi=num_id(model.bic),
        )
    ]
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        from ._ext import Residuals, run
        from .autocorrelation import ljung_box
        from .normality import jarque_bera

        burn = int(getattr(model, "loglikelihood_burn", 0) or 0)
        resid = np.asarray(model.resid, dtype=float)[burn:]
        run(results, notes, "Ljung-Box", ljung_box, Residuals(resid), alpha=alpha)
        run(results, notes, "Jarque-Bera", jarque_bera, Residuals(resid), alpha=alpha)
    return report(
        model=M(
            f"Unobserved components model ({spec or 'structural time series'}) with the Kalman filter",
            f"Model unobserved components ({spec or 'deret waktu struktural'}) dengan filter Kalman",
        ),
        about=about,
        reading=reading,
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=f"Checks for this model (n = {int(model.nobs)})",
    )


def _params_named_values(model, values, index) -> dict:
    if values is None:
        return {}
    arr = np.asarray(values, dtype=float).ravel()
    return dict(zip(index, arr, strict=False)) if arr.size == len(index) else {}


def explain_es(model, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of statsmodels exponential smoothing (Holt-Winters) or ETS fits."""
    kind = kind_of(model)
    inner = model.model
    params = model.params if isinstance(model.params, dict) else None
    if params is None:
        p = _params_named(model)
        params = {str(k): float(v) for k, v in p.items()}
    trend = getattr(inner, "trend", None)
    seasonal = getattr(inner, "seasonal", None)
    has_trend = bool(trend) and trend not in ("None", None)
    has_season = bool(seasonal) and seasonal not in ("None", None)
    name, name_id, keeps, removes, when, caution = _es_texts(has_trend, has_season)
    coefs = []
    texts = {
        "smoothing_level": ("the level", "level"),
        "alpha": ("the level", "level"),
        "smoothing_trend": ("the slope", "kemiringan"),
        "beta": ("the slope", "kemiringan"),
        "smoothing_seasonal": ("the seasons", "musim"),
        "gamma": ("the seasons", "musim"),
    }
    for key, val in params.items():
        if key not in texts and key not in ("damping_trend", "phi"):
            continue
        if val is None or not np.isfinite(float(val)):
            continue
        b = float(val)
        if key in ("damping_trend", "phi"):
            sent = M(
                "{n}: the trend keeps {b} of its strength each step ahead, so long forecasts flatten out.",
                "{n}: tren mempertahankan {bi} kekuatannya setiap langkah ke depan, jadi prediksi jauh mendatar.",
                n=key,
                b=num(b),
                bi=num_id(b),
            )
        else:
            w = texts[key]
            sent = M(
                "{n}: each new value moves {w} {p}% of the way toward itself; close to 100% follows the latest value, "
                "close to 0% keeps {w} steady.",
                "{n}: setiap nilai baru menggeser {wi} {pi}% ke arahnya; mendekati 100% mengikuti nilai terbaru, "
                "mendekati 0% menjaga {wi} tetap stabil.",
                n=key,
                w=w[0],
                wi=w[1],
                p=num(100 * b, 0),
                pi=num_id(100 * b, 0),
            )
        coefs.append(coef(key, b, None, None, None, alpha, sent))
    fit = []
    sse = getattr(model, "sse", None)
    if sse is not None:
        fit.append(
            M(
                "Sum of squared one-step errors = {s}.",
                "Jumlah kuadrat galat satu langkah = {si}.",
                s=num(sse),
                si=num_id(sse),
            )
        )
    aic = getattr(model, "aic", None)
    if aic is not None and np.isfinite(aic):
        fit.append(
            M(
                "AIC = {a}; lower is better when comparing on the same data.",
                "AIC = {ai}; lebih rendah lebih baik saat membandingkan pada data yang sama.",
                a=num(aic),
                ai=num_id(aic),
            )
        )
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        from ._ext import Residuals, run
        from .autocorrelation import ljung_box

        run(
            results,
            notes,
            "Ljung-Box",
            ljung_box,
            Residuals(np.asarray(model.resid, dtype=float)),
            alpha=alpha,
        )
    label = name if kind == "exp_smoothing" else f"ETS model ({name.lower()})"
    label_id = name_id if kind == "exp_smoothing" else f"Model ETS ({name_id.lower()})"
    return report(
        model=M(label, label_id),
        about=M(keeps.en + " " + when.en, keeps.id + " " + when.id),
        reading=M(
            "The smoothing values say how fast each part reacts to new data. " + caution.en,
            "Nilai penghalusan menunjukkan seberapa cepat setiap bagian bereaksi pada data baru. "
            + caution.id,
        ),
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=f"Checks for this model (n = {int(getattr(model, 'nobs', len(model.resid)))})",
    )


READERS = {"unobserved_components": explain_uc, "exp_smoothing": explain_es, "ets": explain_es}
