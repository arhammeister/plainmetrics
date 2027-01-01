"""Mortality: life tables, survival chances, graduation, mortality forecasts and A/E (added in 0.5.0).

One call each:

- :func:`life_table` - a full life table (lx, dx, qx, px, Lx, Tx, life expectancy) from death
  probabilities qx, survivors lx, or deaths and exposures.
- :func:`survival_probability` - the chance of living t more years, of dying within t years, and
  of dying in a window that starts later (u|tq), also at fractional ages.
- :func:`graduate` - smooth rough death rates: Whittaker-Henderson, or the Gompertz and Makeham
  laws fitted by Poisson maximum likelihood, with a chi-square check of the fit.
- :func:`lee_carter` and :func:`cbd_model` - fit and forecast death rates over calendar years.
- :func:`multiple_decrement` - a table with several causes of leaving (death, disability,
  withdrawal...) and the rates each cause would have alone.
- :func:`actual_vs_expected` - actual deaths divided by expected deaths, with an exact Poisson
  interval.

The numbers match R's lifecontingencies (probs2lifetable, exn, Tx, pxt, qxt, qxt.prime.fromMdt),
glm and poisson.test; see ``tests/test_mortality.py`` and ``tests/reference/mortality.R``.
:mod:`plainmetrics.life_insurance` prices annuities and policies with these tables.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._advice_core import Msg
from ._calc import CalcResult, Figure, M, add_columns, calc, need_matplotlib, num, pct
from ._result import format_p

__all__ = [
    "life_table",
    "survival_probability",
    "graduate",
    "lee_carter",
    "cbd_model",
    "multiple_decrement",
    "actual_vs_expected",
]

#: Largest number of ages in a table (ages 0 to 200 at most).
MAX_AGES = 201
#: Largest number of calendar years in a Lee-Carter or CBD fit.
MAX_YEARS = 300
#: Largest number of rows in an input table.
MAX_ROWS = 100_000
#: Largest total count for the exact Poisson test.
MAX_COUNT = 1_000_000

add_columns(
    {
        "age": "umur",
        "lx": "lx",
        "dx": "dx",
        "qx": "qx",
        "px": "px",
        "mx": "mx",
        "Lx": "Lx",
        "Tx": "Tx",
        "ex": "ex",
        "ex_curtate": "ex_bulat",
        "symbol": "simbol",
        "probability": "peluang",
        "deaths": "kematian",
        "exposure": "eksposur",
        "crude_rate": "laju_kasar",
        "graduated_rate": "laju_halus",
        "graduated_qx": "qx_halus",
        "expected_deaths": "kematian_harapan",
        "std_deviation": "deviasi_baku",
        "parameter": "parameter",
        "estimate": "estimasi",
        "se": "galat_baku",
        "a": "a",
        "b": "b",
        "year": "tahun",
        "k": "k",
        "lower": "batas_bawah",
        "upper": "batas_atas",
        "k1": "k1",
        "k2": "k2",
        "k1_lower": "k1_bawah",
        "k1_upper": "k1_atas",
        "k2_lower": "k2_bawah",
        "k2_upper": "k2_atas",
        "d_total": "d_total",
        "q_total": "q_total",
        "p_total": "p_total",
        "group": "kelompok",
        "actual": "aktual",
        "expected": "harapan",
        "ae_ratio": "rasio_ah",
        "p_value": "nilai_p",
    }
)

_ALIASES: dict[str, tuple[str, ...]] = {
    "age": ("age", "umur", "usia", "x"),
    "qx": ("qx", "q_x", "q"),
    "lx": ("lx", "l_x", "l"),
    "mx": ("mx", "m_x", "m"),
    "deaths": ("deaths", "death", "kematian", "dx", "d"),
    "exposure": ("exposure", "exposures", "central_exposure", "eksposur", "paparan", "etr"),
    "rate": ("rate", "crude_rate", "mx", "m", "laju"),
    "qrate": ("qx", "q", "rate", "laju"),
    "year": ("year", "tahun", "t"),
    "actual": ("actual", "observed", "deaths", "claims", "aktual", "kematian"),
}


# --------------------------------------------------------------------------------------------
# Input helpers (also used by plainmetrics.life_insurance)
# --------------------------------------------------------------------------------------------


def _frame(data: Any, func: str) -> pd.DataFrame:
    """A DataFrame from a DataFrame, a dict of columns or a list of row dicts."""
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, dict):
        try:
            df = pd.DataFrame(data)
        except ValueError as exc:
            raise ValueError(f"{func}: the columns must all have the same length.") from exc
    elif isinstance(data, (list, tuple)) and data and all(isinstance(r, dict) for r in data):
        df = pd.DataFrame(list(data))
    else:
        raise TypeError(
            f"{func}: give a table (a pandas DataFrame, a dict of columns or a list of rows), "
            f"not {type(data).__name__}."
        )
    if len(df) == 0:
        raise ValueError(f"{func}: the table is empty; give at least one row.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"{func}: the table has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    return df


def _find(df: pd.DataFrame, wanted: str, given: Any, func: str, required: bool = True) -> Any:
    """The column for ``wanted``: the name given, or a usual name (any case)."""
    cols = ", ".join(map(str, df.columns))
    if given is not None and not (given == wanted and given not in df.columns):
        if not isinstance(given, str):
            raise TypeError(f"{func}: {wanted} must be a column name (text), not {type(given).__name__}.")
        if given not in df.columns:
            raise ValueError(f"{func}: there is no column called {given!r}. The columns are: {cols}.")
        return given
    lower = {str(c).lower(): c for c in df.columns}
    for name in _ALIASES[wanted]:
        if name in lower:
            return lower[name]
    if required:
        shown = wanted if wanted not in ("qrate",) else "rate"
        raise ValueError(
            f"{func}: could not find the {shown} column. Name it {shown!r} or pass "
            f"{shown}='your column'. The columns are: {cols}."
        )
    return None


def _numbers(df: pd.DataFrame, col: Any, func: str, what: str) -> np.ndarray:
    """A column as finite floats that are 0 or more."""
    try:
        x = pd.to_numeric(df[col], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{func}: the {what} column {str(col)!r} must hold numbers only.") from exc
    if not np.all(np.isfinite(x)):
        raise ValueError(
            f"{func}: the {what} column has missing or infinite values; fill them in or drop those rows."
        )
    if (x < 0).any():
        raise ValueError(f"{func}: the {what} column has negative values; {what} cannot be below 0.")
    return np.asarray(x, dtype=float)


def _whole_ages(x: np.ndarray, func: str) -> np.ndarray:
    """Ages as whole numbers from 0 to 200, one row each, one year apart."""
    if not np.allclose(x, np.round(x)):
        raise ValueError(f"{func}: ages must be whole numbers (age last birthday), like 40, 41, 42.")
    ages = np.round(x).astype(int)
    if len(ages) > MAX_AGES or ages.max() > MAX_AGES - 1:
        raise ValueError(f"{func}: ages must lie between 0 and {MAX_AGES - 1}.")
    if len(ages) > 1 and not np.all(np.diff(ages) == 1):
        raise ValueError(
            f"{func}: the ages must go up one year at a time with no gaps or repeats (sorted from youngest)."
        )
    return np.asarray(ages, dtype=int)


def _sorted_by(df: pd.DataFrame, col: Any, func: str) -> tuple[pd.DataFrame, np.ndarray]:
    raw = _numbers(df, col, func, "age")
    order = np.argsort(raw, kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    return df, _whole_ages(raw[order], func)


def _positive_number(x: Any, func: str, what: str, upper: float = 1e15) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: {what} must be a number, not {type(x).__name__}.")
    v = float(x)
    if not math.isfinite(v) or v <= 0 or v > upper:
        raise ValueError(f"{func}: {what} must be a positive number (at most {upper:g}); got {x!r}.")
    return v


def _whole(x: Any, func: str, what: str, low: int, high: int) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: {what} must be a whole number, not {type(x).__name__}.")
    if not math.isfinite(float(x)) or float(x) != round(float(x)):
        raise ValueError(f"{func}: {what} must be a whole number; got {x!r}.")
    v = int(round(float(x)))
    if v < low or v > high:
        raise ValueError(f"{func}: {what} must be between {low} and {high}; got {v}.")
    return v


def _conf(conf: Any, func: str) -> float:
    if isinstance(conf, bool) or not isinstance(conf, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: conf must be a number such as 0.95.")
    c = float(conf)
    if not 0.5 <= c < 1:
        raise ValueError(f"{func}: conf must be at least 0.5 and below 1 (for example 0.95); got {conf!r}.")
    return c


def _lx_from_q(q: np.ndarray, radix: float) -> np.ndarray:
    surv = np.cumprod(np.concatenate([[1.0], 1.0 - q[:-1]]))
    return np.asarray(radix * surv, dtype=float)


def _close(ages: np.ndarray, q: np.ndarray, func: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """End the table with q = 1: add one age with q = 1 when the last q is below 1."""
    early = np.flatnonzero(q[:-1] >= 1)
    if early.size:
        a = int(ages[early[0]])
        raise ValueError(
            f"{func}: qx is 1 at age {a}, so nobody is left for the older ages; remove the ages after {a}."
        )
    if q[-1] < 1:
        if ages[-1] >= MAX_AGES - 1:
            raise ValueError(f"{func}: the last qx must be 1 when the table reaches age {MAX_AGES - 1}.")
        return np.append(ages, ages[-1] + 1), np.append(q, 1.0), True
    return ages, q, False


def _from_lx(ages: np.ndarray, lx: np.ndarray, func: str) -> tuple[np.ndarray, np.ndarray]:
    """Clean survivors: drop trailing zeros, check they never rise."""
    if lx[0] <= 0:
        raise ValueError(f"{func}: lx at the first age must be above 0 (the number of people alive).")
    keep = np.flatnonzero(lx > 0)
    last = int(keep[-1])
    if np.any(lx[: last + 1] <= 0):
        raise ValueError(
            f"{func}: lx is 0 at an age before the end, then above 0 again; check the lx column."
        )
    ages, lx = ages[: last + 1], lx[: last + 1]
    if np.any(np.diff(lx) > 1e-9 * lx[0]):
        k = int(np.flatnonzero(np.diff(lx) > 1e-9 * lx[0])[0])
        raise ValueError(
            f"{func}: lx goes up from age {ages[k]} to {ages[k + 1]}; survivors can only go down."
        )
    return ages, np.minimum.accumulate(lx)


def _columns(ages: np.ndarray, lx: np.ndarray) -> pd.DataFrame:
    """Every life-table column from survivors (everyone dies within the last age)."""
    nxt = np.append(lx[1:], 0.0)
    dx = lx - nxt
    qx = dx / lx
    big_l = nxt + 0.5 * dx
    big_t = big_l[::-1].cumsum()[::-1]
    later = nxt[::-1].cumsum()[::-1]
    return pd.DataFrame(
        {
            "age": ages,
            "lx": lx,
            "dx": dx,
            "qx": qx,
            "px": 1.0 - qx,
            "mx": dx / big_l,
            "Lx": big_l,
            "Tx": big_t,
            "ex": big_t / lx,
            "ex_curtate": later / lx,
        }
    )


def _table_arrays(table: Any, func: str) -> tuple[np.ndarray, np.ndarray]:
    """Ages and survivors lx (closed: everyone dies within the last age) of any life table input.

    Accepts a result of :func:`life_table`, or a table with an age column and qx or lx.
    """
    if isinstance(table, CalcResult):
        if "life_table" not in table.tables:
            raise ValueError(
                f"{func}: give a result of pm.life_table(...) or a table with age and qx (or lx)."
            )
        tab = table.tables["life_table"]
        return tab["age"].to_numpy(dtype=int), tab["lx"].to_numpy(dtype=float)
    df = _frame(table, func)
    age_col = _find(df, "age", None, func)
    df, ages = _sorted_by(df, age_col, func)
    lx_col = _find(df, "lx", None, func, required=False)
    if lx_col is not None:
        return _from_lx(ages, _numbers(df, lx_col, func, "lx"), func)
    q_col = _find(df, "qx", None, func, required=False)
    if q_col is None:
        raise ValueError(
            f"{func}: the table needs a qx (or lx) column next to age, or use pm.life_table first."
        )
    q = _numbers(df, q_col, func, "qx")
    if (q > 1).any():
        raise ValueError(f"{func}: qx values are probabilities and cannot be above 1.")
    ages, q, _ = _close(ages, q, func)
    return ages, _lx_from_q(q, 100000.0)


def _l_at(ages: np.ndarray, lx: np.ndarray, y: np.ndarray | float) -> np.ndarray:
    """Survivors at any (fractional) age, straight line within each year (UDD); 0 past the end."""
    full = np.append(lx, 0.0)
    pos = np.asarray(y, dtype=float) - ages[0]
    pos = np.clip(pos, 0.0, len(lx))
    k = np.minimum(np.floor(pos).astype(int), len(lx))
    frac = pos - k
    upper = np.minimum(k + 1, len(lx))
    return np.asarray(full[k] - frac * (full[k] - full[upper]), dtype=float)


def _rate_txt(x: float) -> str:
    """A small rate or probability with four significant figures."""
    if not math.isfinite(x):
        return "n/a"
    return f"{x:.4g}"


# --------------------------------------------------------------------------------------------
# Life table
# --------------------------------------------------------------------------------------------


def _life_plot(result: CalcResult, ax: Any = None, *, what: str = "lx", **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["life_table"]
    if what not in ("lx", "dx", "qx", "ex"):
        raise ValueError("plot: what must be 'lx', 'dx', 'qx' or 'ex'.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tab["age"], tab[what], color="#2563eb", **kwargs)
    if what == "qx":
        ax.set_yscale("log")
    ax.set_xlabel("age")
    ax.set_ylabel(what)
    titles = {
        "lx": "Survivors by age (lx)",
        "dx": "Deaths in each year of age (dx)",
        "qx": "Chance of dying within the year (qx, log scale)",
        "ex": "Life expectancy (ex)",
    }
    ax.set_title(titles[what])
    return ax


def life_table(
    data: Any,
    age: str | None = "age",
    qx: str | None = None,
    lx: str | None = None,
    deaths: str | None = None,
    exposure: str | None = None,
    radix: float = 100000,
    *,
    mx: str | None = None,
    assumption: str = "udd",
) -> CalcResult:
    """A full life table from death probabilities, survivors, or deaths and exposures.

    Parameters
    ----------
    data : DataFrame, dict of columns or list of rows
        One row per age (whole years, one year apart). It needs one of: a ``qx`` column (the
        chance of dying within the year), an ``lx`` column (survivors), an ``mx`` column (central
        death rates), or ``deaths`` and ``exposure`` columns (central exposure: years lived by the
        group at that age).
    age : str, default "age"
        The age column (``umur`` and ``usia`` are found too).
    qx, lx, deaths, exposure, mx : str, optional
        Your own column names. Left out, the usual names are found by themselves, in the order
        qx, lx, mx, deaths and exposure. Give only one kind.
    radix : float, default 100000
        The number of people at the first age when the table is built from qx or rates (an lx
        column is kept as it is).
    assumption : {"udd", "constant_force"}, default "udd"
        How a central death rate m becomes a probability q: ``"udd"`` (deaths spread evenly over
        the year) uses q = m / (1 + m/2); ``"constant_force"`` uses q = 1 - exp(-m).

    Returns
    -------
    CalcResult
        The ``life_table`` table has age, lx, dx, qx, px, mx, Lx (years lived in the year of age),
        Tx (years lived from that age on), ex (complete life expectancy) and ex_curtate (whole
        years only). ``result.plot(what="lx")`` draws the survival curve.

    Notes
    -----
    Lx = l(x+1) + d(x)/2 (deaths spread evenly within each year), so ex = ex_curtate + 1/2. If the
    last qx is below 1 the table is closed by adding one more age where everyone dies, as
    lifecontingencies' ``probs2lifetable`` does. The columns match lifecontingencies' ``exn``
    (``type = "curtate"`` and ``"complete"``), ``Tx``, ``Lxt`` and ``mxt``; see Bowers et al.,
    *Actuarial Mathematics* (1997), chapter 3.

    Examples
    --------
    >>> from plainmetrics.mortality import life_table
    >>> t = life_table({"age": [0, 1, 2], "qx": [0.01, 0.02, 1.0]})
    >>> round(t.values["life_expectancy"], 4)
    2.4602
    """
    func = "life_table"
    if not isinstance(assumption, str) or assumption not in ("udd", "constant_force"):
        raise ValueError(f"{func}: assumption must be 'udd' or 'constant_force'.")
    radix = _positive_number(radix, func, "radix", 1e12)
    df = _frame(data, func)
    df, ages = _sorted_by(df, _find(df, "age", age, func), func)
    chosen = [n for n, v in (("qx", qx), ("lx", lx), ("mx", mx), ("deaths", deaths)) if v is not None]
    if len(chosen) > 1:
        raise ValueError(
            f"{func}: give only one of qx, lx, mx or deaths (+ exposure); you gave {', '.join(chosen)}."
        )
    source = chosen[0] if chosen else None
    if source is None:
        for kind in ("qx", "lx", "mx"):
            if _find(df, kind, None, func, required=False) is not None:
                source = kind
                break
        else:
            if _find(df, "deaths", None, func, required=False) is not None:
                source = "deaths"
            else:
                raise ValueError(
                    f"{func}: the table needs a qx, lx or mx column, or deaths and exposure columns. "
                    f"The columns are: {', '.join(map(str, df.columns))}."
                )
    rate_note: Msg | None = None
    closed = False
    if source == "lx":
        ages, lxs = _from_lx(ages, _numbers(df, _find(df, "lx", lx, func), func, "lx"), func)
    else:
        if source == "qx":
            q = _numbers(df, _find(df, "qx", qx, func), func, "qx")
            if (q > 1).any():
                raise ValueError(f"{func}: qx values are probabilities and cannot be above 1.")
        else:
            if source == "mx":
                m = _numbers(df, _find(df, "mx", mx, func), func, "mx")
            else:
                d = _numbers(df, _find(df, "deaths", deaths, func), func, "deaths")
                e = _numbers(df, _find(df, "exposure", exposure, func), func, "exposure")
                if (e <= 0).any():
                    a = int(ages[np.flatnonzero(e <= 0)[0]])
                    raise ValueError(f"{func}: the exposure is 0 at age {a}; every age needs some exposure.")
                m = d / e
            if assumption == "udd":
                bad = np.flatnonzero(m[:-1] >= 2)
                if bad.size:
                    a = int(ages[bad[0]])
                    raise ValueError(
                        f"{func}: the death rate at age {a} is 2 or more, which cannot be a probability with "
                        "q = m / (1 + m/2); use assumption='constant_force' or group the oldest ages."
                    )
                q = np.minimum(m / (1 + 0.5 * m), 1.0)
                rate_note = M(
                    "Death rates (deaths divided by exposure) became probabilities with q = m / (1 + m/2), "
                    "which assumes deaths are spread evenly over each year of age.",
                    "Laju kematian (kematian dibagi eksposur) diubah menjadi peluang dengan q = m / (1 + m/2), "
                    "dengan anggapan kematian tersebar merata sepanjang tiap tahun umur.",
                )
            else:
                q = 1 - np.exp(-m)
                rate_note = M(
                    "Death rates became probabilities with q = 1 - exp(-m), which assumes the force of mortality "
                    "is constant within each year of age.",
                    "Laju kematian diubah menjadi peluang dengan q = 1 - exp(-m), dengan anggapan laju sesaat "
                    "kematian tetap sepanjang tiap tahun umur.",
                )
        ages, q, closed = _close(ages, q, func)
        lxs = _lx_from_q(q, radix)
    tab = _columns(ages, lxs)
    a0 = int(ages[0])
    l0 = float(lxs[0])
    e0 = float(tab["ex"].iloc[0])
    # Age by which half the starting group has died (straight line within the year).
    ext = np.append(lxs, 0.0)
    k = int(np.flatnonzero(ext <= l0 / 2)[0])
    half = float(ages[0] + k - 1) + (ext[k - 1] - l0 / 2) / (ext[k - 1] - ext[k])
    notes: list[Msg] = []
    if rate_note is not None:
        notes.append(rate_note)
    if closed:
        notes.append(
            M(
                "The table stopped while people were still alive, so it was closed by assuming they all die during "
                "age {last} (the usual way to end a table).",
                "Tabel berhenti saat masih ada yang hidup, jadi tabel ditutup dengan menganggap mereka semua "
                "meninggal pada umur {last} (cara biasa menutup tabel).",
                last=int(ages[-1]),
            )
        )
    note = M("", "")
    for part in notes:
        note = part if not note.en else note + part
    return calc(
        name=M("Life table", "Tabel mortalitas"),
        key="life_table",
        works_out=M(
            "How many of a starting group are still alive at each age, the chance of dying at each age, and how many "
            "more years people live on average (life expectancy).",
            "Berapa banyak dari kelompok awal yang masih hidup di tiap umur, peluang meninggal di tiap umur, dan "
            "berapa tahun lagi rata-rata orang hidup (harapan hidup).",
        ),
        answer=M(
            "Life expectancy at age {a0} is {e} more years. Half of the {l0} people who start at age {a0} are still "
            "alive at age {half}.",
            "Harapan hidup pada umur {a0} adalah {e} tahun lagi. Separuh dari {l0} orang yang mulai pada umur {a0} "
            "masih hidup pada umur {half}.",
            a0=a0,
            e=num(e0, 2),
            l0=num(l0),
            half=num(half, 1),
        ),
        meaning=M(
            "lx is how many are alive at each age, dx how many die during that year of age, qx the chance of dying "
            "within the year, and ex the average number of years still to live (ex_curtate counts whole years only). "
            "{note}",
            "lx adalah jumlah yang masih hidup di tiap umur, dx jumlah yang meninggal selama tahun umur itu, qx peluang "
            "meninggal dalam setahun, dan ex rata-rata sisa tahun hidup (ex_bulat hanya menghitung tahun penuh). "
            "{note}",
            note=note,
        ),
        next_step=M(
            "Use pm.survival_probability for the chance of living a number of years, and pm.annuity, "
            "pm.life_insurance or pm.net_premium to price policies with this table. Rough death rates? Smooth them "
            "first with pm.graduate. result.plot() draws the survival curve.",
            "Gunakan pm.survival_probability untuk peluang hidup sekian tahun, serta pm.annuity, pm.life_insurance "
            "atau pm.net_premium untuk menghitung harga polis dengan tabel ini. Laju kematian masih kasar? Haluskan "
            "dulu dengan pm.graduate. result.plot() menggambar kurva kelangsungan hidup.",
        ),
        figures=[
            Figure(M("life expectancy at age {a}", "harapan hidup pada umur {a}", a=a0), e0, num(e0, 2)),
            Figure(M("half still alive at age", "separuh masih hidup pada umur"), half, num(half, 1)),
            Figure(M("ages", "umur"), len(ages), f"{a0}-{int(ages[-1])}"),
        ],
        tables={"life_table": tab},
        table_titles={"life_table": M("Life table", "Tabel mortalitas")},
        values={
            "life_expectancy": e0,
            "half_alive_age": half,
            "radix": l0,
            "first_age": a0,
            "last_age": int(ages[-1]),
            "closed": closed,
            "source": source,
        },
        plotter=_life_plot,
    )


# --------------------------------------------------------------------------------------------
# Survival probabilities
# --------------------------------------------------------------------------------------------


def _survival_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    curve = result.values["curve"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["years"], curve["survival"], color="#2563eb", **kwargs)
    t = result.values["t"]
    u = result.values["deferral"]
    ax.axvspan(u, u + t, color="#fde68a", alpha=0.6)
    ax.set_xlabel(f"years from age {num(result.values['age'], 2)}")
    ax.set_ylabel("chance of being alive")
    ax.set_title("Survival curve (shaded: the window asked about)")
    return ax


def survival_probability(table: Any, age: float, t: float = 1, deferral: float = 0) -> CalcResult:
    """The chance of living t more years (tpx), of dying within t years (tqx), and u|tqx.

    Parameters
    ----------
    table : CalcResult or DataFrame
        A result of :func:`life_table`, or a table with age and qx (or lx).
    age : float
        The person's age now; fractional ages such as 50.5 are allowed.
    t : float, default 1
        The number of years (fractions allowed).
    deferral : float, default 0
        u, a waiting time: ``deferred_tqx`` is the chance of living u years and then dying in the
        t years after that, u|tqx = upx - (u+t)px.

    Returns
    -------
    CalcResult
        ``values`` has ``tpx``, ``tqx``, ``upx`` and ``deferred_tqx``.

    Notes
    -----
    Between whole ages, survivors fall in a straight line (uniform distribution of deaths, UDD),
    which is lifecontingencies' ``pxt`` and ``qxt`` with ``fractional = "linear"``.

    Examples
    --------
    >>> from plainmetrics.mortality import life_table, survival_probability
    >>> t = life_table({"age": [0, 1, 2], "qx": [0.01, 0.02, 1.0]})
    >>> round(survival_probability(t, 0, 2).values["tpx"], 4)
    0.9702
    """
    func = "survival_probability"
    ages, lxs = _table_arrays(table, func)
    for name, val in (("age", age), ("t", t), ("deferral", deferral)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError(f"{func}: {name} must be a number, not {type(val).__name__}.")
        if not math.isfinite(float(val)):
            raise ValueError(f"{func}: {name} must be a finite number.")
    x, tt, u = float(age), float(t), float(deferral)
    if tt < 0 or u < 0:
        raise ValueError(f"{func}: t and deferral must be 0 or more years.")
    if tt > MAX_AGES or u > MAX_AGES:
        raise ValueError(f"{func}: t and deferral must be at most {MAX_AGES} years.")
    if x < ages[0] or x >= ages[-1] + 1:
        raise ValueError(f"{func}: age must be between {ages[0]} and {ages[-1]} (the ages the table covers).")
    lx_now = float(_l_at(ages, lxs, x))
    lu, lt, lut = (float(_l_at(ages, lxs, x + s)) for s in (u, tt, u + tt))
    tpx = lt / lx_now
    upx = lu / lx_now
    deferred = (lu - lut) / lx_now
    years = np.linspace(0.0, float(ages[-1] + 1) - x, 201)
    curve = pd.DataFrame({"years": years, "survival": _l_at(ages, lxs, x + years) / lx_now})
    rows = [(f"{num(tt, 2)}p{num(x, 2)}", tpx), (f"{num(tt, 2)}q{num(x, 2)}", 1 - tpx)]
    if u > 0:
        rows += [(f"{num(u, 2)}p{num(x, 2)}", upx), (f"{num(u, 2)}|{num(tt, 2)}q{num(x, 2)}", deferred)]
    tab = pd.DataFrame(rows, columns=["symbol", "probability"])
    if u > 0:
        extra = M(
            " The chance of living {u} years and then dying in the {t} years after (between ages {a} and {b}) is "
            "{d}.",
            " Peluang hidup {u} tahun lalu meninggal dalam {t} tahun sesudahnya (antara umur {a} dan {b}) adalah {d}.",
            u=num(u, 2),
            t=num(tt, 2),
            a=num(x + u, 2),
            b=num(x + u + tt, 2),
            d=pct(deferred, 2),
        )
    else:
        extra = M("", "")
    frac = any(abs(v - round(v)) > 1e-12 for v in (x, tt, u))
    frac_note = (
        M(
            " Between whole ages the number alive was taken to fall in a straight line (deaths spread evenly).",
            " Di antara umur bulat, jumlah yang hidup dianggap turun lurus (kematian tersebar merata).",
        )
        if frac
        else M("", "")
    )
    return calc(
        name=M("Survival and death probabilities", "Peluang hidup dan meninggal"),
        key="survival_probability",
        works_out=M(
            "The chance that a person of a given age lives a number of years, or dies within them.",
            "Peluang seseorang pada umur tertentu hidup sekian tahun lagi, atau meninggal dalam jangka itu.",
        ),
        answer=M(
            "Someone aged {x} has a {p} chance of living {t} more years (to age {to}) and a {q} chance of dying "
            "before then.{extra}",
            "Orang berumur {x} punya peluang {p} untuk hidup {t} tahun lagi (sampai umur {to}) dan peluang {q} untuk "
            "meninggal sebelum itu.{extra}",
            x=num(x, 2),
            p=pct(tpx, 2),
            t=num(tt, 2),
            to=num(x + tt, 2),
            q=pct(1 - tpx, 2),
            extra=extra,
        ),
        meaning=M(
            "These come straight from the life table: the number alive at the later age divided by the number alive "
            "now. Actuaries write them as {sp} (survive) and {sq} (die).{frac}",
            "Angka ini langsung dari tabel mortalitas: jumlah yang hidup pada umur kemudian dibagi jumlah yang hidup "
            "sekarang. Aktuaris menuliskannya sebagai {sp} (hidup) dan {sq} (meninggal).{frac}",
            sp=rows[0][0],
            sq=rows[1][0],
            frac=frac_note,
        ),
        next_step=M(
            "To put a money value on payments that depend on survival, use pm.annuity (paid while alive) or "
            "pm.life_insurance (paid on death). result.plot() draws the survival curve.",
            "Untuk memberi nilai uang pada pembayaran yang bergantung pada kelangsungan hidup, gunakan pm.annuity "
            "(dibayar selama hidup) atau pm.life_insurance (dibayar saat meninggal). result.plot() menggambar kurva "
            "kelangsungan hidup.",
        ),
        figures=[
            Figure(M("survive {t} years", "hidup {t} tahun", t=num(tt, 2)), tpx, pct(tpx, 2)),
            Figure(
                M("die within {t} years", "meninggal dalam {t} tahun", t=num(tt, 2)), 1 - tpx, pct(1 - tpx, 2)
            ),
        ]
        + ([Figure(M("deferred death", "meninggal tertunda"), deferred, pct(deferred, 2))] if u > 0 else []),
        tables={"probabilities": tab},
        table_titles={"probabilities": M("Probabilities", "Peluang")},
        values={
            "tpx": tpx,
            "tqx": 1 - tpx,
            "upx": upx,
            "deferred_tqx": deferred,
            "age": x,
            "t": tt,
            "deferral": u,
            "curve": curve,
        },
        plotter=_survival_plot,
    )


# --------------------------------------------------------------------------------------------
# Graduation
# --------------------------------------------------------------------------------------------


def _whittaker(u: np.ndarray, w: np.ndarray, h: float, order: int) -> tuple[np.ndarray, float]:
    """Whittaker-Henderson: minimise sum w (u - v)^2 + h sum (diff^order v)^2. Returns v and edf."""
    n = len(u)
    k = np.diff(np.eye(n), n=order, axis=0)
    lhs = np.diag(w) + h * (k.T @ k)
    v = np.linalg.solve(lhs, w * u)
    edf = float(np.trace(np.linalg.solve(lhs, np.diag(w))))
    return np.asarray(v, dtype=float), edf


def _poisson_law(
    y: np.ndarray, d: np.ndarray, e: np.ndarray, makeham: bool, func: str
) -> tuple[np.ndarray, np.ndarray]:
    """Gompertz (mu = exp(b0 + b1 z)) or Makeham (mu = A + exp(b0 + b1 z)) by Poisson maximum likelihood.

    z = y - mean(y). Newton-Raphson (Gompertz: the canonical Poisson GLM) or Fisher scoring
    (Makeham), with step halving. Returns the estimates and their covariance matrix.
    """
    z = y - y.mean()
    crude = d.sum() / e.sum()
    theta = np.array([math.log(crude), 0.0])

    def parts(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(th) == 3:
            g = np.exp(th[1] + th[2] * z)
            mu = th[0] + g
            jac = np.column_stack([np.ones_like(z), g, g * z])
        else:
            mu = np.exp(th[0] + th[1] * z)
            jac = np.column_stack([mu, mu * z])
        return mu, jac, mu

    def loglik(th: np.ndarray) -> float:
        mu = parts(th)[0]
        if np.any(mu <= 0) or not np.all(np.isfinite(mu)):
            return -math.inf
        return float(np.sum(d * np.log(mu) - e * mu))

    def fit(th: np.ndarray) -> np.ndarray:
        ll = loglik(th)
        for _ in range(500):
            mu, jac, _ = parts(th)
            score = jac.T @ (d / mu - e)
            info = (jac * (e / mu)[:, None]).T @ jac
            try:
                step = np.linalg.solve(info, score)
            except np.linalg.LinAlgError as exc:  # pragma: no cover - only for degenerate data
                raise ValueError(f"{func}: the law could not be fitted to these data.") from exc
            s = 1.0
            while True:
                new = th + s * step
                new_ll = loglik(new)
                if new_ll >= ll - 1e-12 * abs(ll) or s < 1e-10:
                    break
                s /= 2
            if new_ll == -math.inf:
                raise ValueError(f"{func}: the fit ran into negative death rates; try method='gompertz'.")
            done = abs(new_ll - ll) <= 1e-13 * max(1.0, abs(ll)) and np.max(np.abs(s * step)) < 1e-9
            th, ll = new, new_ll
            if done:
                return np.asarray(th, dtype=float)
        raise ValueError(f"{func}: the fit did not settle; try method='gompertz' or check the data.")

    theta = fit(theta)
    if makeham:
        theta = fit(np.array([0.0, theta[0], theta[1]]))
    mu, jac, _ = parts(theta)
    info = (jac * (e / mu)[:, None]).T @ jac
    return theta, np.linalg.inv(info)


def _graduate_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["graduation"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    crude = tab["crude_rate"].to_numpy(dtype=float)
    ok = crude > 0
    ax.scatter(tab["age"][ok], crude[ok], s=14, color="#64748b", label="crude")
    ax.plot(tab["age"], tab["graduated_rate"], color="#b91c1c", label="graduated", **kwargs)
    ax.set_yscale("log")
    ax.set_xlabel("age")
    ax.set_ylabel("death rate (log scale)")
    ax.set_title("Crude and graduated death rates")
    ax.legend()
    return ax


def graduate(
    data: Any,
    method: str = "whittaker",
    *,
    age: str | None = "age",
    deaths: str | None = None,
    exposure: str | None = None,
    rate: str | None = None,
    weights: Any = None,
    h: float = 10.0,
    order: int = 2,
    log_scale: bool = True,
) -> CalcResult:
    """Smooth rough death rates (graduation) and check the smooth rates against the deaths.

    Parameters
    ----------
    data : DataFrame, dict of columns or list of rows
        One row per age with ``deaths`` and central ``exposure`` (years lived at that age), or for
        Whittaker-Henderson only, a column of crude rates (``rate``).
    method : {"whittaker", "gompertz", "makeham"}, default "whittaker"
        ``"whittaker"`` smooths the rates directly (Whittaker-Henderson); ``"gompertz"`` fits
        mu(x) = B c^x and ``"makeham"`` fits mu(x) = A + B c^x, both by Poisson maximum likelihood
        on deaths and exposures.
    age, deaths, exposure, rate : str, optional
        Your own column names (the usual names are found by themselves).
    weights : str, array or None
        Whittaker only: a column name or numbers, one per age. Left out: the deaths on the log
        scale (deaths measure how precise each log rate is), the exposure on the plain scale, or
        equal weights when only rates are given. Weights are rescaled to average 1, so ``h`` means
        the same whatever the size of the data.
    h : float, default 10
        Whittaker only: how smooth (0 = no smoothing; larger = smoother).
    order : {2, 3}, default 2
        Whittaker only: the order of the differences that are kept small (2 makes the curve close
        to straight pieces, 3 close to parabolas).
    log_scale : bool, default True
        Whittaker only: smooth the logarithm of the rates (keeps them positive).

    Returns
    -------
    CalcResult
        The ``graduation`` table has age, the crude and graduated rates, graduated_qx (the chance
        of dying within the year), and with deaths and exposure the expected deaths and the
        standardised deviations z = (actual - expected) / sqrt(expected). ``values`` has the
        chi-square test (``chi2``, ``df``, ``p_value``) and, for the laws, ``A``, ``B``, ``c``.

    Notes
    -----
    Whittaker-Henderson minimises sum w (u - v)^2 + h sum (diff^z v)^2, solved as
    v = (W + h K'K)^-1 W u; its effective number of parameters is the trace of
    (W + h K'K)^-1 W. The laws treat deaths at age x as Poisson with mean E_x mu(x + 1/2); the
    Gompertz fit is exactly R's ``glm(D ~ I(x + 0.5), family = poisson, offset = log(E))``. Graduated
    qx: q = m / (1 + m/2) for Whittaker, and q = 1 - exp(-integral of mu over the year) for the
    laws. The chi-square test uses n - (parameters) degrees of freedom (the effective number for
    Whittaker), as in Macdonald, Richards & Currie, *Modelling Mortality with Actuarial
    Applications* (2018), chapter 5.

    Examples
    --------
    >>> from plainmetrics.mortality import graduate
    >>> ages = list(range(60, 70))
    >>> data = {"age": ages, "exposure": [1000] * 10,
    ...         "deaths": [10, 12, 12, 15, 16, 18, 21, 22, 26, 28]}
    >>> fit = graduate(data, method="gompertz")
    >>> round(fit.values["c"], 3)
    1.12
    """
    func = "graduate"
    if not isinstance(method, str) or method not in ("whittaker", "gompertz", "makeham"):
        raise ValueError(f"{func}: method must be 'whittaker', 'gompertz' or 'makeham'.")
    if not isinstance(log_scale, bool):
        raise TypeError(f"{func}: log_scale must be True or False.")
    df = _frame(data, func)
    df, ages = _sorted_by(df, _find(df, "age", age, func), func)
    n = len(ages)
    if n < 5:
        raise ValueError(f"{func}: graduation needs at least 5 ages; you gave {n}.")
    d_col = _find(df, "deaths", deaths, func, required=method != "whittaker")
    e_col = _find(df, "exposure", exposure, func, required=d_col is not None)
    have_counts = d_col is not None and e_col is not None
    d = np.zeros(n)
    e = np.ones(n)
    if have_counts:
        d = _numbers(df, d_col, func, "deaths")
        e = _numbers(df, e_col, func, "exposure")
        if (e <= 0).any():
            a = int(ages[np.flatnonzero(e <= 0)[0]])
            raise ValueError(f"{func}: the exposure is 0 at age {a}; every age needs some exposure.")
        if d.sum() <= 0:
            raise ValueError(f"{func}: there are no deaths at all, so there is nothing to graduate.")
    names: dict[str, Msg] = {
        "whittaker": M("Whittaker-Henderson", "Whittaker-Henderson"),
        "gompertz": M("Gompertz law", "hukum Gompertz"),
        "makeham": M("Makeham law", "hukum Makeham"),
    }
    values: dict[str, Any] = {"method": method}
    tables: dict[str, pd.DataFrame] = {}
    titles: dict[str, Msg] = {}
    if method == "whittaker":
        if isinstance(h, bool) or not isinstance(h, (int, float, np.integer, np.floating)):
            raise TypeError(f"{func}: h must be a number, such as 10.")
        if not math.isfinite(float(h)) or not 0 <= float(h) <= 1e12:
            raise ValueError(f"{func}: h must be between 0 and 1e12.")
        if isinstance(order, bool) or order not in (2, 3):
            raise ValueError(f"{func}: order must be 2 or 3.")
        if rate is not None or not have_counts:
            crude = _numbers(df, _find(df, "rate", rate, func), func, "rate")
        else:
            crude = d / e
        if weights is None:
            w = (d if log_scale else e).astype(float) if have_counts else np.ones(n)
        elif isinstance(weights, str):
            w = _numbers(df, _find(df, "rate", weights, func), func, "weights")
        else:
            try:
                w = np.asarray(weights, dtype=float).ravel()
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{func}: weights must be a column name or a list of numbers.") from exc
            if len(w) != n or not np.all(np.isfinite(w)) or (w < 0).any():
                raise ValueError(f"{func}: weights must be {n} numbers, each 0 or more (one per age).")
        if (w > 0).sum() < order + 1:
            raise ValueError(f"{func}: at least {order + 1} ages need a weight above 0.")
        w = w / w.mean()
        if log_scale:
            bad = np.flatnonzero((crude <= 0) & (w > 0))
            if bad.size:
                a = int(ages[bad[0]])
                raise ValueError(
                    f"{func}: the rate at age {a} is 0, which has no logarithm; set log_scale=False or give that "
                    "age weight 0."
                )
            u = np.log(np.where(crude > 0, crude, 1.0))
        else:
            u = crude
        v, edf = _whittaker(u, w, float(h), int(order))
        grad = np.exp(v) if log_scale else v
        if (grad <= 0).any():
            a = int(ages[np.flatnonzero(grad <= 0)[0]])
            raise ValueError(
                f"{func}: the smooth rate came out 0 or below at age {a}; use log_scale=True or a smaller h."
            )
        gq = np.minimum(grad / (1 + 0.5 * grad), 1.0)
        n_par = edf
        values.update(h=float(h), order=int(order), edf=edf, log_scale=log_scale)
        law_text = M(
            "The rates were smoothed with Whittaker-Henderson (h = {h}, differences of order {z}{scale}). The smooth "
            "curve uses about {edf} effective parameters.",
            "Laju dihaluskan dengan Whittaker-Henderson (h = {h}, selisih orde {z}{scale}). Kurva halus memakai "
            "sekitar {edf} parameter efektif.",
            h=num(float(h), 2),
            z=int(order),
            scale=M(", on the log scale", ", pada skala log") if log_scale else M("", ""),
            edf=num(edf, 1),
        )
    else:
        crude = d / e
        y = ages + 0.5
        theta, cov = _poisson_law(y, d, e, method == "makeham", func)
        ybar = float(y.mean())
        if method == "makeham":
            a_par, b0, b1 = (float(t) for t in theta)
            jac = np.array([[1.0, 0, 0], [0, 1.0, -ybar], [0, 0, 1.0]])
            cov_t = jac @ cov @ jac.T
            se_a, se_logb, se_logc = (float(s) for s in np.sqrt(np.diag(cov_t)))
        else:
            a_par = 0.0
            b0, b1 = (float(t) for t in theta)
            jac = np.array([[1.0, -ybar], [0, 1.0]])
            cov_t = jac @ cov @ jac.T
            se_logb, se_logc = (float(s) for s in np.sqrt(np.diag(cov_t)))
            se_a = float("nan")
        c_par = math.exp(b1)
        b_par = math.exp(b0 - b1 * ybar)
        if a_par < 0:
            raise ValueError(
                f"{func}: the Makeham fit gives a negative base death rate A ({a_par:.3g}), which has no meaning: "
                "the data have too few deaths at the youngest ages to measure A. Use method='gompertz' or "
                "method='whittaker'."
            )
        grad = a_par + b_par * c_par**y
        cum = a_par + b_par * c_par**ages * (c_par - 1) / math.log(c_par) if abs(b1) > 1e-12 else grad
        gq = 1 - np.exp(-cum)
        n_par = 3.0 if method == "makeham" else 2.0
        rows = [("B", b_par, b_par * se_logb), ("c", c_par, c_par * se_logc)]
        if method == "makeham":
            rows.insert(0, ("A", a_par, se_a))
        tables["parameters"] = pd.DataFrame(rows, columns=["parameter", "estimate", "se"])
        titles["parameters"] = M("Fitted law", "Hukum hasil taksiran")
        values.update(A=a_par, B=b_par, c=c_par, se_log_B=se_logb, se_log_c=se_logc, se_A=se_a)
        growth = c_par - 1
        change = (
            M("grows by {g}", "naik {g}", g=pct(growth, 1))
            if growth >= 0
            else M("falls by {g}", "turun {g}", g=pct(-growth, 1))
        )
        if method == "makeham":
            law_text = M(
                "The fitted Makeham law is mu(x) = {A} + {B} x {c}^x: a base death rate of {A} at every age (accidents, "
                "illness) plus an ageing part that {g} with each extra year of age.",
                "Hukum Makeham hasil taksiran adalah mu(x) = {A} + {B} x {c}^x: laju dasar {A} di semua umur "
                "(kecelakaan, penyakit) ditambah bagian penuaan yang {g} setiap tambah satu tahun umur.",
                A=_rate_txt(a_par),
                B=_rate_txt(b_par),
                c=num(c_par, 4),
                g=change,
            )
        else:
            law_text = M(
                "The fitted Gompertz law is mu(x) = {B} x {c}^x: the death rate {g} with each extra year of age.",
                "Hukum Gompertz hasil taksiran adalah mu(x) = {B} x {c}^x: laju kematian {g} setiap tambah satu "
                "tahun umur.",
                B=_rate_txt(b_par),
                c=num(c_par, 4),
                g=change,
            )
    tab = pd.DataFrame({"age": ages})
    if have_counts:
        tab["deaths"] = d
        tab["exposure"] = e
    tab["crude_rate"] = crude
    tab["graduated_rate"] = grad
    tab["graduated_qx"] = gq
    warning: bool | None = None
    if have_counts:
        expected = e * grad
        zdev = (d - expected) / np.sqrt(expected)
        tab["expected_deaths"] = expected
        tab["std_deviation"] = zdev
        chi2 = float(np.sum(zdev**2))
        df_fit = float(n - n_par)
        p_fit = float(stats.chi2.sf(chi2, df_fit)) if df_fit > 0 else float("nan")
        big = int(np.sum(np.abs(zdev) > 2))
        pos = int(np.sum(d > expected))
        neg = int(np.sum(d < expected))
        signs_p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg > 0 else 1.0
        values.update(
            chi2=chi2,
            df=df_fit,
            p_value=p_fit,
            large_deviations=big,
            positive=pos,
            negative=neg,
            signs_p_value=signs_p,
            actual=float(d.sum()),
            expected=float(expected.sum()),
        )
        warning = bool(p_fit < 0.05) if math.isfinite(p_fit) else None
        fits = (
            M("agree with", "sesuai dengan")
            if not warning
            else M("do not agree well with", "kurang sesuai dengan")
        )
        test_text = M(
            " The chi-square test of fit gives chi2 = {chi}, df = {df}, p = {p}: the smooth rates {fits} the deaths "
            "seen.",
            " Uji kecocokan chi-kuadrat memberi chi2 = {chi}, df = {df}, p = {p}: laju halus {fits} kematian yang "
            "teramati.",
            chi=num(chi2, 2),
            df=num(df_fit, 1),
            p=format_p(p_fit),
            fits=fits,
        )
        meaning = M(
            "Graduation keeps the overall pattern of the crude rates but removes random ups and downs. A standardised "
            "deviation z compares actual and expected deaths at one age: {big} of {n} ages are beyond plus or minus "
            "2 (about {exp} would be by chance). {pos} ages had more deaths than the smooth rates predict and {neg} "
            "fewer (signs test p = {sp}); a long run of one sign means the curve misses part of the shape.",
            "Graduasi mempertahankan pola umum laju kasar tetapi membuang naik-turun acak. Deviasi baku z "
            "membandingkan kematian aktual dan harapan pada satu umur: {big} dari {n} umur melewati plus-minus 2 "
            "(sekitar {exp} wajar karena kebetulan). {pos} umur punya kematian lebih banyak dari perkiraan laju halus "
            "dan {neg} lebih sedikit (uji tanda p = {sp}); deretan panjang bertanda sama berarti kurva melewatkan "
            "sebagian bentuk.",
            big=big,
            n=n,
            exp=num(0.0455 * n, 1),
            pos=pos,
            neg=neg,
            sp=format_p(signs_p),
        )
        figures = [
            Figure(M("chi-square", "chi-kuadrat"), chi2, num(chi2, 2)),
            Figure(M("p-value", "nilai p"), p_fit, format_p(p_fit)),
            Figure(M("ages with |z| > 2", "umur dengan |z| > 2"), big, str(big)),
        ]
    else:
        test_text = M(
            " Without deaths and exposures the fit cannot be tested.",
            " Tanpa data kematian dan eksposur, kecocokan tidak dapat diuji.",
        )
        meaning = M(
            "Graduation keeps the overall pattern of the crude rates but removes random ups and downs. Give deaths and "
            "exposure columns to get a chi-square test of how well the smooth rates fit.",
            "Graduasi mempertahankan pola umum laju kasar tetapi membuang naik-turun acak. Isi kolom kematian dan "
            "eksposur untuk mendapat uji chi-kuadrat seberapa cocok laju halusnya.",
        )
        figures = [Figure(M("effective parameters", "parameter efektif"), n_par, num(n_par, 1))]
    values["graduated_rate"] = grad
    values["graduated_qx"] = gq
    tables = {"graduation": tab, **tables}
    titles["graduation"] = M("Crude and graduated rates", "Laju kasar dan laju halus")
    return calc(
        name=M("Graduation ({m})", "Graduasi ({m})", m=names[method]),
        key="graduate",
        works_out=M(
            "Smooth death rates from rough data, and whether the smooth rates fit the deaths actually seen.",
            "Laju kematian yang halus dari data kasar, dan apakah laju halus itu cocok dengan kematian yang teramati.",
        ),
        answer=M("{law}{test}", "{law}{test}", law=law_text, test=test_text),
        meaning=meaning,
        next_step=M(
            "Build a life table from the smooth rates with pm.life_table(result.tables['graduation'], "
            "qx='graduated_qx'), then price policies with pm.annuity or pm.life_insurance. If the test fails, try "
            "another h, order or method. result.plot() shows crude and smooth rates.",
            "Bangun tabel mortalitas dari laju halus dengan pm.life_table(result.tables['graduation'], "
            "qx='graduated_qx'), lalu hitung harga polis dengan pm.annuity atau pm.life_insurance. Jika uji gagal, "
            "coba h, orde atau metode lain. result.plot() menampilkan laju kasar dan halus.",
        ),
        figures=figures,
        tables=tables,
        table_titles=titles,
        values=values,
        warning=warning,
        plotter=_graduate_plot,
    )


# --------------------------------------------------------------------------------------------
# Mortality over time: Lee-Carter and Cairns-Blake-Dowd
# --------------------------------------------------------------------------------------------


def _surface(
    rates: Any,
    func: str,
    *,
    age: str | None,
    year: str | None,
    rate: str | None,
    deaths: str | None,
    exposure: str | None,
    probability: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ages, years and an ages x years matrix of rates, from a long or a wide table."""
    if isinstance(rates, (dict, list, tuple)):
        rates = _frame(rates, func)
    if not isinstance(rates, pd.DataFrame):
        raise TypeError(
            f"{func}: give a DataFrame: long (columns age, year and rate, or deaths and exposure) or wide (ages "
            f"as the index, years as the columns), not {type(rates).__name__}."
        )
    df = rates
    if len(df) == 0:
        raise ValueError(f"{func}: the table is empty.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"{func}: the table has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    age_col = _find(df, "age", age, func, required=False)
    year_col = _find(df, "year", year, func, required=False)
    if age_col is not None and year_col is not None:
        a = _numbers(df, age_col, func, "age")
        y = _numbers(df, year_col, func, "year")
        r_col = _find(df, "qrate" if probability else "rate", rate, func, required=False)
        if r_col is not None:
            r = _numbers(df, r_col, func, "rate")
        else:
            d_col = _find(df, "deaths", deaths, func, required=False)
            if d_col is None:
                raise ValueError(
                    f"{func}: the long table needs a rate column, or deaths and exposure columns."
                )
            dd = _numbers(df, d_col, func, "deaths")
            ee = _numbers(df, _find(df, "exposure", exposure, func), func, "exposure")
            if (ee <= 0).any():
                raise ValueError(f"{func}: every age and year needs an exposure above 0.")
            r = dd / ee
            if probability:
                r = 1 - np.exp(-r)
        long = pd.DataFrame({"age": a, "year": y, "rate": r})
        if long.duplicated(["age", "year"]).any():
            raise ValueError(f"{func}: some age and year pairs appear twice; keep one row for each.")
        wide = long.pivot(index="age", columns="year", values="rate")
    else:
        wide = df
    try:
        ages = np.asarray(pd.to_numeric(pd.Index(wide.index)), dtype=float)
        years = np.asarray(pd.to_numeric(pd.Index(wide.columns)), dtype=float)
        mat = wide.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{func}: a wide table needs ages as the index, years as the column names and numbers inside."
        ) from exc
    order_a, order_y = np.argsort(ages), np.argsort(years)
    ages, years, mat = ages[order_a], years[order_y], mat[np.ix_(order_a, order_y)]
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{func}: some ages and years have no rate; every age needs a rate in every year.")
    if len(ages) < 3 or len(years) < 3:
        raise ValueError(f"{func}: give at least 3 ages and 3 years.")
    if len(ages) > MAX_AGES or len(years) > MAX_YEARS:
        raise ValueError(f"{func}: at most {MAX_AGES} ages and {MAX_YEARS} years.")
    if not np.allclose(years, np.round(years)) or not np.allclose(np.diff(years), 1):
        raise ValueError(
            f"{func}: the years must be whole years one apart with none missing (2000, 2001, ...)."
        )
    years = np.round(years).astype(int)
    if np.allclose(ages, np.round(ages)):
        ages = np.round(ages).astype(int)
    if (mat <= 0).any():
        raise ValueError(
            f"{func}: every rate must be above 0 (a rate of 0 has no logarithm); group ages or years."
        )
    if probability and (mat >= 1).any():
        raise ValueError(f"{func}: probabilities of dying must be below 1.")
    return ages, years, mat


def _horizon(horizon: Any, func: str) -> int:
    return _whole(horizon, func, "horizon", 1, 100)


def _year_txt(y: float) -> str:
    return str(int(round(y))) if abs(y - round(y)) < 1e-9 else num(y, 1)


def _lc_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    hist = result.tables["k_index"]
    fc = result.tables["forecast"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["year"], hist["k"], color="#2563eb", label="k (fitted)", **kwargs)
    ax.plot(fc["year"], fc["k"], color="#b91c1c", linestyle="--", label="forecast")
    ax.fill_between(fc["year"], fc["lower"], fc["upper"], color="#fecaca", alpha=0.6)
    ax.set_xlabel("year")
    ax.set_ylabel("k (mortality index)")
    ax.set_title("Lee-Carter mortality index and forecast")
    ax.legend()
    return ax


def lee_carter(
    rates: Any,
    *,
    age: str | None = "age",
    year: str | None = "year",
    rate: str | None = None,
    deaths: str | None = None,
    exposure: str | None = None,
    horizon: int = 10,
    conf: float = 0.95,
) -> CalcResult:
    """Lee-Carter model: log m(x, t) = a(x) + b(x) k(t), fitted by SVD and forecast.

    Parameters
    ----------
    rates : DataFrame
        Central death rates by age and year: long (columns age, year and rate, or deaths and
        exposure) or wide (ages as the index, years as the columns).
    age, year, rate, deaths, exposure : str, optional
        Column names of a long table (the usual names are found by themselves).
    horizon : int, default 10
        Years to forecast.
    conf : float, default 0.95
        Level of the forecast interval for k.

    Returns
    -------
    CalcResult
        Tables ``parameters`` (age, a, b), ``k_index`` (year, k) and ``forecast`` (year, k, lower,
        upper). ``values["forecast_rates"]`` holds the forecast death rates (age, year, rate).

    Notes
    -----
    a(x) is the average log rate of each age; b and k come from the first singular vectors of the
    centred log rates, scaled so that sum(b) = 1 and sum(k) = 0 (Lee & Carter, 1992, *JASA* 87,
    659-671). The second-stage refit of k to the total deaths is not done. k is forecast as a
    random walk with drift: drift d = (k_T - k_1)/(T - 1), sigma = standard deviation of the yearly
    changes, and the h-year interval uses sigma * sqrt(h + h^2/(T - 1)), which includes the
    uncertainty in the drift.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from plainmetrics.mortality import lee_carter
    >>> ages, years = np.arange(60, 65), np.arange(2000, 2010)
    >>> logm = -5 + 0.1 * (ages[:, None] - 60) - 0.02 * (years[None, :] - 2000)
    >>> fit = lee_carter(pd.DataFrame(np.exp(logm), index=ages, columns=years))
    >>> round(fit.values["drift"], 3)
    -0.1
    """
    func = "lee_carter"
    hz = _horizon(horizon, func)
    level = _conf(conf, func)
    ages, years, mat = _surface(
        rates, func, age=age, year=year, rate=rate, deaths=deaths, exposure=exposure, probability=False
    )
    logm = np.log(mat)
    a = logm.mean(axis=1)
    z = logm - a[:, None]
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    total = float(u[:, 0].sum())
    if s[0] <= 1e-12 or abs(total) < 1e-12:
        raise ValueError(
            f"{func}: the death rates do not change over the years in a way Lee-Carter can describe."
        )
    b = u[:, 0] / total
    k = s[0] * vt[0] * total
    explained = float(s[0] ** 2 / np.sum(s**2))
    nt = len(years)
    dk = np.diff(k)
    drift = float(dk.mean())
    sigma = float(dk.std(ddof=1)) if nt > 2 else 0.0
    steps = np.arange(1, hz + 1)
    kf = k[-1] + steps * drift
    se = sigma * np.sqrt(steps + steps**2 / (nt - 1))
    zq = float(stats.norm.ppf(0.5 + level / 2))
    fyears = years[-1] + steps
    forecast = pd.DataFrame({"year": fyears, "k": kf, "lower": kf - zq * se, "upper": kf + zq * se})
    frates = np.exp(a[:, None] + b[:, None] * kf[None, :])
    forecast_rates = pd.DataFrame(
        {"age": np.repeat(ages, hz), "year": np.tile(fyears, len(ages)), "rate": frates.ravel()}
    )
    improve = 1 - np.exp(b * drift)
    mid = len(ages) // 2
    now = float(mat[mid, -1])
    later = float(frates[mid, -1])
    lo, hi = int(np.argmin(improve)), int(np.argmax(improve))
    falling = drift < 0
    return calc(
        name=M("Lee-Carter mortality model", "Model mortalitas Lee-Carter"),
        key="lee_carter",
        works_out=M(
            "How death rates at each age have changed over the years, and a forecast of the coming years.",
            "Bagaimana laju kematian di tiap umur berubah dari tahun ke tahun, dan ramalannya untuk tahun-tahun ke depan.",
        ),
        answer=M(
            "The mortality index k changes by {d} a year, so death rates {dir} by about {lo} to {hi} a year depending "
            "on age. In {fy}, the death rate at age {x} is forecast at {later} (it was {now} in {ly}).",
            "Indeks mortalitas k berubah {d} per tahun, sehingga laju kematian {dir} sekitar {lo} sampai {hi} per "
            "tahun, tergantung umur. Pada {fy}, laju kematian umur {x} diramalkan {later} (pada {ly} sebesar {now}).",
            d=num(drift, 3),
            dir=M("fall", "turun") if falling else M("rise", "naik"),
            lo=pct(abs(float(improve[lo if falling else hi])), 2),
            hi=pct(abs(float(improve[hi if falling else lo])), 2),
            fy=_year_txt(float(fyears[-1])),
            x=num(float(ages[mid]), 1),
            later=_rate_txt(later),
            now=_rate_txt(now),
            ly=_year_txt(float(years[-1])),
        ),
        meaning=M(
            "a is the average shape of the log death rates by age, b shows which ages change most when k moves (it "
            "adds up to 1), and k is the overall level of mortality in each year (it adds up to 0). One a-b-k pattern "
            "explains {ex} of the variation over the years. The forecast assumes k keeps its past average trend (a "
            "random walk with drift); the {lv} interval covers only the uncertainty in k, so real uncertainty is "
            "larger.",
            "a adalah bentuk rata-rata log laju kematian menurut umur, b menunjukkan umur mana yang paling berubah "
            "saat k bergerak (jumlahnya 1), dan k adalah tingkat mortalitas keseluruhan tiap tahun (jumlahnya 0). "
            "Satu pola a-b-k menjelaskan {ex} variasi antartahun. Ramalan menganggap k meneruskan tren rata-ratanya "
            "(random walk dengan drift); interval {lv} hanya mencakup ketidakpastian k, jadi ketidakpastian "
            "sebenarnya lebih besar.",
            ex=pct(explained, 1),
            lv=pct(level, 0),
        ),
        next_step=M(
            "Turn a forecast year into a life table with pm.life_table(f[f.year == {fy}], mx='rate') where "
            "f = result.values['forecast_rates']. For older ages compare with pm.cbd_model. result.plot() draws k and "
            "its forecast.",
            "Ubah satu tahun ramalan menjadi tabel mortalitas dengan pm.life_table(f[f.year == {fy}], mx='rate') "
            "dengan f = result.values['forecast_rates']. Untuk umur tua, bandingkan dengan pm.cbd_model. "
            "result.plot() menggambar k dan ramalannya.",
            fy=_year_txt(float(fyears[-1])),
        ),
        figures=[
            Figure(M("drift of k", "drift k"), drift, num(drift, 3)),
            Figure(M("sigma of k", "sigma k"), sigma, num(sigma, 3)),
            Figure(M("variation explained", "variasi terjelaskan"), explained, pct(explained, 1)),
        ],
        tables={
            "parameters": pd.DataFrame({"age": ages, "a": a, "b": b}),
            "k_index": pd.DataFrame({"year": years, "k": k}),
            "forecast": forecast,
        },
        table_titles={
            "parameters": M("Age pattern a and sensitivity b", "Pola umur a dan kepekaan b"),
            "k_index": M("Mortality index k by year", "Indeks mortalitas k per tahun"),
            "forecast": M("Forecast of k", "Ramalan k"),
        },
        values={
            "drift": drift,
            "sigma": sigma,
            "explained": explained,
            "a": a,
            "b": b,
            "k": k,
            "ages": ages,
            "years": years,
            "forecast_rates": forecast_rates,
            "conf": level,
        },
        plotter=_lc_plot,
    )


def _cbd_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    hist = result.tables["k_index"]
    fc = result.tables["forecast"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["year"], hist["k1"], color="#2563eb", label="k1 (level)", **kwargs)
    ax.plot(fc["year"], fc["k1"], color="#2563eb", linestyle="--")
    ax.fill_between(fc["year"], fc["k1_lower"], fc["k1_upper"], color="#bfdbfe", alpha=0.6)
    ax.set_xlabel("year")
    ax.set_ylabel("k1 (logit q at the average age)")
    ax2 = ax.twinx()
    ax2.plot(hist["year"], hist["k2"], color="#b91c1c", label="k2 (slope)")
    ax2.plot(fc["year"], fc["k2"], color="#b91c1c", linestyle="--")
    ax2.set_ylabel("k2 (slope by age)")
    ax.set_title("CBD indices k1 (blue) and k2 (red) with forecasts")
    return ax


def cbd_model(
    rates: Any,
    *,
    age: str | None = "age",
    year: str | None = "year",
    rate: str | None = None,
    deaths: str | None = None,
    exposure: str | None = None,
    horizon: int = 10,
    conf: float = 0.95,
) -> CalcResult:
    """Cairns-Blake-Dowd model: logit q(x, t) = k1(t) + k2(t) (x - mean age), with a forecast.

    Parameters
    ----------
    rates : DataFrame
        Death probabilities q by age and year: long (columns age, year and qx, or deaths and
        exposure, which become q = 1 - exp(-deaths/exposure)) or wide (ages as the index, years as
        the columns).
    age, year, rate, deaths, exposure : str, optional
        Column names of a long table.
    horizon : int, default 10
        Years to forecast.
    conf : float, default 0.95
        Level of the forecast intervals.

    Returns
    -------
    CalcResult
        Tables ``k_index`` (year, k1, k2) and ``forecast`` (with intervals);
        ``values["forecast_rates"]`` holds the forecast q (age, year, rate).

    Notes
    -----
    Each year's k1 and k2 are the least-squares line through logit q against age minus the mean
    age (Cairns, Blake & Dowd, 2006, *Journal of Risk and Insurance* 73, 687-718). (k1, k2) is
    forecast as a bivariate random walk with drift: the drift is the mean yearly change and the
    covariance that of the yearly changes (divided by T - 2); intervals use
    sqrt(variance * (h + h^2/(T - 1))). The model is built for older ages (about 60 and up), where
    logit q is close to a straight line in age.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from plainmetrics.mortality import cbd_model
    >>> ages, years = np.arange(60, 70), np.arange(2000, 2010)
    >>> lq = -3 - 0.02 * (years[None, :] - 2000) + 0.1 * (ages[:, None] - 64.5)
    >>> fit = cbd_model(pd.DataFrame(1 / (1 + np.exp(-lq)), index=ages, columns=years))
    >>> round(float(fit.values["drift"][0]), 3)
    -0.02
    """
    func = "cbd_model"
    hz = _horizon(horizon, func)
    level = _conf(conf, func)
    ages, years, mat = _surface(
        rates, func, age=age, year=year, rate=rate, deaths=deaths, exposure=exposure, probability=True
    )
    xbar = float(ages.mean())
    xc = ages - xbar
    lq = np.log(mat / (1 - mat))
    k1 = lq.mean(axis=0)
    k2 = (xc @ lq) / float(xc @ xc)
    kk = np.column_stack([k1, k2])
    dk = np.diff(kk, axis=0)
    drift = dk.mean(axis=0)
    cov = np.cov(dk, rowvar=False, ddof=1)
    nt = len(years)
    steps = np.arange(1, hz + 1)
    fc = kk[-1][None, :] + steps[:, None] * drift[None, :]
    scale = np.sqrt(steps + steps**2 / (nt - 1))
    zq = float(stats.norm.ppf(0.5 + level / 2))
    se1 = math.sqrt(max(float(cov[0, 0]), 0.0)) * scale
    se2 = math.sqrt(max(float(cov[1, 1]), 0.0)) * scale
    fyears = years[-1] + steps
    forecast = pd.DataFrame(
        {
            "year": fyears,
            "k1": fc[:, 0],
            "k1_lower": fc[:, 0] - zq * se1,
            "k1_upper": fc[:, 0] + zq * se1,
            "k2": fc[:, 1],
            "k2_lower": fc[:, 1] - zq * se2,
            "k2_upper": fc[:, 1] + zq * se2,
        }
    )
    fq = 1 / (1 + np.exp(-(fc[None, :, 0] + fc[None, :, 1] * xc[:, None])))
    forecast_rates = pd.DataFrame(
        {"age": np.repeat(ages, hz), "year": np.tile(fyears, len(ages)), "rate": fq.ravel()}
    )
    fitted = 1 / (1 + np.exp(-(k1[None, :] + k2[None, :] * xc[:, None])))
    mid = len(ages) // 2
    return calc(
        name=M("Cairns-Blake-Dowd (CBD) mortality model", "Model mortalitas Cairns-Blake-Dowd (CBD)"),
        key="cbd_model",
        works_out=M(
            "How the chance of dying at older ages has changed over the years, as a level and a slope, and a "
            "forecast.",
            "Bagaimana peluang meninggal di umur tua berubah dari tahun ke tahun, sebagai tingkat dan kemiringan, "
            "beserta ramalannya.",
        ),
        answer=M(
            "Each year the log-odds of dying at the average age {xbar} changes by {d1} and the slope by age changes "
            "by {d2}. In {fy}, the chance of dying within a year at age {x} is forecast at {later} (it was {now} in "
            "{ly}).",
            "Setiap tahun log-odds meninggal pada umur rata-rata {xbar} berubah {d1} dan kemiringan menurut umur "
            "berubah {d2}. Pada {fy}, peluang meninggal dalam setahun pada umur {x} diramalkan {later} (pada {ly} "
            "sebesar {now}).",
            xbar=num(xbar, 1),
            d1=num(float(drift[0]), 4),
            d2=_rate_txt(float(drift[1])),
            fy=_year_txt(float(fyears[-1])),
            x=num(float(ages[mid]), 1),
            later=_rate_txt(float(fq[mid, -1])),
            now=_rate_txt(float(mat[mid, -1])),
            ly=_year_txt(float(years[-1])),
        ),
        meaning=M(
            "k1 is the level of mortality (log-odds of dying at age {xbar}); k2 is how much faster it rises with "
            "each year of age. Falling k1 means lower death rates at all ages; rising k2 means the old gain less than "
            "the younger. The fitted lines miss the data by {err} on average on the logit scale. The {lv} intervals "
            "cover only the random walk, not a change in trend.",
            "k1 adalah tingkat mortalitas (log-odds meninggal pada umur {xbar}); k2 menunjukkan seberapa cepat ia "
            "naik tiap tambah satu tahun umur. k1 yang turun berarti laju kematian lebih rendah di semua umur; k2 "
            "yang naik berarti orang yang lebih tua mendapat perbaikan lebih kecil. Garis hasil taksiran meleset rata-"
            "rata {err} pada skala logit. Interval {lv} hanya mencakup random walk, bukan perubahan tren.",
            xbar=num(xbar, 1),
            err=num(float(np.sqrt(np.mean((np.log(fitted / (1 - fitted)) - lq) ** 2))), 4),
            lv=pct(level, 0),
        ),
        next_step=M(
            "Build a life table for a forecast year with pm.life_table(f[f.year == {fy}], qx='rate') where "
            "f = result.values['forecast_rates'] (add younger ages first if you need them), and compare with "
            "pm.lee_carter. result.plot() draws k1 and k2.",
            "Bangun tabel mortalitas untuk satu tahun ramalan dengan pm.life_table(f[f.year == {fy}], qx='rate') "
            "dengan f = result.values['forecast_rates'] (tambahkan umur muda dulu bila perlu), dan bandingkan dengan "
            "pm.lee_carter. result.plot() menggambar k1 dan k2.",
            fy=_year_txt(float(fyears[-1])),
        ),
        figures=[
            Figure(M("drift of k1", "drift k1"), float(drift[0]), num(float(drift[0]), 4)),
            Figure(M("drift of k2", "drift k2"), float(drift[1]), _rate_txt(float(drift[1]))),
        ],
        tables={"k_index": pd.DataFrame({"year": years, "k1": k1, "k2": k2}), "forecast": forecast},
        table_titles={
            "k_index": M("Level k1 and slope k2 by year", "Tingkat k1 dan kemiringan k2 per tahun"),
            "forecast": M("Forecast of k1 and k2", "Ramalan k1 dan k2"),
        },
        values={
            "drift": drift,
            "cov": cov,
            "mean_age": xbar,
            "k1": k1,
            "k2": k2,
            "ages": ages,
            "years": years,
            "forecast_rates": forecast_rates,
            "conf": level,
        },
        plotter=_cbd_plot,
    )


# --------------------------------------------------------------------------------------------
# Multiple decrements
# --------------------------------------------------------------------------------------------


def _mdt_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["decrement_table"]
    causes = result.values["causes"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(tab))
    for c in causes:
        vals = tab[f"d_{c}"].to_numpy(dtype=float)
        ax.bar(tab["age"], vals, bottom=bottom, label=str(c), **kwargs)
        bottom += vals
    ax.set_xlabel("age")
    ax.set_ylabel("number leaving")
    ax.set_title("People leaving at each age, by cause")
    ax.legend()
    return ax


def multiple_decrement(
    data: Any,
    causes: list[str],
    *,
    age: str | None = "age",
    lx: str | None = None,
    radix: float = 100000,
    counts: bool = False,
) -> CalcResult:
    """A multiple-decrement table (several causes of leaving) and the single-decrement rates.

    Parameters
    ----------
    data : DataFrame, dict of columns or list of rows
        One row per age with one column per cause. By default each cause column holds the
        dependent rate q(j): the chance of leaving by that cause within the year, with all causes
        acting together.
    causes : list of str
        The cause columns, for example ``["death", "disability", "withdrawal"]``.
    age : str, default "age"
    lx : str, optional
        A column with the number in the group at the start of each age. With rates it sets the
        starting number; with ``counts=True`` it is checked against the counts. Left out, a column
        called ``lx`` (or ``l_x``, ``l``) is used when the table has one.
    radix : float, default 100000
        The starting number when there is no lx column.
    counts : bool, default False
        True when the cause columns hold numbers of people leaving instead of rates.

    Returns
    -------
    CalcResult
        The ``decrement_table`` has age, lx, d_<cause>, d_total, q_<cause>, q_total, p_total and
        q_single_<cause>, the associated single-decrement rate (the chance of leaving by that cause
        if it were the only one).

    Notes
    -----
    Single-decrement rates assume each cause's exits are spread evenly over the year in the
    multiple-decrement table (UDD): q'(j) = 1 - p_tau^(q(j)/q_tau) (Dickson, Hardy & Waters,
    *Actuarial Mathematics for Life Contingent Risks*, 2nd ed., 2013, section 8.9; Bowers et al.
    1997, section 10.5). This matches lifecontingencies' ``qxt.prime.fromMdt``.

    Examples
    --------
    >>> from plainmetrics.mortality import multiple_decrement
    >>> t = multiple_decrement({"age": [30, 31], "death": [0.01, 0.01], "lapse": [0.1, 0.08]},
    ...                           causes=["death", "lapse"])
    >>> round(float(t.tables["decrement_table"]["q_single_death"][0]), 5)
    0.01054
    """
    func = "multiple_decrement"
    if not isinstance(counts, bool):
        raise TypeError(f"{func}: counts must be True or False.")
    if isinstance(causes, str) or not isinstance(causes, (list, tuple)) or not causes:
        raise TypeError(f"{func}: causes must be a list of column names, such as ['death', 'withdrawal'].")
    if len(causes) > 20 or len(set(causes)) != len(causes) or not all(isinstance(c, str) for c in causes):
        raise ValueError(f"{func}: causes must be 1 to 20 different column names (text).")
    df = _frame(data, func)
    df, ages = _sorted_by(df, _find(df, "age", age, func), func)
    mat = np.column_stack([_numbers(df, _find(df, "age", c, func), func, f"'{c}'") for c in causes])
    lx_col = _find(df, "lx", lx, func, required=False)
    if counts:
        if lx_col is not None:
            lxs = _numbers(df, lx_col, func, "lx")
            l0 = float(lxs[0])
            expect = l0 - np.concatenate([[0.0], np.cumsum(mat.sum(axis=1))[:-1]])
            if not np.allclose(lxs, expect, rtol=1e-8, atol=1e-8 * max(l0, 1.0)):
                k = int(np.flatnonzero(~np.isclose(lxs, expect, rtol=1e-8, atol=1e-8 * max(l0, 1.0)))[0])
                raise ValueError(
                    f"{func}: lx at age {ages[k]} should be lx at the age before minus everyone who left; check the "
                    "lx and count columns."
                )
        else:
            l0 = _positive_number(radix, func, "radix", 1e12)
            lxs = l0 - np.concatenate([[0.0], np.cumsum(mat.sum(axis=1))[:-1]])
        if l0 <= 0:
            raise ValueError(f"{func}: the number at the first age must be above 0.")
        if (lxs <= 0).any() or (mat.sum(axis=1) > lxs * (1 + 1e-12)).any():
            raise ValueError(
                f"{func}: more people leave than are in the group at some age; check the counts."
            )
        q = mat / lxs[:, None]
    else:
        q = mat
        if (q > 1).any():
            raise ValueError(
                f"{func}: rates are probabilities and cannot be above 1 (set counts=True for counts)."
            )
        if (q.sum(axis=1) > 1 + 1e-12).any():
            k = int(np.flatnonzero(q.sum(axis=1) > 1 + 1e-12)[0])
            raise ValueError(f"{func}: at age {ages[k]} the rates add up to more than 1.")
        l0 = (
            float(_numbers(df, lx_col, func, "lx")[0])
            if lx_col is not None
            else _positive_number(radix, func, "radix", 1e12)
        )
        if l0 <= 0:
            raise ValueError(f"{func}: the number at the first age must be above 0.")
        qt = np.minimum(q.sum(axis=1), 1.0)
        lxs = _lx_from_q(qt, l0)
    q_tau = np.minimum(q.sum(axis=1), 1.0)
    p_tau = 1 - q_tau
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(q_tau[:, None] > 0, q / np.where(q_tau > 0, q_tau, 1.0)[:, None], 0.0)
    single = 1 - p_tau[:, None] ** share
    dec = q * lxs[:, None]
    tab = pd.DataFrame({"age": ages, "lx": lxs})
    for j, c in enumerate(causes):
        tab[f"d_{c}"] = dec[:, j]
    tab["d_total"] = dec.sum(axis=1)
    for j, c in enumerate(causes):
        tab[f"q_{c}"] = q[:, j]
    tab["q_total"] = q_tau
    tab["p_total"] = p_tau
    for j, c in enumerate(causes):
        tab[f"q_single_{c}"] = single[:, j]
        add_columns({f"d_{c}": f"d_{c}", f"q_{c}": f"q_{c}", f"q_single_{c}": f"q_tunggal_{c}"})
    totals = dec.sum(axis=0)
    main = int(np.argmax(totals))
    left = float(lxs[-1] * p_tau[-1])
    all_out = float(totals.sum())
    share_main = float(totals[main] / all_out) if all_out > 0 else 0.0
    first = causes[0]
    return calc(
        name=M("Multiple-decrement table", "Tabel dekremen ganda"),
        key="multiple_decrement",
        works_out=M(
            "How a group shrinks when people can leave for several reasons, and how likely each reason would be if it "
            "acted alone.",
            "Bagaimana sebuah kelompok menyusut ketika orang bisa keluar karena beberapa sebab, dan seberapa mungkin "
            "tiap sebab bila bekerja sendirian.",
        ),
        answer=M(
            "Out of {l0} people at age {a0}, {left} are still in the group after age {a1}. The main reason for "
            "leaving is {cause} ({share} of all exits).",
            "Dari {l0} orang pada umur {a0}, {left} masih dalam kelompok setelah umur {a1}. Sebab keluar terbesar "
            "adalah {cause} ({share} dari semua yang keluar).",
            l0=num(l0),
            a0=int(ages[0]),
            left=num(left),
            a1=int(ages[-1]),
            cause=causes[main],
            share=pct(share_main, 1),
        ),
        meaning=M(
            "q_<cause> is the chance of leaving by that cause while all causes compete. q_single_<cause> is the chance "
            "if that cause acted alone; it is a little higher, because the other causes no longer remove people "
            "first (at age {a0}: {q} with all causes, {qs} alone, for {c}). The single rates assume each cause's exits "
            "are spread evenly over the year.",
            "q_<sebab> adalah peluang keluar karena sebab itu ketika semua sebab bersaing. q_tunggal_<sebab> adalah "
            "peluangnya bila sebab itu bekerja sendirian; nilainya sedikit lebih tinggi karena sebab lain tidak lagi "
            "mengeluarkan orang lebih dulu (pada umur {a0}: {q} dengan semua sebab, {qs} sendirian, untuk {c}). Laju "
            "tunggal menganggap yang keluar karena tiap sebab tersebar merata sepanjang tahun.",
            a0=int(ages[0]),
            q=_rate_txt(float(q[0, 0])),
            qs=_rate_txt(float(single[0, 0])),
            c=first,
        ),
        next_step=M(
            "Use a single-decrement column to build a table for one cause, for example pm.life_table(t, "
            "qx='q_single_{c}') with t = result.tables['decrement_table'], or compare a cause with your own data "
            "using pm.actual_vs_expected. result.plot() shows exits by cause.",
            "Gunakan kolom dekremen tunggal untuk membangun tabel satu sebab, misalnya pm.life_table(t, "
            "qx='q_single_{c}') dengan t = result.tables['decrement_table'], atau bandingkan satu sebab dengan data "
            "Anda memakai pm.actual_vs_expected. result.plot() menampilkan yang keluar menurut sebab.",
            c=first,
        ),
        figures=[
            Figure(M("still in the group", "masih dalam kelompok"), left, num(left)),
            Figure(M("main cause", "sebab utama"), share_main, f"{causes[main]} ({pct(share_main, 1)})"),
        ],
        tables={"decrement_table": tab},
        table_titles={"decrement_table": M("Multiple-decrement table", "Tabel dekremen ganda")},
        values={
            "remaining": left,
            "causes": list(causes),
            "exits": dict(zip(causes, totals.tolist(), strict=True)),
            "single_rates": pd.DataFrame(single, columns=list(causes), index=ages),
        },
        plotter=_mdt_plot,
    )


# --------------------------------------------------------------------------------------------
# Actual versus expected
# --------------------------------------------------------------------------------------------


def _poisson_p(x: int, m: float) -> float:
    """Two-sided exact Poisson p-value, computed as R's poisson.test does."""
    if m == 0:
        return float(x == 0)
    rel = 1 + 1e-7
    d = stats.poisson.pmf(x, m)
    if x == m:
        return 1.0
    if x < m:
        n = math.ceil(2 * m - x)
        while stats.poisson.pmf(n, m) > d:
            n *= 2
        i = np.arange(math.ceil(m), n + 1)
        y = int(np.sum(stats.poisson.pmf(i, m) <= d * rel))
        p = stats.poisson.cdf(x, m) + stats.poisson.sf(n - y, m)
    else:
        i = np.arange(0, math.floor(m) + 1)
        y = int(np.sum(stats.poisson.pmf(i, m) <= d * rel))
        p = stats.poisson.cdf(y - 1, m) + stats.poisson.sf(x - 1, m)
    return float(min(1.0, p))


def _garwood(x: float, e: float, level: float) -> tuple[float, float]:
    alpha = (1 - level) / 2
    lo = 0.0 if x == 0 else float(stats.gamma.ppf(alpha, x))
    hi = float(stats.gamma.ppf(1 - alpha, x + 1))
    return lo / e, hi / e


def _ae_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    tab = result.tables["actual_vs_expected"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(2.5, 0.45 * len(tab) + 1)))
    pos = np.arange(len(tab))[::-1]
    r = tab["ae_ratio"].to_numpy(dtype=float)
    err = np.vstack([r - tab["lower"].to_numpy(dtype=float), tab["upper"].to_numpy(dtype=float) - r])
    ax.errorbar(r, pos, xerr=err, fmt="o", color="#2563eb", capsize=3, **kwargs)
    ax.axvline(1.0, color="#64748b", linestyle="--")
    ax.set_yticks(pos)
    ax.set_yticklabels([str(g) for g in tab["group"]])
    ax.set_xlabel("actual / expected")
    ax.set_title("A/E ratios with exact Poisson intervals")
    return ax


def actual_vs_expected(
    actual: Any,
    expected: Any = None,
    by: Any = None,
    conf: float = 0.95,
    *,
    actual_column: str | None = None,
) -> CalcResult:
    """Actual deaths divided by expected deaths (A/E), with an exact Poisson confidence interval.

    Parameters
    ----------
    actual : number, list, array or DataFrame
        Observed numbers of deaths (whole numbers). With a DataFrame, give ``expected`` (and
        ``by``) as column names; the actual column is found by name (actual, observed, deaths,
        claims) or given as ``actual_column``.
    expected : number, list, array or str
        Expected deaths from the table you are checking (for example exposure x qx), one per
        actual value.
    by : list, array or str, optional
        A group label for each value (such as sex or age band); the result then has one row per
        group and a total.
    conf : float, default 0.95
        Level of the intervals.

    Returns
    -------
    CalcResult
        The ``actual_vs_expected`` table has group, actual, expected, ae_ratio, lower, upper and
        p_value (exact test that A/E = 1).

    Notes
    -----
    The interval is Garwood's exact Poisson interval for the count, divided by the expected
    deaths; the p-value is the exact two-sided Poisson test. Both match R's
    ``poisson.test(x, T = expected)``.

    Examples
    --------
    >>> from plainmetrics.mortality import actual_vs_expected
    >>> r = actual_vs_expected(37, 29.4)
    >>> round(r.values["ae_ratio"], 4)
    1.2585
    """
    func = "actual_vs_expected"
    level = _conf(conf, func)
    if isinstance(actual, pd.DataFrame):
        df = _frame(actual, func)
        a_col = _find(df, "actual", actual_column, func)
        if not isinstance(expected, str):
            raise TypeError(
                f"{func}: with a table, give expected as a column name, for example expected='expected'."
            )
        e_col = _find(df, "actual", expected, func)
        a = _numbers(df, a_col, func, "actual")
        e = _numbers(df, e_col, func, "expected")
        if by is not None:
            if not isinstance(by, str):
                raise TypeError(f"{func}: with a table, give by as a column name.")
            groups: np.ndarray | None = df[_find(df, "actual", by, func)].astype(str).to_numpy()
        else:
            groups = None
    else:
        if expected is None:
            raise ValueError(
                f"{func}: give the expected deaths too, for example pm.actual_vs_expected(37, 29.4)."
            )
        try:
            a = np.atleast_1d(np.asarray(actual, dtype=float)).ravel()
            e = np.atleast_1d(np.asarray(expected, dtype=float)).ravel()
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{func}: actual and expected must be numbers or lists of numbers.") from exc
        if len(a) != len(e) or len(a) == 0:
            raise ValueError(
                f"{func}: actual and expected must have the same length (one expected per actual)."
            )
        if len(a) > MAX_ROWS:
            raise ValueError(f"{func}: at most {MAX_ROWS:,} values.")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(e))):
            raise ValueError(f"{func}: actual and expected must not have missing or infinite values.")
        if (a < 0).any() or (e < 0).any():
            raise ValueError(f"{func}: actual and expected cannot be negative.")
        if by is not None:
            groups = np.asarray([str(g) for g in np.atleast_1d(np.asarray(by, dtype=object)).ravel()])
            if len(groups) != len(a):
                raise ValueError(f"{func}: by must have one label for each value.")
        else:
            groups = None
    if not np.allclose(a, np.round(a)):
        raise ValueError(f"{func}: actual deaths must be whole numbers (counts of people).")
    a = np.round(a)
    if a.sum() > MAX_COUNT or e.sum() > MAX_COUNT:
        raise ValueError(f"{func}: totals above {MAX_COUNT:,} deaths are beyond the exact test here.")
    if e.sum() <= 0:
        raise ValueError(f"{func}: the expected deaths add up to 0; A/E needs expected deaths above 0.")

    def row(label: str, x: float, m: float) -> dict[str, Any]:
        if m <= 0:
            raise ValueError(f"{func}: the expected deaths for group {label!r} add up to 0.")
        lo, hi = _garwood(x, m, level)
        return {
            "group": label,
            "actual": x,
            "expected": m,
            "ae_ratio": x / m,
            "lower": lo,
            "upper": hi,
            "p_value": _poisson_p(int(x), m),
        }

    rows = []
    if groups is not None:
        for g in pd.unique(groups):
            sel = groups == g
            rows.append(row(str(g), float(a[sel].sum()), float(e[sel].sum())))
    total = row("total", float(a.sum()), float(e.sum()))
    rows.append(total)
    tab = pd.DataFrame(rows)
    ratio, lo, hi = total["ae_ratio"], total["lower"], total["upper"]
    differs = lo > 1 or hi < 1
    if hi < 1:
        meaning = M(
            "Fewer deaths than the table expects, and more than chance would explain: the table overstates mortality "
            "for this group (life insurance priced on it is too dear; annuities and pensions too cheap).",
            "Kematian lebih sedikit dari perkiraan tabel, dan selisihnya lebih dari sekadar kebetulan: tabel terlalu "
            "tinggi untuk kelompok ini (asuransi jiwa yang memakainya terlalu mahal; anuitas dan pensiun terlalu murah).",
        )
    elif lo > 1:
        meaning = M(
            "More deaths than the table expects, and more than chance would explain: the table understates mortality "
            "for this group (life insurance priced on it is too cheap).",
            "Kematian lebih banyak dari perkiraan tabel, dan selisihnya lebih dari sekadar kebetulan: tabel terlalu "
            "rendah untuk kelompok ini (asuransi jiwa yang memakainya terlalu murah).",
        )
    else:
        meaning = M(
            "The interval includes 1, so the difference could be chance: the data give no clear sign that the table "
            "is wrong for this group.",
            "Interval memuat 1, jadi selisihnya bisa karena kebetulan: data tidak menunjukkan dengan jelas bahwa tabel "
            "keliru untuk kelompok ini.",
        )
    if groups is not None:
        odd = [str(r["group"]) for r in rows[:-1] if r["lower"] > 1 or r["upper"] < 1]
        meaning = meaning + (
            M(
                "Groups with an interval that misses 1: {g}.",
                "Kelompok yang intervalnya tidak memuat 1: {g}.",
                g=", ".join(odd),
            )
            if odd
            else M("Every group's interval includes 1.", "Interval setiap kelompok memuat 1.")
        )
    return calc(
        name=M("Actual versus expected (A/E)", "Aktual dibanding harapan (A/E)"),
        key="actual_vs_expected",
        works_out=M(
            "Whether a mortality table fits a group: actual deaths divided by the deaths the table expects.",
            "Apakah tabel mortalitas cocok untuk suatu kelompok: kematian aktual dibagi kematian yang diperkirakan "
            "tabel.",
        ),
        answer=M(
            "Actual deaths {a} against {e} expected: A/E = {r} ({rp}), {lv} interval {lo} to {hi} (p = {p}).",
            "Kematian aktual {a} dibanding harapan {e}: A/E = {r} ({rp}), interval {lv} {lo} sampai {hi} (p = {p}).",
            a=num(total["actual"]),
            e=num(total["expected"], 2),
            r=num(ratio, 3),
            rp=pct(ratio, 1),
            lv=pct(level, 0),
            lo=num(lo, 3),
            hi=num(hi, 3),
            p=format_p(total["p_value"]),
        ),
        meaning=meaning,
        next_step=M(
            "If A/E is clearly different from 1, scale the table's qx by the A/E ratio, or graduate your own rates "
            "with pm.graduate and build a new table with pm.life_table; then check again. result.plot() shows each "
            "group.",
            "Jika A/E jelas berbeda dari 1, kalikan qx tabel dengan rasio A/E, atau graduasikan laju Anda sendiri "
            "dengan pm.graduate lalu bangun tabel baru dengan pm.life_table; lalu periksa lagi. result.plot() "
            "menampilkan tiap kelompok.",
        ),
        figures=[
            Figure(M("A/E", "A/E"), ratio, num(ratio, 3)),
            Figure(M("{lv} interval", "interval {lv}", lv=pct(level, 0)), lo, f"{num(lo, 3)} - {num(hi, 3)}"),
        ],
        tables={"actual_vs_expected": tab},
        table_titles={"actual_vs_expected": M("A/E by group", "A/E per kelompok")},
        values={
            "ae_ratio": ratio,
            "lower": lo,
            "upper": hi,
            "p_value": total["p_value"],
            "actual": total["actual"],
            "expected": total["expected"],
            "conf": level,
        },
        warning=bool(differs),
        plotter=_ae_plot,
    )
