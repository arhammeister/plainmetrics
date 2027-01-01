"""Claims reserving: how much money an insurer must keep for claims it will still pay (added in 0.5.0).

Claims from one year (the origin or accident year) are not all paid in that year. Some are reported
late, and many are paid bit by bit over the following years. A claims triangle shows how the amount
for each origin year has grown so far; these tools estimate how much it will still grow.

One call each:

- :func:`as_triangle` - turn a wide or long table (incremental or cumulative) into a clean
  cumulative triangle, with clear errors when it is not a triangle.
- :func:`chain_ladder` - development factors, ultimate claims and IBNR per origin year, with Mack's
  (1993) standard errors. Matches ``ChainLadder::MackChainLadder`` in R.
- :func:`bornhuetter_ferguson` - mixes the claims so far with an expected loss ratio on premium.
- :func:`cape_cod` - the Stanard-Buhlmann method: Bornhuetter-Ferguson with a loss ratio estimated
  from your own data (with optional trend and decay).
- :func:`bootstrap_reserve` - England & Verrall's (2002) over-dispersed Poisson bootstrap: the
  whole range of possible reserves, with percentiles. Follows ``ChainLadder::BootChainLadder``.

The numbers are checked against R's ChainLadder package (RAA and GenIns triangles) and against
hand calculations in ``tests/test_reserving.py``; the R script is ``tests/reference/reserving.R``.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct

__all__ = ["as_triangle", "chain_ladder", "bornhuetter_ferguson", "cape_cod", "bootstrap_reserve"]

#: The most origin or development periods a triangle may have (keeps a mistaken file from using all memory).
MAX_PERIODS = 200
#: The most rows a long table may have.
MAX_ROWS = 1_000_000
#: The most simulations, and the most random draws, one bootstrap may make.
MAX_SIMS = 100_000
MAX_DRAWS = 10_000_000
#: The largest claims amount or premium accepted (larger numbers lose precision when squared in the
#: standard errors). Work in thousands or millions for bigger amounts.
MAX_AMOUNT = 1e15
#: The bootstrap's default seed, so results repeat.
DEFAULT_SEED = 20270101
#: The percentiles the bootstrap reports.
QUANTILES = (0.75, 0.90, 0.95, 0.995)

add_columns(
    {
        "origin": "periode_kejadian",
        "latest": "terkini",
        "dev_to_date": "porsi_terlapor",
        "ultimate": "klaim_akhir",
        "ibnr": "ibnr",
        "mack_se": "galat_baku_mack",
        "cv": "koef_variasi",
        "process_se": "galat_proses",
        "parameter_se": "galat_parameter",
        "period": "periode",
        "factor": "faktor",
        "cumulative_factor": "faktor_kumulatif",
        "share_reported": "porsi_terlapor",
        "sigma": "sigma",
        "factor_se": "galat_baku_faktor",
        "premium": "premi",
        "expected_loss_ratio": "rasio_klaim_harapan",
        "expected_ultimate": "klaim_akhir_harapan",
        "share_unreported": "porsi_belum_terlapor",
        "chain_ladder_ultimate": "klaim_akhir_chain_ladder",
        "used_up_premium": "premi_terpakai",
        "mean_ultimate": "rata_klaim_akhir",
        "mean_ibnr": "rata_ibnr",
        "prediction_error": "galat_prediksi",
        "ibnr_75": "ibnr_75",
        "ibnr_90": "ibnr_90",
        "ibnr_95": "ibnr_95",
        "ibnr_99_5": "ibnr_99_5",
    }
)

#: Column names understood in a long table (lower case, spaces as "_"), English and Bahasa Indonesia.
_ALIASES: dict[str, tuple[str, ...]] = {
    "origin": (
        "origin",
        "origin_year",
        "accident_year",
        "underwriting_year",
        "policy_year",
        "year",
        "ay",
        "periode_kejadian",
        "tahun_kejadian",
        "tahun",
        "periode",
    ),
    "dev": ("dev", "development", "development_period", "dev_period", "lag", "age", "perkembangan", "umur"),
    "value": ("value", "amount", "claims", "paid", "incurred", "loss", "losses", "nilai", "klaim", "jumlah"),
}


def _norm(name: object) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def _find(df: pd.DataFrame, role: str) -> str | None:
    names = {_norm(c): c for c in df.columns}
    for alias in _ALIASES[role]:
        if alias in names:
            return str(names[alias])
    return None


def _label(x: Any) -> str:
    """An origin or development label for text: 1981 rather than 1981.0."""
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x)


# ---------------------------------------------------------------------------------------------------
# Reading a triangle
# ---------------------------------------------------------------------------------------------------


def _to_frame(data: Any, func: str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(
                f"{func}: a triangle array must have 2 dimensions (rows and columns); got {data.ndim}."
            )
        df = pd.DataFrame(data)
    elif isinstance(data, Mapping):
        df = pd.DataFrame(dict(data))
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        try:
            df = pd.DataFrame(list(data))
        except (ValueError, TypeError, AttributeError) as exc:  # pandas versions differ in which they raise
            raise ValueError(f"{func}: could not read the rows as a table ({exc}).") from exc
    else:
        raise TypeError(
            f"{func} needs a triangle: a pandas DataFrame, a 2-D numpy array, a list of rows or a dictionary "
            "of columns (for example from pm.load('claims.xlsx'))."
        )
    if df.empty:
        raise ValueError(f"{func}: the table is empty.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"{func} handles up to {MAX_ROWS:,} rows; got {len(df):,}.")
    return df


def _numeric(values: Any, what: str, func: str) -> np.ndarray:
    """Cells as floats; blanks (empty text, None) become NaN, any other text is an error."""
    out = np.empty(len(values), dtype=float)
    for i, v in enumerate(values):
        if v is None:
            out[i] = np.nan
            continue
        if isinstance(v, str):
            text = v.strip()
            if text == "" or text.lower() in ("na", "nan", "-"):
                out[i] = np.nan
                continue
            try:
                out[i] = float(text)
            except ValueError:
                raise ValueError(
                    f"{func}: {what} has the text {v!r}, which is not a number. Fix that cell, or leave it empty "
                    "below the diagonal."
                ) from None
            continue
        if isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{func}: {what} has the value {v!r}; claims amounts must be numbers.")
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{func}: {what} has the value {v!r}, which is not a number.") from None
    if np.isinf(out).any():
        raise ValueError(f"{func}: {what} has an infinite value; claims amounts must be finite numbers.")
    return out


def _sort_labels(labels: list[Any]) -> list[Any]:
    try:
        return sorted(labels, key=float)
    except (TypeError, ValueError):
        return sorted(labels, key=str)


def _from_long(
    df: pd.DataFrame, origin: str | None, dev: str | None, value: str | None, cumulative: bool, func: str
) -> pd.DataFrame:
    cols: dict[str, str] = {}
    for role, given in (("origin", origin), ("dev", dev), ("value", value)):
        name = given if given is not None else _find(df, role)
        if name is None:
            nice = ", ".join(repr(a) for a in _ALIASES[role][:4])
            raise ValueError(
                f"{func}: long data needs a column for '{role}' (for example {nice}). Your columns are: "
                f"{', '.join(map(str, df.columns))}. Tell {func} its name with {role}='your column name'."
            )
        if name not in df.columns:
            raise ValueError(
                f"{func}: there is no column called {name!r}. Your columns are: {', '.join(map(str, df.columns))}."
            )
        cols[role] = name
    org = df[cols["origin"]]
    dv = df[cols["dev"]]
    if org.isna().any() or dv.isna().any():
        raise ValueError(f"{func}: every row needs an origin and a development period; some are empty.")
    vals = _numeric(list(df[cols["value"]]), f"column {cols['value']!r}", func)
    long = pd.DataFrame({"origin": list(org), "dev": list(dv), "value": vals}).dropna(subset=["value"])
    if long.empty:
        raise ValueError(f"{func}: column {cols['value']!r} has no numbers.")
    dup = long.duplicated(subset=["origin", "dev"], keep=False)
    if dup.any():
        if cumulative:
            first = long.loc[dup].iloc[0]
            raise ValueError(
                f"{func}: origin {_label(first['origin'])} has more than one value for development period "
                f"{_label(first['dev'])}. Cumulative data needs one value per cell; if the rows are separate "
                "payments, use cumulative=False and they are added up."
            )
        long = long.groupby(["origin", "dev"], as_index=False, sort=False)["value"].sum()
    origins = _sort_labels(list(pd.unique(long["origin"])))
    devs = _sort_labels(list(pd.unique(long["dev"])))
    if len(origins) > MAX_PERIODS or len(devs) > MAX_PERIODS:
        raise ValueError(f"{func} handles up to {MAX_PERIODS} origin and {MAX_PERIODS} development periods.")
    wide = long.pivot(index="origin", columns="dev", values="value").reindex(index=origins, columns=devs)
    return wide.astype(float)


def _one_based(labels: pd.Index) -> list[Any]:
    """Unnamed rows or columns (0, 1, 2, ... from a plain list or array) become 1, 2, 3, ... for the text."""
    if isinstance(labels, pd.RangeIndex) and labels.start == 0 and labels.step == 1:
        return list(range(1, len(labels) + 1))
    return list(labels)


def _from_wide(df: pd.DataFrame, func: str) -> pd.DataFrame:
    first = df.columns[0]
    org_col = _find(df, "origin")
    if org_col is not None and org_col == str(first):
        df = df.set_index(first)
    elif not pd.api.types.is_numeric_dtype(df[first]) and df.shape[1] > 1:
        try:
            _numeric(list(df[first]), "x", func)
        except ValueError:
            df = df.set_index(first)
    if df.shape[0] > MAX_PERIODS or df.shape[1] > MAX_PERIODS:
        raise ValueError(f"{func} handles up to {MAX_PERIODS} origin and {MAX_PERIODS} development periods.")
    out = pd.DataFrame(index=_one_based(df.index), columns=_one_based(df.columns), dtype=float)
    for col, name in zip(df.columns, out.columns, strict=True):
        out[name] = _numeric(list(df[col]), f"development period {_label(name)}", func)
    if out.index.has_duplicates:
        dupes = sorted({_label(x) for x in out.index[out.index.duplicated()]})
        raise ValueError(
            f"{func}: origin {', '.join(dupes[:5])} appears on more than one row; each origin needs one row."
        )
    return out


def _clean(wide: pd.DataFrame, cumulative: bool, func: str) -> pd.DataFrame:
    """Check the shape, make the triangle cumulative and warn about drops."""
    empty_rows = wide.index[wide.isna().all(axis=1)]
    if len(empty_rows):
        warnings.warn(
            f"{func}: origin {', '.join(_label(x) for x in empty_rows[:5])} has no values and was left out.",
            UserWarning,
            stacklevel=3,
        )
        wide = wide.drop(index=empty_rows)
    filled = wide.notna().any(axis=0).to_numpy()
    if filled.any():
        last = int(np.flatnonzero(filled)[-1])
        wide = wide.iloc[:, : last + 1]
    if wide.shape[0] < 3:
        raise ValueError(
            f"{func} needs at least 3 origin periods (rows) to estimate how claims develop; got {wide.shape[0]}."
        )
    if wide.shape[1] < 2:
        raise ValueError(f"{func} needs at least 2 development periods (columns); got {wide.shape[1]}.")
    mask = wide.notna().to_numpy()
    counts = mask.sum(axis=1)
    for i, label in enumerate(wide.index):
        row = mask[i]
        if not row[0]:
            raise ValueError(
                f"{func}: origin {_label(label)} has no value in the first development period. Every row of a "
                "triangle starts in the first column."
            )
        if not row[: counts[i]].all():
            gap = wide.columns[int(np.flatnonzero(~row[: counts[i]])[0])]
            raise ValueError(
                f"{func}: origin {_label(label)} has a blank at development period {_label(gap)} with values after "
                "it. A triangle has no gaps: fill in the missing value (0 if nothing was paid)."
            )
        if i and counts[i] > counts[i - 1]:
            raise ValueError(
                f"{func}: this is not a triangle - origin {_label(label)} has more development periods "
                f"({counts[i]}) than the older origin {_label(wide.index[i - 1])} ({counts[i - 1]}). Put the oldest "
                "origin on the first row and leave the cells below the diagonal empty."
            )
    values = wide.to_numpy(dtype=float)
    if np.nanmax(np.abs(values)) > MAX_AMOUNT:
        raise ValueError(
            f"{func}: the triangle has amounts above {MAX_AMOUNT:,.0f}. Divide every amount by 1,000 or 1,000,000 "
            "(work in thousands or millions) and run it again."
        )
    if not cumulative:
        values = np.where(mask, np.cumsum(np.where(mask, values, 0.0), axis=1), np.nan)
    with np.errstate(invalid="ignore"):
        drops = np.zeros_like(mask)
        drops[:, 1:] = mask[:, 1:] & (values[:, 1:] < values[:, :-1])
    if drops.any():
        cells = [
            f"origin {_label(wide.index[i])} at development period {_label(wide.columns[j])}"
            for i, j in zip(*np.nonzero(drops), strict=True)
        ][:5]
        warnings.warn(
            f"{func}: the cumulative amount goes down for {'; '.join(cells)}. That can be right (salvage, recoveries, "
            "a case estimate cut), but check those cells: the estimates still use them.",
            UserWarning,
            stacklevel=3,
        )
    out = pd.DataFrame(
        values,
        index=pd.Index(list(wide.index), name="origin"),
        columns=pd.Index(list(wide.columns), name="dev"),
    )
    return out


def _as_triangle(
    data: Any, origin: str | None, dev: str | None, value: str | None, cumulative: bool, func: str
) -> pd.DataFrame:
    if not isinstance(cumulative, (bool, np.bool_)):
        raise TypeError(f"{func}: cumulative must be True or False.")
    df = _to_frame(data, func)
    is_long = (
        origin is not None
        or dev is not None
        or value is not None
        or (
            _find(df, "origin") is not None
            and _find(df, "dev") is not None
            and _find(df, "value") is not None
        )
    )
    wide = _from_long(df, origin, dev, value, bool(cumulative), func) if is_long else _from_wide(df, func)
    return _clean(wide, bool(cumulative), func)


def as_triangle(
    data: Any,
    origin: str | None = None,
    dev: str | None = None,
    value: str | None = None,
    cumulative: bool = True,
) -> pd.DataFrame:
    """Turn claims data into a clean cumulative triangle (rows = origin years, columns = development).

    Parameters
    ----------
    data : DataFrame, 2-D array, list of rows or dict of columns
        Either a **wide** triangle - one row per origin (accident) year, one column per development
        period, empty cells (NaN, None or "") below the diagonal; the first column may hold the origin
        years - or **long** data with one row per cell (or per payment) and columns for the origin,
        the development period and the amount.
    origin, dev, value : str, optional
        The column names in long data. Left out, names such as ``origin``/``accident_year``/
        ``tahun_kejadian``, ``dev``/``development``/``lag`` and ``value``/``paid``/``incurred``/``klaim``
        are found by themselves. Giving any of them means the data are long.
    cumulative : bool, default True
        True if the amounts are totals to date; False if they are the amounts of each period alone
        (incremental). Incremental rows of long data that share a cell are added up.

    Returns
    -------
    pandas.DataFrame
        The cumulative triangle as floats: index ``origin`` (sorted for long data), columns ``dev``,
        NaN below the diagonal.

    Raises
    ------
    ValueError
        For fewer than 3 origins or 2 development periods, text in a cell, gaps inside a row, or a row
        with more development periods than an older one (not a triangle). A cumulative amount that
        goes down gives a warning only.

    Notes
    -----
    Same layout as ``ChainLadder::as.triangle`` in R (origin by development, cumulative).

    Examples
    --------
    >>> import pandas as pd
    >>> from plainmetrics.reserving import as_triangle
    >>> long = pd.DataFrame({"origin": [2021, 2021, 2021, 2022, 2022, 2023],
    ...                      "dev": [1, 2, 3, 1, 2, 1], "paid": [100, 50, 10, 120, 70, 130]})
    >>> as_triangle(long, cumulative=False).loc[2021].tolist()
    [100.0, 150.0, 160.0]
    """
    return _as_triangle(data, origin, dev, value, cumulative, "as_triangle")


# ---------------------------------------------------------------------------------------------------
# Chain ladder and Mack standard errors
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Ladder:
    """The pieces of a chain ladder fit that the other methods reuse."""

    tri: pd.DataFrame
    C: np.ndarray  # observed cumulative values (NaN below the diagonal)
    last: np.ndarray  # index of each origin's latest observed column
    latest: np.ndarray
    f: np.ndarray  # development factors, one per step (n - 1), without the tail
    sigma: np.ndarray
    f_se: np.ndarray
    n_used: np.ndarray  # number of link ratios behind each factor
    alpha: float
    tail: float
    cdf_col: np.ndarray  # factor from each development column to ultimate (tail included)

    @property
    def cdf(self) -> np.ndarray:
        """Factor from each origin's latest value to its ultimate."""
        return np.asarray(self.cdf_col[self.last], dtype=float)

    @property
    def ultimate(self) -> np.ndarray:
        return np.asarray(self.latest * self.cdf, dtype=float)


def _check_method(method: str, func: str) -> float:
    if method not in ("volume", "simple"):
        raise ValueError(
            f"{func}: method must be 'volume' (factors weighted by the claims amounts, the usual chain ladder) or "
            f"'simple' (plain average of the link ratios); got {method!r}."
        )
    return 1.0 if method == "volume" else 0.0


def _check_tail(tail: Any, func: str) -> float:
    if isinstance(tail, (bool, np.bool_)) or not isinstance(tail, (int, float, np.integer, np.floating)):
        raise TypeError(
            f"{func}: tail must be a number such as 1.05 (1 means no growth after the last column)."
        )
    value = float(tail)
    if not math.isfinite(value) or value < 1.0 or value > 10.0:
        raise ValueError(
            f"{func}: tail must be between 1 and 10 (1 means no growth after the last column, 1.05 means 5% more); "
            f"got {value}. A tail below 1 is planned for 0.6.0."
        )
    return value


def _fit(triangle: Any, method: str, tail: Any, func: str) -> _Ladder:
    alpha = _check_method(method, func)
    tail = _check_tail(tail, func)
    tri = _as_triangle(triangle, None, None, None, True, func)
    C = tri.to_numpy(dtype=float)
    mask = ~np.isnan(C)
    m, n = C.shape
    last = mask.sum(axis=1) - 1
    latest = C[np.arange(m), last]
    f = np.ones(n - 1)
    sigma = np.full(n - 1, np.nan)
    wsum = np.zeros(n - 1)
    n_used = np.zeros(n - 1, dtype=int)
    skipped: list[str] = []
    for k in range(n - 1):
        rows = np.flatnonzero(last >= k + 1)
        x = C[rows, k]
        y = C[rows, k + 1]
        ok = x > 0
        if (~ok).any():
            skipped += [
                f"origin {_label(tri.index[r])} at development period {_label(tri.columns[k])}"
                for r in rows[~ok]
            ]
        x, y = x[ok], y[ok]
        if x.size == 0:
            raise ValueError(
                f"{func}: no link ratio can be worked out from development period {_label(tri.columns[k])} to "
                f"{_label(tri.columns[k + 1])}: every amount there is 0 or less."
            )
        w = x**alpha
        ratio = y / x
        f[k] = float(np.sum(w * ratio) / np.sum(w))
        if f[k] <= 0:
            raise ValueError(
                f"{func}: the development factor from period {_label(tri.columns[k])} to "
                f"{_label(tri.columns[k + 1])} is {num(f[k])}: the claims fall to nothing or below. A claims "
                "triangle grows (or shrinks a little); check that column, and that the amounts are cumulative "
                "(use as_triangle(..., cumulative=False) for amounts per period)."
            )
        wsum[k] = float(np.sum(w))
        n_used[k] = x.size
        if x.size > 1:
            sigma[k] = math.sqrt(float(np.sum(w * (ratio - f[k]) ** 2)) / (x.size - 1))
    if skipped:
        warnings.warn(
            f"{func}: amounts of 0 or less cannot be grown by a factor, so these cells were left out of the "
            f"development factors: {'; '.join(skipped[:5])}.",
            UserWarning,
            stacklevel=3,
        )
    # Mack's (1993) rule for a step with a single link ratio (usually the last one), as est.sigma="Mack".
    for k in (int(j) for j in np.flatnonzero(np.isnan(sigma))):
        s1 = sigma[k - 1] ** 2 if k >= 1 else np.nan
        s2 = sigma[k - 2] ** 2 if k >= 2 else np.nan
        if k >= 2 and s2 > 0:
            sigma[k] = math.sqrt(min(s1**2 / s2, s1, s2))
        else:
            avail = [v for v in (s1, s2) if not np.isnan(v)]
            sigma[k] = math.sqrt(min(avail)) if avail else 0.0
    f_se = sigma / np.sqrt(wsum)
    cdf_col = np.ones(n) * tail
    for k in range(n - 2, -1, -1):
        cdf_col[k] = cdf_col[k + 1] * f[k]
    return _Ladder(tri, C, last, latest, f, sigma, f_se, n_used, alpha, tail, cdf_col)


def _tail_se(fit: _Ladder, full: np.ndarray, func: str) -> tuple[float, float, np.ndarray]:
    """Standard errors for the tail step by log-linear extrapolation, as ChainLadder's tail_SE."""
    n = fit.C.shape[1]
    dev = np.arange(1, n, dtype=float)

    def loglin(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
        good = (y > 0) & np.isfinite(y)
        if good.sum() < 2 or np.ptp(x[good]) == 0:
            return None
        slope, intercept = np.polyfit(x[good], np.log(y[good]), 1)
        return float(intercept), float(slope)

    mf = loglin(dev, fit.f - 1.0)
    pos = None if mf is None or mf[1] == 0 else (math.log(fit.tail - 1.0) - mf[0]) / mf[1]
    mse = loglin(dev, fit.f_se)
    msig = loglin(dev, fit.sigma)
    if pos is None or mse is None or msig is None:
        warnings.warn(
            f"{func}: the uncertainty of the tail factor could not be estimated (the factors do not fall in a "
            "steady pattern), so the standard errors leave the tail's uncertainty out.",
            UserWarning,
            stacklevel=3,
        )
        return 0.0, 0.0, np.zeros(full.shape[0])
    tail_se = math.exp(mse[0] + mse[1] * pos)
    tail_sigma = math.exp(msig[0] + msig[1] * pos)
    base = full[:, n - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        F_se = np.where(base > 0, tail_sigma / np.sqrt(np.abs(base) ** fit.alpha), 0.0)
    return tail_se, tail_sigma, F_se


def _mack(fit: _Ladder, func: str) -> dict[str, Any]:
    """Squared triangle and Mack's recursive process and parameter risk (MackChainLadder, mse.method="Mack")."""
    C, last = fit.C, fit.last
    m, n = C.shape
    width = n + 1 if fit.tail > 1 else n
    full = np.zeros((m, width))
    full[:, :n] = np.where(np.isnan(C), 0.0, C)
    for i in range(m):
        for k in range(last[i], n - 1):
            full[i, k + 1] = full[i, k] * fit.f[k]
    f = np.append(fit.f, fit.tail) if width > n else fit.f.copy()
    f_se = fit.f_se.copy()
    sigma = fit.sigma.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        F_se = np.where(full[:, : n - 1] > 0, sigma / np.sqrt(np.abs(full[:, : n - 1]) ** fit.alpha), 0.0)
    if width > n:
        full[:, n] = full[:, n - 1] * fit.tail
        t_se, t_sigma, t_F = _tail_se(fit, full, func)
        f_se = np.append(f_se, t_se)
        sigma = np.append(sigma, t_sigma)
        F_se = np.column_stack([F_se, t_F])
    proc = np.zeros((m, width))
    par = np.zeros((m, width))
    for k in range(width - 1):
        rows = last <= k
        proc[rows, k + 1] = np.sqrt(full[rows, k] ** 2 * F_se[rows, k] ** 2 + proc[rows, k] ** 2 * f[k] ** 2)
        par[rows, k + 1] = np.sqrt(full[rows, k] ** 2 * f_se[k] ** 2 + par[rows, k] ** 2 * f[k] ** 2)
    total_par = 0.0
    for k in range(width - 1):
        mk = float(np.sum(full[last <= k, k]))
        total_par = math.sqrt(mk**2 * f_se[k] ** 2 + total_par**2 * f[k] ** 2)
    total_proc = math.sqrt(float(np.sum(proc[:, -1] ** 2)))
    return {
        "full": full,
        "process": proc[:, -1],
        "parameter": par[:, -1],
        "se": np.sqrt(proc[:, -1] ** 2 + par[:, -1] ** 2),
        "total_process": total_proc,
        "total_parameter": total_par,
        "total_se": math.sqrt(total_proc**2 + total_par**2),
        "tail_se": float(f_se[-1]) if width > n else None,
        "tail_sigma": float(sigma[-1]) if width > n else None,
    }


def _periods(tri: pd.DataFrame, tail: float) -> list[str]:
    cols = [_label(c) for c in tri.columns]
    names = [f"{a}-{b}" for a, b in zip(cols[:-1], cols[1:], strict=True)]
    return names + (["tail"] if tail > 1 else [])


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, with NaN where b is 0 (an origin with nothing reported yet)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan), dtype=float)


def _young(fit: _Ladder) -> int:
    """The youngest origin with IBNR (the last row, unless it is fully developed)."""
    return int(len(fit.latest) - 1)


def chain_ladder(triangle: Any, tail: float = 1.0, method: str = "volume", se: bool = True) -> CalcResult:
    """Chain ladder reserve with Mack's standard errors: how much the claims will still grow.

    Parameters
    ----------
    triangle : DataFrame, 2-D array or list of rows
        A cumulative claims triangle (rows = origin years, oldest first; columns = development
        periods; empty below the diagonal), as :func:`as_triangle` returns. Use :func:`as_triangle`
        first for long or incremental data.
    tail : float, default 1.0
        Growth after the last development column (1.05 means claims grow 5% more). Its standard
        error is extrapolated log-linearly, as ``MackChainLadder(tail=...)`` does.
    method : {"volume", "simple"}, default "volume"
        "volume" weights each link ratio by the claims amount (the usual chain ladder, Mack's
        alpha = 1); "simple" takes their plain average (alpha = 0).
    se : bool, default True
        Work out Mack's standard errors (process and parameter risk).

    Returns
    -------
    CalcResult
        ``values["ibnr"]``, ``values["ultimate"]``, ``values["latest"]``, ``values["mack_se"]``
        (totals) and per-origin arrays; tables ``by_origin`` (with a total row) and ``factors``;
        ``values["full_triangle"]`` holds the completed triangle. ``result.plot()`` draws the
        development of each origin and the ultimates with error bars (``kind="development"`` or
        ``kind="ultimate"`` for one of them).

    Notes
    -----
    Matches ``ChainLadder::MackChainLadder(triangle, est.sigma = "Mack")`` (``alpha = 0`` for
    ``method="simple"``, ``tail = ...`` for a tail): factors, sigma (the last one by Mack's rule
    sigma^2 = min(s_{n-2}^4 / s_{n-3}^2, s_{n-3}^2, s_{n-2}^2)), process and parameter risk per origin
    and for the total. Mack, T. (1993) "Distribution-free calculation of the standard error of chain
    ladder reserve estimates", ASTIN Bulletin 23(2). Cells of 0 or less are left out of the factors.

    Examples
    --------
    >>> from plainmetrics.reserving import chain_ladder
    >>> tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    >>> round(chain_ladder(tri).values["ibnr"], 1)
    86.5
    """
    func = "chain_ladder"
    if not isinstance(se, (bool, np.bool_)):
        raise TypeError(f"{func}: se must be True or False.")
    fit = _fit(triangle, method, tail, func)
    tri = fit.tri
    m, n = fit.C.shape
    ult = fit.ultimate
    ibnr = ult - fit.latest
    total_latest = float(fit.latest.sum())
    total_ult = float(ult.sum())
    total_ibnr = total_ult - total_latest
    mack = _mack(fit, func) if se else None
    origins = list(tri.index)
    by_origin = pd.DataFrame(
        {
            "origin": origins,
            "latest": fit.latest,
            "dev_to_date": _ratio(fit.latest, ult),
            "ultimate": ult,
            "ibnr": ibnr,
        }
    )
    values: dict[str, Any] = {
        "ibnr": total_ibnr,
        "ultimate": total_ult,
        "latest": total_latest,
        "origins": origins,
        "origin_latest": fit.latest,
        "origin_ultimate": ult,
        "origin_ibnr": ibnr,
        "factors": fit.f,
        "cumulative_factors": fit.cdf_col,
        "sigma": fit.sigma,
        "factor_se": fit.f_se,
        "tail": fit.tail,
        "method": method,
    }
    total_row: dict[str, Any] = {
        "origin": "Total",
        "latest": total_latest,
        "dev_to_date": float(_ratio(np.array([total_latest]), np.array([total_ult]))[0]),
        "ultimate": total_ult,
        "ibnr": total_ibnr,
    }
    figures = [
        Figure(M("IBNR", "IBNR"), total_ibnr, money(total_ibnr)),
        Figure(M("ultimate", "klaim akhir"), total_ult, money(total_ult)),
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        if mack is not None:
            cv = np.where(ibnr != 0, mack["se"] / ibnr, np.nan)
            by_origin["mack_se"] = mack["se"]
            by_origin["cv"] = cv
            by_origin["process_se"] = mack["process"]
            by_origin["parameter_se"] = mack["parameter"]
            total_cv = mack["total_se"] / total_ibnr if total_ibnr != 0 else float("nan")
            total_row.update(
                mack_se=mack["total_se"],
                cv=total_cv,
                process_se=mack["total_process"],
                parameter_se=mack["total_parameter"],
            )
            values.update(
                mack_se=mack["total_se"],
                cv=total_cv,
                process_se=mack["total_process"],
                parameter_se=mack["total_parameter"],
                origin_mack_se=mack["se"],
                origin_cv=cv,
                origin_process_se=mack["process"],
                origin_parameter_se=mack["parameter"],
                tail_se=mack["tail_se"],
                tail_sigma=mack["tail_sigma"],
            )
            figures.append(
                Figure(M("Mack standard error", "galat baku Mack"), mack["total_se"], money(mack["total_se"]))
            )
            figures.append(Figure(M("CV (SE / IBNR)", "KV (galat baku / IBNR)"), total_cv, pct(total_cv)))
            full = mack["full"]
        else:
            full = np.zeros((m, n + (1 if fit.tail > 1 else 0)))
            full[:, :n] = np.where(np.isnan(fit.C), 0.0, fit.C)
            for i in range(m):
                for k in range(fit.last[i], n - 1):
                    full[i, k + 1] = full[i, k] * fit.f[k]
            if fit.tail > 1:
                full[:, n] = full[:, n - 1] * fit.tail
    cols = list(tri.columns) + (["ultimate"] if fit.tail > 1 else [])
    values["full_triangle"] = pd.DataFrame(full, index=tri.index, columns=pd.Index(cols, name="dev"))
    values["triangle"] = tri
    by_origin = pd.concat([by_origin, pd.DataFrame([total_row])], ignore_index=True)
    n_steps = n - 1 + (1 if fit.tail > 1 else 0)
    factors = pd.DataFrame(
        {
            "period": _periods(tri, fit.tail),
            "factor": np.append(fit.f, fit.tail)[:n_steps],
            "cumulative_factor": fit.cdf_col[:n_steps] if fit.tail > 1 else fit.cdf_col[:-1],
            "share_reported": 1.0 / (fit.cdf_col[:n_steps] if fit.tail > 1 else fit.cdf_col[:-1]),
        }
    )
    if mack is not None:
        factors["sigma"] = np.append(fit.sigma, mack["tail_sigma"])[:n_steps] if fit.tail > 1 else fit.sigma
        factors["factor_se"] = np.append(fit.f_se, mack["tail_se"])[:n_steps] if fit.tail > 1 else fit.f_se
    y = _young(fit)
    young = _label(origins[y])
    share_y = float(1.0 / fit.cdf[y])
    simple_note = (
        M(
            " The factors are plain averages of the link ratios (method='simple'), so a small origin year counts as much "
            "as a big one.",
            " Faktornya adalah rata-rata biasa dari rasio perkembangan (method='simple'), jadi tahun kejadian yang kecil "
            "dihitung sama berat dengan yang besar.",
        )
        if method == "simple"
        else M("", "")
    )
    tail_note = (
        M(
            " A tail factor of {t} adds growth after the last column.",
            " Faktor ekor (tail) {t} menambah pertumbuhan setelah kolom terakhir.",
            t=num(fit.tail, 4),
        )
        if fit.tail > 1
        else M("", "")
    )
    if mack is not None:
        answer = M(
            "Claims are expected to grow from {lat} today to {ult} in the end, so the IBNR reserve (claims that have "
            "happened but are not yet reported or fully paid) is {ibnr}, give or take {se} (Mack standard error), "
            "which is {cv} of the IBNR.",
            "Klaim diperkirakan tumbuh dari {lat} hari ini menjadi {ult} pada akhirnya, jadi cadangan IBNR (klaim yang "
            "sudah terjadi tetapi belum dilaporkan atau belum dibayar penuh) adalah {ibnr}, kurang lebih {se} (galat "
            "baku Mack), yaitu {cv} dari IBNR.",
            lat=money(total_latest),
            ult=money(total_ult),
            ibnr=money(total_ibnr),
            se=money(mack["total_se"]),
            cv=pct(values["cv"]),
        )
        young_msg = M(
            "The youngest year, {y}, has only {share} of its claims in so far, so {rest} of its ultimate is still a "
            "projection: its IBNR is {iy}, give or take {se}.",
            "Tahun termuda, {y}, baru mencatat {share} dari klaimnya, jadi {rest} dari klaim akhirnya masih berupa "
            "proyeksi: IBNR-nya {iy}, kurang lebih {se}.",
            y=young,
            share=pct(share_y),
            rest=pct(1.0 - share_y),
            iy=money(float(ibnr[y])),
            se=money(float(mack["se"][y])),
        )
    else:
        answer = M(
            "Claims are expected to grow from {lat} today to {ult} in the end, so the IBNR reserve (claims that have "
            "happened but are not yet reported or fully paid) is {ibnr}.",
            "Klaim diperkirakan tumbuh dari {lat} hari ini menjadi {ult} pada akhirnya, jadi cadangan IBNR (klaim yang "
            "sudah terjadi tetapi belum dilaporkan atau belum dibayar penuh) adalah {ibnr}.",
            lat=money(total_latest),
            ult=money(total_ult),
            ibnr=money(total_ibnr),
        )
        young_msg = M(
            "The youngest year, {y}, has only {share} of its claims in so far, so its IBNR of {iy} rests on the least "
            "data.",
            "Tahun termuda, {y}, baru mencatat {share} dari klaimnya, jadi IBNR-nya sebesar {iy} bersandar pada data "
            "paling sedikit.",
            y=young,
            share=pct(share_y),
            iy=money(float(ibnr[y])),
        )
    meaning = M(
        "A development factor is how much claims grow from one period to the next: the first one is {f1}, so claims "
        "at period {c2} are on average {f1} times those at period {c1}. Multiplying the factors gives the ultimate, the "
        "final amount once every claim is settled.{simple}{tail} {young}",
        "Faktor perkembangan (development factor) adalah seberapa besar klaim tumbuh dari satu periode ke periode "
        "berikutnya: faktor pertama {f1}, artinya klaim pada periode {c2} rata-rata {f1} kali klaim pada periode {c1}. "
        "Mengalikan faktor-faktor ini memberi klaim akhir (ultimate), yaitu jumlah final setelah semua klaim selesai."
        "{simple}{tail} {young}",
        f1=num(float(fit.f[0]), 4),
        c1=_label(tri.columns[0]),
        c2=_label(tri.columns[1]),
        simple=simple_note,
        tail=tail_note,
        young=young_msg,
    )
    return calc(
        name=M("Chain ladder reserve (Mack)", "Cadangan klaim chain ladder (Mack)"),
        key="chain_ladder",
        works_out=M(
            "How much more the claims of each origin year will grow before they are all settled (IBNR), from how claims "
            "grew in the past, and how sure that estimate is (Mack's standard error).",
            "Berapa banyak lagi klaim setiap tahun kejadian akan bertambah sampai semuanya selesai (IBNR), berdasarkan "
            "pola pertumbuhan klaim di masa lalu, dan seberapa yakin perkiraan itu (galat baku Mack).",
        ),
        answer=answer,
        meaning=meaning,
        next_step=M(
            "For young years the chain ladder leans on very little data: compare with pm.bornhuetter_ferguson (it needs "
            "premiums and an expected loss ratio) or pm.cape_cod. Check the triangle for changes in how claims are "
            "handled or reserved (for example compare paid and incurred triangles); such changes break the chain "
            "ladder. For the whole range of outcomes use pm.bootstrap_reserve. result.plot() draws the development and "
            "the ultimates with error bars.",
            "Untuk tahun-tahun muda, chain ladder bersandar pada data yang sangat sedikit: bandingkan dengan "
            "pm.bornhuetter_ferguson (perlu premi dan rasio klaim harapan) atau pm.cape_cod. Periksa apakah ada "
            "perubahan cara klaim ditangani atau dicadangkan (misalnya bandingkan segitiga klaim dibayar dan klaim "
            "terjadi); perubahan seperti itu merusak chain ladder. Untuk melihat seluruh rentang kemungkinan, gunakan "
            "pm.bootstrap_reserve. result.plot() menggambar perkembangan klaim dan klaim akhir dengan batang galat.",
        ),
        figures=figures,
        tables={"by_origin": by_origin, "factors": factors},
        table_titles={
            "by_origin": M("Reserve for each origin year", "Cadangan untuk setiap tahun kejadian"),
            "factors": M("Development factors", "Faktor perkembangan"),
        },
        values=values,
        plotter=_ladder_plot,
    )


def _ladder_plot(result: CalcResult, ax: Any = None, *, kind: str = "both", **kwargs: Any) -> Any:
    """Development of each origin (observed solid, projected dashed) and ultimates with Mack error bars."""
    plt = need_matplotlib()
    if kind not in ("both", "development", "ultimate"):
        raise ValueError("chain_ladder plot: kind must be 'both', 'development' or 'ultimate'.")
    if kind == "both":
        if ax is None:
            _, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        else:
            axes = np.ravel(np.asarray(ax, dtype=object))
            if axes.size != 2:
                raise ValueError(
                    "chain_ladder plot: kind='both' needs two axes (or ax=None); give kind='ultimate' for one."
                )
        _development_axes(result, axes[0])
        _ultimate_axes(result, axes[1])
        return axes
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    return _development_axes(result, ax) if kind == "development" else _ultimate_axes(result, ax)


def _development_axes(result: CalcResult, ax: Any) -> Any:
    tri: pd.DataFrame = result.values["triangle"]
    full: pd.DataFrame = result.values["full_triangle"]
    x = np.arange(full.shape[1])
    for i, label in enumerate(tri.index):
        obs = int(tri.iloc[i].notna().sum())
        (line,) = ax.plot(x[:obs], full.iloc[i, :obs], marker="o", ms=3, label=_label(label))
        ax.plot(x[obs - 1 :], full.iloc[i, obs - 1 :], ls="--", color=line.get_color())
    ax.set_xticks(x)
    ax.set_xticklabels([_label(c) for c in full.columns], rotation=45 if len(x) > 12 else 0)
    ax.set_xlabel("development period")
    ax.set_ylabel("cumulative claims")
    ax.set_title("Development by origin (dashed = projected)")
    if len(tri) <= 15:
        ax.legend(fontsize="x-small", ncol=2)
    return ax


def _ultimate_axes(result: CalcResult, ax: Any) -> Any:
    v = result.values
    labels = [_label(o) for o in v["origins"]]
    x = np.arange(len(labels))
    ax.bar(x, v["origin_latest"], color="#2563eb", label="latest")
    ax.bar(x, v["origin_ibnr"], bottom=v["origin_latest"], color="#93c5fd", label="IBNR")
    if "origin_mack_se" in v:
        ax.errorbar(
            x,
            v["origin_ultimate"],
            yerr=v["origin_mack_se"],
            fmt="none",
            ecolor="black",
            capsize=3,
            label="± 1 Mack SE",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(x) > 8 else 0)
    ax.set_xlabel("origin")
    ax.set_ylabel("claims")
    ax.set_title("Ultimate claims by origin")
    ax.legend(fontsize="small")
    return ax


# ---------------------------------------------------------------------------------------------------
# Bornhuetter-Ferguson and Cape Cod
# ---------------------------------------------------------------------------------------------------


def _per_origin(
    x: Any, origins: list[Any], what: str, func: str, *, upper: float | None = None
) -> np.ndarray:
    """A number per origin from a scalar, a list/array (in triangle order) or a dict/Series keyed by origin."""
    m = len(origins)
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{func}: {what} must be a number or one number per origin year.")
    if isinstance(x, (int, float, np.integer, np.floating)):
        out = np.full(m, float(x))
    elif isinstance(x, (Mapping, pd.Series)):
        items = dict(x.items())
        keys = {_label(k): v for k, v in items.items()}
        missing = [_label(o) for o in origins if o not in items and _label(o) not in keys]
        if missing:
            raise ValueError(f"{func}: {what} has no value for origin {', '.join(missing[:5])}.")
        out = _numeric([items[o] if o in items else keys[_label(o)] for o in origins], what, func)
    elif isinstance(x, (np.ndarray, Sequence)) and not isinstance(x, (str, bytes)):
        arr = list(np.ravel(np.asarray(x, dtype=object)))
        if len(arr) != m:
            raise ValueError(f"{func}: {what} needs one value per origin year ({m}); got {len(arr)}.")
        out = _numeric(arr, what, func)
    else:
        raise TypeError(
            f"{func}: {what} must be a number, a list (one per origin year) or a dict keyed by origin."
        )
    if np.isnan(out).any() or (out <= 0).any():
        raise ValueError(f"{func}: every {what} must be a number above 0.")
    if (out > MAX_AMOUNT).any():
        raise ValueError(
            f"{func}: {what} above {MAX_AMOUNT:,.0f} is too large; work in thousands or millions (divide the "
            "triangle and the premiums by the same number)."
        )
    if upper is not None and (out > upper).any():
        raise ValueError(
            f"{func}: {what} above {num(upper)} is not believable; check the input (0.65 means 65%)."
        )
    return out


def _bf_table(
    fit: _Ladder, premium: np.ndarray, elr: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cdf = fit.cdf
    unreported = 1.0 - 1.0 / cdf
    ibnr = premium * elr * unreported
    ult = fit.latest + ibnr
    table = pd.DataFrame(
        {
            "origin": list(fit.tri.index),
            "latest": fit.latest,
            "premium": premium,
            "expected_loss_ratio": elr,
            "expected_ultimate": premium * elr,
            "cumulative_factor": cdf,
            "share_unreported": unreported,
            "ibnr": ibnr,
            "ultimate": ult,
            "chain_ladder_ultimate": fit.ultimate,
        }
    )
    return table, ibnr, ult


def _with_total(table: pd.DataFrame, sums: list[str]) -> pd.DataFrame:
    row: dict[str, Any] = {c: (float(table[c].sum()) if c in sums else np.nan) for c in table.columns}
    row["origin"] = "Total"
    return pd.concat([table, pd.DataFrame([row])], ignore_index=True)


def _compare_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    """Ultimate by origin: this method beside the chain ladder."""
    plt = need_matplotlib()
    v = result.values
    labels = [_label(o) for o in v["origins"]]
    x = np.arange(len(labels))
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, v["chain_ladder_ultimate"], width=0.4, color="#94a3b8", label="chain ladder")
    ax.bar(x + 0.2, v["origin_ultimate"], width=0.4, color="#2563eb", label=v["short_name"])
    ax.plot(x, v["origin_latest"], "k_", ms=14, mew=2, label="latest")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(x) > 8 else 0)
    ax.set_xlabel("origin")
    ax.set_ylabel("ultimate claims")
    ax.set_title(f"Ultimate claims: {v['short_name']} and chain ladder")
    ax.legend(fontsize="small")
    return ax


def bornhuetter_ferguson(
    triangle: Any,
    premium: Any,
    loss_ratio: Any,
    *,
    tail: float = 1.0,
    method: str = "volume",
) -> CalcResult:
    """Bornhuetter-Ferguson reserve: claims so far plus the expected claims not yet reported.

    BF ultimate = latest + premium x expected loss ratio x (1 - 1 / CDF), where CDF is the chain
    ladder's cumulative development factor from the latest period to ultimate.

    Parameters
    ----------
    triangle : DataFrame, 2-D array or list of rows
        A cumulative claims triangle (see :func:`as_triangle`).
    premium : float, list, array, dict or Series
        Earned premium (or another exposure) per origin year: one number for all, a list in the
        triangle's row order, or a dict/Series keyed by origin.
    loss_ratio : float, list, array, dict or Series
        The expected (a priori) loss ratio, as a share: 0.65 means claims are expected to be 65% of
        premium. One number or one per origin.
    tail, method :
        As in :func:`chain_ladder` (used for the CDFs).

    Returns
    -------
    CalcResult
        ``values["ibnr"]``, ``values["ultimate"]`` (totals) and per-origin arrays; the ``by_origin``
        table also shows the chain ladder ultimate. ``result.plot()`` compares the two.

    Notes
    -----
    Bornhuetter & Ferguson (1972); Friedland, J. (2010) *Estimating Unpaid Claims Using Basic
    Techniques*, Casualty Actuarial Society, chapter 9. BF equals the chain ladder for an origin when
    its expected loss ratio is the chain ladder's own (ultimate / premium). R's ChainLadder has no BF
    function; the tests check hand-computed values.

    Examples
    --------
    >>> from plainmetrics.reserving import bornhuetter_ferguson
    >>> tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    >>> round(bornhuetter_ferguson(tri, premium=250, loss_ratio=0.7).values["ibnr"], 1)
    74.9
    """
    func = "bornhuetter_ferguson"
    fit = _fit(triangle, method, tail, func)
    origins = list(fit.tri.index)
    prem = _per_origin(premium, origins, "premium", func)
    elr = _per_origin(loss_ratio, origins, "loss_ratio", func, upper=10.0)
    table, ibnr, ult = _bf_table(fit, prem, elr)
    return _bf_result(fit, table, ibnr, ult, prem, elr, cape=None)


def cape_cod(
    triangle: Any,
    premium: Any,
    trend: float = 0.0,
    decay: float = 1.0,
    *,
    tail: float = 1.0,
    method: str = "volume",
) -> CalcResult:
    """Cape Cod (Stanard-Buhlmann) reserve: Bornhuetter-Ferguson with a loss ratio from your own data.

    The expected loss ratio is ELR = sum(latest) / sum(premium x share reported), where the share
    reported is 1 / CDF (the "used-up" premium). Then IBNR = premium x ELR x (1 - 1 / CDF).

    Parameters
    ----------
    triangle : DataFrame, 2-D array or list of rows
        A cumulative claims triangle (see :func:`as_triangle`).
    premium : float, list, array, dict or Series
        Earned premium (or exposure) per origin year.
    trend : float, default 0.0
        Yearly claims inflation, as a share (0.03 = 3%). Claims of origin j are moved to the cost
        level of origin i by (1 + trend)^(i - j), counting origin periods.
    decay : float, default 1.0
        Between 0 and 1. Each origin i gets its own loss ratio, weighting origin j by
        decay^|i - j|: 1 gives one loss ratio for all years (classic Cape Cod), 0 uses each year's own
        data alone (the chain ladder).
    tail, method :
        As in :func:`chain_ladder`.

    Returns
    -------
    CalcResult
        ``values["loss_ratio"]`` is the estimated ELR (with decay < 1, the mean of the per-origin
        values in ``values["origin_loss_ratio"]``), plus IBNR and ultimates as in
        :func:`bornhuetter_ferguson`.

    Notes
    -----
    Stanard, J. (1985) "A simulation test of prediction errors of loss reserve estimation
    techniques", PCAS; Gluck, S. (1997) "Balancing development and trend in loss reserve analysis"
    (the generalised Cape Cod with trend and decay); Friedland (2010), chapter 10. Checked by hand
    in the tests.

    Examples
    --------
    >>> from plainmetrics.reserving import cape_cod
    >>> tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    >>> round(cape_cod(tri, premium=[220, 240, 250]).values["loss_ratio"], 4)
    0.7703
    """
    func = "cape_cod"
    for name, val in (("trend", trend), ("decay", decay)):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError(f"{func}: {name} must be a number.")
    trend, decay = float(trend), float(decay)
    if not math.isfinite(trend) or not -0.5 < trend < 1.0:
        raise ValueError(
            f"{func}: trend is a yearly share between -0.5 and 1 (0.03 means 3% a year); got {trend}."
        )
    if not math.isfinite(decay) or not 0.0 <= decay <= 1.0:
        raise ValueError(
            f"{func}: decay must be between 0 and 1 (1 = one loss ratio for all years); got {decay}."
        )
    fit = _fit(triangle, method, tail, func)
    origins = list(fit.tri.index)
    prem = _per_origin(premium, origins, "premium", func)
    used = prem / fit.cdf
    m = len(origins)
    pos = np.arange(m, dtype=float)
    diff = pos[:, None] - pos[None, :]
    weight = np.where(diff == 0, 1.0, decay ** np.abs(diff))
    on_level = fit.latest[None, :] * (1.0 + trend) ** diff
    elr = (weight * on_level).sum(axis=1) / (weight * used[None, :]).sum(axis=1)
    if (elr <= 0).any():
        raise ValueError(f"{func}: the estimated loss ratio is 0 or less; check the triangle and premiums.")
    table, ibnr, ult = _bf_table(fit, prem, elr)
    table.insert(3, "used_up_premium", used)
    return _bf_result(fit, table, ibnr, ult, prem, elr, cape=(trend, decay))


def _bf_result(
    fit: _Ladder,
    table: pd.DataFrame,
    ibnr: np.ndarray,
    ult: np.ndarray,
    prem: np.ndarray,
    elr: np.ndarray,
    cape: tuple[float, float] | None,
) -> CalcResult:
    origins = list(fit.tri.index)
    total_ibnr = float(ibnr.sum())
    total_ult = float(ult.sum())
    cl_ibnr = float(fit.ultimate.sum() - fit.latest.sum())
    y = _young(fit)
    young = _label(origins[y])
    share_y = float(1.0 / fit.cdf[y])
    sums = ["latest", "premium", "expected_ultimate", "ibnr", "ultimate", "chain_ladder_ultimate"]
    if cape is not None:
        sums.append("used_up_premium")
    shown = _with_total(table, sums)
    one_elr = bool(np.allclose(elr, elr[0]))
    values: dict[str, Any] = {
        "ibnr": total_ibnr,
        "ultimate": total_ult,
        "latest": float(fit.latest.sum()),
        "chain_ladder_ibnr": cl_ibnr,
        "loss_ratio": float(elr[0]) if one_elr else float(elr.mean()),
        "origins": origins,
        "origin_latest": fit.latest,
        "origin_ibnr": ibnr,
        "origin_ultimate": ult,
        "origin_loss_ratio": elr,
        "premium": prem,
        "cumulative_factors": fit.cdf,
        "chain_ladder_ultimate": fit.ultimate,
        "short_name": "BF" if cape is None else "Cape Cod",
    }
    elr_text = (
        pct(float(elr[0]))
        if one_elr
        else M("{a} to {b}", "{a} sampai {b}", a=pct(float(elr.min())), b=pct(float(elr.max())))
    )
    figures = [
        Figure(M("IBNR", "IBNR"), total_ibnr, money(total_ibnr)),
        Figure(M("ultimate", "klaim akhir"), total_ult, money(total_ult)),
        Figure(
            M("expected loss ratio", "rasio klaim harapan")
            if one_elr
            else M("mean loss ratio", "rata-rata rasio klaim"),
            values["loss_ratio"],
            elr_text if one_elr else pct(values["loss_ratio"]),
        ),
    ]
    meaning_bf = M(
        "BF trusts each year's own claims only as far as they are reported: the youngest year, {y}, has {share} of "
        "its claims in, so "
        "{rest} of its ultimate comes from the expected loss ratio (premium x {elr}). Older years lean on their own "
        "claims, almost as in the chain ladder (which gives IBNR {cl}). This keeps one odd early number in a young year "
        "from being multiplied by a large factor.",
        "BF hanya memercayai klaim setiap tahun sejauh klaim itu sudah terlapor: tahun termuda, {y}, baru mencatat "
        "{share} dari "
        "klaimnya, jadi {rest} dari klaim akhirnya berasal dari rasio klaim harapan (premi x {elr}). Tahun-tahun lama "
        "bersandar pada klaimnya sendiri, hampir seperti chain ladder (yang memberi IBNR {cl}). Dengan begitu, satu "
        "angka awal yang aneh di tahun muda tidak ikut dikalikan dengan faktor yang besar.",
        y=young,
        share=pct(share_y),
        rest=pct(1.0 - share_y),
        elr=pct(float(elr[y])),
        cl=money(cl_ibnr),
    )
    if cape is None:
        name = M("Bornhuetter-Ferguson reserve", "Cadangan Bornhuetter-Ferguson")
        key = "bornhuetter_ferguson"
        works = M(
            "The reserve for each origin year, mixing what the claims show so far with what was expected from the "
            "premium (premium x expected loss ratio).",
            "Cadangan untuk setiap tahun kejadian, dengan memadukan apa yang ditunjukkan klaim sejauh ini dan apa yang "
            "diharapkan dari premi (premi x rasio klaim harapan).",
        )
        answer = M(
            "With an expected loss ratio of {elr}, the IBNR reserve (claims that have happened but are not yet reported "
            "or fully paid) is {ibnr} and the ultimate claims are {ult}.",
            "Dengan rasio klaim harapan {elr}, cadangan IBNR (klaim yang sudah terjadi tetapi belum dilaporkan atau "
            "belum dibayar penuh) adalah {ibnr} dan klaim akhir (ultimate) {ult}.",
            elr=elr_text,
            ibnr=money(total_ibnr),
            ult=money(total_ult),
        )
        meaning = meaning_bf
        next_step = M(
            "If BF and the chain ladder differ a lot for the young years, ask why: is the expected loss ratio realistic "
            "(check pricing and past years)? pm.cape_cod estimates the loss ratio from your own triangle instead of "
            "assuming it, and pm.bootstrap_reserve shows the range of outcomes. result.plot() compares BF with the chain "
            "ladder.",
            "Jika BF dan chain ladder sangat berbeda untuk tahun-tahun muda, cari tahu sebabnya: apakah rasio klaim "
            "harapan realistis (periksa penetapan harga dan tahun-tahun lalu)? pm.cape_cod memperkirakan rasio klaim "
            "dari segitiga Anda sendiri alih-alih mengandaikannya, dan pm.bootstrap_reserve menunjukkan rentang "
            "kemungkinan. result.plot() membandingkan BF dengan chain ladder.",
        )
        title = M(
            "Bornhuetter-Ferguson reserve by origin year", "Cadangan Bornhuetter-Ferguson per tahun kejadian"
        )
    else:
        trend, decay = cape
        name = M("Cape Cod reserve (Stanard-Buhlmann)", "Cadangan Cape Cod (Stanard-Buhlmann)")
        key = "cape_cod"
        works = M(
            "An expected loss ratio estimated from your own triangle (claims so far divided by the premium already "
            "'used up'), and the Bornhuetter-Ferguson reserve that uses it.",
            "Rasio klaim harapan yang diperkirakan dari segitiga Anda sendiri (klaim sejauh ini dibagi premi yang sudah "
            "'terpakai'), dan cadangan Bornhuetter-Ferguson yang memakainya.",
        )
        answer = M(
            "Your data point to an expected loss ratio of {elr}; with it the IBNR reserve (claims that have happened but "
            "are not yet reported or fully paid) is {ibnr} and the ultimate claims are {ult}.",
            "Data Anda menunjukkan rasio klaim harapan {elr}; dengan rasio itu cadangan IBNR (klaim yang sudah terjadi "
            "tetapi belum dilaporkan atau belum dibayar penuh) adalah {ibnr} dan klaim akhir (ultimate) {ult}.",
            elr=elr_text,
            ibnr=money(total_ibnr),
            ult=money(total_ult),
        )
        if trend != 0 or decay != 1:
            used_msg = M(
                "The used-up premium is the premium times the share of claims already reported. With trend {t} a year "
                "and decay {d}, each year gets its own loss ratio: claims so far over used-up premium, with nearby "
                "years counting more and older claims moved to that year's cost level.",
                "Premi terpakai adalah premi dikali porsi klaim yang sudah terlapor. Dengan tren {t} per tahun dan "
                "peluruhan (decay) {d}, setiap tahun punya rasio klaimnya sendiri: klaim sejauh ini dibagi premi "
                "terpakai, dengan tahun-tahun terdekat lebih berpengaruh dan klaim lama disesuaikan ke tingkat biaya "
                "tahun itu.",
                t=pct(trend),
                d=num(decay),
            )
        else:
            used_msg = M(
                "The used-up premium is the premium times the share of claims already reported; dividing all claims "
                "so far by it gives one loss ratio for all years.",
                "Premi terpakai adalah premi dikali porsi klaim yang sudah terlapor; membagi semua klaim sejauh ini "
                "dengan premi terpakai memberi satu rasio klaim untuk semua tahun.",
            )
        meaning = used_msg + meaning_bf
        next_step = M(
            "Compare the loss ratio with pricing and past years, and the reserve with pm.chain_ladder and "
            "pm.bornhuetter_ferguson; big gaps for young years deserve a closer look. If claims costs rise each year, "
            "give trend=; to let recent years count more, give decay below 1. pm.bootstrap_reserve shows the range.",
            "Bandingkan rasio klaim ini dengan penetapan harga dan tahun-tahun lalu, dan cadangannya dengan "
            "pm.chain_ladder dan pm.bornhuetter_ferguson; selisih besar pada tahun muda perlu diperiksa lebih dekat. "
            "Jika biaya klaim naik setiap tahun, isi trend=; agar tahun-tahun terbaru lebih berpengaruh, isi decay di "
            "bawah 1. pm.bootstrap_reserve menunjukkan rentangnya.",
        )
        title = M("Cape Cod reserve by origin year", "Cadangan Cape Cod per tahun kejadian")
        values.update(trend=trend, decay=decay, used_up_premium=prem / fit.cdf)
    return calc(
        name=name,
        key=key,
        works_out=works,
        answer=answer,
        meaning=meaning,
        next_step=next_step,
        figures=figures,
        tables={"by_origin": shown},
        table_titles={"by_origin": title},
        values=values,
        plotter=_compare_plot,
    )


# ---------------------------------------------------------------------------------------------------
# Bootstrap (England & Verrall 2002)
# ---------------------------------------------------------------------------------------------------


def _future_mask(last: np.ndarray, n: int) -> np.ndarray:
    return np.arange(n)[None, :] > last[:, None]


def bootstrap_reserve(
    triangle: Any,
    n: int = 1000,
    seed: int | None = DEFAULT_SEED,
    process: str = "gamma",
) -> CalcResult:
    """Bootstrap the chain ladder: the whole range of possible reserves (England & Verrall 2002).

    Parameters
    ----------
    triangle : DataFrame, 2-D array or list of rows
        A cumulative claims triangle (see :func:`as_triangle`).
    n : int, default 1000
        Number of simulated futures (at most 100,000). More gives steadier percentiles.
    seed : int or None, default 20270101
        Random seed, so the result repeats; None gives a new result each time.
    process : {"gamma", "od_poisson"}, default "gamma"
        The distribution of future claims around their expected value: a gamma or an
        over-dispersed Poisson, both with variance phi x mean.

    Returns
    -------
    CalcResult
        ``values["mean_ibnr"]``, ``values["prediction_error"]``, ``values["quantiles"]`` (75%, 90%,
        95%, 99.5% of the total), per-origin arrays and ``values["simulated_ibnr"]`` (the total of
        each simulation). ``result.plot()`` draws a histogram.

    Notes
    -----
    The over-dispersed Poisson bootstrap of England & Verrall (2002, "Stochastic claims reserving
    in general insurance", British Actuarial Journal 8(3)), as ``ChainLadder::BootChainLadder``:
    Pearson residuals of the chain ladder fit, scaled by sqrt(N / (N - p)) (N cells, p = origins +
    development periods - 1), resampled with replacement (cells whose fitted increment is 0 are
    left out of the pool, as R leaves out their 0/0 residuals); each pseudo-triangle is refitted by
    the volume-weighted chain ladder, and future claims are drawn with variance phi x mean,
    phi = sum(residual^2) / (N - p). Results are close to R's but not identical, because the random
    numbers differ. R accepts only square triangles here; with more origin years than development
    periods this function uses every cell, while R refuses the triangle.

    Examples
    --------
    >>> from plainmetrics.reserving import bootstrap_reserve
    >>> tri = [[100, 150, 160], [120, 175, None], [130, None, None]]
    >>> res = bootstrap_reserve(tri, n=200)
    >>> res.values["mean_ibnr"] > 0
    True
    """
    func = "bootstrap_reserve"
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"{func}: n must be a whole number of simulations, such as 1000.")
    if not 100 <= int(n) <= MAX_SIMS:
        raise ValueError(f"{func}: n must be between 100 and {MAX_SIMS:,}; got {n}.")
    n = int(n)
    if seed is not None and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))):
        raise TypeError(f"{func}: seed must be a whole number (or None for a different result each time).")
    if seed is not None and int(seed) < 0:
        raise ValueError(f"{func}: seed must be 0 or more; got {seed}.")
    if process not in ("gamma", "od_poisson"):
        raise ValueError(f"{func}: process must be 'gamma' or 'od_poisson'; got {process!r}.")
    fit = _fit(triangle, "volume", 1.0, func)
    C, last = fit.C, fit.last
    m, n_dev = C.shape
    obs = ~np.isnan(C)
    fut = _future_mask(last, n_dev)
    n_obs = int(obs.sum())
    dof = n_obs - (m + n_dev - 1)
    if dof <= 0:
        raise ValueError(
            f"{func}: the triangle has too few cells ({n_obs}) for its {m + n_dev - 1} parameters; it needs more "
            "origin years or development periods."
        )
    if n * (n_obs + int(fut.sum())) > MAX_DRAWS:
        raise ValueError(f"{func}: n x cells must stay under {MAX_DRAWS:,} random draws; lower n.")
    # Fitted cumulative values for the past, backwards from each latest value.
    back = np.ones((m, n_dev))
    for i in range(m):
        for j in range(last[i] - 1, -1, -1):
            back[i, j] = back[i, j + 1] * fit.f[j]
    fitted_cum = np.where(obs, fit.latest[:, None] / back, np.nan)
    fitted_inc = np.where(obs, np.diff(np.nan_to_num(fitted_cum), prepend=0.0, axis=1), np.nan)
    actual_inc = np.where(obs, np.diff(np.nan_to_num(C), prepend=0.0, axis=1), np.nan)
    scale = np.sqrt(np.abs(np.nan_to_num(fitted_inc)))
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(obs & (scale > 0), (actual_inc - fitted_inc) / scale, 0.0)
    phi = float(np.sum(resid[obs] ** 2)) / dof
    adj = resid * math.sqrt(n_obs / dof)
    # R leaves out the cells whose fitted increment is 0 (their residual is 0/0); their pseudo values stay 0.
    pool = adj[obs & (scale > 0)]
    rng = np.random.default_rng(seed)
    obs_idx = np.nonzero(obs)
    ibnr_sims = np.zeros((n, m))
    chunk = max(1, min(n, 2_000_000 // max(1, m * n_dev)))
    for start in range(0, n, chunk):
        s = min(chunk, n - start)
        picks = pool[rng.integers(0, pool.size, size=(s, n_obs))]
        inc = np.zeros((s, m, n_dev))
        inc[:, obs_idx[0], obs_idx[1]] = picks * scale[obs_idx] + fitted_inc[obs_idx]
        cum = np.cumsum(inc, axis=2)
        f = np.ones((s, n_dev - 1))
        for k in range(n_dev - 1):
            rows = last >= k + 1
            den = cum[:, rows, k].sum(axis=1)
            num_ = cum[:, rows, k + 1].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                fk = num_ / den
            f[:, k] = np.where((den != 0) & np.isfinite(fk), fk, 1.0)
        proj = cum.copy()
        for k in range(n_dev - 1):
            rows = last <= k
            proj[:, rows, k + 1] = proj[:, rows, k] * f[:, k][:, None]
        mean_inc = np.diff(proj, axis=2, prepend=0.0)
        mu = mean_inc[:, fut]
        absmu = np.abs(mu)
        if phi <= 0:  # the chain ladder fits the triangle exactly: no randomness left
            draw = absmu
        elif process == "gamma":
            draw = rng.gamma(shape=absmu / phi, scale=phi)
        elif phi > 1:
            nb_n = np.where(absmu > 0, absmu / (phi - 1.0), 1.0)
            draw = np.where(absmu > 0, rng.negative_binomial(nb_n, 1.0 / phi), 0.0)
        else:
            draw = rng.poisson(absmu).astype(float)
        draws = np.zeros((s, m, n_dev))
        draws[:, fut] = np.sign(mu) * draw
        ibnr_sims[start : start + s] = draws.sum(axis=2)
    total = ibnr_sims.sum(axis=1)
    q_origin = np.quantile(ibnr_sims, QUANTILES, axis=0)
    q_total = np.quantile(total, QUANTILES)
    mean_o = ibnr_sims.mean(axis=0)
    pe_o = ibnr_sims.std(axis=0, ddof=1)
    mean_t = float(total.mean())
    pe_t = float(total.std(ddof=1))
    origins = list(fit.tri.index)
    table = pd.DataFrame(
        {
            "origin": origins + ["Total"],
            "latest": np.append(fit.latest, fit.latest.sum()),
            "mean_ultimate": np.append(fit.latest + mean_o, fit.latest.sum() + mean_t),
            "mean_ibnr": np.append(mean_o, mean_t),
            "prediction_error": np.append(pe_o, pe_t),
        }
    )
    for name, qo, qt in zip(("ibnr_75", "ibnr_90", "ibnr_95", "ibnr_99_5"), q_origin, q_total, strict=True):
        table[name] = np.append(qo, qt)
    cl_ibnr = float(fit.ultimate.sum() - fit.latest.sum())
    values: dict[str, Any] = {
        "mean_ibnr": mean_t,
        "prediction_error": pe_t,
        "quantiles": dict(zip(("75%", "90%", "95%", "99.5%"), (float(x) for x in q_total), strict=True)),
        "chain_ladder_ibnr": cl_ibnr,
        "phi": phi,
        "n_residuals": int(pool.size),
        "origins": origins,
        "origin_mean_ibnr": mean_o,
        "origin_prediction_error": pe_o,
        "origin_quantiles": q_origin,
        "simulated_ibnr": total,
        "residuals": pd.DataFrame(np.where(obs, adj, np.nan), index=fit.tri.index, columns=fit.tri.columns),
        "n": n,
        "seed": seed,
        "process": process,
    }
    cv = pe_t / mean_t if mean_t != 0 else float("nan")
    return calc(
        name=M("Bootstrap reserve (England & Verrall)", "Cadangan bootstrap (England & Verrall)"),
        key="bootstrap_reserve",
        works_out=M(
            "The whole range of possible IBNR reserves, by re-running the chain ladder on {n} made-up triangles that look "
            "like yours and adding the randomness of future claims.",
            "Seluruh rentang kemungkinan cadangan IBNR, dengan menjalankan ulang chain ladder pada {n} segitiga buatan yang "
            "mirip dengan segitiga Anda dan menambahkan keacakan klaim di masa depan.",
            n=f"{n:,}",
        ),
        answer=M(
            "On average the IBNR (claims that have happened but are not yet reported or fully paid) is {mean}, with a "
            "prediction error of {pe} ({cv} of the mean). In 3 futures out of 4 it stays at or below {q75} (the 75% "
            "point); in 1 future out of 200 it is {q995} or more (the 99.5% point).",
            "Rata-rata IBNR (klaim yang sudah terjadi tetapi belum dilaporkan atau belum dibayar penuh) adalah {mean}, "
            "dengan galat prediksi {pe} ({cv} dari rata-ratanya). Dalam 3 dari 4 kemungkinan nilainya paling banyak {q75} "
            "(titik 75%); dalam 1 dari 200 kemungkinan nilainya {q995} atau lebih (titik 99,5%).",
            mean=money(mean_t),
            pe=money(pe_t),
            cv=pct(cv),
            q995=money(float(q_total[3])),
            q75=money(float(q_total[0])),
        ),
        meaning=M(
            "The prediction error is how far the real IBNR is likely to land from the average, like a standard deviation. "
            "It counts both the luck of future claims (process risk) and not knowing the true development factors "
            "(parameter risk). The chain ladder's own IBNR is {cl}; the bootstrap mean is usually close to it.",
            "Galat prediksi (prediction error) adalah seberapa jauh IBNR yang sebenarnya kemungkinan meleset dari "
            "rata-ratanya, mirip simpangan baku. Galat ini mencakup keberuntungan klaim di masa depan (risiko proses) dan "
            "ketidaktahuan tentang faktor perkembangan yang sebenarnya (risiko parameter). IBNR chain ladder sendiri "
            "adalah {cl}; rata-rata bootstrap biasanya dekat dengan angka itu.",
            cl=money(cl_ibnr),
        ),
        next_step=M(
            "Compare the mean with pm.chain_ladder's IBNR and the prediction error with its Mack standard error: they "
            "should be close. If they are not, or result.values['residuals'] shows a pattern, check the triangle for "
            "changes in claims handling. If your rules ask for a safety margin, hold the reserve at a percentile (for "
            "example 75%). result.plot() draws the histogram.",
            "Bandingkan rata-ratanya dengan IBNR dari pm.chain_ladder dan galat prediksinya dengan galat baku Mack: "
            "keduanya seharusnya dekat. Jika tidak, atau result.values['residuals'] menunjukkan pola, periksa apakah ada "
            "perubahan cara penanganan klaim. Jika aturan Anda meminta margin keamanan, tetapkan cadangan pada suatu "
            "persentil (misalnya 75%). result.plot() menggambar histogramnya.",
        ),
        figures=[
            Figure(M("mean IBNR", "rata-rata IBNR"), mean_t, money(mean_t)),
            Figure(M("prediction error", "galat prediksi"), pe_t, money(pe_t)),
            Figure(M("99.5% IBNR", "IBNR 99,5%"), float(q_total[3]), money(float(q_total[3]))),
        ],
        tables={"by_origin": table},
        table_titles={"by_origin": M("Simulated IBNR by origin year", "IBNR simulasi per tahun kejadian")},
        values=values,
        plotter=_boot_plot,
    )


def _boot_plot(result: CalcResult, ax: Any = None, *, bins: int = 50, **kwargs: Any) -> Any:
    """Histogram of the simulated total IBNR, with the mean and the 75% and 99.5% points."""
    plt = need_matplotlib()
    v = result.values
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(v["simulated_ibnr"], bins=bins, color="#93c5fd", edgecolor="white")
    ax.axvline(v["mean_ibnr"], color="#1d4ed8", lw=2, label=f"mean {money(v['mean_ibnr'])}")
    ax.axvline(v["quantiles"]["75%"], color="#b45309", ls="--", label=f"75% {money(v['quantiles']['75%'])}")
    ax.axvline(
        v["quantiles"]["99.5%"], color="#b91c1c", ls=":", label=f"99.5% {money(v['quantiles']['99.5%'])}"
    )
    ax.set_xlabel("total IBNR")
    ax.set_ylabel("number of simulations")
    ax.set_title(f"Bootstrap of the total IBNR ({v['n']:,} simulations)")
    ax.legend(fontsize="small")
    return ax
