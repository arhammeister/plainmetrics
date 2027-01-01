"""Describe columns and their correlations in plain words (added in 0.5.0).

>>> import plainmetrics as pm
>>> data = pm.load("sample", show=False)
>>> print(pm.describe(data))                              # doctest: +SKIP
>>> print(pm.correlation(data, ["age", "income", "card_spending"]))   # doctest: +SKIP

``describe`` gives, for each number column: count, empty cells, mean, standard deviation
(n - 1), median, minimum, maximum, skewness and excess kurtosis (the bias-corrected versions of
Excel ``SKEW``/``KURT``, SPSS and SAS); text columns get their most common value. ``correlation``
gives Pearson's r (or Spearman's rho, Kendall's tau-b) for every pair, with p-values and 95%
confidence intervals, matching R ``cor.test``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import _config
from .easy import DataProblem, _in, _require_columns, _t


def _skew(x: np.ndarray) -> float:
    n = len(x)
    if n < 3 or np.std(x) == 0:
        return math.nan
    m = x - x.mean()
    g1 = (m**3).mean() / (m**2).mean() ** 1.5
    return float(math.sqrt(n * (n - 1)) / (n - 2) * g1)


def _kurt(x: np.ndarray) -> float:
    n = len(x)
    if n < 4 or np.std(x) == 0:
        return math.nan
    m = x - x.mean()
    g2 = (m**4).mean() / (m**2).mean() ** 2 - 3
    return float((n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6))


@dataclass
class Descriptives:
    """What :func:`describe` found. ``.table`` holds the numbers; print it to read them."""

    table: pd.DataFrame
    text_table: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lang = _config.language
        head = _in(_t("Describing your data", "Deskripsi data Anda"), lang)
        lines = [head, "=" * len(head), ""]
        if not self.table.empty:
            shown = self.table.copy()
            for column in ("mean", "sd", "median", "min", "max", "skewness", "kurtosis"):
                shown[column] = shown[column].map(lambda v: "-" if pd.isna(v) else f"{v:.3g}")
            lines.append(shown.to_string())
            lines.append("")
        if not self.text_table.empty:
            lines.append(_in(_t("Text columns:", "Kolom teks:"), lang))
            lines.append(self.text_table.to_string())
            lines.append("")
        lines.extend("- " + _in(note, lang) for note in self.notes)
        lines.append(
            _in(
                _t(
                    "How to read it: mean = average; sd = how far values typically are from the mean; median = the "
                    "middle value. Skewness beyond -1..1 means a long tail on one side (then the median describes "
                    "the middle better than the mean). Kurtosis is 0 for a normal curve; above 3 means many extreme "
                    "values. Next: compare "
                    "groups or look at links between columns (pm.correlation).",
                    "Cara membaca: mean = rata-rata; sd = seberapa jauh nilai biasanya dari rata-rata; median = nilai "
                    "tengah. Skewness di luar -1..1 berarti ekor panjang di satu sisi (median lebih tepat daripada "
                    "rata-rata). Kurtosis bernilai 0 untuk kurva normal; di atas 3 berarti banyak nilai ekstrem. "
                    "Berikutnya: bandingkan kelompok atau "
                    "lihat hubungan antarkolom (pm.correlation).",
                ),
                lang,
            )
        )
        return "\n".join(lines)

    __repr__ = __str__


def describe(data: pd.DataFrame, columns: Sequence[str] | None = None) -> Descriptives:
    """Count, mean, standard deviation, median, range, skewness and kurtosis of each column.

    Parameters
    ----------
    data : pandas.DataFrame
    columns : list of str, optional
        The columns to describe (all by default).

    Returns
    -------
    Descriptives
        ``.table`` (number columns) and ``.text_table`` (text columns: groups and most common value).

    Examples
    --------
    >>> import pandas as pd, plainmetrics as pm
    >>> d = pm.describe(pd.DataFrame({"x": [3, 4, 5, 2, 3, 4, 5, 6, 4, 7]}))
    >>> round(float(d.table.loc["x", "skewness"]), 6)    # Excel SKEW(3,4,5,2,3,4,5,6,4,7)
    0.359543
    """
    if not isinstance(data, pd.DataFrame):
        raise DataProblem(
            _t(
                "data must be a table: data = pm.load('file.xlsx').",
                "data harus tabel: data = pm.load('file.xlsx').",
            )
        )
    names = [str(c) for c in data.columns] if columns is None else list(columns)
    _require_columns(data, names)
    rows = {}
    text_rows = {}
    notes: list[str] = []
    for name in names:
        col = data[name]
        if pd.api.types.is_bool_dtype(col):
            col = col.astype(float)
        if pd.api.types.is_numeric_dtype(col):
            x = col.dropna().to_numpy(dtype=float)
            rows[name] = {
                "n": len(x),
                "empty": int(col.isna().sum()),
                "mean": float(x.mean()) if len(x) else math.nan,
                "sd": float(x.std(ddof=1)) if len(x) > 1 else math.nan,
                "median": float(np.median(x)) if len(x) else math.nan,
                "min": float(x.min()) if len(x) else math.nan,
                "max": float(x.max()) if len(x) else math.nan,
                "skewness": _skew(x),
                "kurtosis": _kurt(x),
            }
        else:
            values = col.dropna().astype(str)
            top = values.value_counts()
            text_rows[name] = {
                "n": len(values),
                "empty": int(col.isna().sum()),
                "groups": int(values.nunique()),
                "most_common": str(top.index[0]) if len(top) else "",
                "count": int(top.iloc[0]) if len(top) else 0,
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    text_table = pd.DataFrame.from_dict(text_rows, orient="index")
    skewed = [n for n, r in rows.items() if not math.isnan(r["skewness"]) and abs(r["skewness"]) > 1]
    if skewed:
        notes.append(
            _t(
                f"Long tail (skewness beyond 1): {', '.join(skewed)}. Report the median as well as the mean.",
                f"Ekor panjang (skewness di luar 1): {', '.join(skewed)}. Laporkan median selain rata-rata.",
            )
        )
    return Descriptives(table, text_table, notes)


@dataclass
class Correlation:
    """What :func:`correlation` found: ``.r``, ``.p`` and ``.n`` matrices and ``.pairs``. Print it."""

    method: str
    r: pd.DataFrame
    p: pd.DataFrame
    n: pd.DataFrame
    pairs: pd.DataFrame
    alpha: float

    def __str__(self) -> str:
        lang = _config.language
        label = {"pearson": "Pearson r", "spearman": "Spearman rho", "kendall": "Kendall tau-b"}[self.method]
        head = _in(_t(f"Correlations ({label})", f"Korelasi ({label})"), lang)
        lines = [head, "=" * len(head), "", self.r.round(3).to_string(), ""]
        for row in self.pairs.itertuples(index=False):
            strength = _strength(row.r)
            sig = row.p < self.alpha
            ci = "" if math.isnan(row.ci_low) else f", 95% CI [{row.ci_low:.2f}, {row.ci_high:.2f}]"
            word_en = ("positive" if row.r > 0 else "negative") if sig else "no clear"
            word_id = ("positif" if row.r > 0 else "negatif") if sig else "tidak jelas"
            lines.append(
                _in(
                    _t(
                        f"{row.a} and {row.b}: r = {row.r:.3f}{ci}, p = {row.p:.4f}, n = {row.n}. "
                        f"{'A ' + strength[0] + ' ' + word_en if sig else 'No clear'} link.",
                        f"{row.a} dan {row.b}: r = {row.r:.3f}{ci}, p = {row.p:.4f}, n = {row.n}. "
                        f"{'Hubungan ' + word_id + ' ' + strength[1] if sig else 'Hubungan tidak jelas'}.",
                    ),
                    lang,
                )
            )
        lines.append("")
        lines.append(
            _in(
                _t(
                    "A correlation shows that two columns move together, not that one causes the other. Next: to "
                    "explain one column from several others, run a regression (pm.analyze).",
                    "Korelasi menunjukkan dua kolom bergerak bersama, bukan sebab-akibat. Berikutnya: untuk "
                    "menjelaskan satu kolom dari beberapa kolom lain, jalankan regresi (pm.analyze).",
                ),
                lang,
            )
        )
        return "\n".join(lines)

    __repr__ = __str__


def _strength(r: float) -> tuple[str, str]:
    a = abs(r)
    if a < 0.1:
        return "negligible", "sangat lemah"
    if a < 0.3:
        return "weak", "lemah"
    if a < 0.5:
        return "moderate", "sedang"
    return "strong", "kuat"


def correlation(
    data: pd.DataFrame, columns: Sequence[str] | None = None, *, method: str = "pearson", alpha: float = 0.05
) -> Correlation:
    """Correlation of every pair of number columns, with p-values and confidence intervals.

    Parameters
    ----------
    data : pandas.DataFrame
    columns : list of str, optional
        At least two number columns (all number columns by default).
    method : {"pearson", "spearman", "kendall"}
        Pearson for straight-line links between numbers; Spearman or Kendall for ratings (1-5),
        ranks, or numbers with outliers. Strength words follow Cohen (0.1 weak, 0.3 moderate, 0.5 strong).
    alpha : float, default 0.05

    Each pair uses the rows where both columns are filled. The Pearson interval uses Fisher's z,
    as R ``cor.test`` does.

    Examples
    --------
    >>> import pandas as pd, plainmetrics as pm
    >>> x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    >>> y = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    >>> c = pm.correlation(pd.DataFrame({"x": x, "y": y}))      # Anscombe's first data set
    >>> round(float(c.r.loc["x", "y"]), 4), round(float(c.p.loc["x", "y"]), 5)
    (0.8164, 0.00217)
    """
    if method not in ("pearson", "spearman", "kendall"):
        raise DataProblem(
            _t(
                "method must be 'pearson', 'spearman' or 'kendall'.",
                "method harus 'pearson', 'spearman' atau 'kendall'.",
            )
        )
    if not isinstance(data, pd.DataFrame):
        raise DataProblem(
            _t(
                "data must be a table: data = pm.load('file.xlsx').",
                "data harus tabel: data = pm.load('file.xlsx').",
            )
        )
    if columns is None:
        names = [str(c) for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    else:
        names = list(columns)
        _require_columns(data, names)
    text = [
        n for n in names if not pd.api.types.is_numeric_dtype(data[n]) or pd.api.types.is_bool_dtype(data[n])
    ]
    if text:
        raise DataProblem(
            _t(
                f"Correlation needs number columns; {text} are not numbers.",
                f"Korelasi memerlukan kolom angka; {text} bukan angka.",
            )
        )
    if len(names) < 2:
        raise DataProblem(_t("Give at least two number columns.", "Berikan minimal dua kolom angka."))
    k = len(names)
    r = pd.DataFrame(np.eye(k), index=names, columns=names)
    p = pd.DataFrame(np.zeros((k, k)), index=names, columns=names)
    n = pd.DataFrame(np.zeros((k, k), dtype=int), index=names, columns=names)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            both = data[[names[i], names[j]]].dropna()
            x, y = both.iloc[:, 0].to_numpy(dtype=float), both.iloc[:, 1].to_numpy(dtype=float)
            if len(both) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                raise DataProblem(
                    _t(
                        f"{names[i]} and {names[j]}: fewer than 3 complete rows, or a column with one value only.",
                        f"{names[i]} dan {names[j]}: kurang dari 3 baris lengkap, atau kolom hanya satu nilai.",
                    )
                )
            low = high = math.nan
            if method == "pearson":
                res = stats.pearsonr(x, y)
                value, pval = float(res.statistic), float(res.pvalue)
                if len(both) > 3:
                    ci = res.confidence_interval(0.95)
                    low, high = float(ci.low), float(ci.high)
            elif method == "spearman":
                res2 = stats.spearmanr(x, y)
                value, pval = float(res2.statistic), float(res2.pvalue)
            else:
                res3 = stats.kendalltau(x, y)
                value, pval = float(res3.statistic), float(res3.pvalue)
            r.iloc[i, j] = r.iloc[j, i] = value
            p.iloc[i, j] = p.iloc[j, i] = pval
            n.iloc[i, j] = n.iloc[j, i] = len(both)
            pairs.append(
                {
                    "a": names[i],
                    "b": names[j],
                    "r": value,
                    "p": pval,
                    "n": len(both),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    for i in range(k):
        n.iloc[i, i] = int(data[names[i]].notna().sum())
    frame = pd.DataFrame(pairs).sort_values("r", key=lambda s: -s.abs()).reset_index(drop=True)
    return Correlation(method, r, p, n, frame, float(alpha))
