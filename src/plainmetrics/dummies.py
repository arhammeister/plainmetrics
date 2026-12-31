"""Dummy variables: build them from a text column, add seasonal ones, catch the dummy variable trap, and
test for a structural break (Chow test).

A dummy variable is a 0/1 column that says whether a row belongs to a group (1 = yes). A text column
with k groups needs k - 1 dummies; the group left out is the **reference group**, and each dummy's
coefficient is the difference from it. Putting all k dummies in a model with a constant is the
**dummy variable trap**: the dummies add up to the constant, so the model cannot separate them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._advice_core import and_list
from ._hints import did_you_mean
from ._msgresult import M, MsgResult, make_result
from ._result import format_number

__all__ = ["make_dummies", "seasonal_dummies", "dummy_trap", "chow_test"]


def _safe_name(value) -> str:
    text = str(value).strip()
    out = "".join(ch if ch.isalnum() else "_" for ch in text)
    return out or "blank"


def make_dummies(
    data: pd.DataFrame,
    column: str,
    *,
    reference=None,
    prefix: str | None = None,
    keep_original: bool = True,
) -> pd.DataFrame:
    """Turn a text (or category) column into 0/1 dummy columns, leaving out a reference group.

    Parameters
    ----------
    data : DataFrame
    column : str
        The column with group labels, for example "region" with values "Java", "Sumatra", "Bali".
    reference : optional
        The group to leave out; each dummy then compares a group with it. By default the most common
        group, which gives the most stable comparisons.
    prefix : str, optional
        Start of the new column names (default: the column name).
    keep_original : bool, default True
        Keep the original column next to the dummies.

    Returns
    -------
    DataFrame
        A copy of the data with one 0/1 column per group except the reference. ``df.attrs["dummies"]``
        records the column, the reference group and the new column names.

    Examples
    --------
    >>> df2 = pm.make_dummies(df, "region", reference="Java")  # doctest: +SKIP
    >>> smf.ols("sales ~ price + region_Sumatra + region_Bali", data=df2).fit()  # doctest: +SKIP
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if column not in data.columns:
        raise KeyError(f"Column {column!r} is not in the data.{did_you_mean(column, data.columns)}")
    values = data[column]
    if values.isna().any():
        raise ValueError(
            f"{column!r} has {int(values.isna().sum())} missing value(s). Fill them in or drop those rows first, "
            "so no row is silently put in the reference group."
        )
    levels = list(pd.unique(values))
    if len(levels) < 2:
        raise ValueError(f"{column!r} has only one group, so there is nothing to compare.")
    if reference is None:
        counts = values.value_counts()
        reference = counts.index[0]
    elif reference not in levels:
        raise ValueError(
            f"Reference group {reference!r} is not in {column!r}. Groups: {sorted(map(str, levels))}."
        )
    pre = prefix or column
    out = data.copy() if keep_original else data.drop(columns=[column])
    names = []
    used = set(out.columns)
    for level in sorted((lv for lv in levels if lv != reference), key=str):
        name = f"{pre}_{_safe_name(level)}"
        while name in used:
            name += "_"
        used.add(name)
        out[name] = (values == level).astype(float).to_numpy()
        names.append(name)
    out.attrs["dummies"] = {"column": column, "reference": reference, "columns": names}
    return out


def seasonal_dummies(
    index, period: int | None = None, *, reference: int = 1, prefix: str | None = None
) -> pd.DataFrame:
    """Seasonal dummies for quarterly, monthly or weekday data, leaving out one season as the reference.

    Parameters
    ----------
    index : DatetimeIndex, PeriodIndex, Series of dates, or int
        The dates of your rows, or the number of rows (then the first row is season 1).
    period : int, optional
        Seasons per cycle: 4 (quarters), 12 (months), 7 (days of the week). Found from dated data when not
        given.
    reference : int, default 1
        The season to leave out (1 = first quarter, January or Monday).
    prefix : str, optional
        Start of the column names: "Q", "M" or "D" by default.

    Returns
    -------
    DataFrame
        One 0/1 column per season except the reference, with the same index as the dates.
    """
    if isinstance(index, (int, np.integer)):
        if period is None:
            raise ValueError(
                "With a number of rows, say the period: 4 (quarters), 12 (months) or 7 (weekdays)."
            )
        n = int(index)
        if n < 1:
            raise ValueError("The number of rows must be at least 1.")
        season = np.arange(n) % period + 1
        idx = pd.RangeIndex(n)
    else:
        dates = (
            index
            if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex))
            else pd.DatetimeIndex(pd.to_datetime(index))
        )
        if isinstance(dates, pd.PeriodIndex):
            dates = dates.to_timestamp()
        if period is None:
            # Tell the period from the typical gap between dates (about 91, 30 or 1 days).
            gap = (
                float(np.median((dates[1:] - dates[:-1]) / pd.Timedelta(days=1))) if len(dates) >= 2 else 0.0
            )
            if 80 <= gap <= 100:
                period = 4
            elif 27 <= gap <= 32:
                period = 12
            elif 0.9 <= gap <= 1.1:
                period = 7
            else:
                raise ValueError("Could not tell the period from the dates; pass period=4, 12 or 7.")
        if period == 4:
            season = np.asarray(dates.quarter)
        elif period == 12:
            season = np.asarray(dates.month)
        elif period == 7:
            season = np.asarray(dates.day_of_week) + 1
        else:
            raise ValueError("For dated data, period must be 4, 12 or 7.")
        idx = index.index if isinstance(index, pd.Series) else dates
    if period is None or period < 2:
        raise ValueError("period must be 2 or more.")
    if not 1 <= reference <= period:
        raise ValueError(f"reference must be a season between 1 and {period}.")
    pre = prefix or {4: "Q", 12: "M", 7: "D"}.get(period, "S")
    cols = {f"{pre}{s}": (season == s).astype(float) for s in range(1, period + 1) if s != reference}
    return pd.DataFrame(cols, index=idx)


def _design(model_or_data) -> tuple[pd.DataFrame, bool]:
    if hasattr(model_or_data, "model") and hasattr(model_or_data.model, "exog"):
        exog = np.asarray(model_or_data.model.exog, dtype=float)
        names = list(model_or_data.model.exog_names)[: exog.shape[1]]
        X = pd.DataFrame(exog, columns=names)
    elif isinstance(model_or_data, pd.DataFrame):
        X = model_or_data.apply(pd.to_numeric, errors="coerce").dropna()
    else:
        raise TypeError("dummy_trap() takes a fitted model or a DataFrame of predictors.")
    const = [c for c in X.columns if np.allclose(X[c].to_numpy(), 1.0)]
    return X, bool(const)


def dummy_trap(model_or_data, *, constant: bool | None = None) -> MsgResult:
    """Check for the dummy variable trap: a full set of dummies together with a constant.

    Parameters
    ----------
    model_or_data : fitted model or DataFrame
        A fitted statsmodels model, or a DataFrame of the predictors you plan to use.
    constant : bool, optional
        Whether the model has a constant. Found from the model; for a DataFrame, True unless it is given
        (statsmodels formulas add one).

    Returns
    -------
    Result
        ``problem`` is True when some 0/1 columns add up to 1 in every row (the trap), or when 0/1 columns
        are otherwise perfectly overlapping. ``details["sets"]`` lists the columns of each full set.
    """
    X, has_const = _design(model_or_data)
    if constant is None:
        constant = has_const or isinstance(model_or_data, pd.DataFrame)
    binary = [c for c in X.columns if set(np.unique(X[c].to_numpy())) <= {0.0, 1.0} and X[c].nunique() == 2]
    sets: list[list[str]] = []
    # Group dummies by their stem (text before the last "_" or patsy's "[T."), then look for full sets.
    stems: dict[str, list[str]] = {}
    for c in binary:
        stem = c.split("[T.")[0] if "[T." in c else (c.rsplit("_", 1)[0] if "_" in c else c)
        stems.setdefault(stem, []).append(c)
    for cols in stems.values():
        if len(cols) >= 2 and np.allclose(X[cols].sum(axis=1).to_numpy(), 1.0):
            sets.append(cols)
    if not sets and len(binary) >= 2 and np.allclose(X[binary].sum(axis=1).to_numpy(), 1.0):
        sets.append(binary)
    trapped = bool(sets) and bool(constant)
    rank_def = np.linalg.matrix_rank(X.to_numpy()) < X.shape[1] if len(X) >= X.shape[1] else False
    details = {"sets": sets, "dummies": binary, "constant": bool(constant), "rank_deficient": bool(rank_def)}
    if trapped:
        listed = and_list([" + ".join(s) for s in sets])
        return make_result(
            key="dummy_trap",
            name=M("Dummy variable trap", "Jebakan variabel dummy"),
            checks=_CHECKS,
            verdict=M(
                "Trap found: {s} add up to 1 in every row, which duplicates the constant.",
                "Ada jebakan: {s} berjumlah 1 di setiap baris, sehingga sama dengan konstanta.",
                s=listed,
            ),
            meaning=M(
                "The model cannot tell these groups apart from the constant, so their coefficients are not "
                "identified (software drops one at random or gives nonsense).",
                "Model tidak bisa membedakan kelompok-kelompok ini dari konstanta, jadi koefisiennya tidak "
                "teridentifikasi (software membuang salah satunya secara acak atau memberi hasil tak masuk akal).",
            ),
            next_step=M(
                "Drop one dummy from each set; that group becomes the reference the others are compared with. "
                "pm.make_dummies(df, column, reference=...) builds the right set.",
                "Buang satu dummy dari tiap set; kelompok itu menjadi pembanding (reference) bagi yang lain. "
                "pm.make_dummies(df, kolom, reference=...) membuat set yang benar.",
            ),
            statistic=None,
            problem=True,
            details=details,
        )
    if sets and not constant:
        verdict = M(
            "{s} form a full set, but there is no constant, so each coefficient is a group's own level. No trap.",
            "{s} membentuk set lengkap, tetapi tidak ada konstanta, jadi tiap koefisien adalah tingkat kelompok itu "
            "sendiri. Tidak ada jebakan.",
            s=and_list([" + ".join(s) for s in sets]),
        )
    else:
        verdict = M(
            "No trap: no set of 0/1 columns adds up to the constant.",
            "Tidak ada jebakan: tidak ada set kolom 0/1 yang jumlahnya sama dengan konstanta.",
        )
    return make_result(
        key="dummy_trap",
        name=M("Dummy variable trap", "Jebakan variabel dummy"),
        checks=_CHECKS,
        verdict=verdict,
        meaning=M(
            "Each dummy's coefficient is the difference between its group and the group left out.",
            "Koefisien tiap dummy adalah selisih antara kelompoknya dan kelompok yang tidak dimasukkan.",
        ),
        next_step=M(
            "Say in your write-up which group is the reference.",
            "Sebutkan dalam tulisan Anda kelompok mana yang menjadi pembanding.",
        ),
        statistic=None,
        problem=False,
        details=details,
    )


_CHECKS = M(
    "Whether a full set of dummy (0/1) variables sits in the model together with a constant. k groups need "
    "only k - 1 dummies.",
    "Apakah satu set lengkap variabel dummy (0/1) masuk ke model bersama konstanta. k kelompok hanya butuh "
    "k - 1 dummy.",
)


def chow_test(data: pd.DataFrame, formula: str, *, split, alpha: float = 0.05) -> MsgResult:
    """Chow (1960) test: do the regression coefficients change at a break point or between two groups?

    Parameters
    ----------
    data : DataFrame
    formula : str
        A statsmodels formula, for example ``"sales ~ price + income"``.
    split : int, label, or boolean array
        Where to split: a row position (rows before it form the first period), an index label, or a 0/1
        or True/False column name or array marking the second group (for example "after_2020").
    alpha : float, default 0.05

    Returns
    -------
    Result
        F statistic and p-value. ``details`` holds the residual sums of squares and both group sizes.
    """
    import statsmodels.formula.api as smf

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    full = smf.ols(formula, data=data).fit()
    rows = full.model.data.row_labels
    used = data.loc[rows]
    if isinstance(split, str) and split in data.columns:
        mask = used[split].astype(bool).to_numpy()
        where = M("between the groups of {s}", "antara kelompok {s}", s=split)
    elif isinstance(split, (list, np.ndarray, pd.Series)):
        arr = np.asarray(split)
        if len(arr) != len(data):
            raise ValueError("A split array must have one value per row of the data.")
        mask = pd.Series(arr, index=data.index).loc[rows].astype(bool).to_numpy()
        where = M("between the two groups", "antara dua kelompok")
    else:
        if isinstance(split, (int, np.integer)) and not isinstance(split, bool):
            pos = int(split)
            label = used.index[pos] if 0 <= pos < len(used) else split
        else:
            if split not in used.index:
                raise KeyError(f"Break point {split!r} is not in the data's index.")
            pos = int(used.index.get_loc(split))
            label = split
        mask = np.arange(len(used)) >= pos
        where = M("at row {p}", "pada baris {p}", p=str(label))
    k = int(full.df_model) + int(full.k_constant)
    n1, n2 = int((~mask).sum()), int(mask.sum())
    if min(n1, n2) <= k:
        raise ValueError(f"Each part needs more rows than coefficients ({k}); got {n1} and {n2}.")
    fit1 = smf.ols(formula, data=used.iloc[np.flatnonzero(~mask)]).fit()
    fit2 = smf.ols(formula, data=used.iloc[np.flatnonzero(mask)]).fit()
    ssr_p, ssr_u = float(full.ssr), float(fit1.ssr + fit2.ssr)
    df2 = n1 + n2 - 2 * k
    f = ((ssr_p - ssr_u) / k) / (ssr_u / df2)
    p = float(stats.f.sf(f, k, df2))
    broke = p < alpha
    verdict = (
        M(
            "The coefficients differ {w} (F = {f}, p = {p}).",
            "Koefisien berbeda {w} (F = {f}, p = {p}).",
            w=where,
            f=format_number(f),
            p=format_number(p),
        )
        if broke
        else M(
            "No clear sign that the coefficients differ {w} (F = {f}, p = {p}).",
            "Tidak ada tanda jelas bahwa koefisien berbeda {w} (F = {f}, p = {p}).",
            w=where,
            f=format_number(f),
            p=format_number(p),
        )
    )
    return make_result(
        key="chow",
        name=M("Chow test (structural break)", "Uji Chow (perubahan struktural)"),
        checks=M(
            "Whether one regression fits both parts of the data, or the coefficients change between them "
            "(Chow, 1960). It assumes the error spread is the same in both parts.",
            "Apakah satu regresi cocok untuk kedua bagian data, atau koefisiennya berubah di antara keduanya "
            "(Chow, 1960). Uji ini menganggap sebaran galat sama di kedua bagian.",
        ),
        verdict=verdict,
        meaning=(
            M(
                "One set of coefficients does not describe both parts well.",
                "Satu set koefisien tidak cukup menggambarkan kedua bagian.",
            )
            if broke
            else M(
                "One regression for all rows is reasonable on this count.",
                "Satu regresi untuk semua baris wajar dipakai dalam hal ini.",
            )
        ),
        next_step=(
            M(
                "Fit the parts separately, or add a dummy for the second part and its products with the predictors "
                "to see which coefficients change.",
                "Estimasi kedua bagian terpisah, atau tambahkan dummy untuk bagian kedua beserta perkaliannya dengan "
                "prediktor untuk melihat koefisien mana yang berubah.",
            )
            if broke
            else M("Keep one regression for all rows.", "Pertahankan satu regresi untuk semua baris.")
        ),
        statistic=f,
        p_value=p,
        alpha=alpha,
        problem=broke,
        statistic_name="F",
        details={"ssr_pooled": ssr_p, "ssr_parts": ssr_u, "n1": n1, "n2": n2, "k": k, "df": (k, df2)},
    )
