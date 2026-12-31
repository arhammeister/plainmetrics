"""Principal component analysis (PCA), principal component regression (PCR) and PLS regression.

Three one-call entry points, each explained in plain English and Bahasa Indonesia:

- :func:`pca` summarises many related variables in a few components
  (as R's ``prcomp``, or ``princomp`` with ``variance="population"``).
- :func:`pcr` predicts an outcome from the first principal components of the
  predictors (as R's ``pls::pcr``).
- :func:`pls_regression` predicts one or more outcomes from components built
  to predict them (as R's ``pls::plsr``, kernel or NIPALS algorithm).

>>> import plainmetrics as pm
>>> fit = pm.pca(pm.datasets.load("usarrests"))  # doctest: +SKIP
>>> print(fit)  # doctest: +SKIP
>>> fit = pm.pls_regression("mpg ~ cyl + disp + hp + drat + wt + qsec", data=pm.datasets.load("mtcars"))  # doctest: +SKIP

This is PLS *regression*. For PLS-SEM (path models with latent constructs)
see the separate PLS-SEM module.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _components_core as core
from ._advice_core import CITE, ISSUES, SOURCES, Msg
from ._compat import check_alpha
from ._methods_core import MethodReport, Section, Text, bi_result, pick, register_advice
from ._result import Result
from ._result import format_number as _f

__all__ = [
    "PCAResult",
    "PCRResult",
    "PLSRegressionResult",
    "ComponentRegressionResult",
    "pca",
    "pcr",
    "pls_regression",
]

# ---------------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------------

_SOURCES = {
    "jolliffe2002": "Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer.",
    "jolliffe1982": (
        "Jolliffe, I. T. (1982). A note on the use of principal components in regression. Journal of the "
        "Royal Statistical Society: Series C (Applied Statistics), 31(3), 300-303."
    ),
    "kaiser1960": (
        "Kaiser, H. F. (1960). The application of electronic computers to factor analysis. Educational and "
        "Psychological Measurement, 20(1), 141-151."
    ),
    "cattell1966": (
        "Cattell, R. B. (1966). The scree test for the number of factors. Multivariate Behavioral Research, "
        "1(2), 245-276."
    ),
    "jackson1993": (
        "Jackson, D. A. (1993). Stopping rules in principal components analysis: A comparison of heuristical "
        "and statistical approaches. Ecology, 74(8), 2204-2214."
    ),
    "mevik_wehrens2007": (
        "Mevik, B.-H., & Wehrens, R. (2007). The pls package: Principal component and partial least squares "
        "regression in R. Journal of Statistical Software, 18(2), 1-23."
    ),
    "mevik_cederkvist2004": (
        "Mevik, B.-H., & Cederkvist, H. R. (2004). Mean squared error of prediction (MSEP) estimates for "
        "principal component regression (PCR) and partial least squares regression (PLSR). Journal of "
        "Chemometrics, 18(9), 422-429."
    ),
    "hastie2009": (
        "Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data "
        "Mining, Inference, and Prediction (2nd ed.). Springer."
    ),
    "vandervoet1994": (
        "van der Voet, H. (1994). Comparing the predictive accuracy of models using a simple randomization "
        "test. Chemometrics and Intelligent Laboratory Systems, 25(2), 313-323."
    ),
    "wold2001": (
        "Wold, S., Sjostrom, M., & Eriksson, L. (2001). PLS-regression: A basic tool of chemometrics. "
        "Chemometrics and Intelligent Laboratory Systems, 58(2), 109-130."
    ),
    "wold1993": (
        "Wold, S., Johansson, E., & Cocchi, M. (1993). PLS: Partial least squares projections to latent "
        "structures. In H. Kubinyi (Ed.), 3D QSAR in Drug Design: Theory, Methods and Applications "
        "(pp. 523-550). ESCOM."
    ),
    "eriksson2006": (
        "Eriksson, L., Johansson, E., Kettaneh-Wold, N., Trygg, J., Wikstrom, C., & Wold, S. (2006). Multi- "
        "and Megavariate Data Analysis, Part I: Basic Principles and Applications (2nd ed.). Umetrics."
    ),
    "chong_jun2005": (
        "Chong, I.-G., & Jun, C.-H. (2005). Performance of some variable selection methods when "
        "multicollinearity is present. Chemometrics and Intelligent Laboratory Systems, 78(1-2), 103-112."
    ),
    "mehmood2012": (
        "Mehmood, T., Liland, K. H., Snipen, L., & Saebo, S. (2012). A review of variable selection methods "
        "in partial least squares regression. Chemometrics and Intelligent Laboratory Systems, 118, 62-69."
    ),
    "dejong1993": (
        "de Jong, S. (1993). SIMPLS: An alternative approach to partial least squares regression. Chemometrics "
        "and Intelligent Laboratory Systems, 18(3), 251-263."
    ),
    "dayal1997": (
        "Dayal, B. S., & MacGregor, J. F. (1997). Improved PLS algorithms. Journal of Chemometrics, 11(1), "
        "73-85."
    ),
    "frank_friedman1993": (
        "Frank, I. E., & Friedman, J. H. (1993). A statistical view of some chemometrics regression tools. "
        "Technometrics, 35(2), 109-135."
    ),
    "hoerl_kennard1970": (
        "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal "
        "problems. Technometrics, 12(1), 55-67."
    ),
    "belsley1980": (
        "Belsley, D. A., Kuh, E., & Welsch, R. E. (1980). Regression Diagnostics: Identifying Influential "
        "Data and Sources of Collinearity. Wiley."
    ),
    "tracy1992": (
        "Tracy, N. D., Young, J. C., & Mason, R. L. (1992). Multivariate control charts for individual "
        "observations. Journal of Quality Technology, 24(2), 88-95."
    ),
    "martens2000": (
        "Martens, H., & Martens, M. (2000). Modified jack-knife estimation of parameter uncertainty in bilinear "
        "modelling by partial least squares regression (PLSR). Food Quality and Preference, 11(1-2), 5-16."
    ),
    "jackson_mudholkar1979": (
        "Jackson, J. E., & Mudholkar, G. S. (1979). Control procedures for residuals associated with "
        "principal component analysis. Technometrics, 21(3), 341-349."
    ),
}
_CITE = {
    "jolliffe2002": "Jolliffe, 2002",
    "jolliffe1982": "Jolliffe, 1982",
    "kaiser1960": "Kaiser, 1960",
    "cattell1966": "Cattell, 1966",
    "jackson1993": "Jackson, 1993",
    "mevik_wehrens2007": "Mevik & Wehrens, 2007",
    "mevik_cederkvist2004": "Mevik & Cederkvist, 2004",
    "hastie2009": "Hastie et al., 2009",
    "vandervoet1994": "van der Voet, 1994",
    "wold2001": "Wold et al., 2001",
    "wold1993": "Wold et al., 1993",
    "eriksson2006": "Eriksson et al., 2006",
    "chong_jun2005": "Chong & Jun, 2005",
    "mehmood2012": "Mehmood et al., 2012",
    "dayal1997": "Dayal & MacGregor, 1997",
    "dejong1993": "de Jong, 1993",
    "frank_friedman1993": "Frank & Friedman, 1993",
    "hoerl_kennard1970": "Hoerl & Kennard, 1970",
    "belsley1980": "Belsley et al., 1980",
    "tracy1992": "Tracy et al., 1992",
    "jackson_mudholkar1979": "Jackson & Mudholkar, 1979",
    "martens2000": "Martens & Martens, 2000",
}
for _k, _v in _SOURCES.items():
    SOURCES.setdefault(_k, _v)
    CITE.setdefault(_k, _CITE[_k])
# The advisor names a family with no decision ("No decision needed: ...") from ISSUES.
ISSUES.setdefault(
    "components",
    ("Principal components, PCR and PLS regression", "Komponen utama, PCR dan regresi PLS"),
)

# ---------------------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------------------


def _frame(obj: Any, name: str) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, pd.Series):
        return obj.to_frame(name=obj.name if obj.name is not None else name)
    arr = np.asarray(obj)
    if arr.ndim == 1:
        return pd.DataFrame({name: arr})
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a table (rows by columns); got an array with {arr.ndim} dimensions."
        )
    width = len(str(arr.shape[1]))
    return pd.DataFrame(
        arr,
        columns=[
            f"{name}{i + 1:0{width}d}" if name == "x" else f"{name}{i + 1}" for i in range(arr.shape[1])
        ],
    )


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def _pick_columns(
    df: pd.DataFrame, columns: Sequence[str] | None, *, what: str
) -> tuple[list[str], list[str]]:
    """Numeric columns to use, and the non-numeric ones left out."""
    if columns is not None:
        columns = list(columns)
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing} not found in the data. Columns that exist: {list(map(str, df.columns))}."
            )
        bad = [c for c in columns if not _is_numeric(df[c])]
        if bad:
            raise TypeError(
                f"{what} must be numbers, but {bad} are not numeric (text, categories or True/False). "
                "Turn them into numbers first or leave them out."
            )
        return columns, []
    use = [c for c in df.columns if _is_numeric(df[c])]
    skipped = [str(c) for c in df.columns if c not in use]
    return use, skipped


def _row_labels(df: pd.DataFrame, labels: Any) -> pd.Index:
    if labels is not None:
        if isinstance(labels, str):
            if labels not in df.columns:
                raise KeyError(f"labels={labels!r} is not a column. Columns: {list(map(str, df.columns))}.")
            return pd.Index(df[labels].astype(str))
        lab = pd.Index(np.asarray(labels).astype(str))
        if len(lab) != len(df):
            raise ValueError(f"labels has {len(lab)} values but the data have {len(df)} rows.")
        return lab
    text = [c for c in df.columns if not _is_numeric(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    for c in text:
        if df[c].is_unique and df[c].notna().all():
            return pd.Index(df[c].astype(str))
    return pd.Index(df.index.astype(str))


def _check_constant(X: pd.DataFrame, what: str) -> None:
    const = [str(c) for c in X.columns if X[c].nunique(dropna=True) < 2]
    if const:
        raise ValueError(
            f"{what} {const} have the same value in every row, so they carry no information and cannot be "
            "scaled. Remove them and run again."
        )


_NAME = r"`[^`]+`|[^\s+~\-()*:^/]+"


def _formula_terms(side: str) -> list[str]:
    side = side.strip()
    if side.startswith("cbind(") and side.endswith(")"):
        side = side[len("cbind(") : -1].replace(",", "+")
    return [t.strip().strip("`") for t in side.split("+") if t.strip()]


def _parse_formula(formula: str, data: pd.DataFrame) -> tuple[list[str], list[str]]:
    if formula.count("~") != 1:
        raise ValueError(f"A formula needs exactly one '~', like 'y ~ x1 + x2'; got {formula!r}.")
    left, right = formula.split("~")
    ys = _formula_terms(left)
    if not ys:
        raise ValueError("Put the outcome on the left of '~', like 'y ~ x1 + x2'.")
    right = right.strip()
    drops: list[str] = []
    if " - " in f" {right} ":
        head, *rest = re.split(r"\s+-\s+", right)
        right = head
        for r in rest:
            drops += _formula_terms(r)
    if right == ".":
        xs = [c for c in data.columns if c not in ys and c not in drops and _is_numeric(data[c])]
    else:
        xs = [t for t in _formula_terms(right) if t not in drops]
        for t in xs:
            if not re.fullmatch(_NAME, t) and t not in data.columns:
                raise ValueError(
                    f"{t!r} in the formula is not a column name. Only plain column names are allowed "
                    "(no transformations such as log(x) or x1:x2); make such columns first."
                )
    missing = [c for c in [*ys, *xs] if c not in data.columns]
    if missing:
        raise KeyError(
            f"Column(s) {missing} not found in the data. Columns that exist: {list(map(str, data.columns))}."
        )
    return ys, xs


def _prepare_xy(
    formula_or_y: Any, data: Any, X: Any, labels: Any
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index, dict[str, Any]]:
    """The predictors, the outcome(s), row labels and notes on what was done."""
    info: dict[str, Any] = {"formula": None, "dropped_rows": 0, "skipped": []}
    if isinstance(formula_or_y, str) and "~" in formula_or_y:
        if data is None:
            raise ValueError("A formula needs data=..., the DataFrame that holds the columns.")
        df = _frame(data, "data")
        ys, xs = _parse_formula(formula_or_y, df)
        info["formula"] = formula_or_y
        Ydf, Xdf = df[ys], df[xs]
        lab = _row_labels(df, labels)
    elif (
        isinstance(formula_or_y, (str, list, tuple))
        and data is not None
        and all(
            isinstance(v, str)
            for v in (formula_or_y if not isinstance(formula_or_y, str) else [formula_or_y])
        )
    ):
        df = _frame(data, "data")
        ys = [formula_or_y] if isinstance(formula_or_y, str) else list(formula_or_y)
        missing = [c for c in ys if c not in df.columns]
        if missing:
            raise KeyError(
                f"Outcome column(s) {missing} not found. Columns that exist: {list(map(str, df.columns))}."
            )
        if X is None:
            xs, skipped = _pick_columns(df.drop(columns=ys), None, what="Predictors")
            info["skipped"] = skipped
        elif isinstance(X, (list, tuple)) and all(isinstance(v, str) for v in X):
            xs, _ = _pick_columns(df, list(X), what="Predictors")
        else:
            raise TypeError("With an outcome column name, give X as a list of column names, or leave X out.")
        Ydf, Xdf = df[ys], df[xs]
        lab = _row_labels(df, labels)
    else:
        if X is None:
            raise ValueError(
                "Give the predictors: either a formula with data (pm.pls_regression('y ~ x1 + x2', data=df)) "
                "or the outcome and X (pm.pls_regression(df['y'], X=df[['x1', 'x2']]))."
            )
        Ydf = _frame(formula_or_y, "y")
        Xdf = _frame(X, "x")
        if len(Ydf) != len(Xdf):
            raise ValueError(f"The outcome has {len(Ydf)} rows but X has {len(Xdf)} rows; they must match.")
        Xdf = Xdf.reset_index(drop=True) if not Xdf.index.equals(Ydf.index) else Xdf
        Ydf = Ydf.reset_index(drop=True) if not Xdf.index.equals(Ydf.index) else Ydf
        lab = _row_labels(Xdf, labels)
    for name, part in (("Outcome", Ydf), ("Predictors", Xdf)):
        bad = [str(c) for c in part.columns if not _is_numeric(part[c])]
        if bad:
            raise TypeError(
                f"{name} must be numbers, but {bad} are not numeric (text, categories or True/False). "
                "Turn them into numbers (for example 0/1 dummies) or leave them out."
            )
    overlap = [c for c in Ydf.columns if c in Xdf.columns]
    if overlap:
        raise ValueError(
            f"{overlap} cannot be both an outcome and a predictor. If the outcome is a different variable that only "
            "shares the name, rename it (for example y.rename('y')); otherwise remove it from X."
        )
    if Xdf.shape[1] < 1:
        raise ValueError("No numeric predictors were found. Name them in the formula or in X.")
    both = pd.concat([Ydf.reset_index(drop=True), Xdf.reset_index(drop=True)], axis=1)
    keep = both.notna().all(axis=1).to_numpy()
    info["dropped_rows"] = int((~keep).sum())
    Ydf = Ydf.loc[Ydf.index[keep]].astype(float)
    Xdf = Xdf.loc[Xdf.index[keep]].astype(float)
    lab = lab[keep]
    if len(Xdf) < 4:
        raise ValueError(f"Only {len(Xdf)} complete rows are left; PCR and PLS regression need at least 4.")
    _check_constant(Xdf, "Predictors")
    _check_constant(Ydf, "Outcome(s)")
    Xdf.columns = [str(c) for c in Xdf.columns]
    Ydf.columns = [str(c) for c in Ydf.columns]
    return Xdf, Ydf, lab, info


def _new_x(new_data: Any, names: list[str]) -> np.ndarray:
    if isinstance(new_data, pd.DataFrame):
        missing = [c for c in names if c not in new_data.columns]
        if missing:
            raise KeyError(
                f"new_data is missing the column(s) {missing}. It needs every predictor the model used: {names}."
            )
        return new_data[names].to_numpy(dtype=float)
    arr = np.atleast_2d(np.asarray(new_data, dtype=float))
    if arr.shape[1] != len(names):
        raise ValueError(
            f"new_data has {arr.shape[1]} columns but the model has {len(names)} predictors: {names}."
        )
    return arr


def _comp_names(k: int, prefix: str) -> list[str]:
    return [f"{prefix}{i + 1}" for i in range(k)]


def _top(series: pd.Series, k: int = 3) -> str:
    s = series.reindex(series.abs().sort_values(ascending=False).index)[:k]
    return ", ".join(f"{name} ({_f(v, 2)})" for name, v in s.items())


def _names_text(names: Sequence[str], limit: int = 6) -> tuple[str, str]:
    names = list(map(str, names))
    if not names:
        return "none", "tidak ada"
    if len(names) <= limit:
        if len(names) == 1:
            return names[0], names[0]
        return ", ".join(names[:-1]) + " and " + names[-1], ", ".join(names[:-1]) + " dan " + names[-1]
    head = ", ".join(names[:limit])
    return f"{head} and {len(names) - limit} more", f"{head} dan {len(names) - limit} lainnya"


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - only without matplotlib
        raise ImportError("Plots need matplotlib: pip install matplotlib") from err
    return plt


# ---------------------------------------------------------------------------------------------------
# Outliers in score space (shared by PCA, PCR and PLS)
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Outliers:
    t2: pd.Series
    q: pd.Series
    t2_limit95: float
    t2_limit99: float
    q_limit95: float
    q_limit99: float
    #: Limits for a single extreme row: the 99% level adjusted for testing every row (1 - 0.01 / n).
    t2_limit_extreme: float = float("nan")
    q_limit_extreme: float = float("nan")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "T2": self.t2,
                "Q": self.q,
                "T2_over_99": self.t2 > self.t2_limit99,
                "Q_over_99": self.q > self.q_limit99 if np.isfinite(self.q_limit99) else False,
            }
        )


def _outliers(
    scores: np.ndarray, variances: np.ndarray, resid: np.ndarray, n: int, labels: pd.Index
) -> _Outliers:
    a = scores.shape[1]
    t2 = core.hotelling_t2(scores, variances)
    q = (resid**2).sum(axis=1)
    s = np.linalg.svd(resid, compute_uv=False)
    lam = s**2 / (n - 1)
    return _Outliers(
        t2=pd.Series(t2, index=labels, name="T2"),
        q=pd.Series(q, index=labels, name="Q"),
        t2_limit95=core.t2_limit(n, a, 0.95),
        t2_limit99=core.t2_limit(n, a, 0.99),
        q_limit95=core.q_limit(lam, 0.95),
        q_limit99=core.q_limit(lam, 0.99),
        t2_limit_extreme=core.t2_limit(n, a, 1 - 0.01 / n),
        q_limit_extreme=core.q_limit(lam, 1 - 0.01 / n),
    )


def _outlier_check(out: _Outliers, key: str, a: int, prefix: tuple[str, str]) -> Result:
    over_t2 = [str(i) for i in out.t2.index[out.t2 > out.t2_limit99]]
    over_q = [str(i) for i in out.q.index[out.q > out.q_limit99]] if np.isfinite(out.q_limit99) else []
    n = len(out.t2)
    order = list(map(str, out.t2.index))
    flagged = sorted(set(over_t2) | set(over_q), key=order.index)
    extreme = [str(i) for i in out.t2.index[out.t2 > out.t2_limit_extreme]]
    if np.isfinite(out.q_limit_extreme):
        extreme += [str(i) for i in out.q.index[out.q > out.q_limit_extreme]]
    extreme = sorted(set(extreme), key=order.index)
    from scipy import stats as _st

    # Is the number of rows over the 99% limit more than chance gives? (binomial, 1% per row and statistic)
    p_many = min(
        float(_st.binom.sf(len(over_t2) - 1, n, 0.01)) if over_t2 else 1.0,
        float(_st.binom.sf(len(over_q) - 1, n, 0.01)) if over_q else 1.0,
    )
    expected = 0.01 * n
    how = (
        "Hotelling's T-squared (T2) measures how far a row lies from the centre inside the space of the "
        f"{a} component(s): an extreme but well-described case. The Q residual measures how much of a row the "
        "components cannot describe: a row that does not fit the pattern of the others. Each has a 99% upper "
        "limit (Tracy et al., 1992, for T2; Jackson & Mudholkar, 1979, for Q); about 1 row in 100 crosses it "
        "by chance. A row is called extreme when it crosses the limit adjusted for the number of rows "
        "(1 - 0.01/n, a Bonferroni adjustment).",
        "Hotelling's T-squared (T2) mengukur seberapa jauh sebuah baris dari pusat di dalam ruang "
        f"{a} komponen: kasus ekstrem tetapi masih tergambarkan. Residual Q mengukur seberapa besar bagian "
        "baris yang tidak bisa digambarkan komponen: baris yang tidak mengikuti pola baris lain. Masing-masing "
        "punya batas atas 99% (Tracy dkk., 1992, untuk T2; Jackson & Mudholkar, 1979, untuk Q); sekitar 1 dari "
        "100 baris melewatinya karena kebetulan. Sebuah baris disebut ekstrem bila melewati batas yang disesuaikan "
        "dengan jumlah baris (1 - 0,01/n, penyesuaian Bonferroni).",
    )
    serious = bool(extreme) or p_many < 0.05
    if flagged and not serious:
        en_list, id_list = _names_text(flagged)
        verdict = (
            f"{len(flagged)} of {n} rows {'crosses' if len(flagged) == 1 else 'cross'} the 99% limit ({en_list}), "
            "about what chance alone gives "
            f"(roughly {_f(expected, 1)} per statistic), and none is extreme.",
            f"{len(flagged)} dari {n} baris melewati batas 99% ({id_list}), kurang lebih sebanyak yang terjadi karena "
            f"kebetulan (sekitar {_f(expected, 1)} per statistik), dan tidak ada yang ekstrem.",
        )
        meaning = (
            "With many rows, a few always cross a 99% limit by chance, so this alone is not a sign of trouble.",
            "Dengan banyak baris, selalu ada beberapa yang melewati batas 99% karena kebetulan, jadi ini saja bukan "
            "tanda masalah.",
        )
        step = (
            f"Glance at these rows in the raw data for typing errors; otherwise keep them. {prefix[0]}",
            f"Lihat sekilas baris-baris ini di data mentah untuk mencari salah ketik; selain itu pertahankan. "
            f"{prefix[1]}",
        )
        problem: bool | None = None
    elif flagged:
        en_list, id_list = _names_text(flagged)
        ext_en = (
            f" Extreme even after allowing for the number of rows: {_names_text(extreme)[0]}."
            if extreme
            else ""
        )
        ext_id = (
            f" Tetap ekstrem meski jumlah baris diperhitungkan: {_names_text(extreme)[1]}." if extreme else ""
        )
        verdict = (
            f"{len(flagged)} of {n} rows cross the 99% limit: {en_list} "
            f"(T2: {len(over_t2)}, Q: {len(over_q)}).{ext_en}",
            f"{len(flagged)} dari {n} baris melewati batas 99%: {id_list} (T2: {len(over_t2)}, Q: {len(over_q)})."
            f"{ext_id}",
        )
        meaning = (
            "These rows are unusual. A high T2 row is extreme on the main pattern and can pull the components "
            "towards itself; a high Q row follows a pattern of its own. Either can be a data entry error, a "
            "special case, or simply a genuine extreme.",
            "Baris-baris ini tidak biasa. Baris dengan T2 tinggi ekstrem pada pola utama dan bisa menarik komponen "
            "ke arahnya; baris dengan Q tinggi punya pola sendiri. Keduanya bisa berupa salah input data, kasus "
            "khusus, atau memang nilai ekstrem yang asli.",
        )
        step = (
            f"Look at these rows in the raw data first. Fix errors; keep genuine cases, but run the analysis "
            f"once without them and report whether the conclusions change. {prefix[0]}",
            f"Periksa dulu baris-baris ini di data mentah. Perbaiki yang salah; pertahankan kasus yang asli, "
            f"tetapi jalankan analisis sekali lagi tanpa mereka dan laporkan apakah kesimpulannya berubah. "
            f"{prefix[1]}",
        )
        problem = True
    else:
        verdict = (
            f"No row crosses the 99% limit of T2 or Q (largest T2 = {_f(out.t2.max(), 2)}, limit "
            f"{_f(out.t2_limit99, 2)}).",
            f"Tidak ada baris yang melewati batas 99% T2 maupun Q (T2 terbesar = {_f(out.t2.max(), 2)}, batas "
            f"{_f(out.t2_limit99, 2)}).",
        )
        meaning = (
            "No row stands far from the others, so no single case is likely to drive the components.",
            "Tidak ada baris yang jauh dari yang lain, jadi kecil kemungkinan satu kasus menentukan komponen.",
        )
        step = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        problem = False
    return bi_result(
        key=key,
        outcome="outliers" if problem else ("chance" if flagged else "ok"),
        test=(
            "Unusual rows (Hotelling T2 and Q residuals)",
            "Baris tidak biasa (Hotelling T2 dan residual Q)",
        ),
        checks=(
            "Is any row far from the others in the space of the components, or badly described by them?",
            "Apakah ada baris yang jauh dari yang lain di ruang komponen, atau tidak tergambarkan oleh komponen?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=step,
        problem=problem,
        statistic=float(out.t2.max()),
        statistic_name="T2 (max)",
        how_to_read=how,
        details={
            "flagged": flagged,
            "t2_over": over_t2,
            "q_over": over_q,
            "t2_limit99": out.t2_limit99,
            "q_limit99": out.q_limit99,
            "extreme": extreme,
            "p_too_many": p_many,
            "nobs": n,
        },
    )


def _scaling_check(key: str, scale: bool, sds: pd.Series, what: tuple[str, str]) -> Result:
    ratio = float(sds.max() / sds.min())
    big, small = str(sds.idxmax()), str(sds.idxmin())
    test = ("Scaling of the variables", "Penskalaan variabel")
    checks = (
        "Are variables measured on very different scales, so that the biggest numbers would dominate?",
        "Apakah variabel diukur dengan skala yang sangat berbeda, sehingga angka terbesar akan mendominasi?",
    )
    details = {"sd_ratio": ratio, "largest_sd": big, "smallest_sd": small, "scaled": scale}
    if scale:
        return bi_result(
            key=key,
            outcome="scaled",
            test=test,
            checks=checks,
            verdict=(
                f"Every variable was scaled to a standard deviation of 1 before {what[0]} (the spread of the raw "
                f"variables differs up to {_f(ratio, 1)} times, {big} vs {small}).",
                f"Setiap variabel diskalakan ke simpangan baku 1 sebelum {what[1]} (sebaran variabel mentah "
                f"berbeda sampai {_f(ratio, 1)} kali, {big} vs {small}).",
            ),
            meaning=(
                "Each variable counts equally, whatever its unit. This is the right choice when variables are in "
                "different units (Jolliffe, 2002, Section 3.3).",
                "Setiap variabel dihitung setara, apa pun satuannya. Ini pilihan yang tepat bila satuan variabel "
                "berbeda (Jolliffe, 2002, Bagian 3.3).",
            ),
            next_step=(
                "Nothing to do. Use scale=False only when all variables share one unit and their size matters, "
                "such as spectra.",
                "Tidak ada yang perlu dilakukan. Gunakan scale=False hanya bila semua variabel bersatuan sama dan "
                "besarnya bermakna, misalnya data spektrum.",
            ),
            problem=False,
            statistic=ratio,
            statistic_name="SD max/min",
            details=details,
        )
    mixed = ratio > 10
    return bi_result(
        key=key,
        outcome="unscaled_mixed" if mixed else "unscaled_ok",
        test=test,
        checks=checks,
        verdict=(
            f"Variables were not scaled, and their spread differs up to {_f(ratio, 1)} times ({big} vs {small}).",
            f"Variabel tidak diskalakan, dan sebarannya berbeda sampai {_f(ratio, 1)} kali ({big} vs {small}).",
        ),
        meaning=(
            (
                f"If the variables are in different units, {big} dominates the components just because its numbers "
                "are bigger, not because it matters more (Jolliffe, 2002, Section 3.3). If they share one unit and "
                "their size matters, as in spectra, this is intended.",
                f"Bila satuan variabel berbeda, {big} mendominasi komponen hanya karena angkanya lebih besar, bukan "
                "karena lebih penting (Jolliffe, 2002, Bagian 3.3). Bila satuannya sama dan besarnya bermakna, "
                "seperti pada data spektrum, hal ini memang disengaja.",
            )
            if mixed
            else (
                "The spreads are similar, so leaving the variables unscaled does not let one of them dominate.",
                "Sebarannya mirip, jadi tanpa penskalaan pun tidak ada variabel yang mendominasi.",
            )
        ),
        next_step=(
            (
                "If the units differ, run it again with scale=True (the default).",
                "Bila satuannya berbeda, jalankan ulang dengan scale=True (bawaan).",
            )
            if mixed
            else ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        ),
        problem=None if mixed else False,
        statistic=ratio,
        statistic_name="SD max/min",
        details=details,
    )


# ---------------------------------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------------------------------


@dataclass
class PCAResult:
    """A fitted principal component analysis.

    Attributes
    ----------
    variables : list of str
        The variables analysed.
    n_obs : int
        Number of rows used (rows with a missing value are left out).
    scale : bool
        Whether each variable was scaled to standard deviation 1 (PCA of the
        correlation matrix) or only centred (PCA of the covariance matrix).
    variance : str
        ``"sample"`` (divisor n - 1, as R's ``prcomp``) or ``"population"``
        (divisor n, as R's ``princomp``).
    n_components : int
        Number of components kept (used for T2, Q and the reading).
    rule : str
        How ``n_components`` was chosen: ``"kaiser"``, ``"given"`` or ``"variance"``.
    sdev : Series
        Standard deviation of each component (R's ``sdev``).
    eigenvalues : Series
        Variance of each component (``sdev ** 2``).
    explained : DataFrame
        Eigenvalue, % of variance, cumulative %, broken-stick % and whether
        each component passes the Kaiser rule.
    loadings : DataFrame
        The rotation (eigenvectors): weight of each variable in each component.
    scores : DataFrame
        Component scores of each row.
    correlations : DataFrame
        Correlation of each variable with each component (the "component
        matrix" of SPSS; ``coord`` of factoextra for scaled PCA).
    cos2 : DataFrame
        Squared correlations: how well each component represents each variable.
    contributions : DataFrame
        Percentage contribution of each variable to each component.
    t2, q : Series
        Hotelling's T2 and Q residual of each row for the kept components.
    means, scales : Series
        Means and scaling used (scales are 1 when ``scale=False``).
    communalities : Series
        Share of each variable's variance carried by the kept components (``h2`` in psych and SPSS).
    rotation : str
        ``"none"``, ``"varimax"`` or ``"promax"``.
    rotated_loadings : DataFrame or None
        Loadings of the kept components after rotation (columns RC1, RC2, ...), as ``psych::principal``;
        for promax these are pattern loadings.
    rotation_matrix : DataFrame or None
        The matrix that turns the unrotated loadings into the rotated ones.
    component_correlations : DataFrame or None
        Correlations between the rotated components (promax only; varimax components are uncorrelated).
    rotated_scores : DataFrame or None
        Scores of the rotated components (regression method, standardized), as ``psych::principal``.
    rotated_variance : DataFrame or None
        Sum of squared loadings, % of variance and cumulative % of each rotated component.
    """

    variables: list[str]
    n_obs: int
    scale: bool
    variance: str
    n_components: int
    rule: str
    sdev: pd.Series
    eigenvalues: pd.Series
    explained: pd.DataFrame
    loadings: pd.DataFrame
    scores: pd.DataFrame
    correlations: pd.DataFrame
    cos2: pd.DataFrame
    contributions: pd.DataFrame
    t2: pd.Series
    q: pd.Series
    means: pd.Series
    scales: pd.Series
    kaiser_n: int
    broken_stick_n: int
    variance_n: dict[int, int]
    rotation: str = "none"
    rotated_loadings: pd.DataFrame | None = None
    rotation_matrix: pd.DataFrame | None = None
    component_correlations: pd.DataFrame | None = None
    rotated_scores: pd.DataFrame | None = None
    rotated_variance: pd.DataFrame | None = None
    communalities: pd.Series | None = None
    dropped_rows: int = 0
    skipped_columns: list[str] = field(default_factory=list)
    _out: _Outliers | None = field(default=None, repr=False)
    _sds: pd.Series | None = field(default=None, repr=False)
    _X: np.ndarray | None = field(default=None, repr=False)

    # -- numbers ---------------------------------------------------------------------------------
    @property
    def n_variables(self) -> int:
        return len(self.variables)

    def n_for_variance(self, share: float) -> int:
        """Smallest number of components whose cumulative variance reaches ``share`` (0 to 1)."""
        if not 0 < share <= 1:
            raise ValueError("share must be between 0 and 1, for example 0.8 for 80%.")
        cum = self.explained["cumulative %"].to_numpy() / 100
        return int(np.argmax(cum >= share - 1e-12) + 1)

    def transform(self, new_data: Any) -> pd.DataFrame:
        """Component scores of new rows, using this analysis's means, scaling and loadings."""
        Xn = _new_x(new_data, self.variables)
        Z = (Xn - self.means.to_numpy()) / self.scales.to_numpy()
        idx = new_data.index if isinstance(new_data, pd.DataFrame) else None
        return pd.DataFrame(Z @ self.loadings.to_numpy(), index=idx, columns=self.loadings.columns)

    def bootstrap(self, n_boot: int = 1000, seed: int | None = None, level: float = 0.95) -> pd.DataFrame:
        """Bootstrap confidence intervals for the eigenvalues and the % of variance of each component.

        Rows are resampled with replacement ``n_boot`` times and the PCA is redone each time (same
        scaling and divisor); the intervals are the percentile intervals (on bootstrap inference in PCA, see Jolliffe, 2002, Section 3.7).
        Pass ``seed`` to repeat the result.
        """
        if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 50:
            raise ValueError("n_boot must be a whole number of at least 50, for example 1000.")
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1, for example 0.95.")
        assert self._X is not None  # noqa: S101
        X = self._X
        n = X.shape[0]
        rng = np.random.default_rng(seed)
        ddof = 1 if self.variance == "sample" else 0
        k = self.eigenvalues.size
        ev = np.full((int(n_boot), k), np.nan)
        for b in range(int(n_boot)):
            Xb = X[rng.integers(0, n, n)]
            Xc = Xb - Xb.mean(axis=0)
            if self.scale:
                sd = np.sqrt((Xc**2).sum(axis=0) / (n - ddof))
                if np.any(sd <= 0):
                    continue
                Xc = Xc / sd
            d = np.linalg.svd(Xc, compute_uv=False)[:k]
            ev[b, : d.size] = d**2 / (n - ddof)
        ev = ev[~np.isnan(ev).any(axis=1)]
        share = 100 * ev / ev.sum(axis=1, keepdims=True)
        cum = np.cumsum(share, axis=1)
        lo, hi = 50 * (1 - level), 50 * (1 + level)
        return pd.DataFrame(
            {
                "eigenvalue": self.eigenvalues.to_numpy(),
                "eigenvalue_low": np.percentile(ev, lo, axis=0),
                "eigenvalue_high": np.percentile(ev, hi, axis=0),
                "% variance": self.explained["% variance"].to_numpy(),
                "% variance_low": np.percentile(share, lo, axis=0),
                "% variance_high": np.percentile(share, hi, axis=0),
                "cumulative %_low": np.percentile(cum, lo, axis=0),
                "cumulative %_high": np.percentile(cum, hi, axis=0),
            },
            index=self.eigenvalues.index,
        )

    def outliers(self) -> pd.DataFrame:
        """T2 and Q of each row with flags for the 99% limits."""
        assert self._out is not None  # noqa: S101 - always set by pca()
        return self._out.frame()

    @property
    def limits(self) -> dict[str, float]:
        """95% and 99% limits of T2 and Q."""
        assert self._out is not None  # noqa: S101
        o = self._out
        return {"T2_95": o.t2_limit95, "T2_99": o.t2_limit99, "Q_95": o.q_limit95, "Q_99": o.q_limit99}

    # -- reading ---------------------------------------------------------------------------------
    def _checks(self) -> list[Result]:
        k, p = self.n_components, self.n_variables
        cum = float(self.explained["cumulative %"].iloc[k - 1])
        crit = (
            ("Kaiser, 1960: eigenvalue above 1", "Kaiser, 1960: eigenvalue di atas 1")
            if self.scale
            else (
                "Jolliffe, 2002: for unscaled data, eigenvalue above the average eigenvalue",
                "Jolliffe, 2002: untuk data tanpa skala, eigenvalue di atas rata-rata eigenvalue",
            )
        )
        rules_agree = len({self.kaiser_n, self.broken_stick_n, self.variance_n[80]}) == 1
        ev = self.eigenvalues.to_numpy()
        line = 1.0 if self.scale else float(ev.mean())
        near = [i for i in range(ev.size) if 0.9 * line <= ev[i] <= line * 1.1 and i > 0]
        border = (
            (
                f" PC{near[0] + 1} is borderline (eigenvalue {_f(ev[near[0]], 2)}, close to {_f(line, 2)}).",
                f" PC{near[0] + 1} berada di batas (eigenvalue {_f(ev[near[0]], 2)}, dekat {_f(line, 2)}).",
            )
            if near
            else ("", "")
        )
        out: list[Result] = []
        out.append(
            bi_result(
                key="pca_retain",
                outcome="agree" if rules_agree else "differ",
                test=("How many components to keep", "Berapa komponen yang dipertahankan"),
                checks=(
                    "Do the usual rules agree on how many components are worth keeping?",
                    "Apakah aturan-aturan yang lazim sepakat tentang berapa komponen yang layak dipertahankan?",
                ),
                verdict=(
                    f"Kept {k}. The Kaiser rule ({crit[0]}) keeps {self.kaiser_n}; the broken-stick rule "
                    f"(Jackson, 1993) keeps {self.broken_stick_n}; reaching 80% of the variance takes "
                    f"{self.variance_n[80]}.{border[0]}",
                    f"Dipertahankan {k}. Aturan Kaiser ({crit[1]}) mempertahankan {self.kaiser_n}; aturan "
                    f"broken-stick (Jackson, 1993) mempertahankan {self.broken_stick_n}; untuk mencapai 80% varians "
                    f"perlu {self.variance_n[80]}.{border[1]}",
                ),
                meaning=(
                    (
                        "The rules agree, so this number of components is well supported.",
                        "Aturan-aturan itu sepakat, jadi jumlah komponen ini didukung dengan baik.",
                    )
                    if rules_agree
                    else (
                        "The rules disagree, which is common. The Kaiser rule tends to keep too many when there are "
                        "many variables; the broken-stick rule is stricter; the variance target depends on how much "
                        "detail you need (Jolliffe, 2002, Section 6.1).",
                        "Aturan-aturan itu tidak sepakat, dan itu biasa. Aturan Kaiser cenderung mempertahankan "
                        "terlalu banyak bila variabelnya banyak; aturan broken-stick lebih ketat; target varians "
                        "bergantung pada seberapa rinci yang Anda perlukan (Jolliffe, 2002, Bagian 6.1).",
                    )
                ),
                next_step=(
                    (
                        "Look at the scree plot (fit.plot('scree')) too: keep the components before the curve "
                        "flattens (Cattell, 1966). Choose components you can name, and say which rule you used.",
                        "Lihat juga scree plot (fit.plot('scree')): pertahankan komponen sebelum kurva melandai "
                        "(Cattell, 1966). Pilih komponen yang bisa Anda beri nama, dan sebutkan aturan yang dipakai.",
                    )
                ),
                problem=None if not rules_agree else False,
                statistic=float(self.eigenvalues.iloc[k - 1]),
                statistic_name="eigenvalue (last kept)",
                how_to_read=(
                    "An eigenvalue is the variance a component carries; with scaled data each variable carries 1, "
                    "so a component above 1 carries more than one variable's worth. The broken-stick rule keeps a "
                    "component while it explains more than a random split of the variance would give it.",
                    "Eigenvalue adalah varians yang dibawa sebuah komponen; pada data yang diskalakan setiap "
                    "variabel membawa 1, jadi komponen di atas 1 membawa lebih dari nilai satu variabel. Aturan "
                    "broken-stick mempertahankan komponen selama ia menjelaskan lebih banyak daripada pembagian "
                    "varians secara acak.",
                ),
                details={
                    "kaiser": self.kaiser_n,
                    "broken_stick": self.broken_stick_n,
                    "variance_80": self.variance_n[80],
                    "variance_70": self.variance_n[70],
                    "kept": k,
                    "nobs": self.n_obs,
                },
            )
        )
        low = cum < 70
        out.append(
            bi_result(
                key="pca_variance",
                outcome="low" if low else "ok",
                test=(
                    "Variance explained by the kept components",
                    "Varians yang dijelaskan komponen terpilih",
                ),
                checks=(
                    "Do the kept components summarise most of the information in the variables?",
                    "Apakah komponen yang dipertahankan merangkum sebagian besar informasi dalam variabel?",
                ),
                verdict=(
                    (
                        f"The kept component explains {_f(cum, 1)}% of the total variance."
                        if k == 1
                        else f"The {k} kept components explain {_f(cum, 1)}% of the total variance."
                    ),
                    (
                        f"Komponen yang dipertahankan menjelaskan {_f(cum, 1)}% dari total varians."
                        if k == 1
                        else f"{k} komponen yang dipertahankan menjelaskan {_f(cum, 1)}% dari total varians."
                    ),
                ),
                meaning=(
                    (
                        "That is below the 70% that Jolliffe (2002, Section 6.1.1) gives as the lower end of the usual "
                        "target (70% to 90%): much of the variables' information is left out.",
                        "Itu di bawah 70%, batas bawah target yang lazim (70% sampai 90%) menurut Jolliffe (2002, "
                        "Bagian 6.1.1): banyak informasi variabel yang tertinggal.",
                    )
                    if low
                    else (
                        "That is within or above the usual target of 70% to 90% (Jolliffe, 2002, Section 6.1.1).",
                        "Itu berada dalam atau di atas target lazim 70% sampai 90% (Jolliffe, 2002, Bagian 6.1.1).",
                    )
                ),
                next_step=(
                    (
                        f"Consider keeping more components (80% needs {self.variance_n[80]}), or accept that the "
                        "variables do not share one strong pattern and say so.",
                        f"Pertimbangkan mempertahankan lebih banyak komponen (80% perlu {self.variance_n[80]}), atau "
                        "terima bahwa variabel tidak berbagi satu pola yang kuat dan nyatakan hal itu.",
                    )
                    if low
                    else ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
                ),
                problem=None if low else False,
                statistic=cum,
                statistic_name="cumulative %",
                details={"cumulative": cum, "kept": k, "nobs": self.n_obs},
            )
        )
        ratio = self.n_obs / p
        small = self.n_obs < 50 or ratio < 5
        out.append(
            bi_result(
                key="pca_sample_size",
                outcome="small" if small else "ok",
                test=("Sample size for PCA", "Ukuran sampel untuk PCA"),
                checks=(
                    "Are there enough rows for stable components?",
                    "Apakah jumlah baris cukup untuk komponen yang stabil?",
                ),
                verdict=(
                    f"{self.n_obs} rows for {p} variables ({_f(ratio, 1)} rows per variable).",
                    f"{self.n_obs} baris untuk {p} variabel ({_f(ratio, 1)} baris per variabel).",
                ),
                meaning=(
                    (
                        "That is below the guide of Hair et al. (2019): at least 50 rows (preferably 100 or more) "
                        "and at least 5 rows per variable. With few rows the loadings can change a lot from sample "
                        "to sample.",
                        "Itu di bawah pedoman Hair dkk. (2019): minimal 50 baris (sebaiknya 100 atau lebih) dan minimal "
                        "5 baris per variabel. Dengan sedikit baris, loading bisa berubah banyak dari sampel ke sampel.",
                    )
                    if small
                    else (
                        "That meets the guide of Hair et al. (2019): at least 50 rows and 5 rows per variable.",
                        "Itu memenuhi pedoman Hair dkk. (2019): minimal 50 baris dan 5 baris per variabel.",
                    )
                ),
                next_step=(
                    (
                        "Treat the components as descriptive for this sample, avoid fine interpretation of small "
                        "loadings, and collect more data if you can.",
                        "Anggap komponen sebagai gambaran untuk sampel ini saja, hindari menafsirkan loading kecil "
                        "terlalu jauh, dan tambah data bila bisa.",
                    )
                    if small
                    else ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
                ),
                problem=None if small else False,
                statistic=ratio,
                statistic_name="n/p",
                details={"nobs": self.n_obs, "n_variables": p},
            )
        )
        assert self.communalities is not None  # noqa: S101
        low = self.communalities[self.communalities < 0.5].sort_values()
        en_low, id_low = _names_text([f"{i} ({_f(v, 2)})" for i, v in low.items()])
        out.append(
            bi_result(
                key="pca_communality",
                outcome="low" if len(low) else "ok",
                test=("How well each variable is represented", "Seberapa baik tiap variabel terwakili"),
                checks=(
                    "Do the kept components carry at least half of each variable's variance (its communality)?",
                    "Apakah komponen yang dipertahankan membawa setidaknya separuh varians tiap variabel "
                    "(communality-nya)?",
                ),
                verdict=(
                    (
                        f"{len(low)} variable(s) have a communality below 0.5: {en_low}."
                        if len(low)
                        else "Every variable has a communality of 0.5 or more."
                    ),
                    (
                        f"{len(low)} variabel punya communality di bawah 0,5: {id_low}."
                        if len(low)
                        else "Setiap variabel punya communality 0,5 atau lebih."
                    ),
                ),
                meaning=(
                    (
                        f"The kept components describe {'this variable' if len(low) == 1 else 'these variables'} "
                        "poorly: most of the variation is left out. Hair et al. (2019) suggest communalities of 0.5 "
                        "or more.",
                        "Komponen yang dipertahankan kurang menggambarkan variabel tersebut: sebagian besar "
                        "variasinya tertinggal. Hair dkk. (2019) menyarankan communality 0,5 atau lebih.",
                    )
                    if len(low)
                    else (
                        "The kept components describe every variable reasonably well (Hair et al., 2019, suggest 0.5 "
                        "or more).",
                        "Komponen yang dipertahankan cukup baik menggambarkan setiap variabel (Hair dkk., 2019, "
                        "menyarankan 0,5 atau lebih).",
                    )
                ),
                next_step=(
                    (
                        "Keep one more component, or accept that "
                        f"{'this variable stands' if len(low) == 1 else 'these variables stand'} somewhat apart and "
                        "say so; drop a variable only if it does not belong to what you want to summarise.",
                        "Pertahankan satu komponen lagi, atau terima bahwa variabel tersebut agak berdiri sendiri "
                        "dan nyatakan hal itu; buang variabel hanya bila memang tidak termasuk hal yang ingin "
                        "dirangkum.",
                    )
                    if len(low)
                    else ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
                ),
                problem=None if len(low) else False,
                statistic=float(self.communalities.min()),
                statistic_name="h2 (min)",
                how_to_read=(
                    "A communality is the share of a variable's variance that the kept components carry: 1 means "
                    "fully described, 0 means not at all.",
                    "Communality adalah bagian varians sebuah variabel yang dibawa komponen terpilih: 1 berarti "
                    "tergambar sepenuhnya, 0 berarti sama sekali tidak.",
                ),
                details={
                    "communalities": self.communalities.to_dict(),
                    "low": list(low.index),
                    "nobs": self.n_obs,
                },
            )
        )
        assert self._sds is not None and self._out is not None  # noqa: S101
        out.append(_scaling_check("pca_scaling", self.scale, self._sds, ("the analysis", "analisis")))
        out.append(
            _outlier_check(
                self._out,
                "pca_outliers",
                k,
                (
                    "Plot them with fit.plot('outliers').",
                    "Gambarkan dengan fit.plot('outliers').",
                ),
            )
        )
        return out

    def _sections(self) -> list[Section]:
        k = self.n_components
        secs: list[Section] = []
        lines: list[Text | Msg] = [
            (
                f"{self.n_obs} rows and {self.n_variables} variables: {_names_text(self.variables)[0]}.",
                f"{self.n_obs} baris dan {self.n_variables} variabel: {_names_text(self.variables)[1]}.",
            ),
            (
                "Each variable was centred and scaled to standard deviation 1 (PCA of the correlation matrix)."
                if self.scale
                else "Each variable was centred but not scaled (PCA of the covariance matrix).",
                "Setiap variabel dipusatkan dan diskalakan ke simpangan baku 1 (PCA atas matriks korelasi)."
                if self.scale
                else "Setiap variabel dipusatkan tetapi tidak diskalakan (PCA atas matriks kovarians).",
            ),
        ]
        if self.dropped_rows:
            lines.append(
                (
                    f"{self.dropped_rows} row(s) with a missing value were left out.",
                    f"{self.dropped_rows} baris dengan nilai kosong tidak diikutkan.",
                )
            )
        if self.skipped_columns:
            lines.append(
                (
                    f"Non-numeric column(s) left out: {', '.join(self.skipped_columns)}.",
                    f"Kolom bukan angka yang tidak diikutkan: {', '.join(self.skipped_columns)}.",
                )
            )
        secs.append(Section(title=("The data", "Data"), lines=lines))
        ex = self.explained
        first = ex.iloc[0]
        lines = [
            (
                f"Component 1 carries {_f(first['% variance'], 1)}% of the total variance"
                + (
                    f"; the first {k} together carry {_f(ex['cumulative %'].iloc[k - 1], 1)}%."
                    if k > 1
                    else "."
                ),
                f"Komponen 1 membawa {_f(first['% variance'], 1)}% dari total varians"
                + (
                    f"; {k} komponen pertama bersama-sama membawa {_f(ex['cumulative %'].iloc[k - 1], 1)}%."
                    if k > 1
                    else "."
                ),
            ),
            (
                f"Kaiser rule: {self.kaiser_n}; broken-stick rule: {self.broken_stick_n}; 70% of the variance: "
                f"{self.variance_n[70]}; 80%: {self.variance_n[80]}. Kept: {k}.",
                f"Aturan Kaiser: {self.kaiser_n}; aturan broken-stick: {self.broken_stick_n}; 70% varians: "
                f"{self.variance_n[70]}; 80%: {self.variance_n[80]}. Dipertahankan: {k}.",
            ),
        ]
        secs.append(
            Section(
                title=("How many components", "Berapa banyak komponen"),
                lines=lines,
                table=ex,
                table_id_columns={
                    "eigenvalue": "eigenvalue",
                    "% variance": "% varians",
                    "cumulative %": "% kumulatif",
                    "broken-stick %": "% broken-stick",
                    "kaiser": "lolos Kaiser",
                },
                digits=3,
            )
        )
        cor = self.correlations.iloc[:, :k]
        lines = []
        for c in cor.columns:
            strong = cor[c][cor[c].abs() >= 0.5]
            if len(strong):
                lines.append(
                    (
                        f"{c} is mostly {_top(strong, 4)} (correlations of 0.5 or more in size).",
                        f"{c} terutama terdiri dari {_top(strong, 4)} (korelasi berukuran 0,5 atau lebih).",
                    )
                )
            else:
                lines.append(
                    (
                        f"{c} has no variable with a correlation of 0.5 or more; its strongest are {_top(cor[c], 3)}.",
                        f"{c} tidak punya variabel dengan korelasi 0,5 atau lebih; yang terkuat {_top(cor[c], 3)}.",
                    )
                )
        lines.append(
            (
                "Variables with the same sign move together on that component; opposite signs move in opposite "
                "directions. The sign of a whole component is arbitrary.",
                "Variabel dengan tanda yang sama bergerak bersama pada komponen itu; tanda berlawanan bergerak "
                "berlawanan arah. Tanda sebuah komponen secara keseluruhan bersifat arbitrer.",
            )
        )
        secs.append(
            Section(
                title=(
                    "What each kept component is made of (correlation of each variable with the component)",
                    "Isi setiap komponen terpilih (korelasi tiap variabel dengan komponen)",
                ),
                lines=lines,
                table=cor,
            )
        )
        if self.rotated_loadings is not None:
            assert self.rotated_variance is not None and self.communalities is not None  # noqa: S101
            rl = self.rotated_loadings
            name = {"varimax": ("varimax", "varimax"), "promax": ("promax", "promax")}[self.rotation]
            total = float(self.explained["cumulative %"].iloc[k - 1])
            lines = [
                (
                    f"The {k} kept components were rotated with {name[0]} so that each variable loads mainly on one "
                    "component, which makes them easier to name. Rotation moves variance between components but "
                    f"keeps the total they carry ({_f(total, 1)}%)."
                    + (
                        " With correlated (promax) components the sums of squared loadings overlap, so they cannot be "
                        "added up to that total."
                        if self.rotation == "promax"
                        else ""
                    ),
                    f"{k} komponen terpilih dirotasi dengan {name[1]} agar setiap variabel bermuatan terutama pada satu "
                    "komponen, sehingga lebih mudah dinamai. Rotasi memindahkan varians antarkomponen tetapi total "
                    f"yang dibawanya tetap ({_f(total, 1)}%)."
                    + (
                        " Pada komponen yang berkorelasi (promax), jumlah kuadrat loading saling tumpang tindih, jadi "
                        "tidak bisa dijumlahkan menjadi total itu."
                        if self.rotation == "promax"
                        else ""
                    ),
                )
            ]
            for c in rl.columns:
                strong = rl[c][rl[c].abs() >= 0.5]
                pick_ = strong if len(strong) else rl[c]
                lines.append(
                    (
                        f"{c}: {_top(pick_, 4)}.",
                        f"{c}: {_top(pick_, 4)}.",
                    )
                )
            if self.component_correlations is not None:
                r12 = float(self.component_correlations.iloc[0, 1])
                lines.append(
                    (
                        f"Promax lets components correlate: RC1 and RC2 correlate {_f(r12, 2)}. The loadings shown are "
                        "pattern loadings (the unique link of each variable with each component).",
                        f"Promax membolehkan komponen berkorelasi: RC1 dan RC2 berkorelasi {_f(r12, 2)}. Loading yang "
                        "ditampilkan adalah pattern loading (hubungan unik tiap variabel dengan tiap komponen).",
                    )
                )
            tab = rl.copy()
            tab["communality"] = self.communalities
            secs.append(
                Section(
                    title=(f"Rotated components ({name[0]})", f"Komponen setelah rotasi ({name[1]})"),
                    lines=lines,
                    table=tab,
                    table_id_columns={"communality": "communality"},
                )
            )
        o = self.outliers()
        top = o.sort_values("T2", ascending=False).head(5)
        secs.append(
            Section(
                title=("Rows that stand out", "Baris yang menonjol"),
                lines=[
                    (
                        f"Highest T2: {', '.join(map(str, top.index))}. 99% limits: T2 {_f(self.limits['T2_99'], 2)}, "
                        f"Q {_f(self.limits['Q_99'], 3)}.",
                        f"T2 tertinggi: {', '.join(map(str, top.index))}. Batas 99%: T2 {_f(self.limits['T2_99'], 2)}, "
                        f"Q {_f(self.limits['Q_99'], 3)}.",
                    )
                ],
                table=top[["T2", "Q"]],
            )
        )
        return secs

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        check_alpha(alpha)
        return MethodReport(
            title="Checks for the principal component analysis",
            title_id="Pemeriksaan analisis komponen utama",
            results=self._checks() if checks else [],
            method=("Principal component analysis (PCA)", "Analisis komponen utama (PCA)"),
            about=(
                "PCA turns many related variables into a few new ones, called components. Each component is a "
                "weighted sum of the variables; the first carries as much of their shared variation as possible, "
                "the second as much of what is left, and so on. Components are not correlated with each other.",
                "PCA mengubah banyak variabel yang saling berkaitan menjadi beberapa variabel baru yang disebut "
                "komponen. Setiap komponen adalah jumlah berbobot dari variabel; komponen pertama membawa sebanyak "
                "mungkin variasi bersama, komponen kedua sebanyak mungkin dari sisanya, dan seterusnya. Komponen "
                "tidak saling berkorelasi.",
            ),
            sections=self._sections(),
            tables={
                "explained": self.explained,
                "loadings": self.loadings,
                "scores": self.scores,
                "correlations": self.correlations,
                "cos2": self.cos2,
                "contributions": self.contributions,
                "outliers": self.outliers(),
                **({"rotated_loadings": self.rotated_loadings} if self.rotated_loadings is not None else {}),
            },
            fitted=self,
        )

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full reading as a :class:`MethodReport` (same as ``pm.explain(fit)``)."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading and every check explained, in English (``"en"``) or Bahasa Indonesia (``"id"``)."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph for a thesis, in English or Bahasa Indonesia."""
        k = self.n_components
        cum = _f(self.explained["cumulative %"].iloc[k - 1], 1)
        rule = {
            "kaiser": ("Following the Kaiser rule", "Berdasarkan aturan Kaiser"),
            "given": ("By the researcher's choice", "Berdasarkan pilihan peneliti"),
            "variance": ("Following a cumulative variance target", "Berdasarkan target varians kumulatif"),
        }[self.rule]
        mat = ("correlation", "korelasi") if self.scale else ("covariance", "kovarians")
        kept_en = (
            "1 component was kept, explaining" if k == 1 else f"{k} components were kept, together explaining"
        )
        text = (
            f"A principal component analysis of the {mat[0]} matrix of {self.n_variables} variables "
            f"(n = {self.n_obs}) was carried out. {rule[0]}, {kept_en} {cum}% of the total variance "
            f"(Kaiser rule: {self.kaiser_n}; broken-stick rule: {self.broken_stick_n}).",
            f"Analisis komponen utama dilakukan atas matriks {mat[1]} dari {self.n_variables} variabel "
            f"(n = {self.n_obs}). {rule[1]}, {k} komponen dipertahankan, yang menjelaskan {cum}% dari "
            f"total varians (aturan Kaiser: {self.kaiser_n}; aturan broken-stick: {self.broken_stick_n}).",
        )
        if self.rotated_loadings is not None:
            text = (
                text[0]
                + f" The components were rotated with {self.rotation}"
                + (" (an oblique rotation, so they may correlate)." if self.rotation == "promax" else "."),
                text[1]
                + f" Komponen dirotasi dengan {self.rotation}"
                + (
                    " (rotasi oblik, sehingga komponen boleh berkorelasi)."
                    if self.rotation == "promax"
                    else "."
                ),
            )
        return pick(text, language)

    # -- plots -----------------------------------------------------------------------------------
    def plot(self, kind: str = "scree", components: tuple[int, int] = (1, 2), ax: Any = None) -> Any:
        """Draw a standard PCA plot and return the matplotlib Axes.

        ``kind`` is ``"scree"`` (eigenvalues with the Kaiser line), ``"biplot"``
        (rows and variable arrows), ``"scores"``, ``"loadings"`` (variable
        correlations with two components, with the unit circle) or
        ``"outliers"`` (T2 against Q with their 99% limits).
        """
        i, j = (c - 1 for c in components)
        if kind not in {"scree", "biplot", "scores", "loadings", "outliers"}:
            raise ValueError("kind must be 'scree', 'biplot', 'scores', 'loadings' or 'outliers'.")
        if (
            kind != "scree"
            and kind != "outliers"
            and not (min(i, j) >= 0 and max(i, j) < self.loadings.shape[1])
        ):
            raise ValueError(f"components must be between 1 and {self.loadings.shape[1]}.")
        plt = _plt()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4.5))
        if kind == "scree":
            ev = self.eigenvalues.to_numpy()
            x = np.arange(1, ev.size + 1)
            ax.plot(x, ev, "o-", color="#1f4e79", label="eigenvalue")
            line = 1.0 if self.scale else float(ev.mean())
            ax.axhline(line, color="#b45309", ls="--", lw=1, label="Kaiser line")
            bs = self.explained["broken-stick %"].to_numpy() / 100 * ev.sum()
            ax.plot(x, bs, ":", color="#4b5563", label="broken stick")
            ax.set_xticks(x)
            ax.set_xlabel("Component")
            ax.set_ylabel("Eigenvalue")
            ax.set_title("Scree plot")
            ax.legend(frameon=False)
        elif kind in {"biplot", "scores"}:
            sc = self.scores.to_numpy()
            ax.scatter(sc[:, i], sc[:, j], s=14, color="#1f4e79", alpha=0.7)
            if kind == "biplot":
                for lab, x0, y0 in zip(self.scores.index, sc[:, i], sc[:, j], strict=False):
                    ax.annotate(str(lab), (x0, y0), fontsize=6, alpha=0.7)
                load = self.loadings.to_numpy()
                f = 0.8 * np.abs(sc[:, [i, j]]).max() / max(np.abs(load[:, [i, j]]).max(), 1e-12)
                for name, (a, b) in zip(self.variables, load[:, [i, j]], strict=False):
                    ax.arrow(
                        0, 0, f * a, f * b, color="#b45309", head_width=0.03 * f, length_includes_head=True
                    )
                    ax.annotate(name, (f * a * 1.08, f * b * 1.08), color="#b45309", fontsize=8)
            ax.axhline(0, color="grey", lw=0.5)
            ax.axvline(0, color="grey", lw=0.5)
            ax.set_xlabel(f"PC{i + 1} ({_f(self.explained['% variance'].iloc[i], 1)}%)")
            ax.set_ylabel(f"PC{j + 1} ({_f(self.explained['% variance'].iloc[j], 1)}%)")
            ax.set_title("Biplot" if kind == "biplot" else "Component scores")
        elif kind == "loadings":
            cor = self.correlations.to_numpy()
            t = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.cos(t), np.sin(t), color="grey", lw=0.7)
            for name, (a, b) in zip(self.variables, cor[:, [i, j]], strict=False):
                ax.arrow(0, 0, a, b, color="#1f4e79", head_width=0.03, length_includes_head=True)
                ax.annotate(name, (a * 1.07, b * 1.07), fontsize=8)
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_aspect("equal")
            ax.set_xlabel(f"PC{i + 1}")
            ax.set_ylabel(f"PC{j + 1}")
            ax.set_title("Correlation of variables with components")
        else:
            _outlier_plot(ax, self.outliers(), self.limits)
        return ax


def _outlier_plot(ax: Any, o: pd.DataFrame, limits: dict[str, float]) -> None:
    ax.scatter(o["T2"], o["Q"], s=14, color="#1f4e79")
    ax.axvline(limits["T2_99"], color="#b45309", ls="--", lw=1, label="99% limit")
    if np.isfinite(limits["Q_99"]):
        ax.axhline(limits["Q_99"], color="#b45309", ls="--", lw=1)
    for lab, r in o.iterrows():
        if r["T2_over_99"] or r["Q_over_99"]:
            ax.annotate(str(lab), (r["T2"], r["Q"]), fontsize=7)
    ax.set_xlabel("Hotelling T2")
    ax.set_ylabel("Q residual")
    ax.set_title("Unusual rows")
    ax.legend(frameon=False)


def pca(
    data: Any,
    *,
    scale: bool = True,
    n_components: int | float | None = None,
    columns: Sequence[str] | None = None,
    variance: str = "sample",
    labels: Any = None,
    rotation: str = "none",
) -> PCAResult:
    """Principal component analysis, explained in plain language.

    Parameters
    ----------
    data : DataFrame or 2-D array
        The variables. Non-numeric columns are left out (and named in the
        reading) unless ``columns`` is given.
    scale : bool, default True
        Scale each variable to standard deviation 1 (PCA of the correlation
        matrix, R's ``prcomp(..., scale. = TRUE)``). Use False only when all
        variables share one unit and their size matters.
    n_components : int, float or None
        Components to keep for the reading, T2 and Q. ``None`` uses the Kaiser
        rule (eigenvalue above 1; above the mean eigenvalue when unscaled). A
        float between 0 and 1 keeps the fewest components that reach that
        share of variance (``0.8`` for 80%). All components are always in the
        tables.
    columns : list of str, optional
        Which columns to analyse.
    variance : {"sample", "population"}
        Divisor ``n - 1`` (R's ``prcomp``, SPSS) or ``n`` (R's ``princomp``).
    labels : str or sequence, optional
        Row labels (a column name or values), used to name unusual rows. By
        default a text column with unique values (such as a name) is used.
    rotation : {"none", "varimax", "promax"}
        Rotate the kept components to make them easier to name, as SPSS and
        R's ``psych::principal`` do: varimax keeps them uncorrelated, promax
        lets them correlate. Needs ``scale=True`` and at least 2 kept
        components.

    Returns
    -------
    PCAResult

    Raises
    ------
    KeyError
        A named column does not exist (the message lists those that do).
    TypeError
        A named column is not numeric.
    ValueError
        Fewer than 3 complete rows, fewer than 2 variables, a constant
        variable, or a bad ``n_components`` or ``variance``.
    """
    if variance not in {"sample", "population"}:
        raise ValueError(
            "variance must be 'sample' (divisor n - 1, like prcomp) or 'population' (n, like princomp)."
        )
    if rotation not in {"none", "varimax", "promax"}:
        raise ValueError("rotation must be 'none', 'varimax' or 'promax'.")
    if rotation != "none" and not scale:
        raise ValueError(
            "Rotation works on the correlation loadings of scaled data: use scale=True with rotation."
        )
    df = _frame(data, "x")
    use, skipped = _pick_columns(df, columns, what="Variables")
    if len(use) < 2:
        raise ValueError(
            f"PCA needs at least 2 numeric variables; found {len(use)}. Columns: {list(map(str, df.columns))}."
        )
    lab = _row_labels(df, labels)
    X = df[use]
    keep = X.notna().all(axis=1).to_numpy()
    X = X.loc[keep].astype(float)
    lab = lab[keep]
    n, p = X.shape
    if n < 3:
        raise ValueError(f"Only {n} complete rows are left; PCA needs at least 3.")
    _check_constant(X, "Variables")
    names = [str(c) for c in X.columns]
    ddof = 1 if variance == "sample" else 0
    fit = core.pca_fit(X.to_numpy(), scale=scale, ddof=ddof)
    k_all = fit.sdev.size
    pcs = _comp_names(k_all, "PC")
    ev = fit.sdev**2
    share = ev / ev.sum()
    bs = core.broken_stick(p)[:k_all]
    line = 1.0 if scale else float(ev.sum() / p)
    kaiser_n = max(1, int((ev > line + 1e-12).sum()))
    over = share > bs
    broken_n = int(np.argmin(over)) if not over.all() else k_all
    broken_n = max(1, broken_n)
    cum = np.cumsum(share)
    var_n = {s: int(np.argmax(cum >= s / 100 - 1e-12) + 1) for s in (70, 80, 90)}
    if n_components is None:
        k, rule = kaiser_n, "kaiser"
    elif isinstance(n_components, float) and 0 < n_components < 1:
        k, rule = int(np.argmax(cum >= n_components - 1e-12) + 1), "variance"
    else:
        if not isinstance(n_components, (int, np.integer)) or isinstance(n_components, bool):
            raise ValueError("n_components must be a whole number, a share between 0 and 1, or None.")
        if not 1 <= int(n_components) <= k_all:
            raise ValueError(f"n_components must be between 1 and {k_all} here; got {n_components}.")
        k, rule = int(n_components), "given"
    explained = pd.DataFrame(
        {
            "eigenvalue": ev,
            "% variance": 100 * share,
            "cumulative %": 100 * cum,
            "broken-stick %": 100 * bs,
            "kaiser": ev > line + 1e-12,
        },
        index=pcs,
    )
    sds = pd.Series(np.sqrt(((X - X.mean()) ** 2).sum() / (n - ddof)).to_numpy(), index=names)
    rot = pd.DataFrame(fit.rotation, index=names, columns=pcs)
    corr = fit.rotation * fit.sdev / (sds.to_numpy() / fit.scales)[:, None]
    corr_df = pd.DataFrame(corr, index=names, columns=pcs)
    Z = (X.to_numpy() - fit.means) / fit.scales
    resid = Z - fit.scores[:, :k] @ fit.rotation[:, :k].T
    comm = pd.Series((corr[:, :k] ** 2).sum(axis=1), index=names, name="communality")
    rot_parts: dict[str, Any] = {}
    if rotation != "none" and k >= 2:
        rot_parts = _rotate(corr[:, :k], rotation, names, Z, ddof, lab)
        comm = rot_parts.pop("communalities")
    # T2 uses the n - 1 variance of the scores (Tracy et al., 1992), also when variance="population".
    out = _outliers(fit.scores[:, :k], ev[:k] * (n - ddof) / (n - 1), resid, n, lab)
    return PCAResult(
        variables=names,
        n_obs=n,
        scale=scale,
        variance=variance,
        n_components=k,
        rule=rule,
        sdev=pd.Series(fit.sdev, index=pcs, name="sdev"),
        eigenvalues=pd.Series(ev, index=pcs, name="eigenvalue"),
        explained=explained,
        loadings=rot,
        scores=pd.DataFrame(fit.scores, index=lab, columns=pcs),
        correlations=corr_df,
        cos2=corr_df**2,
        contributions=100 * rot**2,
        t2=out.t2,
        q=out.q,
        means=pd.Series(fit.means, index=names),
        scales=pd.Series(fit.scales, index=names),
        kaiser_n=kaiser_n,
        broken_stick_n=broken_n,
        variance_n=var_n,
        dropped_rows=int((~keep).sum()),
        skipped_columns=skipped,
        rotation=rotation if rot_parts else "none",
        communalities=comm,
        _out=out,
        _sds=sds,
        _X=X.to_numpy(dtype=float),
        **rot_parts,
    )


def _rotate(
    load: np.ndarray, rotation: str, names: list[str], Z: np.ndarray, ddof: int, lab: pd.Index
) -> dict[str, Any]:
    """Rotated loadings, as ``psych::principal``: rotate, order by sum of squares, make column sums positive."""
    k = load.shape[1]
    if rotation == "varimax":
        L, T = core.varimax(load)
        phi = np.eye(k)
    else:
        L, T = core.promax(load)
        ui = np.linalg.inv(T)
        phi = ui @ ui.T
    ss = np.diag(L.T @ L)
    order = np.argsort(-ss, kind="stable")
    L, T, phi, ss = L[:, order], T[:, order], phi[np.ix_(order, order)], ss[order]
    signs = np.sign(L.sum(axis=0))
    signs[signs == 0] = 1
    L, T = L * signs, T * signs
    phi = phi * np.outer(signs, signs)
    rcs = _comp_names(k, "RC")
    # regression-method scores of the rotated components (standardized data times R^-1 times the structure)
    n = Z.shape[0]
    Zs = Z * np.sqrt((n - 1) / (n - ddof)) if ddof == 0 else Z
    R = np.corrcoef(Zs, rowvar=False)
    structure = L @ phi
    scores = Zs @ np.linalg.solve(R, structure)
    p = load.shape[0]
    comm = np.diag(L @ phi @ L.T)
    return {
        "rotated_loadings": pd.DataFrame(L, index=names, columns=rcs),
        "rotation_matrix": pd.DataFrame(T, index=_comp_names(k, "PC"), columns=rcs),
        "component_correlations": None
        if rotation == "varimax"
        else pd.DataFrame(phi, index=rcs, columns=rcs),
        "rotated_scores": pd.DataFrame(scores, index=lab, columns=rcs),
        "rotated_variance": pd.DataFrame(
            {"SS loadings": ss, "% variance": 100 * ss / p, "cumulative %": 100 * np.cumsum(ss) / p},
            index=rcs,
        ),
        "communalities": pd.Series(comm, index=names, name="communality"),
    }


# ---------------------------------------------------------------------------------------------------
# PCR and PLS regression
# ---------------------------------------------------------------------------------------------------

_KIND_NAME = {
    "pcr": ("Principal component regression (PCR)", "Regresi komponen utama (PCR)"),
    "pls": (
        "Partial least squares regression (PLS regression)",
        "Regresi kuadrat terkecil parsial (regresi PLS)",
    ),
}
_ABOUT = {
    "pcr": (
        "PCR first turns the predictors into principal components (new, uncorrelated variables that summarise "
        "them, built without looking at the outcome), then regresses the outcome on the first few components. "
        "It is used when predictors overlap so much (multicollinearity) that ordinary regression is unstable, "
        "or when there are more predictors than rows. The number of components is chosen by cross-validation: "
        "the data are split into parts, each part is predicted by a model fitted on the others, and the "
        "prediction errors are compared.",
        "PCR terlebih dahulu mengubah prediktor menjadi komponen utama (variabel baru yang tidak saling "
        "berkorelasi dan merangkum prediktor, dibentuk tanpa melihat outcome), lalu meregresikan outcome pada "
        "beberapa komponen pertama. PCR dipakai bila prediktor sangat tumpang tindih (multikolinearitas) sehingga "
        "regresi biasa tidak stabil, atau bila jumlah prediktor melebihi jumlah baris. Jumlah komponen dipilih "
        "dengan validasi silang (cross-validation): data dibagi menjadi beberapa bagian, setiap bagian diprediksi "
        "oleh model yang diestimasi dari bagian lain, lalu kesalahan prediksinya dibandingkan.",
    ),
    "pls": (
        "PLS regression builds new variables (components) from the predictors, each chosen to be as strongly "
        "related to the outcome as possible, and then regresses the outcome on them. Like PCR it copes with "
        "predictors that overlap heavily (multicollinearity) or outnumber the rows, but its components are "
        "built for predicting the outcome, so it usually needs fewer of them. The number of components is "
        "chosen by cross-validation: the data are split into parts, each part is predicted by a model fitted "
        "on the others, and the prediction errors are compared. This is PLS regression, not PLS-SEM.",
        "Regresi PLS membentuk variabel baru (komponen) dari prediktor, masing-masing dipilih agar sekuat mungkin "
        "berhubungan dengan outcome, lalu meregresikan outcome pada komponen tersebut. Seperti PCR, regresi PLS "
        "mampu menangani prediktor yang sangat tumpang tindih (multikolinearitas) atau lebih banyak dari jumlah "
        "baris, tetapi komponennya dibentuk untuk memprediksi outcome, sehingga biasanya perlu lebih sedikit "
        "komponen. Jumlah komponen dipilih dengan validasi silang (cross-validation): data dibagi menjadi beberapa "
        "bagian, setiap bagian diprediksi oleh model yang diestimasi dari bagian lain, lalu kesalahan prediksinya "
        "dibandingkan. Ini regresi PLS, bukan PLS-SEM.",
    ),
}


@dataclass
class ComponentRegressionResult:
    """A fitted PCR or PLS regression (see :class:`PCRResult` and :class:`PLSRegressionResult`).

    Attributes
    ----------
    kind : str
        ``"pcr"`` or ``"pls"``.
    method : str
        R's name of the algorithm: ``"svdpc"``, ``"kernelpls"`` or ``"oscorespls"``.
    outcomes, predictors : list of str
        Names of the outcome(s) and predictors.
    n_obs : int
        Rows used (rows with a missing value are left out).
    n_components : int
        Number of components used for coefficients, predictions, VIP, T2 and Q.
    max_components : int
        Largest number of components fitted and cross-validated.
    scale : bool
        Whether predictors were scaled to standard deviation 1 (outcomes are never scaled, as in R).
    cv : str
        The cross-validation scheme, such as ``"10-fold (random)"``, ``"leave-one-out"`` or ``"none"``.
    select : str
        Rule used to choose ``n_components``: ``"onesigma"``, ``"min"``, ``"randomization"`` or ``"given"``.
    ncomp_min, ncomp_onesigma, ncomp_randomization : dict or None
        For each outcome, the number of components at the cross-validation minimum, by the one-sigma rule
        and by the randomization test (``None`` without cross-validation).
    validation : DataFrame
        For each outcome and number of components (0 = the mean only): RMSEP on the fitted data, RMSEP by
        cross-validation (``CV`` and bias-adjusted ``adjCV``), its standard error, fitted R2 and Q2.
    explained : DataFrame
        Percentage of variance of X and of each outcome explained by each component and cumulatively.
    x_loadings, x_scores, y_loadings, projection : DataFrame
        R's ``loadings``, ``scores``, ``Yloadings`` and ``projection``.
    weights, y_scores : DataFrame or None
        R's ``loading.weights`` and ``Yscores`` (PLS only).
    x_means, x_scales, y_means : Series
        Means and scaling of the predictors (on their original scale) and means of the outcomes.
    vif : Series or None
        Variance inflation factor of each predictor (None when there are too few rows to compute it).
    condition_number : float
        Condition number of the predictors' correlation matrix (infinite when n <= p).
    """

    kind: str
    method: str
    outcomes: list[str]
    predictors: list[str]
    n_obs: int
    n_components: int
    max_components: int
    scale: bool
    cv: str
    select: str
    ncomp_min: dict[str, int] | None
    ncomp_onesigma: dict[str, int] | None
    ncomp_randomization: dict[str, int] | None
    randomization_pvalues: dict[str, pd.Series] | None
    validation: pd.DataFrame
    explained: pd.DataFrame
    x_loadings: pd.DataFrame
    x_scores: pd.DataFrame
    y_loadings: pd.DataFrame
    projection: pd.DataFrame
    weights: pd.DataFrame | None
    y_scores: pd.DataFrame | None
    x_means: pd.Series
    x_scales: pd.Series
    y_means: pd.Series
    vif: pd.Series | None
    condition_number: float
    formula: str | None = None
    dropped_rows: int = 0
    skipped_columns: list[str] = field(default_factory=list)
    seed: int | None = None
    cv_selected: int | None = None
    _B: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)), repr=False)
    _fit: Any = field(default=None, repr=False)
    _cvres: Any = field(default=None, repr=False)
    _X: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)
    _Y: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)
    _labels: pd.Index = field(default_factory=lambda: pd.Index([]), repr=False)
    _xsd: pd.Series | None = field(default=None, repr=False)

    # -- basics ----------------------------------------------------------------------------------
    @property
    def n_predictors(self) -> int:
        return len(self.predictors)

    def _k(self, n_components: int | None) -> int:
        if n_components is None:
            return self.n_components
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)):
            raise TypeError("n_components must be a whole number.")
        if not 1 <= int(n_components) <= self.max_components:
            raise ValueError(f"n_components must be between 1 and {self.max_components}; got {n_components}.")
        return int(n_components)

    def _outcome(self, outcome: str | None) -> int:
        if outcome is None:
            return 0
        if outcome not in self.outcomes:
            raise KeyError(f"No outcome {outcome!r}. Outcomes: {self.outcomes}.")
        return self.outcomes.index(outcome)

    @property
    def has_cv(self) -> bool:
        return self._cvres is not None

    # -- coefficients ----------------------------------------------------------------------------
    def coefficients(self, n_components: int | None = None, scale: str = "original") -> pd.DataFrame:
        """Regression coefficients with ``n_components`` components (default: the chosen number).

        ``scale`` is ``"original"`` (per unit of each predictor, with the intercept: use these to predict),
        ``"standardized"`` (per standard deviation of each predictor, outcome in its own units; what R's
        ``coef()`` gives with ``scale = TRUE``) or ``"beta"`` (per standard deviation of predictor and
        outcome, comparable across predictors and outcomes).
        """
        k = self._k(n_components)
        B = self._B[:, :, k - 1] / self.x_scales.to_numpy()[:, None]  # original units
        if scale == "original":
            icpt = self.y_means.to_numpy() - self.x_means.to_numpy() @ B
            return pd.DataFrame(
                np.vstack([icpt, B]), index=["(Intercept)", *self.predictors], columns=self.outcomes
            )
        assert self._xsd is not None  # noqa: S101
        Bs = B * self._xsd.to_numpy()[:, None]
        if scale == "standardized":
            return pd.DataFrame(Bs, index=self.predictors, columns=self.outcomes)
        if scale == "beta":
            ysd = self._Y.std(axis=0, ddof=1)
            return pd.DataFrame(Bs / ysd, index=self.predictors, columns=self.outcomes)
        raise ValueError("scale must be 'original', 'standardized' or 'beta'.")

    @property
    def intercept(self) -> pd.Series:
        """Intercept(s) with the chosen number of components."""
        return self.coefficients().loc["(Intercept)"]

    def coefficient_path(self, outcome: str | None = None, scale: str = "original") -> pd.DataFrame:
        """Coefficients (rows: predictors) for 1, 2, ... components (columns)."""
        j = self._outcome(outcome)
        cols = {
            f"{a} comps": self.coefficients(a, scale).iloc[:, j] for a in range(1, self.max_components + 1)
        }
        out = pd.DataFrame(cols)
        return out.drop(index="(Intercept)") if scale == "original" else out

    # -- fit and prediction ----------------------------------------------------------------------
    def _stat(self, column: str, n_components: int | None) -> pd.Series:
        k = self._k(n_components)
        v = self.validation
        rows = v[v["components"] == k].set_index("outcome")[column]
        return rows.reindex(self.outcomes).rename(column)

    def r2(self, n_components: int | None = None) -> pd.Series:
        """Fitted R2 of each outcome (on the data used to fit)."""
        return self._stat("r2_train", n_components)

    def q2(self, n_components: int | None = None) -> pd.Series:
        """Cross-validated R2 (Q2) of each outcome; NaN without cross-validation."""
        return self._stat("q2", n_components)

    def rmsep(self, n_components: int | None = None, estimate: str = "CV") -> pd.Series:
        """Root mean squared error of prediction: ``estimate`` is "train", "CV" or "adjCV"."""
        col = {"train": "rmsep_train", "CV": "rmsep_cv", "adjCV": "rmsep_adjcv"}.get(estimate)
        if col is None:
            raise ValueError("estimate must be 'train', 'CV' or 'adjCV'.")
        return self._stat(col, n_components)

    def fitted_values(self, n_components: int | None = None) -> pd.DataFrame:
        """Fitted values of each outcome."""
        k = self._k(n_components)
        return pd.DataFrame(self._fit.fitted[:, :, k - 1], index=self._labels, columns=self.outcomes)

    def residuals(self, n_components: int | None = None) -> pd.DataFrame:
        """Observed minus fitted values."""
        return pd.DataFrame(self._Y, index=self._labels, columns=self.outcomes) - self.fitted_values(
            n_components
        )

    def cv_predictions(self, n_components: int | None = None) -> pd.DataFrame:
        """Cross-validated predictions (each row predicted by a model fitted without it)."""
        if not self.has_cv:
            raise ValueError(
                "This model was fitted without cross-validation (cv=None). Refit with cv=10 or 'loo'."
            )
        k = self._k(n_components)
        return pd.DataFrame(self._cvres.pred[:, :, k - 1], index=self._labels, columns=self.outcomes)

    def predict(self, new_data: Any, n_components: int | None = None) -> pd.Series | pd.DataFrame:
        """Predict the outcome(s) for new rows (a DataFrame with the predictor columns, or an array).

        Returns a Series for one outcome and a DataFrame for several.
        """
        Xn = _new_x(new_data, self.predictors)
        coef = self.coefficients(n_components)
        pred = Xn @ coef.iloc[1:].to_numpy() + coef.iloc[0].to_numpy()
        idx = new_data.index if isinstance(new_data, pd.DataFrame) else None
        out = pd.DataFrame(pred, index=idx, columns=self.outcomes)
        return out.iloc[:, 0] if len(self.outcomes) == 1 else out

    def transform(self, new_data: Any, n_components: int | None = None) -> pd.DataFrame:
        """Component scores of new rows (R's ``predict(..., type = "scores")``)."""
        k = self._k(n_components)
        Xn = _new_x(new_data, self.predictors)
        Z = Xn / self.x_scales.to_numpy() - self._fit.Xmeans
        idx = new_data.index if isinstance(new_data, pd.DataFrame) else None
        return pd.DataFrame(
            Z @ self.projection.to_numpy()[:, :k], index=idx, columns=self.projection.columns[:k]
        )

    # -- VIP and outliers ------------------------------------------------------------------------
    def vip_scores(self, n_components: int | None = None) -> pd.Series:
        """Variable importance in projection (PLS only), over all outcomes together."""
        if self.weights is None:
            if self.method == "simpls":
                raise ValueError(
                    "VIP scores need the loading weights, which SIMPLS does not produce (as in R). Refit with "
                    "algorithm='kernel' (same coefficients for one outcome) or look at fit.coefficients(scale='beta')."
                )
            raise ValueError(
                "VIP scores are defined for PLS regression, not PCR. Use pm.pls_regression(...) or look at the "
                "standardized coefficients: fit.coefficients(scale='beta')."
            )
        k = self._k(n_components)
        v = core.vip(self._fit.weights, self._fit.Yloadings, self._fit.scores, k)
        return pd.Series(v, index=self.predictors, name="VIP")

    @property
    def vip(self) -> pd.Series | None:
        """VIP scores with the chosen number of components (None for PCR)."""
        return None if self.weights is None else self.vip_scores()

    def _outliers(self, n_components: int | None = None) -> _Outliers:
        k = self._k(n_components)
        T = self._fit.scores[:, :k]
        n = self.n_obs
        var = (T**2).sum(axis=0) / (n - 1)
        Z = self._X / self.x_scales.to_numpy() - self._fit.Xmeans
        E = Z - T @ self._fit.loadings[:, :k].T
        return _outliers(T, var, E, n, self._labels)

    def outliers(self, n_components: int | None = None) -> pd.DataFrame:
        """Hotelling T2 and Q residual of each row in the space of the components, with 99% flags."""
        return self._outliers(n_components).frame()

    def limits(self, n_components: int | None = None) -> dict[str, float]:
        """95% and 99% limits of T2 and Q."""
        o = self._outliers(n_components)
        return {"T2_95": o.t2_limit95, "T2_99": o.t2_limit99, "Q_95": o.q_limit95, "Q_99": o.q_limit99}

    def jackknife(self, n_components: int | None = None, level: float = 0.95) -> pd.DataFrame:
        """Approximate uncertainty of each coefficient from the cross-validation models (as ``pls::jack.test``).

        Each fold's model gives its own coefficients; their spread estimates the standard error
        (Martens & Martens, 2000). The t value is the coefficient divided by its standard error, with
        (folds - 1) degrees of freedom. Returns one row per predictor (and outcome): ``estimate`` and
        ``std_error`` on the original units, ``t``, ``df``, ``p_value`` and a ``level`` confidence interval.
        These p-values are approximate; they are most trustworthy with leave-one-out or many folds.
        """
        if not self.has_cv or self._cvres.coefficients is None:
            raise ValueError(
                "The jackknife needs the cross-validation models: refit with cv=10 or cv='loo' "
                "(it is not kept when there are very many predictors, folds and components)."
            )
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1, for example 0.95.")
        from scipy import stats

        k = self._k(n_components)
        sd_scaled = core.jackknife_sd(self._cvres.coefficients, k)  # on the scale X was fitted on
        est_scaled = self._B[:, :, k - 1]
        scales = self.x_scales.to_numpy()[:, None]
        df = len(self._cvres.segments) - 1
        t = est_scaled / sd_scaled
        crit = float(stats.t.ppf(0.5 + level / 2, df))
        rows = []
        for j, y in enumerate(self.outcomes):
            est = est_scaled[:, j] / scales[:, 0]
            se = sd_scaled[:, j] / scales[:, 0]
            for i, x in enumerate(self.predictors):
                rows.append(
                    {
                        "outcome": y,
                        "predictor": x,
                        "estimate": est[i],
                        "std_error": se[i],
                        "t": t[i, j],
                        "df": df,
                        "p_value": float(2 * stats.t.sf(abs(t[i, j]), df)),
                        "ci_low": est[i] - crit * se[i],
                        "ci_high": est[i] + crit * se[i],
                    }
                )
        out = pd.DataFrame(rows)
        if len(self.outcomes) == 1:
            return out.drop(columns="outcome").set_index("predictor")
        return out.set_index(["outcome", "predictor"])

    # -- checks ----------------------------------------------------------------------------------
    def _check_why(self) -> Result:
        n, p = self.n_obs, self.n_predictors
        vif = self.vif
        maxvif = float(vif.max()) if vif is not None else float("inf")
        cond = self.condition_number
        worst = str(vif.idxmax()) if vif is not None else ""
        how = (
            "A VIF (variance inflation factor) says how many times a coefficient's variance grows because the "
            "predictor overlaps with the others; above 10 is serious (Hair et al., 2019). The condition number "
            "summarises the overlap of all predictors at once; Belsley et al. (1980) treat values above 30 as "
            "serious. Here it is computed on the standardized predictors (the correlation matrix), which gives "
            "smaller values than Belsley's uncentred version, so read it as a rough guide.",
            "VIF (variance inflation factor) menunjukkan berapa kali varians sebuah koefisien membesar karena "
            "prediktornya tumpang tindih dengan prediktor lain; di atas 10 tergolong serius (Hair dkk., 2019). "
            "Condition number merangkum tumpang tindih semua prediktor sekaligus; Belsley dkk. (1980) menganggap "
            "nilai di atas 30 serius. Di sini nilainya dihitung dari prediktor yang distandarkan (matriks "
            "korelasi), yang hasilnya lebih kecil daripada versi Belsley tanpa pemusatan, jadi anggap sebagai "
            "panduan kasar.",
        )
        details = {"max_vif": maxvif, "condition_number": cond, "nobs": n, "n_predictors": p}
        test = (
            "Why components? Overlap between predictors",
            "Mengapa komponen? Tumpang tindih antarprediktor",
        )
        checks = (
            "Do the predictors overlap (multicollinearity) or outnumber the rows, so that ordinary regression "
            "would struggle?",
            "Apakah prediktor saling tumpang tindih (multikolinearitas) atau lebih banyak dari jumlah baris, sehingga "
            "regresi biasa akan kesulitan?",
        )
        if p == 1:
            return bi_result(
                key="comp_why",
                outcome="one_predictor",
                test=test,
                checks=checks,
                verdict=("There is only one predictor.", "Hanya ada satu prediktor."),
                meaning=(
                    "With one predictor there is nothing to combine: one component is just that predictor, and the "
                    "model equals ordinary regression.",
                    "Dengan satu prediktor tidak ada yang perlu digabungkan: satu komponen sama dengan prediktor itu, "
                    "dan modelnya sama dengan regresi biasa.",
                ),
                next_step=(
                    "Use ordinary regression instead: smf.ols('y ~ x', data=df).fit().",
                    "Gunakan regresi biasa saja: smf.ols('y ~ x', data=df).fit().",
                ),
                problem=None,
                statistic=1.0,
                statistic_name="p",
                details=details,
            )
        if n <= p + 1:
            verdict = (
                f"There are {p} predictors but only {n} rows, so ordinary regression cannot be estimated at all.",
                f"Ada {p} prediktor tetapi hanya {n} baris, jadi regresi biasa sama sekali tidak bisa diestimasi.",
            )
            meaning = (
                "This is exactly the situation PCR and PLS regression are made for: a few components replace the "
                "many predictors (Wold et al., 2001).",
                "Inilah situasi yang menjadi alasan PCR dan regresi PLS dibuat: beberapa komponen menggantikan banyak "
                "prediktor (Wold dkk., 2001).",
            )
            return bi_result(
                key="comp_why",
                outcome="wide",
                test=test,
                checks=checks,
                verdict=verdict,
                meaning=meaning,
                next_step=(
                    "Rely on cross-validation to judge the model, because with so few rows a good fit is easy and "
                    "proves little.",
                    "Andalkan validasi silang untuk menilai model, karena dengan baris sesedikit ini model yang pas "
                    "mudah didapat dan tidak banyak membuktikan.",
                ),
                problem=False,
                statistic=cond,
                statistic_name="kappa",
                how_to_read=how,
                details=details,
            )
        strong = maxvif > 10 or cond > 30
        moderate = maxvif > 5
        if strong or moderate:
            return bi_result(
                key="comp_why",
                outcome="collinear" if strong else "moderate",
                test=test,
                checks=checks,
                verdict=(
                    f"The predictors overlap: the largest VIF is {_f(maxvif, 1)} ({worst}) and the condition number "
                    f"is {_f(cond, 1)}.",
                    f"Prediktor saling tumpang tindih: VIF terbesar {_f(maxvif, 1)} ({worst}) dan condition number "
                    f"{_f(cond, 1)}.",
                ),
                meaning=(
                    (
                        "In ordinary regression the coefficients would be unstable and their signs could even flip. "
                        "Components combine the overlapping predictors, which is the reason to use this method "
                        "(Frank & Friedman, 1993)."
                        if strong
                        else "The overlap is moderate (VIF between 5 and 10). Components give more stable "
                        "coefficients, though ordinary regression may still be usable."
                    ),
                    (
                        "Pada regresi biasa koefisien akan tidak stabil dan tandanya bahkan bisa berbalik. Komponen "
                        "menggabungkan prediktor yang tumpang tindih, dan itulah alasan memakai metode ini (Frank & "
                        "Friedman, 1993)."
                        if strong
                        else "Tumpang tindihnya sedang (VIF antara 5 dan 10). Komponen memberi koefisien yang lebih "
                        "stabil, meski regresi biasa mungkin masih bisa dipakai."
                    ),
                ),
                next_step=(
                    "Report the VIFs or condition number as your reason for using components.",
                    "Laporkan VIF atau condition number sebagai alasan Anda memakai komponen.",
                ),
                problem=False,
                statistic=maxvif,
                statistic_name="VIF (max)",
                how_to_read=how,
                details=details,
            )
        return bi_result(
            key="comp_why",
            outcome="no_collinearity",
            test=test,
            checks=checks,
            verdict=(
                f"The predictors hardly overlap: the largest VIF is {_f(maxvif, 1)} and the condition number is "
                f"{_f(cond, 1)}, and there are more rows ({n}) than predictors ({p}).",
                f"Prediktor hampir tidak tumpang tindih: VIF terbesar {_f(maxvif, 1)} dan condition number "
                f"{_f(cond, 1)}, dan jumlah baris ({n}) lebih banyak dari prediktor ({p}).",
            ),
            meaning=(
                "Ordinary regression would work here and is easier to report: it gives a coefficient, standard "
                "error and p-value for every predictor. Components add little except some shrinkage.",
                "Regresi biasa bisa dipakai di sini dan lebih mudah dilaporkan: ia memberi koefisien, standard error "
                "dan p-value untuk setiap prediktor. Komponen tidak banyak menambah selain sedikit penyusutan.",
            ),
            next_step=(
                "Consider ordinary regression (smf.ols) and use pm.explain() on it; keep PCR/PLS only if prediction is "
                "your goal and cross-validation shows it predicts better.",
                "Pertimbangkan regresi biasa (smf.ols) dan gunakan pm.explain() padanya; pertahankan PCR/PLS hanya "
                "bila tujuan Anda prediksi dan validasi silang menunjukkan prediksinya lebih baik.",
            ),
            problem=None,
            statistic=maxvif,
            statistic_name="VIF (max)",
            how_to_read=how,
            details=details,
        )

    def _band(self, j: int) -> list[int]:
        """Numbers of components whose CV error is within one standard error of the minimum."""
        v = self.validation[self.validation["outcome"] == self.outcomes[j]]
        r = v["rmsep_cv"].to_numpy()
        se = v["rmsep_cv_se"].to_numpy()
        best = int(np.argmin(r))
        return [int(c) for c in v["components"].to_numpy()[(r - se) < r[best]]]

    def _check_ncomp(self) -> Result:
        k = self.n_components
        test = ("Number of components", "Jumlah komponen")
        checks = (
            "How many components predict best in cross-validation, and does the choice matter much?",
            "Berapa komponen yang memprediksi paling baik dalam validasi silang, dan apakah pilihannya berpengaruh "
            "besar?",
        )
        how = (
            "RMSEP (root mean squared error of prediction) is the typical size of a prediction error, in the "
            "outcome's units; lower is better. The one-sigma rule picks the fewest components whose error is "
            "within one standard error of the lowest (Hastie et al., 2009, Section 7.10), because a simpler "
            "model that predicts about as well is safer.",
            "RMSEP (root mean squared error of prediction) adalah ukuran khas kesalahan prediksi, dalam satuan "
            "outcome; makin kecil makin baik. Aturan one-sigma memilih komponen paling sedikit yang kesalahannya "
            "masih dalam satu standard error dari yang terendah (Hastie dkk., 2009, Bagian 7.10), karena model "
            "yang lebih sederhana dengan prediksi yang hampir sama baiknya lebih aman.",
        )
        if not self.has_cv:
            return bi_result(
                key="comp_ncomp",
                outcome="no_cv",
                test=test,
                checks=checks,
                verdict=(
                    f"{k} component(s) were set by you; no cross-validation was run.",
                    f"{k} komponen ditetapkan oleh Anda; validasi silang tidak dijalankan.",
                ),
                meaning=(
                    "Without cross-validation there is no evidence that this number of components predicts well, "
                    "and the fitted R2 always grows with more components.",
                    "Tanpa validasi silang tidak ada bukti bahwa jumlah komponen ini memprediksi dengan baik, dan R2 "
                    "fit selalu naik bila komponen ditambah.",
                ),
                next_step=(
                    "Refit with cv=10 (or cv='loo' for small data) and let the one-sigma rule choose.",
                    "Estimasi ulang dengan cv=10 (atau cv='loo' untuk data kecil) dan biarkan aturan one-sigma memilih.",
                ),
                problem=None,
                statistic=float(self.r2().min()),
                statistic_name="R2",
                how_to_read=how,
                details={"nobs": self.n_obs, "chosen": k},
            )
        assert self.ncomp_min is not None and self.ncomp_onesigma is not None  # noqa: S101
        mins = self.ncomp_min
        ones = self.ncomp_onesigma
        rand = self.ncomp_randomization or {}
        zero = self.cv_selected == 0
        parts_en, parts_id = [], []
        flat_any = False
        for j, y in enumerate(self.outcomes):
            band = self._band(j)
            flat = len(band) >= 3
            flat_any = flat_any or flat
            pre = f"{y}: " if len(self.outcomes) > 1 else ""
            r_en = f", randomization test {rand[y]}" if y in rand else ""
            r_id = f", uji randomisasi {rand[y]}" if y in rand else ""
            parts_en.append(
                f"{pre}{'lowest' if pre else 'Lowest'} CV error at {mins[y]} component(s), one-sigma rule {ones[y]}{r_en}"
                + (
                    f"; errors are within one standard error from {band[0]} to {band[-1]} components"
                    if flat
                    else ""
                )
            )
            parts_id.append(
                f"{pre}{'kesalahan' if pre else 'Kesalahan'} CV terendah pada {mins[y]} komponen, aturan one-sigma {ones[y]}{r_id}"
                + (
                    f"; kesalahannya berada dalam satu standard error dari {band[0]} sampai {band[-1]} komponen"
                    if flat
                    else ""
                )
            )
        rule_en = {
            "onesigma": "the one-sigma rule",
            "min": "the CV minimum",
            "randomization": "the randomization test",
            "given": "you",
        }[self.select]
        rule_id = {
            "onesigma": "aturan one-sigma",
            "min": "minimum CV",
            "randomization": "uji randomisasi",
            "given": "Anda",
        }[self.select]
        verdict = (
            f"Using {k} component(s), chosen by {rule_en} ({self.cv} cross-validation). "
            + "; ".join(parts_en)
            + ".",
            f"Memakai {k} komponen, dipilih oleh {rule_id} (validasi silang {self.cv}). "
            + "; ".join(parts_id)
            + ".",
        )
        differ = any(mins[y] != ones[y] for y in self.outcomes)
        if zero:
            meaning = (
                "No number of components predicts better than simply using the average of the outcome. The "
                "predictors, combined this way, do not help prediction in new data; one component was kept only so "
                "that the numbers can be shown.",
                "Tidak ada jumlah komponen yang memprediksi lebih baik daripada sekadar memakai rata-rata outcome. "
                "Prediktor, bila digabungkan dengan cara ini, tidak membantu prediksi pada data baru; satu komponen "
                "dipertahankan hanya agar angkanya bisa ditampilkan.",
            )
            step = (
                "Do not claim predictive power. Check the data, consider other predictors, and see the overfitting "
                "and Q2 checks.",
                "Jangan mengklaim kemampuan prediksi. Periksa data, pertimbangkan prediktor lain, dan lihat "
                "pemeriksaan overfitting dan Q2.",
            )
            problem: bool | None = True
        elif differ:
            meaning = (
                "The minimum and the one-sigma rule disagree. The extra components lower the CV error only a little, "
                "within its uncertainty, so the smaller model is usually preferred (Hastie et al., 2009, Section 7.10)."
                + (" The CV curve is flat over several numbers of components." if flat_any else ""),
                "Minimum dan aturan one-sigma tidak sepakat. Komponen tambahan hanya sedikit menurunkan kesalahan CV, "
                "masih dalam ketidakpastiannya, jadi model yang lebih kecil biasanya lebih dipilih (Hastie dkk., "
                "2009, Bagian 7.10)."
                + (" Kurva CV datar pada beberapa jumlah komponen." if flat_any else ""),
            )
            step = (
                "Report the number you use and the rule. Look at the curve: fit.plot('cv').",
                "Laporkan jumlah yang Anda pakai dan aturannya. Lihat kurvanya: fit.plot('cv').",
            )
            problem = None
        else:
            meaning = (
                "The CV minimum and the one-sigma rule agree, so the number of components is clear."
                + (
                    " The CV curve is flat near it, so a neighbouring number would predict about as well."
                    if flat_any
                    else ""
                ),
                "Minimum CV dan aturan one-sigma sepakat, jadi jumlah komponennya jelas."
                + (
                    " Kurva CV datar di sekitarnya, jadi jumlah di dekatnya akan memprediksi hampir sama baiknya."
                    if flat_any
                    else ""
                ),
            )
            step = (
                "Report it, with the CV curve (fit.plot('cv')).",
                "Laporkan, beserta kurva CV-nya (fit.plot('cv')).",
            )
            problem = False
        picks = {"onesigma": ones, "min": mins, "randomization": rand}.get(self.select, ones)
        zero_some = [y for y in self.outcomes if picks.get(y, 1) == 0] if not zero else []
        if zero_some:
            en_z, id_z = _names_text(zero_some)
            meaning = (
                meaning[0]
                + f" For {en_z}, the rule picks 0 components: no number of components predicts it clearly better "
                "than its average.",
                meaning[1]
                + f" Untuk {id_z}, aturan itu memilih 0 komponen: tidak ada jumlah komponen yang memprediksinya jelas "
                "lebih baik daripada rata-ratanya.",
            )
            if problem is False:
                problem = None
        return bi_result(
            key="comp_ncomp",
            outcome="zero" if zero else ("differ" if differ else "agree"),
            test=test,
            checks=checks,
            verdict=verdict,
            meaning=meaning,
            next_step=step,
            problem=problem,
            statistic=float(self.rmsep().max()),
            statistic_name="RMSEP (CV)",
            how_to_read=how,
            details={
                "chosen": k,
                "cv_min": dict(mins),
                "onesigma": dict(ones),
                "randomization": dict(rand),
                "flat": flat_any,
                "nobs": self.n_obs,
            },
        )

    def _check_q2(self) -> Result:
        test = ("Prediction quality (Q2)", "Kualitas prediksi (Q2)")
        checks = (
            "How well does the model predict rows it was not fitted on?",
            "Seberapa baik model memprediksi baris yang tidak dipakai untuk mengestimasinya?",
        )
        how = (
            "Q2 is R2 computed from cross-validated predictions: 1 is perfect, 0 is no better than the average, "
            "and below 0 is worse than the average. Eriksson et al. (2006) call Q2 above 0.5 good and above 0.9 "
            "excellent.",
            "Q2 adalah R2 yang dihitung dari prediksi validasi silang: 1 sempurna, 0 tidak lebih baik dari rata-rata, "
            "dan di bawah 0 lebih buruk dari rata-rata. Eriksson dkk. (2006) menyebut Q2 di atas 0,5 baik dan di atas "
            "0,9 sangat baik.",
        )
        if not self.has_cv:
            return bi_result(
                key="comp_q2",
                outcome="no_cv",
                test=test,
                checks=checks,
                verdict=(
                    "Not available: the model was fitted without cross-validation.",
                    "Tidak tersedia: model diestimasi tanpa validasi silang.",
                ),
                meaning=(
                    "The fitted R2 says how well the model describes these rows, not how well it predicts new ones.",
                    "R2 fit menunjukkan seberapa baik model menggambarkan baris-baris ini, bukan seberapa baik ia "
                    "memprediksi baris baru.",
                ),
                next_step=("Refit with cv=10 or cv='loo'.", "Estimasi ulang dengan cv=10 atau cv='loo'."),
                problem=None,
                statistic=float(self.r2().min()),
                statistic_name="R2",
                how_to_read=how,
                details={"nobs": self.n_obs},
            )
        q2 = self.q2()
        r2 = self.r2()
        rm = self.rmsep()
        worst = float(q2.min())
        many = len(self.outcomes) > 1
        txt_en = "; ".join(
            f"{y + ': ' if many else ''}Q2 = {_f(q2[y])}, RMSEP = {_f(rm[y])}" for y in self.outcomes
        )
        txt_id = txt_en
        if worst <= 0:
            problem: bool | None = True
            meaning = (
                "At least one outcome is predicted no better than by its average. The model describes these rows "
                f"(fitted R2 {_f(float(r2.min()))} or more) but does not carry over to new data.",
                "Setidaknya satu outcome tidak diprediksi lebih baik daripada oleh rata-ratanya. Model menggambarkan "
                f"baris-baris ini (R2 fit {_f(float(r2.min()))} atau lebih) tetapi tidak berlaku pada data baru.",
            )
            step = (
                "Do not use it for prediction. Check for outliers, try the other method (PCR or PLS) and other "
                "predictors, or collect more data.",
                "Jangan dipakai untuk prediksi. Periksa outlier, coba metode lain (PCR atau PLS) dan prediktor lain, "
                "atau tambah data.",
            )
        elif worst < 0.5:
            problem = None
            meaning = (
                "The model predicts better than the average, but modestly: below the 0.5 that Eriksson et al. (2006) "
                "call good.",
                "Model memprediksi lebih baik dari rata-rata, tetapi sedang saja: di bawah 0,5 yang disebut baik oleh "
                "Eriksson dkk. (2006).",
            )
            step = (
                "Report Q2 and RMSEP honestly, and avoid strong claims about prediction.",
                "Laporkan Q2 dan RMSEP apa adanya, dan hindari klaim prediksi yang kuat.",
            )
        else:
            problem = False
            meaning = (
                "The model predicts new rows well (Q2 of 0.5 or more; Eriksson et al., 2006).",
                "Model memprediksi baris baru dengan baik (Q2 0,5 atau lebih; Eriksson dkk., 2006).",
            )
            step = (
                "Report Q2 and RMSEP with the number of components and the cross-validation scheme.",
                "Laporkan Q2 dan RMSEP beserta jumlah komponen dan skema validasi silangnya.",
            )
        return bi_result(
            key="comp_q2",
            outcome="none" if worst <= 0 else ("modest" if worst < 0.5 else "good"),
            test=test,
            checks=checks,
            verdict=(
                f"With {self.n_components} component(s): {txt_en}.",
                f"Dengan {self.n_components} komponen: {txt_id}.",
            ),
            meaning=meaning,
            next_step=step,
            problem=problem,
            statistic=worst,
            statistic_name="Q2",
            how_to_read=how,
            details={"q2": q2.to_dict(), "r2": r2.to_dict(), "rmsep_cv": rm.to_dict(), "nobs": self.n_obs},
        )

    def _check_overfit(self) -> Result:
        n, p, k = self.n_obs, self.n_predictors, self.n_components
        r2 = self.r2()
        test = ("Overfitting", "Overfitting")
        checks = (
            "Does the model fit these rows much better than it predicts new ones?",
            "Apakah model jauh lebih pas pada baris-baris ini dibanding saat memprediksi baris baru?",
        )
        how = (
            "Overfitting means the model has learned noise in these rows. The gap between the fitted R2 and Q2 "
            "shows it; as a rule of thumb the gap should not exceed 0.2 to 0.3 (Eriksson et al., 2006).",
            "Overfitting berarti model ikut mempelajari noise pada baris-baris ini. Selisih antara R2 fit dan Q2 "
            "menunjukkannya; sebagai pedoman praktis selisihnya sebaiknya tidak lebih dari 0,2 sampai 0,3 (Eriksson "
            "dkk., 2006).",
        )
        wide = n <= p
        wide_en = (
            f" There are more predictors ({p}) than rows ({n}), so a close fit is easy to get."
            if wide
            else ""
        )
        wide_id = (
            f" Jumlah prediktor ({p}) melebihi jumlah baris ({n}), jadi model yang sangat pas mudah didapat."
            if wide
            else ""
        )
        if not self.has_cv:
            return bi_result(
                key="comp_overfit",
                outcome="no_cv",
                test=test,
                checks=checks,
                verdict=(
                    f"Cannot be judged without cross-validation (fitted R2 = {_f(float(r2.min()))}).{wide_en}",
                    f"Tidak bisa dinilai tanpa validasi silang (R2 fit = {_f(float(r2.min()))}).{wide_id}",
                ),
                meaning=(
                    "A high fitted R2 alone can come from overfitting.",
                    "R2 fit yang tinggi saja bisa berasal dari overfitting.",
                ),
                next_step=("Refit with cv=10 or cv='loo'.", "Estimasi ulang dengan cv=10 atau cv='loo'."),
                problem=None,
                statistic=float(r2.min()),
                statistic_name="R2",
                how_to_read=how,
                details={"nobs": n, "n_predictors": p},
            )
        q2 = self.q2()
        gap = (r2 - q2).max()
        y = str((r2 - q2).idxmax())
        pre_en = f" for {y}" if len(self.outcomes) > 1 else ""
        pre_id = f" untuk {y}" if len(self.outcomes) > 1 else ""
        problem: bool | None = True if gap > 0.3 else (None if gap > 0.2 else False)
        if problem is True:
            meaning = (
                "The model fits these rows clearly better than it predicts new ones: part of the fit is noise.",
                "Model jelas lebih pas pada baris-baris ini daripada saat memprediksi baris baru: sebagian kecocokannya "
                "adalah noise.",
            )
            step = (
                "Use fewer components (select='onesigma'), drop predictors that only add noise, or collect more data. "
                "Report Q2, not the fitted R2.",
                "Pakai lebih sedikit komponen (select='onesigma'), buang prediktor yang hanya menambah noise, atau tambah "
                "data. Laporkan Q2, bukan R2 fit.",
            )
        elif problem is None:
            meaning = (
                "The gap is in the grey zone of the 0.2 to 0.3 rule of thumb: some overfitting is possible.",
                "Selisihnya ada di zona abu-abu pedoman 0,2 sampai 0,3: mungkin ada sedikit overfitting.",
            )
            step = (
                "Prefer the smaller number of components if the CV curve allows it, and report Q2.",
                "Pilih jumlah komponen yang lebih kecil bila kurva CV memungkinkan, dan laporkan Q2.",
            )
        else:
            meaning = (
                "Fit and prediction agree, so there is no sign of overfitting.",
                "Kecocokan dan prediksi sejalan, jadi tidak ada tanda overfitting.",
            )
            step = ("Nothing to do.", "Tidak ada yang perlu dilakukan.")
        return bi_result(
            key="comp_overfit",
            outcome={True: "overfit", None: "borderline", False: "ok"}[problem],
            test=test,
            checks=checks,
            verdict=(
                f"Fitted R2 is {_f(float(r2[y]))} and Q2 is {_f(float(q2[y]))}{pre_en}: a gap of {_f(float(gap))} with "
                f"{k} component(s) and {n} rows.{wide_en}",
                f"R2 fit {_f(float(r2[y]))} dan Q2 {_f(float(q2[y]))}{pre_id}: selisih {_f(float(gap))} dengan {k} "
                f"komponen dan {n} baris.{wide_id}",
            ),
            meaning=meaning,
            next_step=step,
            problem=problem,
            statistic=float(gap),
            statistic_name="R2 - Q2",
            how_to_read=how,
            details={"gap": float(gap), "nobs": n, "n_predictors": p, "wide": wide},
        )

    def _check_pcr(self) -> Result:
        y = self._Y[:, 0] - self._Y[:, 0].mean()
        T = self._fit.scores
        cors = np.array([abs(np.corrcoef(T[:, a], y)[0, 1]) for a in range(T.shape[1])])
        k = self.n_components
        kept_min = float(cors[:k].min())
        later = [a for a in range(k, T.shape[1]) if cors[a] > kept_min and cors[a] >= 0.2]
        details = {"abs_cor_with_y": cors.tolist(), "later_strong": [a + 1 for a in later]}
        test = (
            "PCR components are built for X, not for the outcome",
            "Komponen PCR dibentuk untuk X, bukan outcome",
        )
        checks = (
            "Are the components that matter for the outcome among the first ones that PCR keeps?",
            "Apakah komponen yang penting bagi outcome termasuk komponen awal yang dipertahankan PCR?",
        )
        how = (
            "PCR orders components by how much of the predictors' variation they carry, not by how well they "
            "predict. A small component can still matter for the outcome (Jolliffe, 1982).",
            "PCR mengurutkan komponen menurut seberapa banyak variasi prediktor yang dibawanya, bukan menurut "
            "kemampuan prediksinya. Komponen kecil tetap bisa penting bagi outcome (Jolliffe, 1982).",
        )
        if later:
            names = ", ".join(f"Comp {a + 1} (|r| = {_f(cors[a], 2)})" for a in later[:4])
            return bi_result(
                key="pcr_interpret",
                outcome="later_matters",
                test=test,
                checks=checks,
                verdict=(
                    f"Some components after the {k} kept ones are more strongly related to {self.outcomes[0]} than a "
                    f"kept one: {names}.",
                    f"Beberapa komponen setelah {k} komponen terpilih lebih kuat berhubungan dengan {self.outcomes[0]} "
                    f"dibanding komponen terpilih: {names}.",
                ),
                meaning=(
                    "PCR's order has left out information useful for prediction, which is the known weakness of PCR "
                    "(Jolliffe, 1982). Cross-validation then needs more components to reach them.",
                    "Urutan PCR meninggalkan informasi yang berguna untuk prediksi; ini kelemahan PCR yang sudah dikenal "
                    "(Jolliffe, 1982). Validasi silang lalu butuh lebih banyak komponen untuk menjangkaunya.",
                ),
                next_step=(
                    "Compare with PLS regression (pm.pls_regression), whose components are built for the outcome, and "
                    "keep the one with the better Q2.",
                    "Bandingkan dengan regresi PLS (pm.pls_regression), yang komponennya dibentuk untuk outcome, dan "
                    "pertahankan yang Q2-nya lebih baik.",
                ),
                problem=None,
                statistic=float(cors[later].max()),
                statistic_name="|r| (max, left out)",
                how_to_read=how,
                details=details,
            )
        return bi_result(
            key="pcr_interpret",
            outcome="ok",
            test=test,
            checks=checks,
            verdict=(
                f"The components most related to {self.outcomes[0]} are among the {k} kept ones.",
                f"Komponen yang paling berhubungan dengan {self.outcomes[0]} termasuk dalam {k} komponen terpilih.",
            ),
            meaning=(
                "PCR's order (by variance of the predictors) did not leave useful components out here. Remember that "
                "each component is a mix of all predictors, so read the coefficients, not the components, to talk "
                "about single predictors.",
                "Urutan PCR (menurut varians prediktor) tidak meninggalkan komponen yang berguna di sini. Ingat bahwa "
                "setiap komponen adalah campuran semua prediktor, jadi bacalah koefisiennya, bukan komponennya, untuk "
                "membahas prediktor satu per satu.",
            ),
            next_step=("Nothing to do.", "Tidak ada yang perlu dilakukan."),
            problem=False,
            statistic=float(cors[:k].max()),
            statistic_name="|r| (max, kept)",
            how_to_read=how,
            details=details,
        )

    def _check_vip(self) -> Result:
        v = self.vip_scores()
        hi = v[v > 1].sort_values(ascending=False)
        lo = v[v < 1].sort_values()
        how = (
            "VIP (variable importance in projection) sums how much each predictor contributes to the components, "
            "weighted by how much of the outcome each component explains (Wold et al., 1993). The average of the "
            "squared VIPs is always 1, so VIP above 1 means more important than average; 1 is the usual cut-off "
            "(Chong & Jun, 2005; Mehmood et al., 2012).",
            "VIP (variable importance in projection) menjumlahkan sumbangan setiap prediktor pada komponen, dibobot "
            "oleh seberapa banyak outcome yang dijelaskan tiap komponen (Wold dkk., 1993). Rata-rata kuadrat VIP "
            "selalu 1, jadi VIP di atas 1 berarti lebih penting dari rata-rata; 1 adalah batas yang lazim (Chong & "
            "Jun, 2005; Mehmood dkk., 2012).",
        )
        en_hi, id_hi = _names_text([f"{i} ({_f(x, 3)})" for i, x in hi.items()])
        en_lo, id_lo = _names_text([f"{i} ({_f(x, 3)})" for i, x in lo.items()])
        return bi_result(
            key="pls_vip",
            outcome="some_low" if len(lo) else "all_high",
            test=("Importance of the predictors (VIP)", "Kepentingan prediktor (VIP)"),
            checks=(
                "Which predictors matter most for the components that predict the outcome?",
                "Prediktor mana yang paling penting bagi komponen yang memprediksi outcome?",
            ),
            verdict=(
                f"{len(hi)} of {len(v)} predictors have VIP above 1: {en_hi if len(hi) else 'none'}."
                + (f" Below 1: {en_lo}." if len(lo) else ""),
                f"{len(hi)} dari {len(v)} prediktor punya VIP di atas 1: {id_hi if len(hi) else 'tidak ada'}."
                + (f" Di bawah 1: {id_lo}." if len(lo) else ""),
            ),
            meaning=(
                "Predictors with VIP above 1 drive the prediction most. A low VIP does not prove a predictor is "
                "useless: it may matter for a component that explains little, or overlap with another predictor.",
                "Prediktor dengan VIP di atas 1 paling menentukan prediksi. VIP rendah tidak membuktikan prediktor "
                "itu tidak berguna: ia mungkin penting bagi komponen yang menjelaskan sedikit, atau tumpang tindih "
                "dengan prediktor lain.",
            ),
            next_step=(
                "Report the VIPs (fit.vip). Drop low-VIP predictors only for a stated reason, and then check that Q2 "
                "of the smaller model holds up in fresh cross-validation (Mehmood et al., 2012).",
                "Laporkan VIP (fit.vip). Buang prediktor ber-VIP rendah hanya dengan alasan yang jelas, lalu periksa "
                "bahwa Q2 model yang lebih kecil tetap baik dalam validasi silang yang baru (Mehmood dkk., 2012).",
            ),
            problem=None if len(lo) else False,
            statistic=float(v.max()),
            statistic_name="VIP (max)",
            how_to_read=how,
            details={"vip": v.to_dict(), "high": list(hi.index), "low": list(lo.index), "nobs": self.n_obs},
        )

    def _checks(self) -> list[Result]:
        out = [self._check_why(), self._check_ncomp(), self._check_q2(), self._check_overfit()]
        if self.kind == "pcr":
            out.append(self._check_pcr())
        elif self.weights is not None:
            out.append(self._check_vip())
        assert self._xsd is not None  # noqa: S101
        out.append(
            _scaling_check(
                "comp_scaling", self.scale, self._xsd, ("building the components", "membentuk komponen")
            )
        )
        out.append(
            _outlier_check(
                self._outliers(),
                "comp_outliers",
                self.n_components,
                ("Plot them with fit.plot('outliers').", "Gambarkan dengan fit.plot('outliers')."),
            )
        )
        return out

    # -- reading ---------------------------------------------------------------------------------
    def _sections(self, alpha: float = 0.05) -> list[Section]:
        k = self.n_components
        secs: list[Section] = []
        ys_en, ys_id = _names_text(self.outcomes)
        xs_en, xs_id = _names_text(self.predictors)
        alg = {
            "svdpc": (
                "singular value decomposition, as R's pls::pcr",
                "dekomposisi nilai singular, seperti pls::pcr di R",
            ),
            "kernelpls": (
                "the kernel algorithm, as R's pls::plsr",
                "algoritma kernel, seperti pls::plsr di R",
            ),
            "oscorespls": (
                "NIPALS with orthogonal scores, as R's plsr(method = 'oscorespls')",
                "NIPALS dengan skor ortogonal, seperti plsr(method = 'oscorespls') di R",
            ),
            "simpls": (
                "SIMPLS (de Jong, 1993), as R's plsr(method = 'simpls')",
                "SIMPLS (de Jong, 1993), seperti plsr(method = 'simpls') di R",
            ),
        }[self.method]
        lines: list[Text | Msg] = [
            (
                f"{'Outcomes' if len(self.outcomes) > 1 else 'Outcome'}: {ys_en}. {self.n_predictors} predictor(s): "
                f"{xs_en}. {self.n_obs} rows.",
                f"Outcome: {ys_id}. {self.n_predictors} prediktor: {xs_id}. {self.n_obs} baris.",
            ),
            (
                (
                    "Predictors were scaled to standard deviation 1; "
                    if self.scale
                    else "Predictors were centred but not scaled; "
                )
                + f"fitted with {alg[0]}.",
                (
                    "Prediktor diskalakan ke simpangan baku 1; "
                    if self.scale
                    else "Prediktor dipusatkan tetapi tidak diskalakan; "
                )
                + f"diestimasi dengan {alg[1]}.",
            ),
            (
                f"Cross-validation: {self.cv}."
                + (
                    " The folds are random and no seed was set, so the numbers can change slightly each run; pass seed=... to repeat them."
                    if self.cv.endswith("(random)") and self.seed is None
                    else ""
                ),
                f"Validasi silang: {self.cv}."
                + (
                    " Pembagiannya acak dan seed tidak ditetapkan, jadi angkanya bisa sedikit berubah setiap kali dijalankan; berikan seed=... agar bisa diulang."
                    if self.cv.endswith("(random)") and self.seed is None
                    else ""
                ),
            ),
        ]
        if self.dropped_rows:
            lines.append(
                (
                    f"{self.dropped_rows} row(s) with a missing value were left out.",
                    f"{self.dropped_rows} baris dengan nilai kosong tidak diikutkan.",
                )
            )
        if self.skipped_columns:
            lines.append(
                (
                    f"Non-numeric column(s) left out: {', '.join(self.skipped_columns)}.",
                    f"Kolom bukan angka yang tidak diikutkan: {', '.join(self.skipped_columns)}.",
                )
            )
        secs.append(Section(title=("The model", "Model"), lines=lines))
        if self.has_cv:
            v = self.validation
            lines = []
            for y in self.outcomes:
                sub = v[v["outcome"] == y]
                pre = f"{y}: " if len(self.outcomes) > 1 else ""
                r0 = float(sub["rmsep_cv"].iloc[0])
                rk = float(sub[sub["components"] == k]["rmsep_cv"].iloc[0])
                lines.append(
                    (
                        f"{pre}{'p' if pre else 'P'}redicting with the average alone gives a CV error (RMSEP) of "
                        f"{_f(r0)}; with {k} component(s) it is {_f(rk)}.",
                        f"{pre}{'m' if pre else 'M'}emprediksi dengan rata-rata saja memberi kesalahan CV (RMSEP) "
                        f"{_f(r0)}; dengan {k} komponen menjadi {_f(rk)}.",
                    )
                )
            tab = v[["outcome", "components", "rmsep_cv", "rmsep_cv_se", "rmsep_adjcv", "r2_train", "q2"]]
            if len(self.outcomes) == 1:
                tab = tab.drop(columns="outcome")
            secs.append(
                Section(
                    title=(
                        "How many components (cross-validation)",
                        "Berapa banyak komponen (validasi silang)",
                    ),
                    lines=lines,
                    table=tab.set_index(
                        "components" if len(self.outcomes) == 1 else ["outcome", "components"]
                    ),
                    table_id_columns={"rmsep_cv_se": "SE rmsep_cv", "r2_train": "R2 fit", "q2": "Q2"},
                    digits=4,
                )
            )
        ex = self.explained.iloc[:k]
        r2 = self.r2()
        lines = [
            (
                f"The {k} component(s) carry {_f(float(ex['X cumulative %'].iloc[-1]), 1)}% of the variation of the "
                f"predictors and explain {', '.join(f'{_f(100 * float(r2[y]), 1)}% of {y}' for y in self.outcomes)} "
                "(fitted R2).",
                f"{k} komponen membawa {_f(float(ex['X cumulative %'].iloc[-1]), 1)}% variasi prediktor dan menjelaskan "
                f"{', '.join(f'{_f(100 * float(r2[y]), 1)}% dari {y}' for y in self.outcomes)} (R2 fit).",
            )
        ]
        if self.has_cv:
            q2 = self.q2()
            lines.append(
                (
                    "Cross-validated Q2: "
                    + ", ".join(f"{y} {_f(float(q2[y]))}" for y in self.outcomes)
                    + ".",
                    "Q2 validasi silang: "
                    + ", ".join(f"{y} {_f(float(q2[y]))}" for y in self.outcomes)
                    + ".",
                )
            )
        secs.append(
            Section(
                title=(
                    "How much each component explains (%)",
                    "Seberapa banyak yang dijelaskan tiap komponen (%)",
                ),
                lines=lines,
                table=self.explained.iloc[: min(self.max_components, max(k + 2, 5))],
                table_id_columns={
                    "X %": "% X",
                    "X cumulative %": "% kumulatif X",
                    **{f"{y} %": f"% {y}" for y in self.outcomes},
                    **{f"{y} cumulative %": f"% kumulatif {y}" for y in self.outcomes},
                },
                digits=2,
            )
        )
        coef = self.coefficients()
        beta = self.coefficients(scale="beta")
        lines = []
        for y in self.outcomes:
            b = beta[y]
            pre = f"{y}: " if len(self.outcomes) > 1 else ""
            lines.append(
                (
                    f"{pre}largest effects (beta: change in standard deviations of the outcome for one standard "
                    f"deviation of the predictor): {_top(b, 3)}.",
                    f"{pre}pengaruh terbesar (beta: perubahan outcome dalam simpangan baku untuk kenaikan satu "
                    f"simpangan baku prediktor): {_top(b, 3)}.",
                )
            )
        lines.append(
            (
                "Coefficients are on the original units, so they can be used to predict: change in the outcome for a "
                "one-unit rise in the predictor, others held equal. PCR and PLS give no exact standard errors or "
                "p-values; judge the model by cross-validation.",
                "Koefisien dalam satuan asli, jadi bisa dipakai untuk memprediksi: perubahan outcome bila prediktor naik "
                "satu satuan, prediktor lain tetap. PCR dan PLS tidak memberi standard error atau p-value yang eksak; "
                "nilailah model dengan validasi silang.",
            )
        )
        tab = coef.copy()
        jk = None
        if self.has_cv and self._cvres.coefficients is not None:
            jk = self.jackknife()
            sig = jk[jk["p_value"] < alpha]
            names = [f"{i[1]} ({i[0]})" if isinstance(i, tuple) else str(i) for i in sig.index]
            en_n, id_n = _names_text(names)
            lines.append(
                (
                    f"Jackknife check (Martens & Martens, 2000): the coefficient changes from fold to fold of the "
                    f"cross-validation, and that spread gives an approximate standard error. {len(sig)} of {len(jk)} "
                    f"coefficients are clearly different from zero (p < {alpha:g})"
                    + (f": {en_n}." if len(sig) else ".")
                    + " Treat these p-values as a rough guide, not as proof.",
                    f"Pemeriksaan jackknife (Martens & Martens, 2000): koefisien berubah dari satu bagian validasi "
                    f"silang ke bagian lain, dan sebaran itu memberi perkiraan standard error. {len(sig)} dari "
                    f"{len(jk)} koefisien jelas berbeda dari nol (p < {alpha:g})"
                    + (f": {id_n}." if len(sig) else ".")
                    + " Anggap p-value ini sebagai panduan kasar, bukan bukti.",
                )
            )
        if len(self.outcomes) == 1:
            tab.columns = ["coefficient"]
            tab["beta"] = np.r_[np.nan, beta.iloc[:, 0].to_numpy()]
            if jk is not None:
                tab["std_error"] = np.r_[np.nan, jk["std_error"].to_numpy()]
                tab["p_value"] = np.r_[np.nan, jk["p_value"].to_numpy()]
        if len(tab) > 21:
            order = beta.iloc[:, 0].abs().sort_values(ascending=False).index[:15]
            tab = tab.loc[["(Intercept)", *order]]
            lines.append(
                (
                    f"Only the 15 predictors with the largest standardized effects are shown; fit.coefficients() has all {self.n_predictors}.",
                    f"Hanya 15 prediktor dengan pengaruh terstandar terbesar yang ditampilkan; fit.coefficients() memuat semua {self.n_predictors}.",
                )
            )
        secs.append(
            Section(
                title=(f"Coefficients with {k} component(s)", f"Koefisien dengan {k} komponen"),
                lines=lines,
                table=tab,
                table_id_columns={"coefficient": "koefisien", "p_value": "p-value"},
                digits=4,
            )
        )
        if self.weights is not None:
            v = self.vip_scores().sort_values(ascending=False)
            secs.append(
                Section(
                    title=("Which predictors matter most (VIP)", "Prediktor yang paling penting (VIP)"),
                    lines=[
                        (
                            f"{int((v > 1).sum())} of {len(v)} predictors have VIP above 1 (more important than average).",
                            f"{int((v > 1).sum())} dari {len(v)} prediktor punya VIP di atas 1 (lebih penting dari rata-rata).",
                        )
                    ],
                    table=v.head(15).to_frame(),
                )
            )
        o = self.outliers().sort_values("T2", ascending=False).head(5)
        lim = self.limits()
        secs.append(
            Section(
                title=("Rows that stand out", "Baris yang menonjol"),
                lines=[
                    (
                        f"Highest T2: {', '.join(map(str, o.index))}. 99% limits: T2 {_f(lim['T2_99'], 2)}, Q {_f(lim['Q_99'], 3)}.",
                        f"T2 tertinggi: {', '.join(map(str, o.index))}. Batas 99%: T2 {_f(lim['T2_99'], 2)}, Q {_f(lim['Q_99'], 3)}.",
                    )
                ],
                table=o[["T2", "Q"]],
            )
        )
        return secs

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        check_alpha(alpha)
        name = _KIND_NAME[self.kind]
        tables = {
            "validation": self.validation,
            "explained": self.explained,
            "coefficients": self.coefficients(),
            "coefficients_standardized": self.coefficients(scale="standardized"),
            "x_loadings": self.x_loadings,
            "x_scores": self.x_scores,
            "y_loadings": self.y_loadings,
            "outliers": self.outliers(),
        }
        if self.weights is not None:
            tables["weights"] = self.weights
            tables["vip"] = self.vip_scores().to_frame()
        return MethodReport(
            title=f"Checks for the {name[0].split(' (')[0].lower()}",
            title_id=f"Pemeriksaan {name[1].split(' (')[0].lower()}",
            results=self._checks() if checks else [],
            method=name,
            about=_ABOUT[self.kind],
            sections=self._sections(alpha),
            tables=tables,
            fitted=self,
        )

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full reading as a :class:`MethodReport` (same as ``pm.explain(fit)``)."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading and every check explained, in English (``"en"``) or Bahasa Indonesia (``"id"``)."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph for a thesis, in English or Bahasa Indonesia."""
        name = _KIND_NAME[self.kind]
        k = self.n_components
        r2 = self.r2()
        sc = (
            (
                "after scaling each predictor to unit variance",
                "setelah setiap prediktor diskalakan ke varians satu",
            )
            if self.scale
            else ("on centred predictors", "pada prediktor yang dipusatkan")
        )
        ys = ", ".join(self.outcomes)
        en = f"{name[0]} was used to predict {ys} from {self.n_predictors} predictors (n = {self.n_obs}) {sc[0]}. "
        idn = f"{name[1][0].upper() + name[1][1:]} digunakan untuk memprediksi {ys} dari {self.n_predictors} prediktor (n = {self.n_obs}) {sc[1]}. "
        if self.has_cv:
            rule = {
                "onesigma": ("the one-sigma rule", "aturan one-sigma"),
                "min": ("the lowest cross-validated error", "kesalahan validasi silang terendah"),
                "randomization": (
                    "a randomization test (van der Voet, 1994)",
                    "uji randomisasi (van der Voet, 1994)",
                ),
                "given": ("the researcher", "peneliti"),
            }[self.select]
            q2 = self.q2()
            rm = self.rmsep()
            en += (
                f"The number of components was chosen by {rule[0]} with {self.cv} cross-validation: {k} component(s), "
                + "; ".join(
                    f"R2 = {_f(float(r2[y]))}, Q2 = {_f(float(q2[y]))}, RMSEP = {_f(float(rm[y]))} for {y}"
                    for y in self.outcomes
                )
                + "."
            )
            idn += (
                f"Jumlah komponen dipilih dengan {rule[1]} melalui validasi silang {self.cv}: {k} komponen, "
                + "; ".join(
                    f"R2 = {_f(float(r2[y]))}, Q2 = {_f(float(q2[y]))}, RMSEP = {_f(float(rm[y]))} untuk {y}"
                    for y in self.outcomes
                )
                + "."
            )
        else:
            en += (
                f"{k} component(s) were used; "
                + "; ".join(f"R2 = {_f(float(r2[y]))} for {y}" for y in self.outcomes)
                + "."
            )
            idn += (
                f"Digunakan {k} komponen; "
                + "; ".join(f"R2 = {_f(float(r2[y]))} untuk {y}" for y in self.outcomes)
                + "."
            )
        return pick((en, idn), language)

    # -- plots -----------------------------------------------------------------------------------
    def plot(
        self,
        kind: str = "cv",
        outcome: str | None = None,
        components: tuple[int, int] = (1, 2),
        ax: Any = None,
    ) -> Any:
        """Draw a standard plot and return the matplotlib Axes.

        ``kind``: ``"cv"`` (RMSEP by number of components with one-standard-error bars), ``"predicted"``
        (observed against fitted and cross-validated predictions), ``"coefficients"``, ``"vip"`` (PLS only),
        ``"variance"`` (explained variance of X and the outcome), ``"scores"``, ``"loadings"`` or
        ``"outliers"`` (T2 against Q).
        """
        kinds = {"cv", "predicted", "coefficients", "vip", "variance", "scores", "loadings", "outliers"}
        if kind not in kinds:
            raise ValueError(f"kind must be one of {sorted(kinds)}.")
        j = self._outcome(outcome)
        y = self.outcomes[j]
        if kind == "cv" and not self.has_cv:
            raise ValueError("No cross-validation to plot: refit with cv=10 or cv='loo'.")
        if kind == "vip" and self.weights is None:
            raise ValueError(
                "VIP scores are defined for PLS regression with loading weights (not PCR or SIMPLS); try "
                "kind='coefficients'."
            )
        a, b2 = (c - 1 for c in components)
        if kind in {"scores", "loadings"} and not (min(a, b2) >= 0 and max(a, b2) < self.max_components):
            raise ValueError(f"components must be between 1 and {self.max_components}.")
        plt = _plt()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4.5))
        if kind == "cv":
            v = self.validation[self.validation["outcome"] == y]
            ax.errorbar(
                v["components"],
                v["rmsep_cv"],
                yerr=v["rmsep_cv_se"],
                fmt="o-",
                color="#1f4e79",
                capsize=3,
                label="CV",
            )
            ax.plot(v["components"], v["rmsep_train"], "s--", color="#9ca3af", label="fitted (train)")
            ax.axvline(
                self.n_components, color="#b45309", ls="--", lw=1, label=f"chosen: {self.n_components}"
            )
            ax.set_xlabel("Number of components")
            ax.set_ylabel(f"RMSEP of {y}")
            ax.set_title("Cross-validated prediction error")
            ax.legend(frameon=False)
        elif kind == "predicted":
            obs = self._Y[:, j]
            ax.scatter(obs, self.fitted_values().iloc[:, j], s=16, color="#9ca3af", label="fitted")
            if self.has_cv:
                ax.scatter(
                    obs, self.cv_predictions().iloc[:, j], s=16, color="#1f4e79", label="cross-validated"
                )
            lo, hi = float(np.min(obs)), float(np.max(obs))
            ax.plot([lo, hi], [lo, hi], color="#b45309", lw=1)
            ax.set_xlabel(f"Observed {y}")
            ax.set_ylabel(f"Predicted {y}")
            ax.set_title(f"Predicted vs observed ({self.n_components} components)")
            ax.legend(frameon=False)
        elif kind == "coefficients":
            b = self.coefficients(scale="beta").iloc[:, j]
            if len(b) > 30:
                ax.plot(np.arange(1, len(b) + 1), b.to_numpy(), color="#1f4e79")
                ax.set_xlabel("Predictor number")
            else:
                ax.barh(b.index[::-1], b.to_numpy()[::-1], color="#1f4e79")
            ax.axvline(0, color="grey", lw=0.5) if len(b) <= 30 else ax.axhline(0, color="grey", lw=0.5)
            ax.set_title(f"Standardized coefficients ({self.n_components} components)")
        elif kind == "vip":
            v = self.vip_scores()
            if len(v) > 30:
                ax.plot(np.arange(1, len(v) + 1), v.to_numpy(), color="#1f4e79")
                ax.axhline(1, color="#b45309", ls="--", lw=1)
                ax.set_xlabel("Predictor number")
            else:
                s = v.sort_values()
                ax.barh(
                    s.index, s.to_numpy(), color=["#1f4e79" if x > 1 else "#9ca3af" for x in s.to_numpy()]
                )
                ax.axvline(1, color="#b45309", ls="--", lw=1)
            ax.set_title("Variable importance in projection (VIP)")
        elif kind == "variance":
            ex = self.explained
            x = np.arange(1, len(ex) + 1)
            ax.plot(x, ex["X cumulative %"], "o-", color="#1f4e79", label="X")
            ax.plot(x, ex[f"{y} cumulative %"], "s-", color="#b45309", label=y)
            ax.set_xlabel("Number of components")
            ax.set_ylabel("Cumulative % explained")
            ax.set_title("Explained variance")
            ax.legend(frameon=False)
        elif kind in {"scores", "loadings"}:
            M = (self.x_scores if kind == "scores" else self.x_loadings).to_numpy()
            names = self.x_scores.index if kind == "scores" else self.predictors
            ax.scatter(M[:, a], M[:, b2], s=14, color="#1f4e79")
            if len(names) <= 60:
                for nm, x0, y0 in zip(names, M[:, a], M[:, b2], strict=False):
                    ax.annotate(str(nm), (x0, y0), fontsize=7)
            ax.axhline(0, color="grey", lw=0.5)
            ax.axvline(0, color="grey", lw=0.5)
            ax.set_xlabel(f"Comp {a + 1}")
            ax.set_ylabel(f"Comp {b2 + 1}")
            ax.set_title("X scores" if kind == "scores" else "X loadings")
        else:
            _outlier_plot(ax, self.outliers(), self.limits())
        return ax


@dataclass
class PCRResult(ComponentRegressionResult):
    """A fitted principal component regression (see :func:`pcr`)."""


@dataclass
class PLSRegressionResult(ComponentRegressionResult):
    """A fitted PLS regression (see :func:`pls_regression`)."""


def _segments(
    cv: Any, n: int, segments: str, rng: np.random.Generator
) -> tuple[list[np.ndarray] | None, str]:
    if (
        cv is None
        or cv is False
        or (isinstance(cv, (int, np.integer)) and not isinstance(cv, bool) and cv == 0)
    ):
        return None, "none"
    if isinstance(cv, str):
        if cv.lower() != "loo":
            raise ValueError(
                "cv must be a number of folds (like 10), 'loo' (leave-one-out), fold labels, or None."
            )
        return [np.array([i]) for i in range(n)], "leave-one-out"
    if isinstance(cv, (int, np.integer)) and not isinstance(cv, bool):
        k = int(cv)
        if k < 2 or k > n:
            raise ValueError(f"cv must be between 2 and {n} folds here (or 'loo'); got {k}.")
        if k == n:
            return [np.array([i]) for i in range(n)], "leave-one-out"
        if segments not in {"random", "consecutive", "interleaved"}:
            raise ValueError("segments must be 'random', 'consecutive' or 'interleaved'.")
        return core.cv_segments(n, k, segments, rng), f"{k}-fold ({segments})"
    labels = np.asarray(cv)
    if labels.ndim != 1 or labels.size != n:
        raise ValueError(f"Fold labels must have one value per complete row ({n}); got {labels.size}.")
    groups = [np.nonzero(labels == g)[0] for g in pd.unique(labels)]
    if len(groups) < 2:
        raise ValueError("Fold labels must contain at least 2 different folds.")
    return groups, f"{len(groups)} user-defined folds"


def _fit_regression(
    kind: str,
    formula_or_y: Any,
    data: Any,
    X: Any,
    *,
    n_components: int | None,
    scale: bool,
    cv: Any,
    seed: int | None,
    segments: str,
    select: str,
    algorithm: str,
    max_components: int | None,
    labels: Any,
    nperm: int,
    randomization_alpha: float,
) -> ComponentRegressionResult:
    if select not in {"onesigma", "min", "randomization"}:
        raise ValueError("select must be 'onesigma' (default), 'min' or 'randomization'.")
    if kind == "pcr":
        method = "svdpc"
    else:
        if algorithm not in {"kernel", "nipals", "simpls"}:
            raise ValueError(
                "algorithm must be 'kernel' (R's kernelpls, the default), 'nipals' (R's oscorespls) or 'simpls'."
            )
        method = {"kernel": "kernelpls", "nipals": "oscorespls", "simpls": "simpls"}[algorithm]
    if not 0 < randomization_alpha < 1:
        raise ValueError("randomization_alpha must be between 0 and 1, for example 0.01.")
    if int(nperm) < 1:
        raise ValueError("nperm must be a positive whole number, for example 999.")
    Xdf, Ydf, lab, info = _prepare_xy(formula_or_y, data, X, labels)
    n, p = Xdf.shape

    limit = min(n - 1, p)
    for nm, val in (("n_components", n_components), ("max_components", max_components)):
        if val is not None and (
            isinstance(val, bool) or not isinstance(val, (int, np.integer)) or not 1 <= val <= limit
        ):
            raise ValueError(
                f"{nm} must be a whole number between 1 and {limit} (the smaller of rows - 1 and predictors); got {val!r}."
            )
    A = min(limit, 30) if max_components is None else int(max_components)
    if n_components is not None:
        A = max(A, int(n_components))
    Xa = Xdf.to_numpy(dtype=float)
    Ya = Ydf.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    segs, cvdesc = _segments(cv, n, segments, rng)
    cvres = None
    if segs is not None:
        keep = p * Ya.shape[1] * A * len(segs) <= 20_000_000
        cvres = core.mvr_cv(Xa, Ya, A, method=method, scale=scale, segments=segs, keep_coefficients=keep)
        if n_components is not None and n_components > cvres.ncomp:
            raise ValueError(
                f"With this cross-validation at most {cvres.ncomp} components can be checked (each training part "
                f"needs more rows than components). Use n_components <= {cvres.ncomp}, cv='loo', or cv=None."
            )
        A = cvres.ncomp
    elif n_components is None:
        raise ValueError(
            "Without cross-validation (cv=None) the number of components cannot be chosen from the data: give "
            "n_components=..., or use cv=10 or cv='loo'."
        )
    xsd = np.sqrt(((Xa - Xa.mean(axis=0)) ** 2).sum(axis=0) / (n - 1))
    scales = xsd if scale else np.ones(p)
    fit = core.FITTERS[method](Xa / scales, Ya, A)
    # validation table
    ss = ((Ya - Ya.mean(axis=0)) ** 2).sum(axis=0)
    sse = (fit.residuals**2).sum(axis=0)  # (m, A)
    rows = []
    sel_min: dict[str, int] | None = None
    sel_one: dict[str, int] | None = None
    sel_rand: dict[str, int] | None = None
    pvals: dict[str, pd.Series] | None = None
    if cvres is not None:
        sel_min, sel_one, sel_rand, pvals = {}, {}, {}, {}
    for j, y in enumerate(Ydf.columns):
        sse_j = np.concatenate([[ss[j]], sse[j]])
        r_train = np.sqrt(sse_j / n)
        if cvres is not None:
            press = np.concatenate([[cvres.PRESS0[j]], cvres.PRESS[j]])
            r_cv = np.sqrt(press / n)
            adj = np.concatenate([[r_cv[0] ** 2], r_cv[1:] ** 2 + r_train[1:] ** 2 - cvres.adj[j]])
            r_adj = np.sqrt(np.maximum(adj, 0.0))
            q2 = 1 - press / ss[j]
            one, best, se = core.select_onesigma(Ya[:, j], cvres.pred[:, j, :], r_cv)
            rsel, pv = core.select_randomization(
                Ya[:, j], cvres.pred[:, j, :], r_cv, nperm=int(nperm), alpha=randomization_alpha, rng=rng
            )
            assert sel_min is not None and sel_one is not None and sel_rand is not None and pvals is not None  # noqa: S101
            sel_min[y], sel_one[y], sel_rand[y] = best, one, rsel
            pvals[y] = pd.Series(pv, index=pd.RangeIndex(len(pv), name="components"), name="p_value")
        else:
            r_cv = r_adj = q2 = se = np.full(A + 1, np.nan)
        for a in range(A + 1):
            rows.append(
                {
                    "outcome": y,
                    "components": a,
                    "rmsep_train": r_train[a],
                    "rmsep_cv": r_cv[a],
                    "rmsep_adjcv": r_adj[a],
                    "rmsep_cv_se": se[a],
                    "r2_train": 1 - sse_j[a] / ss[j],
                    "q2": q2[a],
                }
            )
    validation = pd.DataFrame(rows)
    cv_selected: int | None = None
    if n_components is not None:
        k, rule = int(n_components), "given"
    else:
        assert sel_min is not None and sel_one is not None and sel_rand is not None  # noqa: S101
        pick_map = {"onesigma": sel_one, "min": sel_min, "randomization": sel_rand}[select]
        cv_selected = max(pick_map.values())
        k, rule = max(1, cv_selected), select
    comps = [f"Comp {a + 1}" for a in range(A)]
    xvar = 100 * fit.Xvar / fit.Xtotvar
    explained = pd.DataFrame({"X %": xvar, "X cumulative %": np.cumsum(xvar)}, index=comps)
    for j, y in enumerate(Ydf.columns):
        cum = 100 * (1 - sse[j] / ss[j])
        explained[f"{y} %"] = np.diff(np.concatenate([[0.0], cum]))
        explained[f"{y} cumulative %"] = cum
    cls = PCRResult if kind == "pcr" else PLSRegressionResult
    vif = core.vifs(Xa)
    return cls(
        kind=kind,
        method=method,
        outcomes=list(Ydf.columns),
        predictors=list(Xdf.columns),
        n_obs=n,
        n_components=k,
        max_components=A,
        scale=scale,
        cv=cvdesc,
        select=rule,
        ncomp_min=sel_min,
        ncomp_onesigma=sel_one,
        ncomp_randomization=sel_rand,
        randomization_pvalues=pvals,
        validation=validation,
        explained=explained,
        x_loadings=pd.DataFrame(fit.loadings, index=Xdf.columns, columns=comps),
        x_scores=pd.DataFrame(fit.scores, index=lab, columns=comps),
        y_loadings=pd.DataFrame(fit.Yloadings, index=Ydf.columns, columns=comps),
        projection=pd.DataFrame(fit.projection, index=Xdf.columns, columns=comps),
        weights=None if fit.weights is None else pd.DataFrame(fit.weights, index=Xdf.columns, columns=comps),
        y_scores=None if fit.Yscores is None else pd.DataFrame(fit.Yscores, index=lab, columns=comps),
        x_means=pd.Series(Xa.mean(axis=0), index=Xdf.columns, name="mean"),
        x_scales=pd.Series(scales, index=Xdf.columns, name="scale"),
        y_means=pd.Series(Ya.mean(axis=0), index=Ydf.columns, name="mean"),
        vif=None if vif is None else pd.Series(vif, index=Xdf.columns, name="VIF"),
        condition_number=core.condition_number(Xa),
        formula=info["formula"],
        dropped_rows=info["dropped_rows"],
        skipped_columns=info["skipped"],
        seed=seed,
        cv_selected=cv_selected,
        _B=fit.coefficients,
        _fit=fit,
        _cvres=cvres,
        _X=Xa,
        _Y=Ya,
        _labels=lab,
        _xsd=pd.Series(xsd, index=Xdf.columns),
    )


_FIT_DOC = """
    Parameters
    ----------
    formula_or_y : str, Series, DataFrame or array
        A formula such as ``"y ~ x1 + x2"``, ``"y ~ ."`` (all other numeric columns), ``"y ~ . - id"`` or
        ``"y1 + y2 ~ x1 + x2"`` (several outcomes) with ``data``; an outcome column name (or list of names)
        with ``data``; or the outcome values with ``X``. Only plain column names are allowed in formulas.
    data : DataFrame, optional
        The data for a formula or column names.
    X : DataFrame, array or list of str, optional
        The predictors (values, or column names in ``data``).
    n_components : int, optional
        Number of components to use. By default it is chosen by cross-validation with ``select``.
    scale : bool, default True
        Scale each predictor to standard deviation 1 (R: ``scale = TRUE``; R's own default is FALSE).
        Use False only when all predictors share one unit and their size matters, such as spectra.
    cv : int, "loo", sequence or None, default 10
        Number of cross-validation folds, ``"loo"`` (leave-one-out, deterministic), one fold label per
        row, or None (no cross-validation; then ``n_components`` is required).
    seed : int, optional
        Seed for random folds and the randomization test, so results can be repeated.
    segments : {"random", "consecutive", "interleaved"}
        How folds are formed, as R's ``segment.type``. Consecutive and interleaved folds are the same as
        in R, so results can be checked against ``pls`` exactly.
    select : {"onesigma", "min", "randomization"}
        Rule for choosing the number of components (R's ``selectNcomp``): the fewest components within one
        standard error of the lowest CV error (default), the lowest CV error, or van der Voet's (1994)
        randomization test. With several outcomes the largest pick over the outcomes is used.
    max_components : int, optional
        Largest number of components to fit and cross-validate (default: the smaller of rows - 1,
        predictors and 30).
    labels : str or sequence, optional
        Row labels used to name unusual rows (a column name or values).
    nperm : int, default 999
        Random sign flips for the randomization test.
    randomization_alpha : float, default 0.01
        Significance level of the randomization test (R's default).

    Raises
    ------
    KeyError
        A column in the formula or names is not in the data (the message lists the columns that exist).
    TypeError
        A predictor or outcome is not numeric.
    ValueError
        Too few complete rows, constant columns, a bad formula, or an invalid option value.
"""


def pcr(
    formula_or_y: Any,
    data: Any = None,
    X: Any = None,
    *,
    n_components: int | None = None,
    scale: bool = True,
    cv: Any = 10,
    seed: int | None = None,
    segments: str = "random",
    select: str = "onesigma",
    max_components: int | None = None,
    labels: Any = None,
    nperm: int = 999,
    randomization_alpha: float = 0.01,
) -> PCRResult:
    """Principal component regression, explained in plain language (matches R's ``pls::pcr``).

    Returns a :class:`PCRResult` with coefficients for every number of components, cross-validated
    RMSEP, R2 and Q2, explained variance, loadings, scores, T2/Q outliers, ``predict()`` and plots.
    """
    out = _fit_regression(
        "pcr",
        formula_or_y,
        data,
        X,
        n_components=n_components,
        scale=scale,
        cv=cv,
        seed=seed,
        segments=segments,
        select=select,
        algorithm="kernel",
        max_components=max_components,
        labels=labels,
        nperm=nperm,
        randomization_alpha=randomization_alpha,
    )
    assert isinstance(out, PCRResult)  # noqa: S101
    return out


def pls_regression(
    formula_or_y: Any,
    data: Any = None,
    X: Any = None,
    *,
    n_components: int | None = None,
    scale: bool = True,
    cv: Any = 10,
    seed: int | None = None,
    segments: str = "random",
    select: str = "onesigma",
    algorithm: str = "kernel",
    max_components: int | None = None,
    labels: Any = None,
    nperm: int = 999,
    randomization_alpha: float = 0.01,
) -> PLSRegressionResult:
    """PLS regression (PLS1 and PLS2), explained in plain language (matches R's ``pls::plsr``).

    ``algorithm`` is ``"kernel"`` (R's default ``kernelpls``), ``"nipals"`` (R's ``oscorespls``; same
    coefficients as kernel) or ``"simpls"`` (de Jong, 1993; same as the others for one outcome, slightly
    different with several; no loading weights, so no VIP). Returns a :class:`PLSRegressionResult` with everything a
    :class:`PCRResult` has plus loading weights, Y scores and VIP scores.

    This is PLS regression, not PLS-SEM.
    """
    out = _fit_regression(
        "pls",
        formula_or_y,
        data,
        X,
        n_components=n_components,
        scale=scale,
        cv=cv,
        seed=seed,
        segments=segments,
        select=select,
        algorithm=algorithm,
        max_components=max_components,
        labels=labels,
        nperm=nperm,
        randomization_alpha=randomization_alpha,
    )
    assert isinstance(out, PLSRegressionResult)  # noqa: S101
    return out


pcr.__doc__ = (pcr.__doc__ or "") + _FIT_DOC
pls_regression.__doc__ = (pls_regression.__doc__ or "") + _FIT_DOC


# ---------------------------------------------------------------------------------------------------
# Advice: the dilemmas of PCA, PCR and PLS regression
# ---------------------------------------------------------------------------------------------------

_KEYS = [
    "pca_communality",
    "pca_retain",
    "pca_variance",
    "pca_sample_size",
    "pca_scaling",
    "pca_outliers",
    "comp_why",
    "comp_ncomp",
    "comp_q2",
    "comp_overfit",
    "pcr_interpret",
    "pls_vip",
    "comp_scaling",
    "comp_outliers",
]


def _decision(
    results: list[Result],
    status: str,
    title: Text,
    options: list[Any],
    rec: str | None,
    situation: Text,
    why: Text,
    nxt: Text,
    sources: list[str],
    links: list[Text] | None = None,
    details: dict[str, Any] | None = None,
) -> Any:
    from ._advice_core import Decision

    return Decision(
        issue="components",
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=Msg(situation[0], situation[1]),
        why_msg=Msg(why[0], why[1]),
        next_msg=Msg(nxt[0], nxt[1]),
        sources=sources,
        links=[Msg(a, b) for a, b in (links or [])],
        details=dict(details or {}),
        title_msg=Msg(title[0], title[1]),
    )


def _esc(text: str) -> str:
    """Escape braces so text with numbers can sit inside a Msg template."""
    return text.replace("{", "{{").replace("}", "}}")


def _outlier_options(redo: str) -> list[Any]:
    from .advisor import _opt

    return [
        _opt(
            "A",
            (
                "Keep the rows and report a check without them",
                "Pertahankan baris itu dan laporkan analisis tanpa mereka",
            ),
            ("the rows are genuine cases, not errors.", "baris itu kasus asli, bukan kesalahan."),
            (
                "You keep all the data and show whether the results depend on a few rows.",
                "Semua data tetap dipakai dan Anda menunjukkan apakah hasil bergantung pada beberapa baris.",
            ),
            ("Two sets of results to report.", "Ada dua set hasil yang dilaporkan."),
            code=f"fit.outliers()  # then: {redo}",
            writeup=(
                "Rows beyond the 99% limits of Hotelling's T2 or the Q residual were inspected; removing them did not change the conclusions.",
                "Baris yang melewati batas 99% Hotelling T2 atau residual Q diperiksa; mengeluarkannya tidak mengubah kesimpulan.",
            ),
        ),
        _opt(
            "B",
            ("Correct or remove rows that are errors", "Perbaiki atau keluarkan baris yang salah"),
            (
                "a flagged row is a typing or coding error, or not from the population you study.",
                "baris yang ditandai adalah salah ketik atau salah kode, atau bukan dari populasi yang diteliti.",
            ),
            (
                "Components that describe the real pattern.",
                "Komponen yang menggambarkan pola yang sebenarnya.",
            ),
            ("You must explain each removed row.", "Anda harus menjelaskan setiap baris yang dikeluarkan."),
            code=redo,
        ),
        _opt(
            "C",
            ("Keep everything without a check", "Pertahankan semuanya tanpa pemeriksaan"),
            (
                "only one or two rows are just over the limit, as chance allows (about 1 in 100).",
                "hanya satu atau dua baris yang sedikit melewati batas, sesuai peluang kebetulan (sekitar 1 dari 100).",
            ),
            ("Simplest.", "Paling sederhana."),
            (
                "A single extreme row may shape the components without you knowing.",
                "Satu baris ekstrem bisa membentuk komponen tanpa Anda sadari.",
            ),
        ),
    ]


def _advise_pca(by: dict[str, Result], results: list[Result], status: str) -> Any:
    from .advisor import _opt

    ret = by.get("pca_retain")
    out = by.get("pca_outliers")
    var = by.get("pca_variance")
    links: list[Text] = []
    if by.get("pca_sample_size") is not None and by["pca_sample_size"].problem is None:
        links.append(
            (
                "The sample is small for PCA (Hair et al., 2019), so treat the loadings as descriptive.",
                "Sampel tergolong kecil untuk PCA (Hair dkk., 2019), jadi anggap loading sebagai gambaran saja.",
            )
        )
    if by.get("pca_communality") is not None and by["pca_communality"].problem is None:
        links.append(
            (
                "Some variables have a communality below 0.5, so the kept components describe them poorly; keeping "
                "one more component would help them.",
                "Beberapa variabel punya communality di bawah 0,5, jadi komponen terpilih kurang menggambarkannya; "
                "mempertahankan satu komponen lagi akan membantu.",
            )
        )
    if by.get("pca_scaling") is not None and by["pca_scaling"].outcome == "unscaled_mixed":
        links.append(
            (
                "The variables were not scaled although their spreads differ a lot; if their units differ, rerun with "
                "scale=True first.",
                "Variabel tidak diskalakan padahal sebarannya sangat berbeda; bila satuannya berbeda, jalankan ulang "
                "dengan scale=True dulu.",
            )
        )
    if ret is not None and (ret.problem is None or (var is not None and var.problem is None)):
        d = ret.details
        kk, bs, v80 = d["kaiser"], d["broken_stick"], d["variance_80"]
        if out is not None and out.problem:
            links.append(
                (
                    "Some rows are unusual (T2 or Q); check them before you settle the number of components.",
                    "Beberapa baris tidak biasa (T2 atau Q); periksa dulu sebelum menetapkan jumlah komponen.",
                )
            )
        options = [
            _opt(
                "A",
                (f"Kaiser rule: keep {kk}", f"Aturan Kaiser: pertahankan {kk}"),
                (
                    "the data are scaled and there are not many variables.",
                    "data diskalakan dan variabelnya tidak banyak.",
                ),
                (
                    "The most widely reported rule; easy to defend to examiners.",
                    "Aturan yang paling banyak dilaporkan; mudah dipertahankan di depan penguji.",
                ),
                (
                    "It tends to keep too many components when there are many variables, and an eigenvalue of 0.99 versus 1.01 is an arbitrary line (Jolliffe, 2002).",
                    "Cenderung mempertahankan terlalu banyak komponen bila variabelnya banyak, dan eigenvalue 0,99 versus 1,01 adalah batas yang arbitrer (Jolliffe, 2002).",
                ),
                code=f"pm.pca(df, n_components={kk})",
                writeup=(
                    "Components with an eigenvalue above 1 were kept (Kaiser, 1960).",
                    "Komponen dengan eigenvalue di atas 1 dipertahankan (Kaiser, 1960).",
                ),
            ),
            _opt(
                "B",
                (f"Broken-stick rule: keep {bs}", f"Aturan broken-stick: pertahankan {bs}"),
                (
                    "you want only components that are clearly more than noise.",
                    "Anda hanya menginginkan komponen yang jelas lebih dari sekadar noise.",
                ),
                (
                    "Stricter and, in comparisons, more accurate than the Kaiser rule (Jackson, 1993).",
                    "Lebih ketat dan, dalam perbandingan, lebih akurat daripada aturan Kaiser (Jackson, 1993).",
                ),
                (
                    "May drop a small component that is still meaningful.",
                    "Bisa membuang komponen kecil yang sebenarnya masih bermakna.",
                ),
                code=f"pm.pca(df, n_components={bs})",
                writeup=(
                    "Components were kept while they explained more variance than the broken-stick distribution expects (Jackson, 1993).",
                    "Komponen dipertahankan selama menjelaskan varians lebih besar dari harapan distribusi broken-stick (Jackson, 1993).",
                ),
            ),
            _opt(
                "C",
                (f"Variance target: keep {v80} (80%)", f"Target varians: pertahankan {v80} (80%)"),
                (
                    "the components will replace the variables in a later analysis, so little information should be lost.",
                    "komponen akan menggantikan variabel pada analisis berikutnya, jadi informasi yang hilang harus sedikit.",
                ),
                (
                    "Keeps most of the information (Jolliffe, 2002, suggests 70% to 90%).",
                    "Mempertahankan sebagian besar informasi (Jolliffe, 2002, menyarankan 70% sampai 90%).",
                ),
                (
                    "More components to name, some of them weak.",
                    "Lebih banyak komponen yang harus dinamai, sebagian di antaranya lemah.",
                ),
                code="pm.pca(df, n_components=0.8)",
                writeup=(
                    "Components were kept until they explained at least 80% of the total variance (Jolliffe, 2002).",
                    "Komponen dipertahankan hingga menjelaskan sedikitnya 80% dari total varians (Jolliffe, 2002).",
                ),
            ),
        ]
        return _decision(
            results,
            "choice",
            ("How many principal components to keep", "Berapa komponen utama yang dipertahankan"),
            options,
            "B" if bs != kk else "A",
            (
                _esc(
                    f"The rules give different answers: Kaiser {kk}, broken-stick {bs}, 80% of the variance {v80}."
                ),
                _esc(
                    f"Aturan-aturan memberi jawaban berbeda: Kaiser {kk}, broken-stick {bs}, 80% varians {v80}."
                ),
            ),
            (
                (
                    "In Jackson's (1993) comparison the broken-stick rule found the right number more often, while the Kaiser rule kept too many. If the components feed a later model, C keeps more information.",
                    "Dalam perbandingan Jackson (1993), aturan broken-stick lebih sering menemukan jumlah yang benar, sedangkan aturan Kaiser mempertahankan terlalu banyak. Bila komponen dipakai di model berikutnya, C mempertahankan lebih banyak informasi.",
                )
                if bs != kk
                else (
                    "Kaiser and broken-stick agree; only the variance target asks for more. Keep their number unless the components must carry most of the information into a later model.",
                    "Kaiser dan broken-stick sepakat; hanya target varians yang meminta lebih banyak. Pertahankan jumlah itu kecuali komponen harus membawa sebagian besar informasi ke model berikutnya.",
                )
            ),
            (
                "Look at the scree plot (fit.plot('scree')), choose components you can name, and report the rule you used.",
                "Lihat scree plot (fit.plot('scree')), pilih komponen yang bisa Anda namai, dan laporkan aturan yang dipakai.",
            ),
            ["kaiser1960", "jackson1993", "jolliffe2002", "cattell1966"],
            links,
            {"kaiser": kk, "broken_stick": bs, "variance_80": v80},
        )
    if out is not None and out.problem:
        return _decision(
            results,
            status,
            ("Unusual rows in the PCA", "Baris tidak biasa dalam PCA"),
            _outlier_options("pm.pca(df.drop(index=[...]))"),
            "A",
            (
                _esc("Rows beyond the 99% limits: " + ", ".join(out.details["flagged"][:8]) + "."),
                _esc("Baris yang melewati batas 99%: " + ", ".join(out.details["flagged"][:8]) + "."),
            ),
            (
                "Genuine extreme cases belong in the data, but you should show that they do not drive the components.",
                "Kasus ekstrem yang asli tetap bagian dari data, tetapi Anda perlu menunjukkan bahwa mereka tidak menentukan komponen.",
            ),
            ("Inspect the flagged rows in the raw data.", "Periksa baris yang ditandai di data mentah."),
            ["tracy1992", "jackson_mudholkar1979"],
            links,
        )
    if links:
        comm = by.get("pca_communality")
        k = int(ret.details["kept"]) if ret is not None else 1
        opts: list[Any] = []
        letters = iter("ABCD")
        if comm is not None and comm.problem is None:
            opts.append(
                _opt(
                    next(letters),
                    (f"Keep one more component ({k + 1})", f"Pertahankan satu komponen lagi ({k + 1})"),
                    (
                        "the poorly described variables matter for what you want to summarise.",
                        "variabel yang kurang tergambarkan itu penting bagi hal yang ingin dirangkum.",
                    ),
                    ("Every variable is better represented.", "Setiap variabel terwakili lebih baik."),
                    (
                        "One more component to name, perhaps a weak one.",
                        "Satu komponen lagi yang harus dinamai, mungkin yang lemah.",
                    ),
                    code=f"pm.pca(df, n_components={k + 1})",
                )
            )
            opts.append(
                _opt(
                    next(letters),
                    (
                        "Keep the number and report the low communalities",
                        "Pertahankan jumlahnya dan laporkan communality yang rendah",
                    ),
                    (
                        "those variables are only loosely part of the pattern you study.",
                        "variabel-variabel itu hanya longgar terkait dengan pola yang diteliti.",
                    ),
                    ("A simpler, clearer summary.", "Ringkasan yang lebih sederhana dan jelas."),
                    (
                        "Part of those variables' information is not in the components.",
                        "Sebagian informasi variabel itu tidak ada dalam komponen.",
                    ),
                )
            )
        if by.get("pca_scaling") is not None and by["pca_scaling"].outcome == "unscaled_mixed":
            opts.append(
                _opt(
                    next(letters),
                    ("Scale the variables", "Skalakan variabel"),
                    ("the variables are in different units.", "satuan variabel berbeda."),
                    (
                        "Every variable counts equally (Jolliffe, 2002).",
                        "Setiap variabel dihitung setara (Jolliffe, 2002).",
                    ),
                    (
                        "The size differences between variables no longer count.",
                        "Perbedaan besar antarvariabel tidak lagi dihitung.",
                    ),
                    code="pm.pca(df, scale=True)",
                )
            )
        if not opts:
            opts.append(
                _opt(
                    next(letters),
                    ("Report the components as descriptive", "Laporkan komponen sebagai gambaran"),
                    ("you cannot collect more data.", "Anda tidak bisa menambah data."),
                    (
                        "Honest about the limits of a small sample; bootstrap intervals show how stable it is.",
                        "Jujur tentang batas sampel kecil; selang bootstrap menunjukkan seberapa stabil hasilnya.",
                    ),
                    ("Weaker conclusions.", "Kesimpulan lebih lemah."),
                    code="fit.bootstrap(seed=1)",
                )
            )
            opts.append(
                _opt(
                    next(letters),
                    ("Collect more data", "Tambah data"),
                    ("more rows are within reach.", "baris tambahan masih bisa dikumpulkan."),
                    (
                        "More stable loadings (Hair et al., 2019).",
                        "Loading yang lebih stabil (Hair dkk., 2019).",
                    ),
                    ("Time and effort.", "Waktu dan tenaga."),
                )
            )
        return _decision(
            results,
            status,
            ("Principal component analysis", "Analisis komponen utama"),
            opts,
            None,
            (links[0][0], links[0][1]),
            (
                "Which option fits depends on what the variables mean in your study.",
                "Pilihan yang cocok bergantung pada makna variabel-variabel itu dalam penelitian Anda.",
            ),
            (
                "Choose an option, rerun pm.pca() and report what you did.",
                "Pilih salah satu opsi, jalankan ulang pm.pca() dan laporkan apa yang Anda lakukan.",
            ),
            ["hair", "jolliffe2002"],
            links[1:],
        )
    return None


def _advise(results: list[Result], ctx: Any) -> Any:
    """Advice for the 'components' family: PCA, PCR and PLS regression."""
    from .advisor import _opt, _status

    status = _status(results)
    if status is None:
        return None
    by = {r.key: r for r in results}
    if any(k.startswith("pca_") for k in by):
        return _advise_pca(by, results, status)
    q2, over, nc = by.get("comp_q2"), by.get("comp_overfit"), by.get("comp_ncomp")
    why, pcr, vip, out, scl = (
        by.get("comp_why"),
        by.get("pcr_interpret"),
        by.get("pls_vip"),
        by.get("comp_outliers"),
        by.get("comp_scaling"),
    )
    is_pcr = pcr is not None
    method = "pcr" if is_pcr else "pls_regression"
    other = "pls_regression" if is_pcr else "pcr"
    links: list[Text] = []
    if scl is not None and scl.outcome == "unscaled_mixed":
        links.append(
            (
                "Predictors were not scaled although their spreads differ a lot; if their units differ, rerun with "
                "scale=True first.",
                "Prediktor tidak diskalakan padahal sebarannya sangat berbeda; bila satuannya berbeda, jalankan ulang "
                "dengan scale=True dulu.",
            )
        )
    if out is not None and out.problem:
        links.append(
            (
                "Some rows are unusual in the component space (T2 or Q); check them, as they can change the components.",
                "Beberapa baris tidak biasa di ruang komponen (T2 atau Q); periksa, karena bisa mengubah komponen.",
            )
        )
    ridge = "sm.OLS(y, sm.add_constant(X_scaled)).fit_regularized(alpha=..., L1_wt=0)  # ridge, statsmodels"
    ridge_opt = _opt(
        "C",
        ("Ridge regression", "Regresi ridge"),
        (
            "you want to keep every predictor with its own coefficient, shrunk towards zero.",
            "Anda ingin mempertahankan setiap prediktor dengan koefisiennya sendiri, disusutkan ke arah nol.",
        ),
        (
            "Smooth shrinkage instead of dropping whole components; often predicts as well as PLS and PCR (Frank & Friedman, 1993).",
            "Penyusutan yang halus alih-alih membuang komponen; sering memprediksi sama baiknya dengan PLS dan PCR (Frank & Friedman, 1993).",
        ),
        (
            "Not in plainmetrics: you choose the penalty yourself by cross-validation, and there are no components to interpret (Hoerl & Kennard, 1970).",
            "Belum ada di plainmetrics: Anda memilih penalti sendiri dengan validasi silang, dan tidak ada komponen untuk ditafsirkan (Hoerl & Kennard, 1970).",
        ),
        code=ridge,
        writeup=(
            "Ridge regression with a penalty chosen by cross-validation was used as a comparison.",
            "Regresi ridge dengan penalti yang dipilih lewat validasi silang dipakai sebagai pembanding.",
        ),
    )
    weak = (
        (q2 is not None and q2.problem is True)
        or (over is not None and over.problem is True)
        or (nc is not None and nc.problem is True)
    )
    if weak:
        assert over is not None  # noqa: S101
        sit = []
        if q2 is not None and q2.problem:
            sit.append(_esc(q2.text("verdict", "en")))
        if over.problem:
            sit.append(_esc(over.text("verdict", "en")))
        sit_id = []
        if q2 is not None and q2.problem:
            sit_id.append(_esc(q2.text("verdict", "id")))
        if over.problem:
            sit_id.append(_esc(over.text("verdict", "id")))
        if nc is not None and nc.problem:
            sit.append("No number of components beat the average in cross-validation.")
            sit_id.append("Tidak ada jumlah komponen yang mengalahkan rata-rata dalam validasi silang.")
        options = [
            _opt(
                "A",
                ("Use fewer components", "Pakai lebih sedikit komponen"),
                (
                    "the CV curve is flat, so a smaller model predicts about as well.",
                    "kurva CV datar, jadi model yang lebih kecil memprediksi hampir sama baiknya.",
                ),
                (
                    "Less noise in the model and a smaller gap between fit and prediction.",
                    "Lebih sedikit noise dalam model dan selisih yang lebih kecil antara kecocokan dan prediksi.",
                ),
                ("A slightly lower fitted R2.", "R2 fit sedikit lebih rendah."),
                code=f"pm.{method}(..., select='onesigma')",
            ),
            _opt(
                "B",
                (
                    f"Try {'PLS regression' if is_pcr else 'PCR'} and compare Q2",
                    f"Coba {'regresi PLS' if is_pcr else 'PCR'} dan bandingkan Q2",
                ),
                (
                    "the components of this method may not capture what predicts the outcome.",
                    "komponen metode ini mungkin tidak menangkap apa yang memprediksi outcome.",
                ),
                ("A fair second opinion on the same data.", "Pendapat kedua yang adil pada data yang sama."),
                (
                    "Trying many models and keeping the best inflates Q2 a little; report all you tried.",
                    "Mencoba banyak model lalu memilih yang terbaik sedikit menggelembungkan Q2; laporkan semua yang dicoba.",
                ),
                code=f"pm.{other}(..., seed=1)",
            ),
            ridge_opt,
        ]
        return _decision(
            results,
            status,
            ("Weak or overfitted prediction", "Prediksi lemah atau overfitting"),
            options,
            "A" if over.problem else "B",
            (" ".join(sit), " ".join(sit_id)),
            (
                "When the model fits much better than it predicts, the first remedy is a simpler model; when it predicts badly at any size, the predictors or the method are the issue (Wold et al., 2001).",
                "Bila model jauh lebih pas daripada kemampuan prediksinya, obat pertama adalah model yang lebih sederhana; bila prediksinya buruk pada ukuran berapa pun, masalahnya ada pada prediktor atau metodenya (Wold dkk., 2001).",
            ),
            (
                "Report Q2 (not only the fitted R2) and avoid claims about prediction until Q2 is clearly above 0.",
                "Laporkan Q2 (bukan hanya R2 fit) dan hindari klaim prediksi sampai Q2 jelas di atas 0.",
            ),
            ["eriksson2006", "wold2001", "frank_friedman1993", "hoerl_kennard1970"],
            links,
        )
    if nc is not None and nc.problem is None and nc.details.get("cv_min"):
        mins, ones = nc.details["cv_min"], nc.details["onesigma"]
        kmin, kone = max(mins.values()), max(ones.values())
        options = [
            _opt(
                "A",
                (f"One-sigma rule: {kone} component(s)", f"Aturan one-sigma: {kone} komponen"),
                (
                    "you want the simplest model that predicts about as well as the best.",
                    "Anda menginginkan model paling sederhana yang prediksinya hampir sama dengan yang terbaik.",
                ),
                (
                    "Fewer components, less risk of overfitting; one of the two rules of R's selectNcomp (Mevik & Wehrens, 2007).",
                    "Lebih sedikit komponen, risiko overfitting lebih kecil; salah satu dari dua aturan selectNcomp di R (Mevik & Wehrens, 2007).",
                ),
                (
                    "A slightly higher CV error than the minimum.",
                    "Kesalahan CV sedikit lebih tinggi dari minimum.",
                ),
                code=f"pm.{method}(..., select='onesigma')",
                writeup=(
                    "The number of components was chosen by the one-sigma rule: the smallest number whose cross-validated error was within one standard error of the minimum (Hastie et al., 2009).",
                    "Jumlah komponen dipilih dengan aturan one-sigma: jumlah terkecil yang kesalahan validasi silangnya masih dalam satu standard error dari minimum (Hastie dkk., 2009).",
                ),
            ),
            _opt(
                "B",
                (f"CV minimum: {kmin} component(s)", f"Minimum CV: {kmin} komponen"),
                (
                    "you have many rows and the minimum is clearly lower than its neighbours.",
                    "baris Anda banyak dan minimumnya jelas lebih rendah dari sekitarnya.",
                ),
                ("The lowest estimated prediction error.", "Kesalahan prediksi terendah yang diperkirakan."),
                (
                    "The minimum is itself uncertain; with a flat curve it can over-fit.",
                    "Minimum itu sendiri tidak pasti; dengan kurva yang datar bisa overfitting.",
                ),
                code=f"pm.{method}(..., select='min')",
            ),
            _opt(
                "C",
                ("Randomization test", "Uji randomisasi"),
                (
                    "you want a formal test of whether extra components really help (van der Voet, 1994).",
                    "Anda menginginkan uji formal apakah komponen tambahan benar-benar membantu (van der Voet, 1994).",
                ),
                (
                    "A p-value for each smaller model against the best one.",
                    "p-value untuk setiap model yang lebih kecil dibanding model terbaik.",
                ),
                ("Random: set seed= to repeat it.", "Acak: tetapkan seed= agar bisa diulang."),
                code=f"pm.{method}(..., select='randomization', seed=1)",
            ),
        ]
        return _decision(
            results,
            "choice",
            (
                "Number of components: CV minimum or one-sigma rule",
                "Jumlah komponen: minimum CV atau aturan one-sigma",
            ),
            options,
            "A",
            (
                _esc(
                    f"The lowest CV error is at {kmin} component(s), but {kone} predict(s) within one standard error of it."
                ),
                _esc(
                    f"Kesalahan CV terendah ada pada {kmin} komponen, tetapi {kone} komponen sudah memprediksi dalam satu standard error darinya."
                ),
            ),
            (
                "Differences within one standard error are within the noise of cross-validation, so the simpler model is the safer pick (Hastie et al., 2009, Section 7.10).",
                "Perbedaan dalam satu standard error masih dalam noise validasi silang, jadi model yang lebih sederhana adalah pilihan yang lebih aman (Hastie dkk., 2009, Bagian 7.10).",
            ),
            (
                "Look at fit.plot('cv') and report the rule you used.",
                "Lihat fit.plot('cv') dan laporkan aturan yang dipakai.",
            ),
            ["hastie2009", "mevik_wehrens2007", "vandervoet1994"],
            links,
        )
    if out is not None and out.problem:
        return _decision(
            results,
            status,
            ("Unusual rows in the component space", "Baris tidak biasa di ruang komponen"),
            _outlier_options(f"pm.{method}(..., data=df.drop(index=[...]))"),
            "A",
            (
                _esc("Rows beyond the 99% limits: " + ", ".join(out.details["flagged"][:8]) + "."),
                _esc("Baris yang melewati batas 99%: " + ", ".join(out.details["flagged"][:8]) + "."),
            ),
            (
                "Extreme rows can tilt the components; showing the results with and without them is the honest answer.",
                "Baris ekstrem bisa memiringkan komponen; menunjukkan hasil dengan dan tanpa mereka adalah jawaban yang jujur.",
            ),
            ("Inspect the flagged rows in the raw data.", "Periksa baris yang ditandai di data mentah."),
            ["tracy1992", "jackson_mudholkar1979"],
            links[:-1],
        )
    if why is not None and why.problem is None:
        options = [
            _opt(
                "A",
                ("Ordinary regression (OLS)", "Regresi biasa (OLS)"),
                (
                    "you want to explain the effect of each predictor, with p-values.",
                    "Anda ingin menjelaskan pengaruh setiap prediktor, lengkap dengan p-value.",
                ),
                (
                    "Standard errors, p-values and confidence intervals that examiners expect.",
                    "Standard error, p-value dan selang kepercayaan yang diharapkan penguji.",
                ),
                (
                    "No protection if predictors overlap more in new data.",
                    "Tidak ada perlindungan bila prediktor lebih tumpang tindih pada data baru.",
                ),
                code="pm.explain(smf.ols('y ~ x1 + x2', data=df).fit())",
            ),
            _opt(
                "B",
                (
                    f"Keep {'PCR' if is_pcr else 'PLS regression'}",
                    f"Pertahankan {'PCR' if is_pcr else 'regresi PLS'}",
                ),
                (
                    "your goal is prediction and cross-validation shows the components predict at least as well.",
                    "tujuan Anda prediksi dan validasi silang menunjukkan komponen memprediksi setidaknya sama baiknya.",
                ),
                (
                    "Stable predictions and a cross-validated error.",
                    "Prediksi yang stabil dan kesalahan validasi silang.",
                ),
                ("No p-values; harder to explain.", "Tanpa p-value; lebih sulit dijelaskan."),
            ),
            ridge_opt,
        ]
        return _decision(
            results,
            "choice",
            ("PCR, PLS, ridge or ordinary regression", "PCR, PLS, ridge atau regresi biasa"),
            options,
            None,
            (_esc(why.text("verdict", "en")), _esc(why.text("verdict", "id"))),
            (
                "Without overlap between predictors the case for components is weak; the choice depends on whether you want to explain (A) or predict (B, C).",
                "Tanpa tumpang tindih antarprediktor, alasan memakai komponen lemah; pilihannya bergantung pada apakah Anda ingin menjelaskan (A) atau memprediksi (B, C).",
            ),
            (
                "Decide your goal first, then fit the matching model.",
                "Tentukan dulu tujuan Anda, lalu estimasi model yang sesuai.",
            ),
            ["frank_friedman1993", "hoerl_kennard1970", "belsley1980", "hair"],
            links,
        )
    if pcr is not None and pcr.problem is None:
        options = [
            _opt(
                "A",
                ("Switch to PLS regression", "Beralih ke regresi PLS"),
                ("the goal is to predict the outcome.", "tujuannya memprediksi outcome."),
                (
                    "Components built for the outcome; usually fewer are needed (Wold et al., 2001).",
                    "Komponen dibentuk untuk outcome; biasanya perlu lebih sedikit (Wold dkk., 2001).",
                ),
                (
                    "Components are less purely a summary of the predictors.",
                    "Komponen kurang murni sebagai ringkasan prediktor.",
                ),
                code="pm.pls_regression(..., seed=1)",
            ),
            _opt(
                "B",
                (
                    "Keep PCR with the components chosen by cross-validation",
                    "Pertahankan PCR dengan komponen yang dipilih validasi silang",
                ),
                (
                    "you need components that summarise the predictors on their own (for example to name them).",
                    "Anda memerlukan komponen yang merangkum prediktor itu sendiri (misalnya untuk dinamai).",
                ),
                (
                    "Components that do not depend on the outcome.",
                    "Komponen yang tidak bergantung pada outcome.",
                ),
                (
                    "May need many components to reach the useful one (Jolliffe, 1982).",
                    "Mungkin perlu banyak komponen untuk mencapai komponen yang berguna (Jolliffe, 1982).",
                ),
            ),
            ridge_opt,
        ]
        return _decision(
            results,
            "choice",
            ("PCR, PLS or ridge", "PCR, PLS atau ridge"),
            options,
            "A",
            (_esc(pcr.text("verdict", "en")), _esc(pcr.text("verdict", "id"))),
            (
                "PCR keeps components by the variance of the predictors, which can leave out the ones that predict; PLS builds them for the outcome (Jolliffe, 1982; Frank & Friedman, 1993).",
                "PCR mempertahankan komponen menurut varians prediktor, yang bisa meninggalkan komponen yang memprediksi; PLS membentuknya untuk outcome (Jolliffe, 1982; Frank & Friedman, 1993).",
            ),
            (
                "Fit PLS regression on the same data and compare Q2.",
                "Estimasi regresi PLS pada data yang sama dan bandingkan Q2.",
            ),
            ["jolliffe1982", "frank_friedman1993", "wold2001"],
            links,
        )
    if vip is not None and vip.problem is None:
        low = vip.details.get("low", [])
        options = [
            _opt(
                "A",
                ("Keep all predictors", "Pertahankan semua prediktor"),
                (
                    "each predictor was chosen for a reason (theory or earlier studies).",
                    "setiap prediktor dipilih dengan alasan (teori atau penelitian terdahulu).",
                ),
                (
                    "No risk of selection bias; PLS already down-weights weak predictors.",
                    "Tidak ada risiko bias seleksi; PLS sudah memberi bobot kecil pada prediktor yang lemah.",
                ),
                (
                    "A longer list of predictors to report.",
                    "Daftar prediktor yang lebih panjang untuk dilaporkan.",
                ),
                writeup=(
                    "All predictors were kept; VIP scores are reported to show their relative importance (Wold et al., 1993).",
                    "Semua prediktor dipertahankan; skor VIP dilaporkan untuk menunjukkan kepentingan relatifnya (Wold dkk., 1993).",
                ),
            ),
            _opt(
                "B",
                (
                    "Drop low-VIP predictors and re-validate",
                    "Buang prediktor ber-VIP rendah dan validasi ulang",
                ),
                (
                    "you need a short, practical model and have enough rows.",
                    "Anda memerlukan model yang ringkas dan praktis serta barisnya cukup.",
                ),
                (
                    "A simpler model that may predict as well or better.",
                    "Model lebih sederhana yang mungkin memprediksi sama baik atau lebih baik.",
                ),
                (
                    "Choosing predictors on the same data makes Q2 look better than it is; check it on new data or with fresh cross-validation (Mehmood et al., 2012).",
                    "Memilih prediktor dari data yang sama membuat Q2 tampak lebih baik dari kenyataannya; periksa pada data baru atau validasi silang baru (Mehmood dkk., 2012).",
                ),
                code="keep = fit.vip[fit.vip > 1].index; pm.pls_regression(y, X=df[list(keep)], seed=2)",
            ),
            _opt(
                "C",
                ("Report VIP only as a ranking", "Laporkan VIP hanya sebagai peringkat"),
                ("the study is exploratory.", "penelitiannya bersifat eksploratif."),
                (
                    "Shows which predictors matter without changing the model.",
                    "Menunjukkan prediktor yang penting tanpa mengubah model.",
                ),
                (
                    "Readers may still read a low VIP as 'no effect', which it does not prove.",
                    "Pembaca mungkin tetap membaca VIP rendah sebagai 'tidak berpengaruh', padahal itu tidak terbukti.",
                ),
            ),
        ]
        return _decision(
            results,
            "choice",
            ("Keep or drop predictors with low VIP", "Pertahankan atau buang prediktor ber-VIP rendah"),
            options,
            "A",
            (
                _esc(f"Predictors with VIP below 1: {', '.join(low[:8])}."),
                _esc(f"Prediktor dengan VIP di bawah 1: {', '.join(low[:8])}."),
            ),
            (
                "VIP below 1 means below-average importance, not no importance. Dropping predictors after looking at the results needs a fresh check of prediction (Chong & Jun, 2005; Mehmood et al., 2012).",
                "VIP di bawah 1 berarti kepentingannya di bawah rata-rata, bukan tidak penting. Membuang prediktor setelah melihat hasil memerlukan pemeriksaan prediksi yang baru (Chong & Jun, 2005; Mehmood dkk., 2012).",
            ),
            (
                "Report the VIP table (fit.vip) and say which option you took.",
                "Laporkan tabel VIP (fit.vip) dan sebutkan opsi yang Anda ambil.",
            ),
            ["wold1993", "chong_jun2005", "mehmood2012"],
            links,
        )
    if links:
        options = [
            _opt(
                "A",
                ("Scale the predictors", "Skalakan prediktor"),
                ("the predictors are in different units.", "satuan prediktor berbeda."),
                (
                    "Every predictor counts equally when the components are built (Jolliffe, 2002).",
                    "Setiap prediktor dihitung setara saat komponen dibentuk (Jolliffe, 2002).",
                ),
                (
                    "Size differences between predictors no longer count.",
                    "Perbedaan besar antarprediktor tidak lagi dihitung.",
                ),
                code=f"pm.{method}(..., scale=True)",
            ),
            _opt(
                "B",
                ("Keep them unscaled", "Biarkan tanpa penskalaan"),
                (
                    "all predictors share one unit and their size matters, as in spectra.",
                    "semua prediktor bersatuan sama dan besarnya bermakna, seperti pada spektrum.",
                ),
                (
                    "Keeps the natural weight of large signals.",
                    "Mempertahankan bobot alami sinyal yang besar.",
                ),
                (
                    "Predictors with large numbers dominate the components.",
                    "Prediktor dengan angka besar mendominasi komponen.",
                ),
            ),
        ]
        return _decision(
            results,
            status,
            ("Scaling of the predictors", "Penskalaan prediktor"),
            options,
            None,
            links[0],
            (
                "Only you know whether the predictors share one unit.",
                "Hanya Anda yang tahu apakah prediktor bersatuan sama.",
            ),
            ("Choose an option and refit.", "Pilih salah satu opsi dan estimasi ulang."),
            ["jolliffe2002"],
            links[1:],
        )
    return None


register_advice("components", _KEYS, _advise)
