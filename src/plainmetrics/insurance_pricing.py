"""Insurance pricing: rating GLMs, the overall rate change and credibility (added in 0.5.0).

One call each:

- :func:`pricing_glm` - how much each rating factor (age group, region, car use...) changes how
  often people claim, how much a claim costs, or the cost per policy year. The answer is a table of
  relativities: "drivers under 25 claim 1.8 times as often as the base group".
- :func:`rate_indication` - how much the overall price should go up or down, by the loss ratio or
  pure premium method of Werner & Modlin, *Basic Ratemaking*, chapter 8.
- :func:`credibility` - how much to trust a small group's own experience: Buhlmann and
  Buhlmann-Straub credibility, and the limited fluctuation ("1,082 claims") standard.

The GLMs wrap statsmodels and match R's ``glm()`` with ``poisson``, ``Gamma(link = "log")`` and
``statmod::tweedie(var.power, link.power = 0)``; the credibility estimators match R's
``actuar::cm()``. See ``tests/test_insurance_pricing.py`` and ``tests/reference/insurance_pricing.R``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ._advice_core import Msg
from ._calc import CalcResult, Figure, M, add_columns, calc, money, need_matplotlib, num, pct

__all__ = ["pricing_glm", "rate_indication", "credibility"]

MAX_ROWS = 2_000_000
MAX_FACTORS = 10
MAX_LEVELS = 60
MAX_GROUPS = 10_000
MAX_PERIODS = 500
MAX_YEARS = 100

add_columns(
    {
        "factor": "faktor",
        "level": "tingkat",
        "relativity": "relativitas",
        "lower": "batas_bawah",
        "upper": "batas_atas",
        "coef": "koefisien",
        "se": "galat_baku",
        "p_value": "nilai_p",
        "exposure": "eksposur",
        "claims": "klaim",
        "base": "dasar",
        "year": "tahun",
        "earned_premium": "premi_diperoleh",
        "trended_premium": "premi_tren",
        "losses": "kerugian",
        "development_factor": "faktor_perkembangan",
        "ultimate_losses": "kerugian_ultimat",
        "loss_trend": "tren_kerugian",
        "projected_losses": "kerugian_proyeksi",
        "loss_ratio": "rasio_kerugian",
        "pure_premium": "premi_murni",
        "group": "kelompok",
        "periods": "periode",
        "weight": "bobot",
        "individual_mean": "rata_rata_sendiri",
        "credibility_factor": "faktor_kredibilitas",
        "credibility_premium": "premi_kredibilitas",
        "observed": "teramati",
        "complement": "pelengkap",
    }
)

_KINDS = ("frequency", "severity", "pure_premium")

_NAMES: dict[str, tuple[str, ...]] = {
    "claims": (
        "claims",
        "claim_count",
        "claim_counts",
        "n_claims",
        "number_of_claims",
        "klaim",
        "jumlah_klaim",
    ),
    "exposure": ("exposure", "exposures", "earned_exposure", "policy_years", "car_years", "eksposur"),
    "amount": (
        "amount",
        "claim_amount",
        "claims_amount",
        "loss",
        "losses",
        "incurred",
        "claim_cost",
        "total_cost",
        "nilai_klaim",
        "kerugian",
    ),
    "group": ("group", "state", "class", "risk", "policyholder", "kelompok", "grup", "kelas"),
    "value": ("value", "ratio", "loss_ratio", "claims_ratio", "pure_premium", "nilai", "rasio"),
    "weight": ("weight", "weights", "exposure", "volume", "bobot", "eksposur"),
}


# ----------------------------------------------------------------------------------------------
# Small input helpers
# ----------------------------------------------------------------------------------------------


def _norm(name: object) -> str:
    return re.sub(r"[\s\-\.]+", "_", str(name).strip().lower())


def _frame(data: Any, func: str) -> pd.DataFrame:
    """Accept a DataFrame, a dict of columns or a list of dicts, and return a copy as a DataFrame."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, Mapping):
        df = pd.DataFrame(dict(data))
    elif isinstance(data, Iterable) and not isinstance(data, (str, bytes)):
        df = pd.DataFrame(list(data))
    else:
        raise TypeError(
            f"{func} needs a table: a pandas DataFrame, a dictionary of columns or a list of dictionaries "
            "(for example from pm.load('policies.xlsx'))."
        )
    if df.empty:
        raise ValueError(f"{func}: the table is empty; give at least a few rows.")
    if len(df) > MAX_ROWS:
        raise ValueError(
            f"{func} handles up to {MAX_ROWS:,} rows; got {len(df):,}. Use a sample or group rows."
        )
    return df


def _lookup(df: pd.DataFrame, given: str | None, role: str, func: str) -> str | None:
    """The column for a role: the name given (checked), or a usual name found in the table, or None."""
    if given is not None:
        if not isinstance(given, str):
            raise TypeError(f"{func}: {role}= must be a column name (text); got {type(given).__name__}.")
        if given not in df.columns:
            raise ValueError(
                f"{func}: there is no column called {given!r}. The columns are: {', '.join(map(str, df.columns))}."
            )
        return given
    found = {_norm(c): c for c in df.columns}
    for name in _NAMES[role]:
        if name in found:
            return str(found[name])
    return None


def _need(df: pd.DataFrame, given: str | None, role: str, func: str) -> str:
    """Like :func:`_lookup`, for a column that must be there."""
    col = _lookup(df, given, role, func)
    if col is None:
        raise ValueError(
            f"{func}: could not find the {role} column. Name it {_NAMES[role][0]!r} or say which column to use "
            f"with {role}='your column'."
        )
    return col


def _values(df: pd.DataFrame, col: str, func: str, *, positive: bool = False) -> np.ndarray:
    """A column as floats, with a clear error for text, missing or negative values."""
    vals: np.ndarray = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(vals)
    if bad.any():
        rows = ", ".join(str(i + 1) for i in np.flatnonzero(bad)[:5])
        raise ValueError(
            f"{func}: column {col!r} must hold numbers; row(s) {rows} do not. Fill or drop them."
        )
    if (vals < 0).any() or (positive and (vals == 0).any()):
        word = "above 0" if positive else "0 or more"
        raise ValueError(f"{func}: every value in {col!r} must be {word}.")
    return vals


def _counts(df: pd.DataFrame, col: str, func: str) -> np.ndarray:
    """Claim counts: whole numbers, 0 or more."""
    vals = _values(df, col, func)
    if not np.allclose(vals, np.round(vals)):
        raise ValueError(f"{func}: claim counts in {col!r} must be whole numbers (0, 1, 2, ...).")
    return vals


def _number(x: Any, name: str, func: str, *, low: float | None = None, high: float | None = None) -> float:
    """A single finite number, optionally inside [low, high]."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{func}: {name} must be a number; got {type(x).__name__}.")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{func}: {name} must be a finite number.")
    if (low is not None and v < low) or (high is not None and v > high):
        raise ValueError(f"{func}: {name} must be between {num(low)} and {num(high)}; got {num(v)}.")
    return v


def _vector(x: Any, name: str, func: str, n: int | None = None) -> np.ndarray:
    """A number or a list of numbers (one per year) as a 1-D float array, checked."""
    if isinstance(x, pd.DataFrame):
        raise TypeError(f"{func}: {name} must be a number or a list of numbers, not a table.")
    if isinstance(x, (str, bytes, bool)) or x is None:
        raise TypeError(f"{func}: {name} must be a number or a list of numbers; got {type(x).__name__}.")
    try:
        arr = np.atleast_1d(np.asarray(x, dtype=float))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{func}: {name} must be a number or a list of numbers.") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{func}: {name} must be one number or a flat list of numbers.")
    if arr.size > MAX_YEARS:
        raise ValueError(f"{func}: {name} can have at most {MAX_YEARS} values; got {arr.size}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{func}: {name} has a missing or infinite value.")
    if n is not None and arr.size not in (1, n):
        raise ValueError(
            f"{func}: {name} has {arr.size} values but there are {n} years; give one per year or one."
        )
    if n is not None and arr.size == 1:
        arr = np.repeat(arr, n)
    return arr


# ----------------------------------------------------------------------------------------------
# pricing_glm
# ----------------------------------------------------------------------------------------------


def _times(r: float) -> Msg:
    """'82% more' / '20% less' / 'the same' for a relativity."""
    if abs(r - 1) < 0.005:
        return M("about the same", "kurang lebih sama")
    if r > 1:
        return M("{p} more", "{p} lebih tinggi", p=pct(r - 1, 0))
    return M("{p} less", "{p} lebih rendah", p=pct(1 - r, 0))


def _reading(kind: str, factor: str, level: str, base: str, r: float) -> Msg:
    """'Policies with age = young claim 1.8 times as often as the base group (age = middle): 80% more.'"""
    en = {
        "frequency": "claim {r} times as often as",
        "severity": "have claims that cost {r} times as much as",
        "pure_premium": "cost {r} times as much per unit of exposure as",
    }[kind]
    idn = {
        "frequency": "frekuensi klaimnya {r} kali",
        "severity": "biaya per klaimnya {r} kali",
        "pure_premium": "biaya klaim per unit eksposurnya {r} kali",
    }[kind]
    return M(
        "Policies with {f} = {lv} " + en + " the base group ({f} = {b}): {d}.",
        "Polis dengan {f} = {lv}: " + idn + " kelompok dasar ({f} = {b}), yaitu {d}.",
        f=factor,
        lv=level,
        b=base,
        r=num(r, 2),
        d=_times(r),
    )


def _factor_list(rating_factors: Any, df: pd.DataFrame, func: str) -> list[str]:
    if isinstance(rating_factors, str):
        factors = [rating_factors]
    elif isinstance(rating_factors, Sequence) and not isinstance(rating_factors, bytes):
        factors = list(rating_factors)
    else:
        raise TypeError(f"{func}: rating_factors must be a column name or a list of column names.")
    if not factors:
        raise ValueError(f"{func}: give at least one rating factor (a column such as 'age_group').")
    if len(factors) > MAX_FACTORS:
        raise ValueError(f"{func} handles up to {MAX_FACTORS} rating factors at once; got {len(factors)}.")
    for f in factors:
        if not isinstance(f, str):
            raise TypeError(
                f"{func}: each rating factor must be a column name (text); got {type(f).__name__}."
            )
        if f not in df.columns:
            raise ValueError(
                f"{func}: there is no column called {f!r}. The columns are: {', '.join(map(str, df.columns))}."
            )
    if len(set(factors)) != len(factors):
        raise ValueError(f"{func}: a rating factor is listed twice; list each column once.")
    return factors


def _design(
    df: pd.DataFrame, factors: list[str], volume: np.ndarray, base: Mapping[str, Any] | None, func: str
) -> tuple[np.ndarray, list[tuple[str, str]], dict[str, str], dict[str, list[str]]]:
    """Treatment-coded design matrix with an intercept; the base level of each factor is left out."""
    if base is not None and not isinstance(base, Mapping):
        raise TypeError(f"{func}: base must be a dictionary like {{'age_group': '25_39'}}.")
    base = dict(base or {})
    unknown = set(base) - set(factors)
    if unknown:
        raise ValueError(f"{func}: base names {sorted(unknown)}, which are not rating factors.")
    cols: list[np.ndarray] = [np.ones(len(df))]
    names: list[tuple[str, str]] = []
    bases: dict[str, str] = {}
    levels_of: dict[str, list[str]] = {}
    for f in factors:
        raw = df[f]
        if raw.isna().any():
            rows = ", ".join(str(i + 1) for i in np.flatnonzero(raw.isna().to_numpy())[:5])
            raise ValueError(f"{func}: rating factor {f!r} is missing in row(s) {rows}; fill or drop them.")
        lv = raw.astype(str).to_numpy()
        levels = sorted(set(lv))
        if len(levels) > MAX_LEVELS:
            raise ValueError(
                f"{func}: rating factor {f!r} has {len(levels)} levels (at most {MAX_LEVELS}). Group a number "
                "column into bands first, for example with pandas.cut(df['age'], [17, 25, 40, 60, 100])."
            )
        if len(levels) < 2:
            raise ValueError(f"{func}: rating factor {f!r} has only one level ({levels[0]!r}); leave it out.")
        if f in base:
            b = str(base[f])
            if b not in levels:
                raise ValueError(
                    f"{func}: {b!r} is not a level of {f!r}; the levels are {', '.join(levels)}."
                )
        else:
            vol = {lev: float(volume[lv == lev].sum()) for lev in levels}
            b = max(levels, key=lambda lev: (vol[lev], -levels.index(lev)))
        bases[f] = b
        levels_of[f] = levels
        for lev in levels:
            if lev != b:
                cols.append((lv == lev).astype(float))
                names.append((f, lev))
    X = np.column_stack(cols)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            f"{func}: two rating factors carry the same information (for example every 'van' is 'business'), "
            "so their effects cannot be told apart. Leave one of them out or merge levels."
        )
    return X, names, bases, levels_of


def _gamma_aic(y: np.ndarray, mu: np.ndarray, w: np.ndarray, deviance: float, k: int) -> float:
    """AIC of a Gamma GLM exactly as R's Gamma()$aic (dispersion = deviance / sum of weights)."""
    disp = deviance / float(w.sum())
    ll = stats.gamma.logpdf(y, a=1.0 / disp, scale=mu * disp)
    return float(-2.0 * np.sum(w * ll) + 2.0 + 2.0 * k)


def _glm_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    t = result.tables["relativities"]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.5))
    labels = [f"{f}: {lv}" for f, lv in zip(t["factor"], t["level"], strict=True)]
    y = np.arange(len(t))[::-1]
    rel = t["relativity"].to_numpy(dtype=float)
    lo = t["lower"].to_numpy(dtype=float)
    hi = t["upper"].to_numpy(dtype=float)
    colours = ["#9ca3af" if b else "#1d4ed8" for b in t["base"]]
    ax.barh(y, rel - 1, left=1, color=colours, **kwargs)
    ax.errorbar(rel, y, xerr=[rel - lo, hi - rel], fmt="none", ecolor="black", capsize=3)
    ax.axvline(1, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("relativity (base level = 1)")
    ax.set_title(result.name("en"))
    return ax


def pricing_glm(
    data: Any,
    rating_factors: str | Sequence[str],
    kind: str = "frequency",
    *,
    claims: str | None = None,
    exposure: str | None = None,
    amount: str | None = None,
    base: Mapping[str, Any] | None = None,
    var_power: float = 1.5,
    level: float = 0.95,
) -> CalcResult:
    """Rating GLM: how much each rating factor changes claim frequency, severity or pure premium.

    A *relativity* is a multiplier. The base level of every factor has relativity 1; a level with
    relativity 1.8 has 1.8 times the base group's value when everything else is the same.

    Parameters
    ----------
    data : DataFrame, dict of columns or list of dicts
        One row per policy (or per group of policies), with the rating factors, the claim count,
        the exposure and, for severity and pure premium, the total claim amount.
    rating_factors : str or list of str
        The columns that set the price, such as ``["age_group", "region"]``. Each is treated as
        categories (group a number column into bands first, e.g. with ``pandas.cut``).
    kind : {"frequency", "severity", "pure_premium"}, default "frequency"
        ``"frequency"``: Poisson GLM, log link, claim counts with ``log(exposure)`` as an offset
        (claims per policy year). ``"severity"``: Gamma GLM, log link, average cost per claim on
        the rows with claims, weighted by the claim count. ``"pure_premium"``: Tweedie GLM, log
        link, claim cost per unit of exposure, weighted by exposure.
    claims, exposure, amount : str, optional
        Column names for the claim count, the exposure (for example policy years) and the total
        claim amount. Usual names (``claims``, ``exposure``, ``amount``, ``klaim``, ...) are found
        by themselves.
    base : dict, optional
        The base level of a factor, like ``{"age_group": "25_39"}``. By default the level with the
        most exposure (most claims for severity) is the base, as Ohlsson & Johansson advise.
    var_power : float, default 1.5
        Tweedie variance power p (between 1 and 2) for ``kind="pure_premium"``.
    level : float, default 0.95
        Confidence level of the intervals for the relativities.

    Returns
    -------
    CalcResult
        The ``relativities`` table has one row per level: relativity = exp(coefficient), its
        confidence interval (Wald, on the log scale), the coefficient, standard error, p-value and
        the exposure (or claims) at that level; base levels show 1. ``values`` holds
        ``base_value`` (the fitted value for the base group), ``relativities`` (a dict),
        ``deviance``, ``null_deviance``, ``aic`` (None for Tweedie, as in R), ``dispersion``,
        ``coefficients`` and ``n``. ``result.plot()`` draws the relativities.

    Notes
    -----
    Fitted with ``statsmodels.GLM`` (IRLS). Matches R ``glm(claims ~ ... + offset(log(exposure)),
    family = poisson)``, ``glm(severity ~ ..., family = Gamma(link = "log"), weights = claims)`` and
    ``glm(pure_premium ~ ..., family = statmod::tweedie(var.power = 1.5, link.power = 0),
    weights = exposure)``; the intervals match ``exp(confint.default(fit))``. The AIC for Gamma
    follows R's ``Gamma()$aic``. See Ohlsson & Johansson (2010), *Non-Life Insurance Pricing with
    Generalized Linear Models*, chapters 2-3, and Werner & Modlin, *Basic Ratemaking*, chapter 10.

    Examples
    --------
    >>> import pandas as pd
    >>> from plainmetrics.insurance_pricing import pricing_glm
    >>> df = pd.DataFrame({"age": ["young"] * 40 + ["older"] * 40, "exposure": 1.0,
    ...                    "claims": [1, 0] * 20 + [1, 0, 0, 0] * 10})
    >>> round(pricing_glm(df, "age").values["relativities"]["age"]["young"], 3)
    2.0
    """
    func = "pricing_glm"
    if kind not in _KINDS:
        raise ValueError(f"{func}: kind must be 'frequency', 'severity' or 'pure_premium'; got {kind!r}.")
    level = _number(level, "level", func, low=0.5, high=0.999)
    if kind == "pure_premium":
        var_power = _number(var_power, "var_power", func)
        if not 1.0 < var_power < 2.0:
            raise ValueError(
                f"{func}: var_power must be between 1 and 2 (a mix of no claims and positive costs); got "
                f"{num(var_power)}. 1.5 is a common choice."
            )
    df = _frame(data, func)
    factors = _factor_list(rating_factors, df, func)
    if kind == "severity":
        n_all = _counts(df, _need(df, claims, "claims", func), func)
        a_col = _need(df, amount, "amount", func)
        amt = _values(df, a_col, func)
        keep = n_all > 0
        if keep.sum() == 0:
            raise ValueError(f"{func}: no row has a claim, so there is no claim cost to model.")
        if (amt[keep] <= 0).any():
            raise ValueError(f"{func}: every row with claims needs a claim amount above 0 in {a_col!r}.")
        df = df.loc[keep].reset_index(drop=True)
        weights = n_all[keep]
        y = amt[keep] / weights
        volume = weights
        offset = None
    else:
        expo = _values(df, _need(df, exposure, "exposure", func), func, positive=True)
        volume = expo
        if kind == "frequency":
            y = _counts(df, _need(df, claims, "claims", func), func)
            if not (y > 0).any():
                raise ValueError(
                    f"{func}: there are no claims at all, so there is no claim frequency to model."
                )
            weights = np.ones(len(df))
            offset = np.log(expo)
        else:
            y = _values(df, _need(df, amount, "amount", func), func) / expo
            weights = expo
            offset = None
            if not (y > 0).any():
                raise ValueError(f"{func}: every claim amount is 0, so there is no cost to model.")

    X, names, bases, levels_of = _design(df, factors, volume, base, func)
    if kind != "severity":
        for f in factors:
            lv_all = df[f].astype(str).to_numpy()
            empty = [lev for lev in levels_of[f] if not (y[lv_all == lev] > 0).any()]
            if empty:
                raise ValueError(
                    f"{func}: {f!r} = {empty[0]!r} has no claims at all, so its relativity cannot be estimated "
                    "(it would be 0). Merge it with a similar level, or leave the factor out."
                )
    k = X.shape[1]
    if len(y) <= k:
        raise ValueError(
            f"{func}: {len(y)} rows are too few for {k} numbers to estimate; use more data or fewer factors."
        )
    family: Any
    if kind == "frequency":
        family = sm.families.Poisson()
    elif kind == "severity":
        family = sm.families.Gamma(link=sm.families.links.Log())
    else:
        family = sm.families.Tweedie(var_power=var_power, link=sm.families.links.Log())
    model = sm.GLM(y, X, family=family, offset=offset, var_weights=None if kind == "frequency" else weights)
    res = model.fit(tol=1e-12, maxiter=200)
    converged = bool(getattr(res, "converged", True))
    coef = np.asarray(res.params, dtype=float)
    se = np.asarray(res.bse, dtype=float)
    pvals = np.asarray(res.pvalues, dtype=float)
    zq = float(stats.norm.ppf(0.5 + level / 2))
    deviance = float(res.deviance)
    null_dev = float(res.null_deviance)
    if kind == "frequency":
        aic: float | None = float(res.aic)
    elif kind == "severity":
        aic = _gamma_aic(y, np.asarray(res.fittedvalues, dtype=float), weights, deviance, k)
    else:
        aic = None
    dispersion = float(res.scale)

    vol_name = "claims" if kind == "severity" else "exposure"
    rows: list[dict[str, Any]] = []
    rel_dict: dict[str, dict[str, float]] = {}
    pos = {nm: i + 1 for i, nm in enumerate(names)}
    for f in factors:
        lv_all = df[f].astype(str).to_numpy()
        rel_dict[f] = {}
        for lev in levels_of[f]:
            vol = float(volume[lv_all == lev].sum())
            if lev == bases[f]:
                rows.append(
                    {"factor": f, "level": lev, "relativity": 1.0, "lower": 1.0, "upper": 1.0, "coef": 0.0,
                     "se": 0.0, "p_value": float("nan"), vol_name: vol, "base": True}
                )  # fmt: skip
                rel_dict[f][lev] = 1.0
                continue
            j = pos[(f, lev)]
            r = float(np.exp(coef[j]))
            rows.append(
                {
                    "factor": f,
                    "level": lev,
                    "relativity": r,
                    "lower": float(np.exp(coef[j] - zq * se[j])),
                    "upper": float(np.exp(coef[j] + zq * se[j])),
                    "coef": float(coef[j]),
                    "se": float(se[j]),
                    "p_value": float(pvals[j]),
                    vol_name: vol,
                    "base": False,
                }
            )
            rel_dict[f][lev] = r
    table = pd.DataFrame(rows)
    nonbase = table.loc[~table["base"]]
    big = nonbase.iloc[int(np.argmax(np.abs(nonbase["coef"].to_numpy())))]
    unclear = nonbase.loc[(nonbase["lower"] <= 1) & (nonbase["upper"] >= 1)]
    base_value = float(np.exp(coef[0]))
    readings = [
        _reading(kind, str(f), str(lv), bases[str(f)], float(r))
        for f, lv, r in zip(nonbase["factor"], nonbase["level"], nonbase["relativity"], strict=True)
    ]
    base_text = ", ".join(f"{f} = {bases[f]}" for f in factors)

    what = {
        "frequency": M(
            "claim frequency (claims per unit of exposure)", "frekuensi klaim (klaim per unit eksposur)"
        ),
        "severity": M(
            "claim severity (average cost of one claim)", "severitas klaim (biaya rata-rata satu klaim)"
        ),
        "pure_premium": M(
            "pure premium (claim cost per unit of exposure)", "premi murni (biaya klaim per unit eksposur)"
        ),
    }[kind]
    model_name = {
        "frequency": M(
            "Poisson GLM with a log link and log(exposure) offset",
            "GLM Poisson, link log, offset log(eksposur)",
        ),
        "severity": M(
            "Gamma GLM with a log link, weighted by claim counts",
            "GLM Gamma, link log, berbobot jumlah klaim",
        ),
        "pure_premium": M(
            "Tweedie GLM (power {p}) with a log link, weighted by exposure",
            "GLM Tweedie (pangkat {p}), link log, berbobot eksposur",
            p=num(var_power, 2),
        ),
    }[kind]
    base_shown = money(base_value) if kind != "frequency" else num(base_value, 4)
    answer = M(
        "Base group ({bt}): {what} = {bv}. Biggest effect: {read}",
        "Kelompok dasar ({bt}): {what} = {bv}. Pengaruh terbesar: {read}",
        bt=base_text,
        what=what,
        bv=base_shown,
        read=_reading(
            kind, str(big["factor"]), str(big["level"]), bases[str(big["factor"])], float(big["relativity"])
        ),
    )
    if kind == "frequency":
        offset_msg = M(
            " Exposure (how long each policy was covered, e.g. half a year = 0.5) enters as an offset: a policy "
            "covered for a full year is expected to have twice the claims of one covered for half a year.",
            " Eksposur (berapa lama polis menanggung risiko, misalnya setengah tahun = 0,5) masuk sebagai offset: "
            "polis setahun penuh diharapkan punya klaim dua kali polis setengah tahun.",
        )
    elif kind == "severity":
        offset_msg = M(
            " Only the {n} rows with claims are used, and each row's average cost counts as many times as it has "
            "claims.",
            " Hanya {n} baris yang punya klaim yang dipakai, dan biaya rata-rata tiap baris dihitung sebanyak jumlah "
            "klaimnya.",
            n=f"{len(y):,}",
        )
    else:
        offset_msg = M(
            " The model looks at claim cost per unit of exposure (for example per policy year), and a policy covered "
            "longer counts more.",
            " Model melihat biaya klaim per unit eksposur (misalnya per tahun polis), dan polis yang lebih lama "
            "ditanggung dihitung lebih berat.",
        )
    if len(unclear):
        unclear_msg = M(
            " {n} relativit{ies} ({list}) {have} an interval that includes 1, so the data cannot tell {them} apart "
            "from the base group yet.",
            " {n} relativitas ({list}) punya interval yang memuat 1, jadi data belum bisa membedakannya dari "
            "kelompok dasar.",
            n=len(unclear),
            ies="ies" if len(unclear) > 1 else "y",
            have="have" if len(unclear) > 1 else "has",
            them="them" if len(unclear) > 1 else "it",
            list=", ".join(f"{f} = {lv}" for f, lv in zip(unclear["factor"], unclear["level"], strict=True)),
        )
    else:
        unclear_msg = M(
            " Every relativity's interval excludes 1, so each level clearly differs from its base.",
            " Interval setiap relativitas tidak memuat 1, jadi setiap tingkat jelas berbeda dari dasarnya.",
        )
    meaning = M(
        "A relativity is a multiplier: the base level of each factor counts as 1, and a level with 1.5 has 1.5 "
        "times the base value when everything else is the same. To price a policy, multiply the base value by "
        "the relativity of each of its levels.{off}{unclear}",
        "Relativitas adalah pengali: tingkat dasar tiap faktor bernilai 1, dan tingkat dengan 1,5 berarti 1,5 kali "
        "nilai dasar bila hal lain sama. Untuk menghitung harga sebuah polis, kalikan nilai dasar dengan "
        "relativitas setiap tingkatnya.{off}{unclear}",
        off=offset_msg,
        unclear=unclear_msg,
    )
    if not converged:  # pragma: no cover - IRLS on these families converges on valid data
        meaning = meaning + M(
            "Warning: the fit did not fully settle; check for levels with very few policies.",
            "Peringatan: model belum benar-benar konvergen; periksa tingkat dengan polis sangat sedikit.",
        )
    next_step = {
        "frequency": M(
            "Fit the cost of a claim with pm.pricing_glm(..., kind='severity') and multiply the two sets of "
            "relativities (or fit kind='pure_premium' directly). Then use pm.rate_indication for the overall price "
            "level, and pm.credibility for levels with little data.",
            "Modelkan biaya per klaim dengan pm.pricing_glm(..., kind='severity') lalu kalikan kedua set relativitas "
            "(atau langsung kind='pure_premium'). Lalu gunakan pm.rate_indication untuk tingkat harga keseluruhan, "
            "dan pm.credibility untuk tingkat yang datanya sedikit.",
        ),
        "severity": M(
            "Multiply these by the frequency relativities from pm.pricing_glm(..., kind='frequency') to get the pure "
            "premium relativities. Then use pm.rate_indication for the overall price level.",
            "Kalikan relativitas ini dengan relativitas frekuensi dari pm.pricing_glm(..., kind='frequency') untuk "
            "mendapat relativitas premi murni. Lalu gunakan pm.rate_indication untuk tingkat harga keseluruhan.",
        ),
        "pure_premium": M(
            "Compare with the frequency and severity models to see where each effect comes from. Then use "
            "pm.rate_indication for the overall price level, and pm.credibility for levels with little data.",
            "Bandingkan dengan model frekuensi dan severitas untuk melihat asal setiap pengaruh. Lalu gunakan "
            "pm.rate_indication untuk tingkat harga keseluruhan, dan pm.credibility untuk tingkat yang datanya "
            "sedikit.",
        ),
    }[kind]
    figures = [
        Figure(M("base value", "nilai dasar"), base_value, base_shown),
        Figure(M("largest relativity", "relativitas terbesar"), float(nonbase["relativity"].max())),
        Figure(M("deviance", "devians"), deviance),
    ]
    if aic is not None:
        figures.append(Figure(M("AIC", "AIC"), aic))
    return calc(
        name=M("Rating GLM: {what}", "GLM tarif: {what}", what=what),
        key="pricing_glm",
        works_out=M(
            "How much each rating factor multiplies the {what}, from a {model}.",
            "Seberapa besar tiap faktor tarif mengalikan {what}, dengan {model}.",
            what=what,
            model=model_name,
        ),
        answer=answer,
        meaning=meaning,
        next_step=next_step,
        figures=figures,
        tables={"relativities": table},
        table_titles={
            "relativities": M(
                "Relativities ({lv} intervals; base level = 1)",
                "Relativitas (interval {lv}; tingkat dasar = 1)",
                lv=pct(level, 0),
            )
        },
        values={
            "base_value": base_value,
            "relativities": rel_dict,
            "base_levels": bases,
            "readings": {"en": [m.render("en") for m in readings], "id": [m.render("id") for m in readings]},
            "coefficients": dict(
                zip(["intercept"] + [f"{f}={lv}" for f, lv in names], coef.tolist(), strict=True)
            ),
            "deviance": deviance,
            "null_deviance": null_dev,
            "aic": aic,
            "dispersion": dispersion,
            "n": len(y),
            "kind": kind,
            "var_power": var_power if kind == "pure_premium" else None,
            "converged": converged,
        },
        warning=None if converged else True,
        plotter=_glm_plot,
    )


# ----------------------------------------------------------------------------------------------
# rate_indication
# ----------------------------------------------------------------------------------------------


def _rate_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    t = result.tables["years"]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    col = "loss_ratio" if "loss_ratio" in t.columns else "pure_premium"
    ax.bar(t["year"].astype(str), t[col], color="#1d4ed8", **kwargs)
    if col == "loss_ratio":
        ax.axhline(
            result.values["permissible_loss_ratio"], color="#b45309", linestyle="--", label="permissible"
        )
        ax.legend()
    ax.set_ylabel(col.replace("_", " "))
    ax.set_title(result.name("en"))
    return ax


def rate_indication(
    earned_premium: Any,
    losses: Any,
    *,
    method: str = "loss_ratio",
    exposures: Any = None,
    development_factors: Any = 1.0,
    loss_trend: Any = 1.0,
    premium_trend: Any = 1.0,
    lae_factor: float = 1.0,
    fixed_expense_ratio: float = 0.0,
    fixed_expense_per_exposure: float = 0.0,
    variable_expense_ratio: float = 0.0,
    profit: float = 0.0,
    credibility: float = 1.0,
    complement: float = 0.0,
    year_weights: Any = None,
    years: Any = None,
) -> CalcResult:
    """Overall rate indication: by how much should prices go up or down?

    Parameters
    ----------
    earned_premium : number or list of numbers
        Earned premium for each experience year, at *current* rates (on-level premium). Needed for
        the loss ratio method; for the pure premium method it is optional (give it to get the
        change as a percentage) and can be ``None``.
    losses : number or list of numbers
        Reported losses (with loss adjustment expense, LAE, if you have it) for each year.
    method : {"loss_ratio", "pure_premium"}, default "loss_ratio"
    exposures : number or list of numbers, optional
        Earned exposures (for example car-years) for each year; needed for the pure premium method.
    development_factors : number or list, default 1.0
        Age-to-ultimate factors that grow reported losses to their final (ultimate) value, for
        example from pm.chain_ladder.
    loss_trend, premium_trend : number or list, default 1.0
        Factors that move each year's losses and premium to the future period the new rates will
        cover (for example 1.05 for two years of 2.5% trend).
    lae_factor : float, default 1.0
        Multiplier for loss adjustment expense not already in ``losses`` (for example 1.10).
    fixed_expense_ratio : float, default 0.0
        Fixed expenses as a share of premium (loss ratio method).
    fixed_expense_per_exposure : float, default 0.0
        Fixed expenses per exposure (pure premium method).
    variable_expense_ratio : float, default 0.0
        Expenses that move with premium (commission, premium tax) as a share of premium.
    profit : float, default 0.0
        Target profit as a share of premium (the underwriting profit provision).
    credibility : float, default 1.0
        How much to trust this experience (0 to 1), for example from pm.credibility.
    complement : float, default 0.0
        The rate change used for the rest of the weight (1 - credibility), for example the trend
        in present rates or a larger group's indication. 0.0 means "no change".
    year_weights : list of numbers, optional
        Weights for each year's loss ratio (or pure premium), e.g. ``[0.2, 0.3, 0.5]``. Left out,
        the years are pooled (total losses / total premium).
    years : list, optional
        Labels for the years, used in the table.

    Returns
    -------
    CalcResult
        ``values["indicated_change"]`` is the change from the experience alone and
        ``values["credibility_weighted_change"]`` the change after credibility weighting (the
        answer). The ``years`` table shows each step for each year.

    Notes
    -----
    Loss ratio method: change = (projected loss & LAE ratio + fixed expense ratio) /
    (1 - variable expense ratio - profit) - 1. Pure premium method: indicated average rate =
    (projected pure premium + fixed expense per exposure) / (1 - variable expense ratio - profit),
    compared with the current average premium. Credibility weighting:
    Z x indicated change + (1 - Z) x complement. Werner & Modlin, *Basic Ratemaking*, chapter 8
    (overall indication) and chapter 12 (credibility).

    Examples
    --------
    >>> from plainmetrics.insurance_pricing import rate_indication
    >>> r = rate_indication(1000, 650, fixed_expense_ratio=0.065, variable_expense_ratio=0.25, profit=0.05)
    >>> round(r.values["indicated_change"], 4)
    0.0214
    """
    func = "rate_indication"
    if method not in ("loss_ratio", "pure_premium"):
        raise ValueError(f"{func}: method must be 'loss_ratio' or 'pure_premium'; got {method!r}.")
    loss = _vector(losses, "losses", func)
    n = loss.size
    if (loss < 0).any():
        raise ValueError(f"{func}: losses cannot be negative.")
    dev = _vector(development_factors, "development_factors", func, n)
    ltr = _vector(loss_trend, "loss_trend", func, n)
    ptr = _vector(premium_trend, "premium_trend", func, n)
    for arr, nm in ((dev, "development_factors"), (ltr, "loss_trend"), (ptr, "premium_trend")):
        if (arr <= 0).any():
            raise ValueError(f"{func}: every value of {nm} must be above 0 (1.0 means no change).")
    lae = _number(lae_factor, "lae_factor", func, low=1.0, high=10.0)
    F = _number(fixed_expense_ratio, "fixed_expense_ratio", func, low=0.0, high=0.99)
    Fe = _number(fixed_expense_per_exposure, "fixed_expense_per_exposure", func, low=0.0)
    V = _number(variable_expense_ratio, "variable_expense_ratio", func, low=0.0, high=0.99)
    Q = _number(profit, "profit", func, low=-0.5, high=0.99)
    Z = _number(credibility, "credibility", func, low=0.0, high=1.0)
    C = _number(complement, "complement", func, low=-0.99, high=10.0)
    permissible = 1.0 - V - Q
    if permissible <= 0:
        raise ValueError(
            f"{func}: variable_expense_ratio + profit must be below 1 (they are shares of premium); got "
            f"{num(V + Q)}."
        )
    if years is None:
        labels = [str(i + 1) for i in range(n)]
    else:
        if isinstance(years, (str, bytes)) or not isinstance(years, Iterable):
            raise TypeError(f"{func}: years must be a list of labels, one per year.")
        labels = [str(y) for y in years]
        if len(labels) != n:
            raise ValueError(f"{func}: years has {len(labels)} labels but there are {n} years of losses.")
    if year_weights is not None:
        yw = _vector(year_weights, "year_weights", func)
        if yw.size != n:
            raise ValueError(f"{func}: year_weights needs one weight per year ({n}); got {yw.size}.")
        if (yw < 0).any() or yw.sum() <= 0:
            raise ValueError(f"{func}: year_weights must be 0 or more and not all 0.")
        yw = yw / yw.sum()
    else:
        yw = None

    ultimate = loss * dev * lae
    projected = ultimate * ltr
    table = pd.DataFrame({"year": labels})
    prem: np.ndarray | None = None
    if earned_premium is not None:
        prem = _vector(earned_premium, "earned_premium", func, n)
        if (prem <= 0).any():
            raise ValueError(f"{func}: earned_premium must be above 0 in every year.")
        table["earned_premium"] = prem
        table["trended_premium"] = prem * ptr
    table["losses"] = loss
    table["development_factor"] = dev
    table["ultimate_losses"] = ultimate
    table["loss_trend"] = ltr
    table["projected_losses"] = projected

    current_avg: float | None = None
    if method == "loss_ratio":
        if prem is None:
            raise ValueError(f"{func}: the loss ratio method needs earned_premium (at current rates).")
        tp = prem * ptr
        lr_years = projected / tp
        table["loss_ratio"] = lr_years
        proj = float(projected.sum() / tp.sum()) if yw is None else float(yw @ lr_years)
        indicated = (proj + F) / permissible - 1.0
        indicated_rate: float | None = None
        key_label = M("projected loss & LAE ratio", "rasio kerugian & LAE proyeksi")
        key_shown = pct(proj)
        works = M(
            "(projected loss ratio {lr} + fixed expenses {f}) / (1 - variable expenses {v} - profit {q}) - 1.",
            "(rasio kerugian proyeksi {lr} + biaya tetap {f}) / (1 - biaya variabel {v} - laba {q}) - 1.",
            lr=pct(proj),
            f=pct(F),
            v=pct(V),
            q=pct(Q),
        )
    else:
        if exposures is None:
            raise ValueError(
                f"{func}: the pure premium method needs exposures (for example car-years per year)."
            )
        ex = _vector(exposures, "exposures", func, n)
        if (ex <= 0).any():
            raise ValueError(f"{func}: exposures must be above 0 in every year.")
        table.insert(1, "exposure", ex)
        pp_years = projected / ex
        table["pure_premium"] = pp_years
        proj = float(projected.sum() / ex.sum()) if yw is None else float(yw @ pp_years)
        indicated_rate = (proj + Fe) / permissible
        key_label = M("projected pure premium", "premi murni proyeksi")
        key_shown = money(proj)
        works = M(
            "(projected pure premium {pp} + fixed expense per exposure {fe}) / (1 - variable expenses {v} - "
            "profit {q}) = indicated average rate.",
            "(premi murni proyeksi {pp} + biaya tetap per eksposur {fe}) / (1 - biaya variabel {v} - laba {q}) = "
            "tarif rata-rata yang diindikasikan.",
            pp=money(proj),
            fe=money(Fe),
            v=pct(V),
            q=pct(Q),
        )
        if prem is not None:
            current_avg = float((prem * ptr).sum() / ex.sum())
            indicated = indicated_rate / current_avg - 1.0
        else:
            if Z < 1:
                raise ValueError(
                    f"{func}: to credibility-weight the pure premium indication, give earned_premium so the change "
                    "can be worked out as a percentage."
                )
            indicated = float("nan")
    weighted = Z * indicated + (1.0 - Z) * C if math.isfinite(indicated) else float("nan")

    figures = [Figure(key_label, proj, key_shown)]
    if indicated_rate is not None:
        figures.append(
            Figure(
                M("indicated average rate", "tarif rata-rata indikasi"), indicated_rate, money(indicated_rate)
            )
        )
    figures.append(
        Figure(M("permissible loss ratio", "rasio kerugian yang diizinkan"), permissible, pct(permissible))
    )
    if math.isfinite(weighted):
        figures.append(Figure(M("indicated change", "perubahan indikasi"), indicated, pct(indicated)))
        figures.append(
            Figure(
                M("credibility-weighted change", "perubahan tertimbang kredibilitas"), weighted, pct(weighted)
            )
        )
        if weighted > 0.0005:
            move = M("Raise rates by {w}", "Naikkan tarif sebesar {w}", w=pct(weighted))
        elif weighted < -0.0005:
            move = M("Lower rates by {w}", "Turunkan tarif sebesar {w}", w=pct(-weighted))
        else:
            move = M(
                "Keep rates as they are (change {w})", "Pertahankan tarif (perubahan {w})", w=pct(weighted)
            )
        if Z < 1:
            answer = M(
                "{move}. The experience alone says {ind}; with credibility {z} it is blended with the complement "
                "{c}: {z} x {ind} + {rest} x {c}.",
                "{move}. Pengalaman sendiri menunjukkan {ind}; dengan kredibilitas {z} angka itu dicampur dengan "
                "pelengkap {c}: {z} x {ind} + {rest} x {c}.",
                move=move,
                ind=pct(indicated),
                z=num(Z),
                rest=num(1 - Z),
                c=pct(C),
            )
        else:
            answer = M("{move}.", "{move}.", move=move)
    else:
        answer = M(
            "The indicated average rate is {r} per exposure. Give earned_premium to see it as a percentage change.",
            "Tarif rata-rata yang diindikasikan adalah {r} per eksposur. Beri earned_premium untuk melihatnya sebagai "
            "persentase perubahan.",
            r=money(indicated_rate),
        )
    meaning = M(
        "Losses are first grown to their final (ultimate) value with development factors, then moved to the future "
        "period with trend. Out of each unit of premium, {perm} is left for claims after variable expenses and profit "
        "(the permissible loss ratio); the new rate is set so the expected claims and fixed costs fit in that space. "
        "Credibility says how much the company's own data is trusted (1 = fully). {extra}",
        "Kerugian lebih dulu ditumbuhkan ke nilai akhirnya (ultimat) dengan faktor perkembangan, lalu dibawa ke periode "
        "mendatang dengan tren. Dari setiap satu unit premi, {perm} tersisa untuk klaim setelah biaya variabel dan laba "
        "(rasio kerugian yang diizinkan); tarif baru disetel agar klaim dan biaya tetap yang diharapkan muat di ruang "
        "itu. Kredibilitas menunjukkan seberapa besar data perusahaan sendiri dipercaya (1 = sepenuhnya). {extra}",
        perm=pct(permissible),
        extra=M(
            "LAE (loss adjustment expense) is the cost of handling claims; the loss ratio is claims / premium.",
            "LAE (biaya penanganan klaim) ikut dihitung; rasio kerugian = klaim / premi.",
        )
        if method == "loss_ratio"
        else M(
            "The pure premium is the expected claim cost for one unit of exposure (for example one car for a year).",
            "Premi murni adalah biaya klaim yang diharapkan untuk satu unit eksposur (misalnya satu mobil selama "
            "setahun).",
        ),
    )
    return calc(
        name=M(
            "Rate indication ({m} method)",
            "Indikasi tarif (metode {m})",
            m=M("loss ratio", "rasio kerugian")
            if method == "loss_ratio"
            else M("pure premium", "premi murni"),
        ),
        key="rate_indication",
        works_out=works,
        answer=answer,
        meaning=meaning,
        next_step=M(
            "Spread the overall change across the rating factors with relativities from pm.pricing_glm, and check "
            "how much to trust the data with pm.credibility.",
            "Sebarkan perubahan keseluruhan ke faktor-faktor tarif dengan relativitas dari pm.pricing_glm, dan periksa "
            "seberapa besar data bisa dipercaya dengan pm.credibility.",
        ),
        figures=figures,
        tables={"years": table},
        table_titles={
            "years": M("Each experience year, step by step", "Setiap tahun pengalaman, langkah demi langkah")
        },
        values={
            "indicated_change": indicated if math.isfinite(indicated) else None,
            "credibility_weighted_change": weighted if math.isfinite(weighted) else None,
            "projected_loss_ratio": proj if method == "loss_ratio" else None,
            "projected_pure_premium": proj if method == "pure_premium" else None,
            "indicated_average_rate": indicated_rate,
            "current_average_premium": current_avg,
            "permissible_loss_ratio": permissible,
            "credibility": Z,
            "complement": C,
            "method": method,
        },
        warning=None,
        plotter=_rate_plot,
    )


# ----------------------------------------------------------------------------------------------
# credibility
# ----------------------------------------------------------------------------------------------


def _long_from_wide(
    df: pd.DataFrame, ratios: Sequence[str], weights: Sequence[str] | None, group: str | None, func: str
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    for c in list(ratios) + list(weights or []):
        if not isinstance(c, str) or c not in df.columns:
            raise ValueError(f"{func}: there is no column called {c!r}.")
    if weights is not None and len(weights) != len(ratios):
        raise ValueError(f"{func}: give one weight column for each ratio column ({len(ratios)}).")
    R = df[list(ratios)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    W = (
        df[list(weights)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if weights is not None
        else np.where(np.isnan(R), np.nan, 1.0)
    )
    if not np.array_equal(np.isnan(R), np.isnan(W)):
        raise ValueError(f"{func}: a ratio is missing where its weight is not (or the other way round).")
    labels = df[group].astype(str).tolist() if group is not None else [str(i + 1) for i in range(len(df))]
    xs = [r[~np.isnan(r)] for r in R]
    ws = [w[~np.isnan(w)] for w in W]
    return labels, xs, ws


def _bs_core(xs: list[np.ndarray], ws: list[np.ndarray], estimator: str) -> dict[str, Any]:
    """Buhlmann-Straub nonparametric estimators, exactly as actuar:::bstraub."""
    wsum = np.array([w.sum() for w in ws])
    xbar = np.array([float(w @ x) / s for x, w, s in zip(xs, ws, wsum, strict=True)])
    n_groups = len(xs)
    n_total = sum(x.size for x in xs)
    s2 = sum(float(w @ (x - m) ** 2) for x, w, m in zip(xs, ws, xbar, strict=True)) / (n_total - n_groups)
    W = float(wsum.sum())
    xw = float(wsum @ xbar) / W
    a = W * (float(wsum @ (xbar - xw) ** 2) - (n_groups - 1) * s2) / (W**2 - float((wsum**2).sum()))
    iterations = 0
    allw = np.concatenate(ws)
    if estimator == "iterative" and np.ptp(allw) > math.sqrt(np.finfo(float).eps):
        if a > 0:
            while True:
                iterations += 1
                a_old = a
                z = 1.0 / (1.0 + s2 / (wsum * a))
                xz = float(z @ xbar) / float(z.sum())
                a = float(z @ (xbar - xz) ** 2) / (n_groups - 1)
                if a <= 0 or abs((a - a_old) / a_old) < math.sqrt(np.finfo(float).eps) or iterations >= 100:
                    break
        else:
            a = 0.0
    if a > 0:
        z = 1.0 / (1.0 + s2 / (wsum * a))
        collective = float(z @ xbar) / float(z.sum())
    else:
        z = np.zeros(n_groups)
        collective = xw
    return {
        "s2": s2,
        "a": a,
        "z": z,
        "xbar": xbar,
        "wsum": wsum,
        "collective": collective,
        "iterations": iterations,
    }


def _cred_plot(result: CalcResult, ax: Any = None, **kwargs: Any) -> Any:
    plt = need_matplotlib()
    t = result.tables["groups"]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(t))
    if "individual_mean" in t.columns:
        ax.bar(x - 0.2, t["individual_mean"], width=0.4, label="own mean", color="#9ca3af", **kwargs)
        ax.bar(x + 0.2, t["credibility_premium"], width=0.4, label="credibility premium", color="#1d4ed8")
        ax.axhline(result.values["collective_mean"], color="#b45309", linestyle="--", label="collective mean")
        ax.legend()
    else:
        ax.bar(x, t["credibility_factor"], color="#1d4ed8", **kwargs)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("credibility factor Z")
    ax.set_xticks(x)
    ax.set_xticklabels(t["group"].astype(str))
    ax.set_title(result.name("en"))
    return ax


def _array_like(x: Any, name: str, func: str, n: int) -> np.ndarray:
    """One number, or one number per group, as an array of length n."""
    try:
        arr = np.atleast_1d(np.asarray(x, dtype=float)) if not isinstance(x, (str, bytes, bool)) else None
    except (TypeError, ValueError):
        arr = None
    if arr is None or arr.ndim != 1 or arr.size not in (1, n) or not np.isfinite(arr).all():
        raise ValueError(f"{func}: {name} must be one number or one number per group ({n}).")
    return np.repeat(arr, n) if arr.size == 1 else arr


def _limited(
    data: Any,
    *,
    claims: str | None,
    group: str | None,
    p: float,
    k: float,
    target: str,
    cv: float | None,
    observed: Any,
    complement: Any,
    func: str,
) -> CalcResult:
    p = _number(p, "p", func, low=0.5, high=0.9999)
    k = _number(k, "k", func, low=0.001, high=0.5)
    if target not in _KINDS:
        raise ValueError(f"{func}: target must be 'frequency', 'severity' or 'pure_premium'; got {target!r}.")
    if target == "frequency":
        factor = 1.0
        cvv: float | None = None
    else:
        if cv is None:
            raise ValueError(
                f"{func}: target={target!r} needs cv, the coefficient of variation of one claim's cost "
                "(standard deviation / mean)."
            )
        cvv = _number(cv, "cv", func, low=0.0, high=100.0)
        factor = cvv**2 if target == "severity" else 1.0 + cvv**2
    z = float(stats.norm.ppf((1.0 + p) / 2.0))
    n0 = (z / k) ** 2
    n_full = n0 * factor
    if isinstance(data, pd.DataFrame):
        df = _frame(data, func)
        counts = _values(df, _need(df, claims, "claims", func), func)
        g_col = _lookup(df, group, "group", func)
        labels = df[g_col].astype(str).tolist() if g_col is not None else [str(i + 1) for i in range(len(df))]
    elif isinstance(data, Mapping):
        labels = [str(key) for key in data]
        try:
            counts = np.asarray(list(data.values()), dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{func}: the number of claims must be numbers.") from exc
    else:
        if isinstance(data, (str, bytes, bool)) or data is None:
            raise TypeError(f"{func}: give the number of claims as a number, a list, a dict or a table.")
        try:
            counts = np.atleast_1d(np.asarray(data, dtype=float))
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{func}: the number of claims must be numbers.") from exc
        labels = (
            [str(i) for i in data.index]
            if isinstance(data, pd.Series)
            else [str(i + 1) for i in range(counts.size)]
        )
    if counts.ndim != 1 or counts.size == 0 or counts.size > MAX_GROUPS:
        raise ValueError(f"{func}: give between 1 and {MAX_GROUPS:,} claim counts.")
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError(f"{func}: claim counts must be numbers, 0 or more.")
    m = counts.size
    Zs = np.minimum(1.0, np.sqrt(counts / n_full))
    table = pd.DataFrame({"group": labels, "claims": counts, "credibility_factor": Zs})
    values: dict[str, Any] = {
        "full_standard": n_full,
        "full_standard_rounded": int(round(n_full)),
        "n0": n0,
        "z": z,
        "p": p,
        "k": k,
        "target": target,
        "cv": cvv,
        "credibility_factor": Zs if m > 1 else float(Zs[0]),
    }
    if (observed is None) != (complement is None):
        raise ValueError(f"{func}: give both observed and complement to get credibility-weighted estimates.")
    if observed is not None:
        obs = _array_like(observed, "observed", func, m)
        comp = _array_like(complement, "complement", func, m)
        prem = Zs * obs + (1.0 - Zs) * comp
        table["observed"] = obs
        table["complement"] = comp
        table["credibility_premium"] = prem
        values["credibility_premium"] = prem if m > 1 else float(prem[0])
    std_text = {
        "frequency": M("(z / k)^2", "(z / k)^2"),
        "severity": M("(z / k)^2 x CV^2", "(z / k)^2 x CV^2"),
        "pure_premium": M("(z / k)^2 x (1 + CV^2)", "(z / k)^2 x (1 + CV^2)"),
    }[target]
    full = int((Zs >= 1).sum())
    if m == 1:
        answer = M(
            "Full credibility needs {nf} claims; with {n} claims the credibility factor is Z = {z}.",
            "Kredibilitas penuh butuh {nf} klaim; dengan {n} klaim faktor kredibilitasnya Z = {z}.",
            nf=num(n_full, 0),
            n=num(float(counts[0]), 0),
            z=num(float(Zs[0])),
        )
    else:
        answer = M(
            "Full credibility needs {nf} claims; {full} of {m} groups {verb} it, the others get Z = sqrt(claims / "
            "{nf}).",
            "Kredibilitas penuh butuh {nf} klaim; {full} dari {m} kelompok mencapainya, sisanya mendapat Z = "
            "akar(klaim / {nf}).",
            nf=num(n_full, 0),
            full=full,
            m=m,
            verb="reaches" if full == 1 else "reach",
        )
    return calc(
        name=M("Limited fluctuation credibility", "Kredibilitas fluktuasi terbatas"),
        key="credibility",
        works_out=M(
            "How many claims you need before your own data can be fully trusted: {std}, with z = {z} for being "
            "{p} sure that the estimate is within {k} of the truth.",
            "Berapa banyak klaim yang dibutuhkan agar data sendiri bisa dipercaya penuh: {std}, dengan z = {z} agar "
            "{p} yakin taksiran berada dalam {k} dari nilai sebenarnya.",
            std=std_text,
            z=num(z, 4),
            p=pct(p, 0),
            k=pct(k, 0),
        ),
        answer=answer,
        meaning=M(
            "Credibility Z is how much weight your own data gets (0 = none, 1 = all). With fewer claims than the "
            "standard, the estimate is a blend: Z x your own figure + (1 - Z) x a complement (for example the "
            "industry or company-wide figure).",
            "Kredibilitas Z adalah bobot yang diberikan pada data sendiri (0 = tidak ada, 1 = semuanya). Bila klaim "
            "lebih sedikit dari standar, taksirannya campuran: Z x angka sendiri + (1 - Z) x pelengkap (misalnya "
            "angka industri atau seluruh perusahaan).",
        ),
        next_step=M(
            "When you have several groups with a few years each, the Buhlmann method (pm.credibility(..., "
            "method='buhlmann_straub')) sets Z from the data instead of a fixed rule. Use the blended figure in "
            "pm.rate_indication(credibility=Z).",
            "Bila Anda punya beberapa kelompok dengan data beberapa tahun, metode Buhlmann (pm.credibility(..., "
            "method='buhlmann_straub')) menentukan Z dari data, bukan aturan tetap. Gunakan angka campurannya di "
            "pm.rate_indication(credibility=Z).",
        ),
        figures=[
            Figure(M("full credibility standard", "standar kredibilitas penuh"), n_full, num(n_full, 0)),
            Figure(M("z", "z"), z, num(z, 4)),
        ],
        tables={"groups": table},
        table_titles={"groups": M("Credibility of each group", "Kredibilitas tiap kelompok")},
        values=values,
        warning=None,
        plotter=_cred_plot,
    )


def credibility(
    data: Any,
    method: str = "buhlmann",
    *,
    group: str | None = None,
    value: str | None = None,
    weight: str | None = None,
    ratios: Sequence[str] | None = None,
    weights: Any = None,
    estimator: str = "unbiased",
    claims: str | None = None,
    p: float = 0.90,
    k: float = 0.05,
    target: str = "frequency",
    cv: float | None = None,
    observed: Any = None,
    complement: Any = None,
) -> CalcResult:
    """Credibility: how much to trust each group's own experience.

    Parameters
    ----------
    data : DataFrame, 2-D array, number, list or dict
        For ``"buhlmann"`` and ``"buhlmann_straub"``: a long table (one row per group and year,
        with ``group``, ``value`` and, for Buhlmann-Straub, ``weight`` columns), a wide table (one
        row per group, with the year columns named in ``ratios`` and ``weights``), or a 2-D array
        (rows = groups, columns = years). For ``"limited_fluctuation"``: the number of claims, as a
        number, a list, a dict ``{group: claims}`` or a table with a ``claims`` column.
    method : {"buhlmann", "buhlmann_straub", "limited_fluctuation"}, default "buhlmann"
    group, value, weight : str, optional
        Column names in a long table (found by themselves when named ``group``, ``value``,
        ``weight``, ``state``, ``ratio``, ``exposure``...).
    ratios : list of str, optional
        The year columns of a wide table (like actuar's ``ratios = ratio.1:ratio.12``).
    weights : list of str or 2-D array, optional
        The matching weight columns of a wide table, or a 2-D array of weights with a 2-D ``data``.
    estimator : {"unbiased", "iterative"}, default "unbiased"
        Buhlmann-Straub between-group variance: the unbiased estimator or the iterative
        (Bichsel-Straub) pseudo-estimator, as ``actuar::cm(method = "iterative")``.
    claims : str, optional
        The claims column for ``"limited_fluctuation"`` with a table.
    p, k : float, default 0.90 and 0.05
        Limited fluctuation: be ``p`` sure that the estimate is within ``k`` of the truth.
    target : {"frequency", "severity", "pure_premium"}, default "frequency"
        Limited fluctuation: what is estimated. Severity and pure premium need ``cv``.
    cv : float, optional
        Coefficient of variation of one claim's cost (standard deviation / mean).
    observed, complement : number or list, optional
        Limited fluctuation: each group's own figure and the figure to blend it with; gives
        credibility-weighted estimates Z x observed + (1 - Z) x complement.

    Returns
    -------
    CalcResult
        Buhlmann(-Straub): ``values`` has ``collective_mean``, ``within_variance`` (s^2),
        ``between_variance`` (a), ``k`` (= s^2 / a), ``credibility_factor`` (Z per group) and
        ``credibility_premium``. Limited fluctuation: ``full_standard`` (claims for full
        credibility), ``z`` and ``credibility_factor``.

    Notes
    -----
    Matches ``actuar::cm(~state, hachemeister, ratios = ratio.1:ratio.12, weights =
    weight.1:weight.12)`` (Buhlmann-Straub) and ``cm(..., ratios)`` without weights (Buhlmann).
    As in actuar, the collective mean is the credibility-weighted mean of the group means and a
    negative between-group variance is set to 0 (then every Z = 0). Limited fluctuation: full
    standard (z / k)^2 claims for frequency, times CV^2 for severity and (1 + CV^2) for pure
    premium; partial credibility Z = sqrt(n / n_full), at most 1 (p = 0.90, k = 0.05 gives 1,082
    claims). Klugman, Panjer & Willmot, *Loss Models*, credibility chapters; Buhlmann & Gisler,
    *A Course in Credibility Theory*, chapter 4; Werner & Modlin, *Basic Ratemaking*, chapter 12.

    Examples
    --------
    >>> import numpy as np
    >>> from plainmetrics.insurance_pricing import credibility
    >>> y = np.array([[3, 5, 4, 4], [5, 4, 6, 5], [8, 9, 7, 8]])
    >>> round(float(credibility(y).values["credibility_factor"][0]), 4)
    0.9615
    >>> credibility(1082, method="limited_fluctuation").values["full_standard_rounded"]
    1082
    """
    func = "credibility"
    if method not in ("buhlmann", "buhlmann_straub", "limited_fluctuation"):
        raise ValueError(
            f"{func}: method must be 'buhlmann', 'buhlmann_straub' or 'limited_fluctuation'; got {method!r}."
        )
    if method == "limited_fluctuation":
        return _limited(
            data,
            claims=claims,
            group=group,
            p=p,
            k=k,
            target=target,
            cv=cv,
            observed=observed,
            complement=complement,
            func=func,
        )
    if estimator not in ("unbiased", "iterative"):
        raise ValueError(f"{func}: estimator must be 'unbiased' or 'iterative'; got {estimator!r}.")
    straub = method == "buhlmann_straub"
    if not straub and (weight is not None or weights is not None):
        raise ValueError(f"{func}: plain Buhlmann uses no weights; use method='buhlmann_straub' to use them.")
    if (
        isinstance(data, (list, tuple))
        and data
        and all(isinstance(r, (list, tuple, np.ndarray)) for r in data)
    ):
        data = np.asarray(data, dtype=object)  # a list of rows (one per group): treat it as an array
    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(
                f"{func}: an array must be 2-D (rows = groups, columns = years), with the same number of years in "
                "every row (use NaN for a missing year)."
            )
        try:
            values = np.asarray(data, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{func}: the array must hold numbers.") from exc
        cols = [f"y{j + 1}" for j in range(values.shape[1])]
        df = pd.DataFrame(values, columns=cols)
        wcols: list[str] | None = None
        if weights is not None:
            try:
                warr = np.asarray(weights, dtype=float)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{func}: weights must be numbers, in the same shape as the data.") from exc
            if warr.shape != data.shape:
                raise ValueError(f"{func}: weights must have the same shape as data {data.shape}.")
            wcols = [f"w{j + 1}" for j in range(data.shape[1])]
            df = pd.concat([df, pd.DataFrame(warr, columns=wcols)], axis=1)
        elif straub:
            raise ValueError(
                f"{func}: Buhlmann-Straub needs weights (for example exposures) for every value."
            )
        labels, xs, ws = _long_from_wide(df, cols, wcols, None, func)
    else:
        df = _frame(data, func)
        if ratios is not None:
            if isinstance(ratios, str) or not isinstance(ratios, Sequence):
                raise TypeError(f"{func}: ratios must be a list of column names.")
            if weights is not None and (isinstance(weights, str) or not isinstance(weights, Sequence)):
                raise TypeError(f"{func}: weights must be a list of column names, one per ratio column.")
            if straub and weights is None:
                raise ValueError(
                    f"{func}: Buhlmann-Straub needs weights=[...], one weight column per ratio column."
                )
            g = _lookup(df, group, "group", func)
            labels, xs, ws = _long_from_wide(
                df, list(ratios), None if weights is None else list(weights), g, func
            )
        else:
            g = _need(df, group, "group", func)
            v = _need(df, value, "value", func)
            x_all = pd.to_numeric(df[v], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(x_all).all():
                raise ValueError(f"{func}: column {v!r} must hold numbers in every row.")
            w_all = _values(df, _need(df, weight, "weight", func), func) if straub else np.ones(len(df))
            keys = df[g].astype(str).to_numpy()
            labels = list(dict.fromkeys(keys))
            xs = [x_all[keys == lab] for lab in labels]
            ws = [w_all[keys == lab] for lab in labels]
    if len(labels) > MAX_GROUPS or max(x.size for x in xs) > MAX_PERIODS:
        raise ValueError(f"{func} handles up to {MAX_GROUPS:,} groups and {MAX_PERIODS} periods per group.")
    if len(labels) < 2:
        raise ValueError(f"{func}: credibility compares groups, so it needs at least 2 groups.")
    allw = np.concatenate(ws)
    if not np.isfinite(allw).all() or (allw < 0).any():
        raise ValueError(f"{func}: weights must be numbers, 0 or more.")
    if any(w.sum() <= 0 for w in ws):
        raise ValueError(f"{func}: every group needs some weight above 0.")
    if sum(x.size for x in xs) - len(xs) < 1:
        raise ValueError(f"{func}: at least one group needs two or more periods, to see how much it varies.")
    if not np.isfinite(np.concatenate(xs)).all():
        raise ValueError(f"{func}: the values must be numbers.")
    est = _bs_core(xs, ws, estimator if straub else "unbiased")
    z = est["z"]
    prem = est["collective"] + z * (est["xbar"] - est["collective"])
    a, s2 = est["a"], est["s2"]
    kk = s2 / a if a > 0 else float("inf")
    table = pd.DataFrame(
        {
            "group": labels,
            "periods": [x.size for x in xs],
            "weight": est["wsum"],
            "individual_mean": est["xbar"],
            "credibility_factor": z,
            "credibility_premium": prem,
        }
    )
    lo, hi = int(np.argmin(z)), int(np.argmax(z))
    name = (
        M("Buhlmann-Straub credibility", "Kredibilitas Buhlmann-Straub")
        if straub
        else M("Buhlmann credibility", "Kredibilitas Buhlmann")
    )
    weight_word = (
        M("weight (for example exposure)", "bobot (misalnya eksposur)")
        if straub
        else M("number of years", "jumlah tahun")
    )
    if a > 0:
        if np.ptp(z) < 1e-12:
            answer = M(
                "Collective mean {cm}. Every group gets the same credibility Z = {z} (they have the same {ww}); each "
                "group's premium is Z x its own mean + (1 - Z) x {cm}.",
                "Rata-rata kolektif {cm}. Setiap kelompok mendapat kredibilitas yang sama, Z = {z} ({ww} mereka "
                "sama); premi tiap kelompok = Z x rata-ratanya sendiri + (1 - Z) x {cm}.",
                cm=num(est["collective"]),
                z=num(float(z[0])),
                ww=weight_word,
            )
        else:
            answer = M(
                "Collective mean {cm}. Credibility Z runs from {zlo} (group {glo}) to {zhi} (group {ghi}); each "
                "group's premium is Z x its own mean + (1 - Z) x {cm}.",
                "Rata-rata kolektif {cm}. Kredibilitas Z berkisar dari {zlo} (kelompok {glo}) sampai {zhi} "
                "(kelompok {ghi}); premi tiap kelompok = Z x rata-ratanya sendiri + (1 - Z) x {cm}.",
                cm=num(est["collective"]),
                zlo=num(float(z[lo])),
                glo=labels[lo],
                zhi=num(float(z[hi])),
                ghi=labels[hi],
            )
        meaning = M(
            "Z = {wt} / ({wt} + k), with k = s^2 / a = {k}. s^2 = {s2} is how much a group bounces around from year "
            "to year; a = {a} is how much the groups truly differ. Groups with more {ww} get a Z closer to 1, so "
            "their own experience counts more.",
            "Z = {wt} / ({wt} + k), dengan k = s^2 / a = {k}. s^2 = {s2} menunjukkan seberapa besar satu kelompok "
            "naik-turun dari tahun ke tahun; a = {a} menunjukkan seberapa besar kelompok benar-benar berbeda. Kelompok "
            "dengan {ww} lebih banyak mendapat Z lebih dekat ke 1, jadi pengalamannya sendiri lebih dihitung.",
            wt=M("weight", "bobot") if straub else M("years", "tahun"),
            k=num(kk),
            s2=num(s2),
            a=num(a),
            ww=weight_word,
        )
        warning: bool | None = None
    else:
        answer = M(
            "The groups do not differ more than chance would make them (between-group variance a = {a} <= 0), so "
            "Z = 0 for every group and each group's premium is the overall mean {cm}.",
            "Perbedaan antar kelompok tidak lebih besar dari yang bisa terjadi karena kebetulan (varians antar "
            "kelompok a = {a} <= 0), jadi Z = 0 untuk setiap kelompok dan premi tiap kelompok adalah rata-rata "
            "keseluruhan {cm}.",
            a=num(a),
            cm=num(est["collective"]),
        )
        meaning = M(
            "s^2 = {s2} (year-to-year noise inside a group) is large compared with the differences between groups, "
            "so no group's own experience can be trusted over the overall mean.",
            "s^2 = {s2} (naik-turun dari tahun ke tahun dalam kelompok) besar dibanding perbedaan antar kelompok, jadi "
            "pengalaman kelompok sendiri belum bisa dipercaya lebih dari rata-rata keseluruhan.",
            s2=num(s2),
        )
        warning = True
    return calc(
        name=name,
        key="credibility",
        works_out=M(
            "How much to trust each group's own average versus the average of all groups, from the year-to-year "
            "noise inside groups and the real differences between them.",
            "Seberapa besar rata-rata kelompok sendiri bisa dipercaya dibanding rata-rata semua kelompok, dari "
            "naik-turun tahunan dalam kelompok dan perbedaan nyata antar kelompok.",
        ),
        answer=answer,
        meaning=meaning,
        next_step=M(
            "Use the credibility premiums as each group's expected cost, or feed Z into "
            "pm.rate_indication(credibility=Z). To find what drives the differences, fit pm.pricing_glm.",
            "Gunakan premi kredibilitas sebagai biaya harapan tiap kelompok, atau masukkan Z ke "
            "pm.rate_indication(credibility=Z). Untuk mencari penyebab perbedaannya, gunakan pm.pricing_glm.",
        ),
        figures=[
            Figure(M("collective mean", "rata-rata kolektif"), est["collective"]),
            Figure(M("within variance s^2", "varians dalam s^2"), s2),
            Figure(M("between variance a", "varians antar a"), a),
            Figure(M("k = s^2 / a", "k = s^2 / a"), kk),
        ],
        tables={"groups": table},
        table_titles={"groups": M("Credibility premium of each group", "Premi kredibilitas tiap kelompok")},
        values={
            "collective_mean": est["collective"],
            "within_variance": s2,
            "between_variance": a,
            "k": kk,
            "credibility_factor": z,
            "credibility_premium": prem,
            "individual_mean": est["xbar"],
            "weights": est["wsum"],
            "groups": labels,
            "method": method,
            "estimator": estimator if straub else "unbiased",
            "iterations": est["iterations"],
        },
        warning=warning,
        plotter=_cred_plot,
    )
