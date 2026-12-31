"""Dynamic panel data models by GMM (added in 0.4.0).

:func:`arellano_bond` estimates a panel regression with a lag of the outcome
on the right-hand side, such as this year's employment depending on last
year's, by the difference GMM of Arellano and Bond (1991). Ordinary fixed
effects is biased in such models when the panel is short (Nickell, 1981).

The model is differenced to remove each unit's fixed effect, and the
differenced lags of the outcome are instrumented with its levels two or more
periods back. Results follow R's ``plm::pgmm`` (Croissant and Millo, 2008):
one-step or two-step estimates, robust standard errors (Windmeijer, 2005, for
two-step), the Sargan/Hansen test of the instruments and the Arellano-Bond
tests for serial correlation of order 1 and 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._advice_core import Msg
from ._compat import check_alpha
from ._ext import ci_msg, coef, make_result, note, num, num_id, pp, register_test, report
from ._model_report import ModelReport
from ._result import Result

M = Msg

register_test(
    "ab_ar",
    "Arellano-Bond test for serial correlation",
    "Uji Arellano-Bond untuk korelasi serial",
    "the differenced errors are not correlated at this order",
    "galat yang di-differencing tidak berkorelasi pada orde ini",
)
register_test(
    "gmm_overid",
    "Sargan-Hansen test (are the instruments valid?)",
    "Uji Sargan-Hansen (apakah instrumen valid?)",
    "all the instruments are valid (unrelated to the errors)",
    "semua instrumen valid (tidak terkait dengan galat)",
)
register_test(
    "instrument_count",
    "Instrument count check (too many instruments?)",
    "Pemeriksaan jumlah instrumen (terlalu banyak instrumen?)",
    rule_en="keep the number of instruments below the number of units (Roodman, 2009)",
    rule_id="jaga jumlah instrumen di bawah jumlah unit (Roodman, 2009)",
)


@dataclass
class DynamicPanelResults:
    """A fitted dynamic panel model from :func:`arellano_bond`.

    Attributes
    ----------
    params, bse, pvalues : pandas.Series
        Coefficients, robust standard errors and p-values (normal
        distribution, as in plm::pgmm). Time effects are named "year=...".
    nobs : int
        Differenced observations used.
    n_units, n_instruments : int
    sargan, sargan_df, sargan_p : float, int, float
        Sargan-Hansen test of the overidentifying restrictions.
    ar1, ar2 : (z, p) tuples
        Arellano-Bond tests for first- and second-order serial correlation of
        the differenced errors.
    """

    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    nobs: int
    n_units: int
    n_instruments: int
    two_step: bool
    sargan: float
    sargan_df: int
    sargan_p: float
    ar1: tuple[float, float]
    ar2: tuple[float, float]
    wald: tuple[float, int, float]
    wald_time: tuple[float, int, float] | None
    y_name: str
    y_lags: list[int]
    cov_params_: np.ndarray = field(repr=False)
    resid: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def model(self) -> DynamicPanelResults:
        return self

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        q = stats.norm.ppf(1 - check_alpha(alpha) / 2)
        return pd.DataFrame({0: self.params - q * self.bse, 1: self.params + q * self.bse})


def _lag_name(var: str, lag: int) -> str:
    return var if lag == 0 else f"{var}.L{lag}"


def _total(parts) -> np.ndarray:
    """Sum of equally shaped arrays (one per unit), always as an array."""
    return np.asarray(np.stack([np.asarray(p, dtype=float) for p in parts]).sum(axis=0))


def arellano_bond(
    data: pd.DataFrame,
    y: str,
    exog: dict[str, list[int]] | None = None,
    *,
    entity: str,
    time: str,
    y_lags: int | list[int] = 1,
    gmm_lags: tuple[int, int | None] = (2, None),
    two_step: bool = True,
    time_effects: bool = True,
) -> DynamicPanelResults:
    """Arellano-Bond difference GMM for a dynamic panel model.

    Parameters
    ----------
    data : DataFrame
        Long format: one row per unit and period.
    y : str
        The outcome column (for example a log).
    exog : dict, optional
        Strictly exogenous predictors and the lags of each to include, for
        example ``{"lwage": [0, 1], "lcap": [0]}``. They serve as their own
        instruments (in differences).
    entity, time : str
        Columns that identify the unit and the period. Periods must be
        consecutive integers within each unit (no gaps).
    y_lags : int or list of int, default 1
        Lags of the outcome on the right-hand side: 2 means lags 1 and 2.
    gmm_lags : (int, int or None), default (2, None)
        Which levels of y instrument the differenced equations: from the
        first lag (at least 2) to the last (None = all available).
    two_step : bool, default True
        Two-step GMM with Windmeijer (2005) corrected standard errors.
        False gives one-step GMM with robust standard errors.
    time_effects : bool, default True
        Add a dummy for each period (plm's ``effect = "twoways"``).

    Returns
    -------
    DynamicPanelResults
        Pass it to :func:`plainmetrics.explain` for a plain-language reading.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame in long format.")
    exog = dict(exog or {})
    ylags = list(range(1, int(y_lags) + 1)) if isinstance(y_lags, int) else sorted({int(v) for v in y_lags})
    if not ylags or min(ylags) < 1:
        raise ValueError("y_lags must include lag 1 or more.")
    g_first, g_last = int(gmm_lags[0]), gmm_lags[1]
    if g_first < 2:
        raise ValueError(
            "gmm_lags must start at 2 or later: lag 1 of y is correlated with the differenced error."
        )
    cols = [y, entity, time] + list(exog)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(f"data has no column called {', '.join(missing)}.")
    for v, lags in exog.items():
        if not lags or min(int(lag) for lag in lags) < 0:
            raise ValueError(f"exog[{v!r}] must list lags of 0 or more, for example [0, 1].")
    d = data[cols].copy()
    if d[[y] + list(exog)].isna().any().any():
        raise ValueError("the outcome and predictors have missing values; drop those rows first.")
    d[time] = pd.to_numeric(d[time], errors="raise").astype(int)
    d = d.sort_values([entity, time])
    if d.duplicated([entity, time]).any():
        raise ValueError("some unit appears twice in the same period.")
    gaps = d.groupby(entity)[time].apply(lambda s: bool(np.any(np.diff(s.to_numpy()) != 1)))
    if gaps.any():
        raise ValueError("periods must be consecutive within each unit (no gaps).")

    # Regressor names (in levels before differencing).
    reg_names = [_lag_name(y, lag) for lag in ylags]
    for v, lags in exog.items():
        reg_names += [_lag_name(v, int(lag)) for lag in sorted({int(x) for x in lags})]
    max_lag = max(ylags + [int(x) for lags in exog.values() for x in lags] + [0])

    units = []
    for unit, g in d.groupby(entity, sort=True):
        yy = g[y].to_numpy(dtype=float)
        tt = g[time].to_numpy()
        series = {y: yy}
        for v in exog:
            series[v] = g[v].to_numpy(dtype=float)

        def lagged(v, lag, series=series):
            arr = series[v]
            out = np.full(arr.size, np.nan)
            if lag < arr.size:
                out[lag:] = arr[: arr.size - lag]
            return out

        levels = np.column_stack(
            [lagged(y, lag) for lag in ylags]
            + [lagged(v, int(lag)) for v, lags in exog.items() for lag in sorted({int(x) for x in lags})]
        )
        dy = np.full(yy.size, np.nan)
        dy[1:] = np.diff(yy)
        dx = np.full_like(levels, np.nan)
        dx[1:] = np.diff(levels, axis=0)
        ok = np.isfinite(dy) & np.all(np.isfinite(dx), axis=1)
        ok &= np.arange(yy.size) >= max_lag + 1
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        units.append({"unit": unit, "t": tt[idx], "dy": dy[idx], "dx": dx[idx], "y": yy, "tt": tt})
    if len(units) < 2:
        raise ValueError("too few units have enough periods for the lags asked for.")
    periods = sorted({int(t) for u in units for t in u["t"]})
    first_year = int(min(int(u["tt"][0]) for u in units))
    # GMM-style instrument columns: one per (period, lag of y) pair, block diagonal across periods.
    gmm_cols: list[tuple[int, int]] = []
    for t in periods:
        last_avail = t - first_year
        top = last_avail if g_last is None else min(int(g_last), last_avail)
        for lag in range(g_first, top + 1):
            gmm_cols.append((t, lag))
    col_pos = {c: i for i, c in enumerate(gmm_cols)}
    n_gmm = len(gmm_cols)
    k_x = len(reg_names)
    n_ylag = len(ylags)
    dummies = periods if time_effects else []
    names = reg_names + [f"{time}={t}" for t in dummies]
    k = len(names)
    # IV-style instruments: the differenced exogenous regressors (not the lagged outcome) and the time dummies.
    n_iv = (k_x - n_ylag) + len(dummies)
    L = n_gmm + n_iv

    Xs, Ys, Zs, Ts = [], [], [], []
    for u in units:
        t_arr = u["t"]
        n_i = t_arr.size
        D = np.zeros((n_i, len(dummies)))
        for r, t in enumerate(t_arr):
            if time_effects:
                D[r, dummies.index(int(t))] = 1.0
        X = np.column_stack([u["dx"], D]) if time_effects else u["dx"]
        Z = np.zeros((n_i, L))
        ymap = dict(zip(u["tt"].tolist(), u["y"].tolist(), strict=True))
        for r, t in enumerate(t_arr):
            for lag in range(g_first, (t - first_year) + 1):
                if g_last is not None and lag > int(g_last):
                    break
                val = ymap.get(int(t) - lag)
                if val is not None:
                    Z[r, col_pos[(int(t), lag)]] = val
        Z[:, n_gmm : n_gmm + k_x - n_ylag] = u["dx"][:, n_ylag:]
        if time_effects:
            Z[:, n_gmm + k_x - n_ylag :] = D
        Xs.append(X)
        Ys.append(u["dy"])
        Zs.append(Z)
        Ts.append(t_arr)

    # Drop instrument columns that are zero for everyone (no unit has that lag).
    used = np.any(np.vstack([np.abs(z) > 0 for z in Zs]), axis=0)
    Zs = [z[:, used] for z in Zs]
    L = int(used.sum())

    def h_matrix(t_arr):
        n_i = t_arr.size
        H = 2.0 * np.eye(n_i)
        for a in range(n_i - 1):
            if t_arr[a + 1] - t_arr[a] == 1:
                H[a, a + 1] = H[a + 1, a] = -1.0
        return H

    zx = _total(z.T @ x for z, x in zip(Zs, Xs, strict=True))
    zy = _total(z.T @ yv for z, yv in zip(Zs, Ys, strict=True))
    a1 = np.linalg.pinv(_total(z.T @ h_matrix(t) @ z for z, t in zip(Zs, Ts, strict=True)))

    def gmm(A):
        m = zx.T @ A @ zx
        b = np.linalg.solve(m, zx.T @ A @ zy)
        return b, np.linalg.inv(m)

    b1, m1_inv = gmm(a1)
    e1 = [yv - x @ b1 for x, yv in zip(Xs, Ys, strict=True)]
    s1 = _total(np.outer(z.T @ e, z.T @ e) for z, e in zip(Zs, e1, strict=True))
    # One-step robust variance.
    v1 = m1_inv @ zx.T @ a1 @ s1 @ a1 @ zx @ m1_inv
    if two_step:
        a2 = np.linalg.pinv(s1)
        b, m2_inv = gmm(a2)
        e2 = [yv - x @ b for x, yv in zip(Xs, Ys, strict=True)]
        # Windmeijer (2005) finite-sample correction.
        D_cols = []
        for j in range(k):
            dS = -_total(
                np.outer(z.T @ (x[:, j]), z.T @ e) + np.outer(z.T @ e, z.T @ (x[:, j]))
                for z, x, e in zip(Zs, Xs, e1, strict=True)
            )
            D_cols.append(m2_inv @ zx.T @ a2 @ dS @ a2 @ _total(z.T @ e for z, e in zip(Zs, e2, strict=True)))
        Dmat = -np.column_stack(D_cols)
        vcov = m2_inv + Dmat @ m2_inv + m2_inv @ Dmat.T + Dmat @ v1 @ Dmat.T
        resid, A_used, vb = e2, a2, vcov
    else:
        b, resid, A_used, vb = b1, e1, a1, v1
    se = np.sqrt(np.clip(np.diag(vb), 0, None))
    params = pd.Series(b, index=names)
    bse = pd.Series(se, index=names)
    with np.errstate(divide="ignore", invalid="ignore"):
        pvals = pd.Series(2 * stats.norm.sf(np.abs(b / se)), index=names)
    # Hansen J (plm's "Sargan test"): (sum Z'e)' W (sum Z'e) with the model's residuals e and the
    # robust weight W = (sum Z'e1 e1'Z)^-1 built from the one-step residuals e1, as plm::sargan() does.
    ze = _total(z.T @ e for z, e in zip(Zs, resid, strict=True))
    sargan = float(ze @ np.linalg.pinv(s1) @ ze)
    sargan_df = L - k
    sargan_p = float(stats.chi2.sf(sargan, sargan_df)) if sargan_df > 0 else float("nan")
    ar = [_ab_test(order, Xs, Zs, Ts, resid, zx, A_used, vb) for order in (1, 2)]
    kx_idx = np.arange(k_x)
    wald = _wald(b, vb, kx_idx)
    wald_time = _wald(b, vb, np.arange(k_x, k)) if time_effects and len(dummies) else None
    return DynamicPanelResults(
        params=params,
        bse=bse,
        pvalues=pvals,
        nobs=int(_total(x.shape[0] for x in Xs)),
        n_units=len(units),
        n_instruments=L,
        two_step=two_step,
        sargan=sargan,
        sargan_df=int(sargan_df),
        sargan_p=sargan_p,
        ar1=ar[0],
        ar2=ar[1],
        wald=wald,
        wald_time=wald_time,
        y_name=y,
        y_lags=ylags,
        cov_params_=vb,
        resid=np.concatenate(resid),
    )


def _wald(b, v, idx) -> tuple[float, int, float]:
    bb = b[idx]
    vv = v[np.ix_(idx, idx)]
    w = float(bb @ np.linalg.solve(vv, bb))
    return w, int(idx.size), float(stats.chi2.sf(w, idx.size))


def _ab_test(order, Xs, Zs, Ts, resid, zx, A, vb) -> tuple[float, float]:
    """Arellano and Bond (1991, eq. 8) test for serial correlation of the given order, robust form."""
    num_ = 0.0
    s_ww = 0.0
    wx = np.zeros(Xs[0].shape[1])
    zw_e = np.zeros(Zs[0].shape[1])
    for x, z, t, e in zip(Xs, Zs, Ts, resid, strict=True):
        pos = {int(tt): r for r, tt in enumerate(t)}
        rows, lag_rows = [], []
        for r, tt in enumerate(t):
            q = pos.get(int(tt) - order)
            if q is not None:
                rows.append(r)
                lag_rows.append(q)
        if not rows:
            continue
        w = e[lag_rows]
        es = e[rows]
        num_ += float(w @ es)
        s_ww += float(w @ es) ** 2
        wx += w @ x[rows]
        zw_e += (z.T @ e) * float(w @ es)
    m_inv = np.linalg.inv(zx.T @ A @ zx)
    term2 = -2.0 * float(wx @ m_inv @ zx.T @ A @ zw_e)
    term3 = float(wx @ vb @ wx)
    denom = s_ww + term2 + term3
    z_stat = num_ / np.sqrt(denom) if denom > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(z_stat))) if np.isfinite(z_stat) else float("nan")
    return float(z_stat), p


def ab_ar_test(model: DynamicPanelResults, order: int = 2, alpha: float = 0.05) -> Result:
    """The Arellano-Bond test of serial correlation of order 1 or 2, as a Result.

    Differenced errors are expected to show order-1 correlation (that is
    built in by differencing). Order-2 correlation means the instruments
    (levels two periods back) are not valid.
    """
    alpha = check_alpha(alpha)
    if not isinstance(model, DynamicPanelResults):
        raise TypeError("ab_ar_test() needs the result of pm.arellano_bond().")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2.")
    z, p = model.ar1 if order == 1 else model.ar2
    found = bool(np.isfinite(p) and p < alpha)
    checks = M(
        "Whether the differenced errors are correlated with those {o} period(s) before."
        + (
            " Correlation at order 1 is expected and is not a problem."
            if order == 1
            else " Correlation at order 2 would make the instruments invalid."
        ),
        "Apakah galat yang di-differencing berkorelasi dengan galat {o} periode sebelumnya."
        + (
            " Korelasi pada orde 1 memang diharapkan dan bukan masalah."
            if order == 1
            else " Korelasi pada orde 2 akan membuat instrumen tidak valid."
        ),
        o=order,
    )
    if order == 1:
        problem: bool | None = False
        verdict = M(
            "Order-1 correlation: {f} (z = {z}, {p}).",
            "Korelasi orde 1: {fi} (z = {zi}, {p}).",
            f="found, as expected" if found else "not clear, which is unusual but not a problem by itself",
            fi="ditemukan, sesuai harapan"
            if found
            else "tidak jelas, tidak biasa tetapi bukan masalah dengan sendirinya",
            z=num(z),
            zi=num_id(z),
            p=pp(p),
        )
        meaning = M(
            "Differencing creates order-1 correlation by construction, so this test is only a sanity check.",
            "Differencing menciptakan korelasi orde 1 dengan sendirinya, jadi uji ini hanya pemeriksaan kewajaran.",
        )
        nxt = M(
            "Look at the order-2 test, which is the one that matters.",
            "Lihat uji orde 2, itulah yang penting.",
        )
    else:
        problem = found
        if found:
            verdict = M(
                "The differenced errors are correlated at order 2 (z = {z}, {p}, below {a}).",
                "Galat yang di-differencing berkorelasi pada orde 2 (z = {zi}, {p}, di bawah {a}).",
                z=num(z),
                zi=num_id(z),
                p=pp(p),
                a=f"{alpha:g}",
            )
            meaning = M(
                "Levels two periods back are not valid instruments, so the estimates are biased.",
                "Level dua periode sebelumnya bukan instrumen yang valid, jadi estimasinya bias.",
            )
            nxt = M(
                "Start the instruments one period later (gmm_lags=(3, None)) or add more lags of y.",
                "Mulai instrumen satu periode lebih lambat (gmm_lags=(3, None)) atau tambah lag y.",
            )
        else:
            verdict = M(
                "No clear sign of order-2 correlation (z = {z}, {p}, not below {a}).",
                "Tidak ada tanda jelas korelasi orde 2 (z = {zi}, {p}, tidak di bawah {a}).",
                z=num(z),
                zi=num_id(z),
                p=pp(p),
                a=f"{alpha:g}",
            )
            meaning = M(
                "The instruments (levels two or more periods back) pass this check.",
                "Instrumen (level dua periode atau lebih sebelumnya) lolos pemeriksaan ini.",
            )
            nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Arellano-Bond test for serial correlation",
        key="ab_ar",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=z,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="z",
        details={"order": order},
    )


def overid_test(model: DynamicPanelResults, alpha: float = 0.05) -> Result:
    """Sargan-Hansen test of the overidentifying restrictions of a dynamic panel GMM fit."""
    alpha = check_alpha(alpha)
    if not isinstance(model, DynamicPanelResults):
        raise TypeError("overid_test() needs the result of pm.arellano_bond().")
    p = model.sargan_p
    problem = bool(p < alpha)
    too_good = bool(p > 0.99)
    checks = M(
        "Whether the instruments agree with each other, a sign that they are valid. It uses {l} instruments for {k} "
        "coefficients.",
        "Apakah instrumen saling sepakat, tanda bahwa instrumen valid. Uji ini memakai {l} instrumen untuk {k} "
        "koefisien.",
        l=model.n_instruments,
        k=len(model.params),
    )
    if problem:
        verdict = M(
            "The instruments do not agree (chi-squared({d}) = {s}, {p}, below {a}).",
            "Instrumen tidak sepakat (chi-kuadrat({d}) = {si}, {p}, di bawah {a}).",
            d=model.sargan_df,
            s=num(model.sargan),
            si=num_id(model.sargan),
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Some instruments may be related to the errors, so the estimates may be biased.",
            "Sebagian instrumen mungkin terkait dengan galat, jadi estimasinya mungkin bias.",
        )
        nxt = M(
            "Check the order-2 test, use fewer or later lags as instruments, and compare one-step and two-step.",
            "Periksa uji orde 2, pakai lebih sedikit atau lag lebih lambat sebagai instrumen, dan bandingkan one-step "
            "dan two-step.",
        )
    else:
        verdict = M(
            "No clear sign that the instruments disagree (chi-squared({d}) = {s}, {p}).",
            "Tidak ada tanda jelas bahwa instrumen tidak sepakat (chi-kuadrat({d}) = {si}, {p}).",
            d=model.sargan_df,
            s=num(model.sargan),
            si=num_id(model.sargan),
            p=pp(p),
        )
        meaning = M(
            "The instruments pass this check."
            + (
                " A p-value this close to 1 is a warning sign of too many instruments (Roodman, 2009)."
                if too_good
                else ""
            ),
            "Instrumen lolos pemeriksaan ini."
            + (
                " p-value yang sedekat ini dengan 1 adalah tanda bahaya terlalu banyak instrumen (Roodman, 2009)."
                if too_good
                else ""
            ),
        )
        nxt = M(
            "No change needed for this issue."
            if not too_good
            else "Limit the instrument lags, for example gmm_lags=(2, 4).",
            "Tidak perlu perubahan untuk masalah ini."
            if not too_good
            else "Batasi lag instrumen, misalnya gmm_lags=(2, 4).",
        )
    return make_result(
        test="Sargan-Hansen test (are the instruments valid?)",
        key="gmm_overid",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=model.sargan,
        p_value=p,
        alpha=alpha,
        problem=problem or (None if too_good else False),
        statistic_name="chi-squared",
        details={"df": model.sargan_df, "instruments": model.n_instruments},
    )


def instrument_count(model: DynamicPanelResults) -> Result:
    """Rule of thumb: the number of instruments should stay below the number of units (Roodman, 2009)."""
    if not isinstance(model, DynamicPanelResults):
        raise TypeError("instrument_count() needs the result of pm.arellano_bond().")
    ratio = model.n_instruments / model.n_units
    problem = model.n_instruments > model.n_units
    checks = M(
        "Whether there are so many instruments that they overfit the endogenous variables and weaken the "
        "Sargan-Hansen test.",
        "Apakah instrumen terlalu banyak sehingga terlalu pas dengan variabel endogen dan melemahkan uji "
        "Sargan-Hansen.",
    )
    if problem:
        verdict = M(
            "{l} instruments for {n} units: too many.",
            "{l} instrumen untuk {n} unit: terlalu banyak.",
            l=model.n_instruments,
            n=model.n_units,
        )
        meaning = M(
            "Too many instruments pull the GMM estimate toward the biased fixed effects answer and make the "
            "Sargan-Hansen test look better than it is.",
            "Instrumen yang terlalu banyak menarik estimasi GMM ke jawaban fixed effects yang bias dan membuat uji "
            "Sargan-Hansen tampak lebih baik dari kenyataan.",
        )
        nxt = M(
            "Limit the instrument lags, for example gmm_lags=(2, 4).",
            "Batasi lag instrumen, misalnya gmm_lags=(2, 4).",
        )
    else:
        verdict = M(
            "{l} instruments for {n} units: fine.",
            "{l} instrumen untuk {n} unit: layak.",
            l=model.n_instruments,
            n=model.n_units,
        )
        meaning = M("The instrument count is within the usual limit.", "Jumlah instrumen dalam batas biasa.")
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Instrument count check (too many instruments?)",
        key="instrument_count",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=ratio,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="instruments per unit",
        details={"instruments": model.n_instruments, "units": model.n_units},
    )


def kind_of(model) -> str | None:
    return "dynamic_panel" if isinstance(model, DynamicPanelResults) else None


def explain_dynamic_panel(
    model: DynamicPanelResults, alpha: float = 0.05, checks: bool = True
) -> ModelReport:
    """Plain-language reading of an Arellano-Bond fit."""
    ci = model.conf_int(alpha)
    y = model.y_name
    coefs = []
    rho = 0.0
    for name in model.params.index:
        n = str(name)
        if "=" in n:
            continue
        b = float(model.params[name])
        lo, hi = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        c = ci_msg(lo, hi, alpha)
        if n.startswith(f"{y}.L"):
            rho += b
            sent = M(
                "{n}: {b} of last period's {y} (lag {l}) carries over into this period's {y}{c}.",
                "{n}: {bi} dari {y} periode lalu (lag {l}) terbawa ke {y} periode ini{c}.",
                n=n,
                b=num(b),
                bi=num_id(b),
                y=y,
                l=n.split(".L")[-1],
                c=c,
            )
        else:
            d = ("higher", "lebih tinggi") if b >= 0 else ("lower", "lebih rendah")
            sent = M(
                "{n}: a one-unit rise goes with {y} {b} {d} in the short run, holding the past fixed{c}.",
                "{n}: kenaikan satu unit sejalan dengan {y} {bi} {di} dalam jangka pendek, dengan masa lalu tetap{c}.",
                n=n,
                y=y,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d=d[0],
                di=d[1],
                c=c,
            )
        coefs.append(coef(n, b, lo, hi, float(model.pvalues[name]), alpha, sent))
    fit = []
    if 0 < rho < 1:
        fit.append(
            M(
                "Persistence (sum of the lags of {y}) is {r}, so a long-run effect is the short-run effect times {m}.",
                "Persistensi (jumlah lag {y}) adalah {ri}, jadi efek jangka panjang adalah efek jangka pendek dikali {mi}.",
                y=y,
                r=num(rho),
                ri=num_id(rho),
                m=num(1 / (1 - rho)),
                mi=num_id(1 / (1 - rho)),
            )
        )
    w, df, p = model.wald
    fit.append(
        M(
            "Taken together the coefficients clearly matter: Wald chi-squared({d}) = {w}, {p}."
            if p < alpha
            else "Taken together the coefficients do not clearly matter: Wald chi-squared({d}) = {w}, {p}.",
            "Secara bersama koefisien jelas berpengaruh: Wald chi-kuadrat({d}) = {wi}, {p}."
            if p < alpha
            else "Secara bersama koefisien tidak jelas berpengaruh: Wald chi-kuadrat({d}) = {wi}, {p}.",
            d=df,
            w=num(w),
            wi=num_id(w),
            p=pp(p),
        )
    )
    if model.wald_time is not None:
        wt, dft, pt = model.wald_time
        fit.append(
            M(
                "Time effects: Wald chi-squared({d}) = {w}, {p}.",
                "Efek waktu: Wald chi-kuadrat({d}) = {wi}, {p}.",
                d=dft,
                w=num(wt),
                wi=num_id(wt),
                p=pp(pt),
            )
        )
    results: list[Result] = []
    notes: list[str] = []
    if checks:
        results += [
            ab_ar_test(model, 1, alpha),
            ab_ar_test(model, 2, alpha),
            overid_test(model, alpha),
            instrument_count(model),
        ]
        notes.append(
            note(
                "Fixed effects is biased when a lag of the outcome is a predictor in a short panel; a sensible GMM "
                "estimate of the lag coefficient lies between fixed effects (too low) and pooled OLS (too high) (Bond, "
                "2002).",
                "Fixed effects bias bila lag variabel terikat menjadi prediktor pada panel pendek; estimasi GMM yang wajar "
                "untuk koefisien lag berada di antara fixed effects (terlalu rendah) dan pooled OLS (terlalu tinggi) "
                "(Bond, 2002).",
            )
        )
    step = "two-step" if model.two_step else "one-step"
    return report(
        model=M(
            f"Dynamic panel model, Arellano-Bond difference GMM ({step})",
            f"Model panel dinamis, GMM difference Arellano-Bond ({step})",
        ),
        about=M(
            "A dynamic panel model lets last period's {y} shape this period's. Each unit's fixed level is removed by "
            "differencing, and the lagged outcome is instrumented with its values two or more periods back "
            "(Arellano and Bond, 1991). {n} units, {o} observations, {l} instruments.",
            "Model panel dinamis membiarkan {y} periode lalu membentuk {y} periode ini. Tingkat tetap tiap unit "
            "dihilangkan dengan differencing, dan lag variabel terikat diinstrumenkan dengan nilainya dua periode atau "
            "lebih sebelumnya (Arellano dan Bond, 1991). {n} unit, {o} observasi, {l} instrumen.",
            y=y,
            n=model.n_units,
            o=model.nobs,
            l=model.n_instruments,
        ),
        reading=M(
            "Coefficients are short-run effects. Standard errors are robust"
            + (" with the Windmeijer (2005) correction." if model.two_step else "."),
            "Koefisien adalah efek jangka pendek. Standard error bersifat robust"
            + (" dengan koreksi Windmeijer (2005)." if model.two_step else "."),
        ),
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=f"Checks for this model (n = {model.nobs})",
    )


READERS = {"dynamic_panel": explain_dynamic_panel}
