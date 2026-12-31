"""Spatial dependence that explains itself: Moran's I, the LM tests and
spatial lag and spatial error models.

- :func:`morans_i`: are nearby values alike? (R: ``spdep::moran.test``)
- :func:`spatial_diagnostics`: Moran's I on regression residuals and the
  Lagrange multiplier tests that point to a lag or an error model
  (R: ``spdep::lm.morantest``, ``lm.LMtests``).
- :func:`spatial_regression`: maximum likelihood spatial lag (SAR) and
  spatial error (SEM) models, with direct, indirect and total effects for the
  lag model (R: ``spatialreg::lagsarlm``, ``errorsarlm``, ``impacts``).

The weights can be any n x n array or DataFrame (1 for neighbours, 0
otherwise, or distances turned into weights) or a ``libpysal`` weights
object. They are row-standardised by default, as in R's ``style = "W"``.
Only numpy and scipy are used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ._compat import check_alpha
from ._estimate import EstimateReport, bi_result, ci_level, coef, need_frame
from ._result import Report, Result, format_number, p_phrase


def weights_matrix(w, n: int | None = None, style: str = "W") -> np.ndarray:
    """Turn spatial weights into a checked n x n numpy array.

    Parameters
    ----------
    w : array-like, DataFrame or libpysal W
    n : int, optional
        Expected number of areas, to catch a mismatch with the data.
    style : {"W", "B"}, default "W"
        "W" row-standardises (each row sums to 1), "B" keeps the weights as given.
    """
    if hasattr(w, "full") and callable(w.full):  # libpysal W
        w = w.full()[0]
    arr = np.asarray(w, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Spatial weights must be a square n x n matrix; got shape {arr.shape}.")
    if n is not None and arr.shape[0] != n:
        raise ValueError(
            f"The weights are {arr.shape[0]} x {arr.shape[0]} but the data have {n} rows. They must match, in the "
            "same order."
        )
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("Spatial weights must be finite numbers of 0 or more.")
    if np.any(np.diag(arr) != 0):
        raise ValueError("An area cannot be its own neighbour: the diagonal of the weights must be 0.")
    rows = arr.sum(axis=1)
    if np.any(rows == 0):
        islands = np.where(rows == 0)[0][:10].tolist()
        raise ValueError(
            f"Some areas have no neighbours (rows {islands}). Give them at least one neighbour (for example the "
            "nearest area) or leave them out."
        )
    if style == "W":
        return arr / rows[:, None]
    if style == "B":
        return arr
    raise ValueError("style must be 'W' (row-standardised) or 'B' (as given).")


def _moran_parts(w: np.ndarray):
    s0 = w.sum()
    s1 = 0.5 * np.sum((w + w.T) ** 2)
    s2 = np.sum((w.sum(axis=0) + w.sum(axis=1)) ** 2)
    return s0, s1, s2


def morans_i(
    x, w, style: str = "W", randomisation: bool = True, alternative: str = "greater", alpha: float = 0.05
) -> Result:
    """Moran's I: are values in nearby areas more alike than chance would give?

    Parameters
    ----------
    x : array-like
        One value per area, in the same order as the weights.
    w : weights (see :func:`weights_matrix`)
    style : {"W", "B"}, default "W"
    randomisation : bool, default True
        Variance under randomisation (no assumption of a bell shape), as R's
        default. False uses the variance under normality.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        "greater" tests for clustering (neighbours alike), "less" for a
        checkerboard pattern (neighbours unlike).
    alpha : float, default 0.05

    Returns
    -------
    Result
        ``details`` has ``I``, ``expected`` and ``variance``.
    """
    alpha = check_alpha(alpha)
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError("alternative must be 'greater', 'less' or 'two-sided'.")
    v = np.asarray(x, dtype=float).ravel()
    if not np.all(np.isfinite(v)):
        raise ValueError(
            "morans_i(): x has missing or infinite values; Moran's I needs a value for every area."
        )
    n = v.size
    if n < 4:
        raise ValueError("morans_i() needs at least 4 areas.")
    w = weights_matrix(w, n, style)
    z = v - v.mean()
    s0, s1, s2 = _moran_parts(w)
    i_stat = n / s0 * (z @ w @ z) / (z @ z)
    e = -1.0 / (n - 1)
    if randomisation:
        k = n * np.sum(z**4) / np.sum(z**2) ** 2
        var = (
            n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0**2)
            - k * (n * (n - 1) * s1 - 2 * n * s2 + 6 * s0**2)
        ) / ((n - 1) * (n - 2) * (n - 3) * s0**2) - e**2
    else:
        var = (n * n * s1 - n * s2 + 3 * s0**2) / ((n * n - 1) * s0**2) - e**2
    zval = (i_stat - e) / math.sqrt(var)
    p = _p_alt(zval, alternative)
    return _moran_result(i_stat, e, var, zval, p, alpha, alternative, residuals=False, n=n)


def _p_alt(zval: float, alternative: str) -> float:
    if alternative == "greater":
        return float(stats.norm.sf(zval))
    if alternative == "less":
        return float(stats.norm.cdf(zval))
    return float(2 * stats.norm.sf(abs(zval)))


def _moran_result(i_stat, e, var, zval, p, alpha, alternative, residuals: bool, n: int) -> Result:
    what = ("the regression errors", "galat regresi") if residuals else ("the values", "nilai-nilainya")
    problem = p < alpha
    alike = i_stat > e
    if problem and alike:
        verdict = (
            f"Nearby areas have similar {what[0]}: Moran's I = {format_number(i_stat)} ({p_phrase(p)}, below "
            f"{alpha:g}).",
            f"Area yang berdekatan memiliki {what[1]} yang mirip: Moran's I = {format_number(i_stat)} "
            f"({p_phrase(p)}, di bawah {alpha:g}).",
        )
        meaning = (
            (
                "The errors cluster on the map, so the rows are not independent. Standard errors from an ordinary "
                "regression are too small, and if the outcome spills over between areas the coefficients are "
                "biased too.",
                "Galat mengelompok di peta, jadi baris-barisnya tidak saling bebas. Standard error dari regresi "
                "biasa terlalu kecil, dan jika hasil menular antararea, koefisiennya juga bias.",
            )
            if residuals
            else (
                "The values cluster on the map: high values sit near high values and low near low.",
                "Nilai-nilainya mengelompok di peta: nilai tinggi berdekatan dengan nilai tinggi, nilai rendah "
                "dengan nilai rendah.",
            )
        )
        nxt = (
            (
                "Look at the LM tests in pm.spatial_diagnostics(model, w) to choose between a spatial lag and a "
                "spatial error model, then fit it with pm.spatial_regression(...).",
                "Lihat uji LM pada pm.spatial_diagnostics(model, w) untuk memilih antara model spatial lag dan "
                "spatial error, lalu estimasi dengan pm.spatial_regression(...).",
            )
            if residuals
            else (
                "If you model these values, check the regression errors for the same pattern with "
                "pm.spatial_diagnostics(model, w).",
                "Jika Anda memodelkan nilai ini, periksa pola yang sama pada galat regresi dengan "
                "pm.spatial_diagnostics(model, w).",
            )
        )
    elif problem:
        verdict = (
            f"Nearby areas have unlike {what[0]} (a checkerboard pattern): Moran's I = {format_number(i_stat)} "
            f"({p_phrase(p)}, below {alpha:g}).",
            f"Area yang berdekatan memiliki {what[1]} yang berlawanan (pola papan catur): Moran's I = "
            f"{format_number(i_stat)} ({p_phrase(p)}, di bawah {alpha:g}).",
        )
        meaning = (
            "High values tend to sit next to low ones. That is rare and can come from competition between "
            "neighbours or from how the areas were drawn.",
            "Nilai tinggi cenderung bersebelahan dengan nilai rendah. Itu jarang terjadi dan bisa berasal dari "
            "persaingan antartetangga atau dari cara area dibagi.",
        )
        nxt = (
            "Check the weights and the area boundaries; a spatial model may still be needed.",
            "Periksa pembobot dan batas area; model spasial mungkin tetap diperlukan.",
        )
    else:
        verdict = (
            f"No clear spatial pattern in {what[0]}: Moran's I = {format_number(i_stat)} ({p_phrase(p)}, not below "
            f"{alpha:g}).",
            f"Tidak ada pola spasial yang jelas pada {what[1]}: Moran's I = {format_number(i_stat)} ({p_phrase(p)}, "
            f"tidak di bawah {alpha:g}).",
        )
        meaning = (
            "Nearby areas are not clearly more alike than distant ones, so treating the areas as independent is "
            "reasonable.",
            "Area yang berdekatan tidak jelas lebih mirip daripada yang berjauhan, jadi memperlakukan area sebagai "
            "saling bebas cukup wajar.",
        )
        nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return bi_result(
        test=(
            "Moran's I (spatial autocorrelation" + (" of residuals)" if residuals else ")"),
            "Moran's I (autokorelasi spasial" + (" residual)" if residuals else ")"),
        ),
        key="morans_i_resid" if residuals else "morans_i",
        checks=(
            f"Whether {what[0]} in nearby areas are more alike than chance would give. Moran's I near 0 means no "
            "pattern; above 0, neighbours are alike.",
            f"Apakah {what[1]} di area yang berdekatan lebih mirip daripada yang dihasilkan kebetulan. Moran's I "
            "mendekati 0 berarti tidak ada pola; di atas 0, tetangga saling mirip.",
        ),
        statistic=zval,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome=("alike" if alike else "unlike") if problem else "ok",
        statistic_name="z",
        details={
            "I": float(i_stat),
            "expected": float(e),
            "variance": float(var),
            "alternative": alternative,
            "nobs": n,
        },
    )


def _ols_parts(model):
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "exog") or type(inner).__name__ not in ("OLS", "WLS"):
        raise TypeError(
            "Expected a fitted OLS regression, for example smf.ols('y ~ x', data=df).fit(), with one row per area."
        )
    if type(inner).__name__ == "WLS" and not np.allclose(getattr(inner, "weights", 1.0), 1.0):
        raise ValueError("The spatial tests here are for unweighted OLS.")
    x = np.asarray(inner.exog, float)
    y = np.asarray(inner.endog, float)
    e = np.asarray(model.resid, float)
    return x, y, e


def spatial_diagnostics(model, w, style: str = "W", alpha: float = 0.05) -> Report:
    """Spatial checks for an OLS regression: Moran's I on the errors and the LM tests.

    Parameters
    ----------
    model : fitted statsmodels OLS, one row per area
    w : weights (see :func:`weights_matrix`), same order as the rows
    style : {"W", "B"}, default "W"
    alpha : float, default 0.05

    Returns
    -------
    Report
        Moran's I of the residuals, then LM-error, LM-lag, robust LM-error,
        robust LM-lag and SARMA. The robust tests decide between a spatial lag
        and a spatial error model (Anselin et al., 1996).
    """
    alpha = check_alpha(alpha)
    x, y, e = _ols_parts(model)
    n, k = x.shape
    w = weights_matrix(w, n, style)
    s0 = w.sum()
    m = np.eye(n) - x @ np.linalg.solve(x.T @ x, x.T)
    mw = m @ w
    i_stat = n / s0 * (e @ w @ e) / (e @ e)
    tr = np.trace(mw)
    ei = n / s0 * tr / (n - k)
    var = (n / s0) ** 2 * (np.trace(mw @ m @ w.T) + np.trace(mw @ mw) + tr**2) / (
        (n - k) * (n - k + 2)
    ) - ei**2
    zval = (i_stat - ei) / math.sqrt(var)
    results = [_moran_result(i_stat, ei, var, zval, _p_alt(zval, "greater"), alpha, "greater", True, n)]
    s2 = e @ e / n
    t = np.trace(w.T @ w + w @ w)
    b = np.linalg.solve(x.T @ x, x.T @ y)
    wxb = w @ x @ b
    nj = (wxb @ m @ wxb + t * s2) / s2
    d_err = e @ w @ e / s2
    d_lag = e @ w @ y / s2
    lm_err = d_err**2 / t
    lm_lag = d_lag**2 / nj
    rlm_err = (d_err - t / nj * d_lag) ** 2 / (t - t * t / nj)
    rlm_lag = (d_lag - d_err) ** 2 / (nj - t)
    sarma = rlm_err + lm_lag
    tests = {"LMerr": lm_err, "LMlag": lm_lag, "RLMerr": rlm_err, "RLMlag": rlm_lag, "SARMA": sarma}
    pv = {kk: float(stats.chi2.sf(v, 2 if kk == "SARMA" else 1)) for kk, v in tests.items()}
    for name, stat in tests.items():
        results.append(_lm_result(name, float(stat), pv[name], alpha, pv))
    rep = Report(title=f"Spatial checks (n = {n})", results=results)
    return rep


_LM_TEXT = {
    "LMerr": ("LM test for spatial error", "Uji LM spatial error", "error"),
    "LMlag": ("LM test for spatial lag", "Uji LM spatial lag", "lag"),
    "RLMerr": ("Robust LM test for spatial error", "Uji LM robust spatial error", "error"),
    "RLMlag": ("Robust LM test for spatial lag", "Uji LM robust spatial lag", "lag"),
    "SARMA": ("LM test for lag and error together (SARMA)", "Uji LM lag dan error bersama (SARMA)", "both"),
}


def _lm_result(name: str, stat: float, p: float, alpha: float, all_p: dict[str, float]) -> Result:
    en, id_, kind = _LM_TEXT[name]
    problem = p < alpha
    if kind == "lag":
        what = (
            "the outcome in one area depends on the outcome in nearby areas (spillover)",
            "hasil di satu area bergantung pada hasil di area sekitarnya (limpahan)",
        )
    elif kind == "error":
        what = (
            "the errors of nearby areas are linked (something unmeasured clusters on the map)",
            "galat area yang berdekatan saling terkait (ada hal tak terukur yang mengelompok di peta)",
        )
    else:
        what = (
            "there is spatial dependence of some kind",
            "ada ketergantungan spasial dalam bentuk tertentu",
        )
    if problem:
        verdict = (
            f"Evidence that {what[0]} ({p_phrase(p)}, below {alpha:g}).",
            f"Ada bukti bahwa {what[1]} ({p_phrase(p)}, di bawah {alpha:g}).",
        )
    else:
        verdict = (
            f"No clear evidence that {what[0]} ({p_phrase(p)}, not below {alpha:g}).",
            f"Tidak ada bukti jelas bahwa {what[1]} ({p_phrase(p)}, tidak di bawah {alpha:g}).",
        )
    lag_sig = all_p["RLMlag"] < alpha
    err_sig = all_p["RLMerr"] < alpha
    if name.startswith("R"):
        meaning = (
            "The robust version allows for the other kind of dependence, so it helps choose between the two models.",
            "Versi robust memperhitungkan jenis ketergantungan yang lain, sehingga membantu memilih di antara dua "
            "model.",
        )
    else:
        meaning = (
            "This plain version can also react to the other kind of dependence; use the robust tests to choose.",
            "Versi biasa ini juga bisa bereaksi terhadap jenis ketergantungan yang lain; gunakan uji robust untuk "
            "memilih.",
        )
    if lag_sig and not err_sig:
        nxt = (
            "Fit a spatial lag model: pm.spatial_regression(..., model='lag').",
            "Estimasi model spatial lag: pm.spatial_regression(..., model='lag').",
        )
    elif err_sig and not lag_sig:
        nxt = (
            "Fit a spatial error model: pm.spatial_regression(..., model='error').",
            "Estimasi model spatial error: pm.spatial_regression(..., model='error').",
        )
    elif lag_sig and err_sig:
        nxt = (
            "Both robust tests flag dependence: fit both models and compare their log-likelihoods, or use a model "
            "with both (SARAR).",
            "Kedua uji robust menunjukkan ketergantungan: estimasi kedua model dan bandingkan log-likelihood-nya, "
            "atau gunakan model yang memuat keduanya (SARAR).",
        )
    elif all_p["LMlag"] < alpha or all_p["LMerr"] < alpha:
        better = "lag" if all_p["LMlag"] < all_p["LMerr"] else "error"
        nxt = (
            f"Only the plain tests flag dependence; the {better} model has the stronger plain test, so start there.",
            f"Hanya uji biasa yang menunjukkan ketergantungan; model {better} memiliki uji biasa yang lebih kuat, "
            "jadi mulai dari sana.",
        )
    else:
        nxt = (
            "No change needed for this issue: ordinary regression is fine.",
            "Tidak perlu perubahan: regresi biasa sudah cukup.",
        )
    return bi_result(
        test=(en + " (spatial dependence)", id_ + " (ketergantungan spasial)"),
        key=f"lm_{name.lower()}",
        checks=(
            f"Whether {what[0]}, using the OLS errors (Anselin, 1988).",
            f"Apakah {what[1]}, berdasarkan galat OLS (Anselin, 1988).",
        ),
        statistic=stat,
        p_value=p,
        alpha=alpha,
        problem=problem,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        outcome="dependence" if problem else "ok",
        statistic_name="chi-squared",
        details={"df": 2 if name == "SARMA" else 1, "test": name},
    )


# ---------------------------------------------------------------------------------------------------
# Spatial lag and spatial error models
# ---------------------------------------------------------------------------------------------------


@dataclass
class SpatialFit:
    """A fitted spatial lag or spatial error model (maximum likelihood)."""

    kind: str
    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    rho: float
    rho_se: float
    sigma2: float
    llf: float
    llf_ols: float
    nobs: int
    exog_names: list[str]
    impacts: pd.DataFrame | None = None
    lm_resid: tuple[float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def model(self):
        return self

    @property
    def aic(self) -> float:
        return -2 * self.llf + 2 * (len(self.exog_names) + 2)

    def _pm_explain(self, alpha: float = 0.05, checks: bool = True) -> EstimateReport:
        return explain_spatial(self, alpha=alpha, checks=checks)


def _bounds(w):
    ev = np.linalg.eigvals(w)
    ev = np.real_if_close(ev)
    return ev, 1 / np.min(ev.real), 1 / np.max(ev.real)


def _logdet(ev, r):
    return float(np.sum(np.log(np.abs(1 - r * ev))).real)


def spatial_regression(
    formula: str, data, w, model: str = "lag", style: str = "W", alpha: float = 0.05, checks: bool = True
) -> EstimateReport:
    """Fit a spatial lag (SAR) or spatial error (SEM) model by maximum likelihood and explain it.

    Parameters
    ----------
    formula : str
        For example ``"crime ~ income + house_value"``.
    data : DataFrame
        One row per area, in the same order as the weights.
    w : weights (see :func:`weights_matrix`)
    model : {"lag", "error"}, default "lag"
        "lag": the outcome spills over between neighbours (y = rho W y + X b + e).
        "error": unmeasured causes cluster on the map (y = X b + u, u = lambda W u + e).
    style : {"W", "B"}, default "W"
    alpha : float, default 0.05
    checks : bool, default True

    Returns
    -------
    EstimateReport
        Coefficients, the spatial parameter (rho or lambda) with its
        likelihood ratio test, and for the lag model the direct, indirect
        (spillover) and total effects of each predictor (``.tables["impacts"]``).

    Notes
    -----
    Matches R's ``spatialreg::lagsarlm`` and ``errorsarlm`` (method "eigen",
    asymptotic standard errors) and ``impacts``.
    """
    import statsmodels.formula.api as smf

    alpha = check_alpha(alpha)
    need_frame(data, "spatial_regression")
    if model not in ("lag", "error"):
        raise ValueError("model must be 'lag' or 'error'.")
    if data.isna().any(axis=None):
        cols = data.columns[data.isna().any()].tolist()
        raise ValueError(
            f"spatial_regression(): columns {cols} have missing values. Spatial models need every area, so fill "
            "or drop them and drop the same areas from the weights."
        )
    ols = smf.ols(formula, data).fit()
    x = np.asarray(ols.model.exog, float)
    y = np.asarray(ols.model.endog, float)
    names = list(ols.model.exog_names)
    n, k = x.shape
    w = weights_matrix(w, n, style)
    ev, lo, hi = _bounds(w)
    eps = 1e-8
    if model == "lag":
        wy = w @ y

        def conc(r):
            b = np.linalg.lstsq(x, y - r * wy, rcond=None)[0]
            e = y - r * wy - x @ b
            s2 = e @ e / n
            return -(_logdet(ev, r) - n / 2 * math.log(2 * math.pi * s2) - n / 2)

        rho = optimize.minimize_scalar(
            conc, bounds=(lo + eps, hi - eps), method="bounded", options={"xatol": 1e-10}
        ).x
        b = np.linalg.lstsq(x, y - rho * wy, rcond=None)[0]
        e = y - rho * wy - x @ b
        s2 = e @ e / n
        a_inv = np.linalg.inv(np.eye(n) - rho * w)
        wa = w @ a_inv
        wxb = wa @ x @ b
        info = np.zeros((k + 2, k + 2))
        info[:k, :k] = x.T @ x / s2
        info[:k, k] = info[k, :k] = x.T @ wxb / s2
        info[k, k] = np.trace(wa @ wa) + np.trace(wa.T @ wa) + wxb @ wxb / s2
        info[k, k + 1] = info[k + 1, k] = np.trace(wa) / s2
        info[k + 1, k + 1] = n / (2 * s2 * s2)
        cov = np.linalg.inv(info)
        llf = -conc(rho)
        impacts = []
        direct_frac = np.trace(a_inv) / n
        for j, nm in enumerate(names):
            if nm == "Intercept":
                continue
            total = b[j] / (1 - rho)
            direct = b[j] * direct_frac
            impacts.append({"term": nm, "direct": direct, "indirect": total - direct, "total": total})
        imp = pd.DataFrame(impacts)
        tw = w @ w + w.T @ w
        rho_se2 = cov[k, k]
        lm = float((e @ w @ e / s2) ** 2 / (np.trace(tw) - np.trace(tw @ a_inv) ** 2 * rho_se2))
        lm_resid = (lm, float(stats.chi2.sf(lm, 1)))
    else:
        wy = w @ y
        wx = w @ x

        def conc(lam):
            ys = y - lam * wy
            xs = x - lam * wx
            b = np.linalg.lstsq(xs, ys, rcond=None)[0]
            e = ys - xs @ b
            s2 = e @ e / n
            return -(_logdet(ev, lam) - n / 2 * math.log(2 * math.pi * s2) - n / 2)

        rho = optimize.minimize_scalar(
            conc, bounds=(lo + eps, hi - eps), method="bounded", options={"xatol": 1e-10}
        ).x
        ys = y - rho * wy
        xs = x - rho * wx
        b = np.linalg.lstsq(xs, ys, rcond=None)[0]
        e = ys - xs @ b
        s2 = e @ e / n
        b_inv = np.linalg.inv(np.eye(n) - rho * w)
        wb = w @ b_inv
        cov_b = np.linalg.inv(xs.T @ xs / s2)
        small = np.array(
            [
                [np.trace(wb @ wb) + np.trace(wb.T @ wb), np.trace(wb) / s2],
                [np.trace(wb) / s2, n / (2 * s2 * s2)],
            ]
        )
        cov_small = np.linalg.inv(small)
        cov = np.zeros((k + 2, k + 2))
        cov[:k, :k] = cov_b
        cov[k:, k:] = cov_small
        llf = -conc(rho)
        imp = None
        lm_resid = None
    se = np.sqrt(np.diag(cov))
    params = pd.Series(b, index=names)
    bse = pd.Series(se[:k], index=names)
    pv = pd.Series(2 * stats.norm.sf(np.abs(b / se[:k])), index=names)
    fit = SpatialFit(
        kind=model,
        params=params,
        bse=bse,
        pvalues=pv,
        rho=float(rho),
        rho_se=float(se[k]),
        sigma2=float(s2),
        llf=float(llf),
        llf_ols=float(ols.llf),
        nobs=n,
        exog_names=names,
        impacts=imp,
        lm_resid=lm_resid,
        extra={"formula": formula},
    )
    return explain_spatial(fit, alpha=alpha, checks=checks)


def explain_spatial(fit: SpatialFit, alpha: float = 0.05, checks: bool = True) -> EstimateReport:
    """Read a fitted :class:`SpatialFit` in plain English."""
    alpha = check_alpha(alpha)
    z = stats.norm.ppf(1 - alpha / 2)
    level = ci_level(alpha)
    lag = fit.kind == "lag"
    sym = "rho" if lag else "lambda"
    coefs = []
    for nm in fit.exog_names:
        if nm == "Intercept":
            continue
        b, s, p = fit.params[nm], fit.bse[nm], fit.pvalues[nm]
        ev = "clear" if p < alpha else "not clear"
        ev_id = "jelas" if p < alpha else "tidak jelas"
        en = (
            f"{nm}: {format_number(b)} ({level}% CI {format_number(b - z * s)} to {format_number(b + z * s)}); the "
            f"evidence is {ev} ({p_phrase(p)})."
        )
        id_ = (
            f"{nm}: {format_number(b)} (CI {level}% {format_number(b - z * s)} sampai {format_number(b + z * s)}); "
            f"buktinya {ev_id} ({p_phrase(p)})."
        )
        extra = {}
        if lag and fit.impacts is not None:
            row = fit.impacts.set_index("term").loc[nm]
            en += (
                f" Because of spillovers, a one-unit rise in every area changes the outcome by {format_number(row.total)} "
                f"in all: {format_number(row.direct)} from the area itself and {format_number(row.indirect)} from its "
                "neighbours."
            )
            id_ += (
                f" Karena efek limpahan, kenaikan satu unit di semua area mengubah hasil sebesar "
                f"{format_number(row.total)} secara total: {format_number(row.direct)} dari area itu sendiri dan "
                f"{format_number(row.indirect)} dari tetangganya."
            )
            extra = {"direct": row.direct, "indirect": row.indirect, "total": row.total}
        coefs.append(coef(nm, b, b - z * s, b + z * s, p, alpha, (en, id_), **extra))
    lr = 2 * (fit.llf - fit.llf_ols)
    lr_p = float(stats.chi2.sf(max(lr, 0.0), 1))
    zr = fit.rho / fit.rho_se
    fit_en = [
        f"{sym} = {format_number(fit.rho)} (standard error {format_number(fit.rho_se)}). Likelihood ratio test "
        f"against ordinary regression: chi-squared = {format_number(lr)}, {p_phrase(lr_p)}.",
        f"{fit.nobs} areas. Log-likelihood {format_number(fit.llf)} (ordinary regression: "
        f"{format_number(fit.llf_ols)}). Residual variance {format_number(fit.sigma2)}.",
    ]
    fit_id = [
        f"{sym} = {format_number(fit.rho)} (standard error {format_number(fit.rho_se)}). Uji likelihood ratio "
        f"terhadap regresi biasa: chi-kuadrat = {format_number(lr)}, {p_phrase(lr_p)}.",
        f"{fit.nobs} area. Log-likelihood {format_number(fit.llf)} (regresi biasa: {format_number(fit.llf_ols)}). "
        f"Varians residual {format_number(fit.sigma2)}.",
    ]
    results: list[Result] = []
    if checks and fit.lm_resid is not None:
        stat, p = fit.lm_resid
        prob = p < alpha
        results.append(
            bi_result(
                test=(
                    "LM test for remaining spatial error (lag model)",
                    "Uji LM sisa spatial error (model lag)",
                ),
                key="lm_resid_lag",
                checks=(
                    "Whether the errors of the lag model are still linked between neighbours.",
                    "Apakah galat model lag masih saling terkait antartetangga.",
                ),
                statistic=stat,
                p_value=p,
                alpha=alpha,
                problem=prob,
                verdict=(
                    (
                        f"The errors are still linked between neighbours ({p_phrase(p)}, below {alpha:g}).",
                        f"Galat masih saling terkait antartetangga ({p_phrase(p)}, di bawah {alpha:g}).",
                    )
                    if prob
                    else (
                        f"No clear link left between neighbours' errors ({p_phrase(p)}, not below {alpha:g}).",
                        f"Tidak ada keterkaitan jelas yang tersisa antargalat tetangga ({p_phrase(p)}, tidak di bawah {alpha:g}).",
                    )
                ),
                meaning=(
                    (
                        "The lag model has not caught all the spatial pattern.",
                        "Model lag belum menangkap seluruh pola spasial.",
                    )
                    if prob
                    else (
                        "The lag model has dealt with the spatial pattern.",
                        "Model lag sudah menangani pola spasialnya.",
                    )
                ),
                next_step=(
                    (
                        "Try a model with both a lag and an error term (SARAR).",
                        "Coba model yang memuat lag dan error sekaligus (SARAR).",
                    )
                    if prob
                    else ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
                ),
                outcome="dependence" if prob else "ok",
                statistic_name="chi-squared",
                details={"df": 1},
            )
        )
    tables = {"coefficients": pd.DataFrame({"coef": fit.params, "se": fit.bse, "p_value": fit.pvalues})}
    if fit.impacts is not None:
        tables["impacts"] = fit.impacts
    if lag:
        name, name_id = (
            "Spatial lag model (SAR, maximum likelihood)",
            "Model spatial lag (SAR, maximum likelihood)",
        )
        about = (
            "Lets the outcome in each area depend on the outcome in its neighbours, so effects spill over. "
            "rho is the strength of that spillover."
        )
        about_id = (
            "Membiarkan hasil di tiap area bergantung pada hasil di area tetangganya, sehingga efeknya melimpah. "
            "rho adalah kekuatan limpahan itu."
        )
        reading = (
            "In a lag model a coefficient is not the whole effect: read the direct, indirect and total effects, "
            "which include the spillover."
        )
        reading_id = (
            "Pada model lag, koefisien bukan seluruh efeknya: bacalah efek langsung, tidak langsung dan total, "
            "yang memasukkan limpahannya."
        )
    else:
        name, name_id = (
            "Spatial error model (SEM, maximum likelihood)",
            "Model spatial error (SEM, maximum likelihood)",
        )
        about = (
            "Allows the errors of nearby areas to be linked, for example because of an unmeasured cause that "
            "clusters on the map. lambda is the strength of that link."
        )
        about_id = (
            "Membiarkan galat area yang berdekatan saling terkait, misalnya karena sebab tak terukur yang "
            "mengelompok di peta. lambda adalah kekuatan keterkaitan itu."
        )
        reading = "Coefficients read as in ordinary regression; only their standard errors change."
        reading_id = "Koefisien dibaca seperti regresi biasa; hanya standard error-nya yang berubah."
    return EstimateReport(
        title=f"Checks for this model (n = {fit.nobs})",
        results=results,
        model=name,
        model_id=name_id,
        about=about,
        about_id=about_id,
        reading=reading + " These are associations unless the design supports a causal reading.",
        reading_id=reading_id + " Ini asosiasi, kecuali desain mendukung tafsiran sebab-akibat.",
        fit=fit_en,
        fit_id=fit_id,
        coefficients=coefs,
        estimates={
            sym: fit.rho,
            f"{sym}_se": fit.rho_se,
            f"{sym}_z": zr,
            "lr": lr,
            "lr_p": lr_p,
            "llf": fit.llf,
        },
        tables=tables,
        fitted=fit,
    )
