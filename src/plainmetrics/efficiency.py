"""Efficiency analysis: data envelopment analysis and stochastic frontiers (added in 0.4.0).

- :func:`dea` measures how efficient each unit (firm, school, hospital,
  bank branch) is compared with the best performers in the data, using
  linear programming (Charnes, Cooper and Rhodes, 1978; Banker, Charnes and
  Cooper, 1984).
- :func:`sfa` estimates a stochastic production or cost frontier, which
  separates inefficiency from random luck (Aigner, Lovell and Schmidt, 1977;
  Meeusen and van den Broeck, 1977).

Both return results that print a plain-language explanation in English or
Bahasa Indonesia, and :func:`plainmetrics.explain` reads an SFA fit.
"""

from __future__ import annotations

import textwrap
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import _config
from ._advice_core import Msg
from ._compat import check_alpha
from ._ext import ci_msg, coef, make_result, note, num, num_id, pp, register_test, report
from ._model_report import ModelReport
from ._result import WIDTH, Result

M = Msg

_RTS = {
    "crs": ("constant returns to scale (CRS, CCR model)", "skala hasil konstan (CRS, model CCR)"),
    "vrs": ("variable returns to scale (VRS, BCC model)", "skala hasil variabel (VRS, model BCC)"),
    "drs": ("non-increasing returns to scale (NIRS)", "skala hasil tidak meningkat (NIRS)"),
    "irs": ("non-decreasing returns to scale (NDRS)", "skala hasil tidak menurun (NDRS)"),
}

register_test(
    "sfa_inefficiency",
    "Likelihood ratio test for inefficiency (is there a frontier gap?)",
    "Uji likelihood ratio untuk inefisiensi (apakah ada selisih dari frontier?)",
    "there is no inefficiency, so ordinary least squares would describe the data as well",
    "tidak ada inefisiensi, jadi kuadrat terkecil biasa menggambarkan data sama baiknya",
)
register_test(
    "sfa_skewness",
    "Residual skewness check (does the data show a frontier gap?)",
    "Pemeriksaan kemencengan residual (apakah data menunjukkan selisih dari frontier?)",
    "the OLS residuals are symmetric, so there is no sign of inefficiency",
    "residual OLS simetris, jadi tidak ada tanda inefisiensi",
)


# ---------------------------------------------------------------------------------------------
# Data envelopment analysis
# ---------------------------------------------------------------------------------------------


@dataclass
class DEAResult:
    """Efficiency scores from :func:`dea`.

    Attributes
    ----------
    frame : pandas.DataFrame
        One row per unit: "efficiency" (1 = on the frontier, 0.8 = could use
        20% less input, or needs 1/0.8 times the output), "peers" (the
        efficient units it is compared with), and the slack columns
        (input excess and output shortfall left after the radial change).
    lambdas : pandas.DataFrame
        The weight each unit (column) gets in each unit's (row) benchmark.
    rts, orientation : str
    scale_efficiency : pandas.Series or None
        CRS efficiency / VRS efficiency, when the model is CRS or VRS.
    """

    frame: pd.DataFrame
    lambdas: pd.DataFrame
    rts: str
    orientation: str
    scale_efficiency: pd.Series | None = None
    targets: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def efficiency(self) -> pd.Series:
        return self.frame["efficiency"]

    def explain(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        e = self.frame["efficiency"]
        n_eff = int(np.sum(e > 1 - 1e-6))
        worst = e.idxmin()
        rts_en, rts_id = _RTS[self.rts]
        orient = (
            (
                "input-oriented: how much less input could give the same output",
                "berorientasi input: seberapa banyak input bisa dikurangi untuk output yang sama",
            )
            if self.orientation == "input"
            else (
                "output-oriented: how much more output the same input could give",
                "berorientasi output: seberapa banyak output bisa ditambah dengan input yang sama",
            )
        )
        lines = [
            M(
                "Data envelopment analysis (DEA), {r}, {o}.",
                "Data envelopment analysis (DEA), {ri}, {oi}.",
                r=rts_en,
                ri=rts_id,
                o=orient[0],
                oi=orient[1],
            ),
            M(
                "{k} of {n} units are on the frontier (efficiency 1). The average efficiency is {m}; the lowest is "
                "{w} ({wv}).",
                "{k} dari {n} unit berada di frontier (efisiensi 1). Rata-rata efisiensi {mi}; yang terendah {w} "
                "({wvi}).",
                k=n_eff,
                n=len(e),
                m=num(e.mean()),
                mi=num_id(e.mean()),
                w=worst,
                wv=num(e.min()),
                wvi=num_id(e.min()),
            ),
            (
                M(
                    "An efficiency of {v} means unit {w} could produce its output with {s}% less of every input, "
                    "if it worked like its peers ({p}).",
                    "Efisiensi {vi} berarti unit {w} bisa menghasilkan outputnya dengan setiap input {si}% lebih "
                    "sedikit, bila bekerja seperti unit acuannya ({p}).",
                    v=num(e.min()),
                    vi=num_id(e.min()),
                    w=worst,
                    s=num(100 * (1 - e.min()), 0),
                    si=num_id(100 * (1 - e.min()), 0),
                    p=self.frame.loc[worst, "peers"],
                )
                if self.orientation == "input"
                else M(
                    "An efficiency of {v} means unit {w} could produce {f} times its output with the same inputs, if "
                    "it worked like its peers ({p}).",
                    "Efisiensi {vi} berarti unit {w} bisa menghasilkan {fi} kali outputnya dengan input yang sama, "
                    "bila bekerja seperti unit acuannya ({p}).",
                    v=num(e.min()),
                    vi=num_id(e.min()),
                    w=worst,
                    f=num(1 / e.min()),
                    fi=num_id(1 / e.min()),
                    p=self.frame.loc[worst, "peers"],
                )
            ),
            M(
                "DEA compares units only with each other, so the scores are relative: a unit on the frontier is the best "
                "in this group, not perfect. It treats every gap as inefficiency, including luck and measurement "
                "error; a stochastic frontier (pm.sfa) separates the two.",
                "DEA hanya membandingkan unit satu sama lain, jadi skornya relatif: unit di frontier adalah yang "
                "terbaik di kelompok ini, bukan sempurna. DEA menganggap setiap selisih sebagai inefisiensi, termasuk "
                "keberuntungan dan kesalahan ukur; stochastic frontier (pm.sfa) memisahkan keduanya.",
            ),
        ]
        if self.scale_efficiency is not None:
            se = self.scale_efficiency
            lines.append(
                M(
                    "Scale efficiency (CRS / VRS score) averages {m}: below 1 means a unit is the wrong size, not "
                    "badly run; {k} units are at the best size.",
                    "Efisiensi skala (skor CRS / VRS) rata-rata {mi}: di bawah 1 berarti unit berukuran kurang tepat, "
                    "bukan dikelola buruk; {k} unit berada pada ukuran terbaik.",
                    m=num(se.mean()),
                    mi=num_id(se.mean()),
                    k=int(np.sum(se > 1 - 1e-6)),
                )
            )
        slack_cols = [c for c in self.frame.columns if c.startswith("slack_")]
        if slack_cols and float(self.frame[slack_cols].abs().to_numpy().max()) > 1e-6:
            lines.append(
                M(
                    "Some units have slacks: after the equal cut in all inputs (or rise in all outputs) they could still "
                    "save more of one input or make more of one output. See the slack columns.",
                    "Sebagian unit punya slack: setelah pengurangan input yang sama (atau kenaikan output yang sama) "
                    "mereka masih bisa menghemat satu input atau menambah satu output lagi. Lihat kolom slack.",
                )
            )
        head = "Efficiency analysis (DEA)" if language == "en" else "Analisis efisiensi (DEA)"
        body = [
            textwrap.fill(f"- {ln.render(language)}", width=WIDTH, subsequent_indent="  ") for ln in lines
        ]
        return "\n".join([head, ""] + body)

    def __str__(self) -> str:
        return self.explain()


def _as_matrix(a, name: str) -> tuple[np.ndarray, list[str], pd.Index | None]:
    if isinstance(a, pd.Series):
        a = a.to_frame()
    if isinstance(a, pd.DataFrame):
        arr = a.to_numpy(dtype=float)
        cols, idx = [str(c) for c in a.columns], a.index
    else:
        arr = np.asarray(a, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        cols, idx = [f"{name}{j + 1}" for j in range(arr.shape[1])], None
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a table with one row per unit.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} has missing or infinite values.")
    if np.any(arr < 0):
        raise ValueError(f"{name} cannot be negative in DEA.")
    return arr, cols, idx


def _dea_scores(X, Y, rts: str, orientation: str):
    from scipy.optimize import linprog

    n, m = X.shape
    s = Y.shape[1]
    scores = np.zeros(n)
    lam = np.zeros((n, n))
    slack_x = np.zeros((n, m))
    slack_y = np.zeros((n, s))
    for o in range(n):
        # Variables: [theta, lambda_1..n]. Input: min theta. Output: max phi (min -phi).
        c = np.zeros(n + 1)
        c[0] = 1.0 if orientation == "input" else -1.0
        if orientation == "input":
            a_in = np.hstack([-X[o][:, None], X.T])  # sum lam x - theta x_o <= 0
            b_in = np.zeros(m)
            a_out = np.hstack([np.zeros((s, 1)), -Y.T])  # -sum lam y <= -y_o
            b_out = -Y[o]
        else:
            a_in = np.hstack([np.zeros((m, 1)), X.T])  # sum lam x <= x_o
            b_in = X[o]
            a_out = np.hstack([Y[o][:, None], -Y.T])  # phi y_o - sum lam y <= 0
            b_out = np.zeros(s)
        a_ub = np.vstack([a_in, a_out])
        b_ub = np.concatenate([b_in, b_out])
        a_eq = b_eq = None
        if rts == "vrs":
            a_eq = np.hstack([[0.0], np.ones(n)])[None, :]
            b_eq = np.array([1.0])
        elif rts == "drs":
            a_ub = np.vstack([a_ub, np.hstack([[0.0], np.ones(n)])])
            b_ub = np.append(b_ub, 1.0)
        elif rts == "irs":
            a_ub = np.vstack([a_ub, np.hstack([[0.0], -np.ones(n)])])
            b_ub = np.append(b_ub, -1.0)
        bounds = [(None, None)] + [(0, None)] * n
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.status != 0:
            raise ValueError(f"the linear program for unit {o + 1} could not be solved ({res.message}).")
        t = float(res.x[0])
        # Phase 2: with the radial score fixed, find the largest total slack.
        c2 = np.concatenate([np.zeros(n), -np.ones(m + s)])
        if orientation == "input":
            a2_in = np.hstack([X.T, np.eye(m), np.zeros((m, s))])
            b2_in = t * X[o]
            a2_out = np.hstack([Y.T, np.zeros((s, m)), -np.eye(s)])
            b2_out = Y[o]
        else:
            a2_in = np.hstack([X.T, np.eye(m), np.zeros((m, s))])
            b2_in = X[o]
            a2_out = np.hstack([Y.T, np.zeros((s, m)), -np.eye(s)])
            b2_out = t * Y[o]
        a2_eq = np.vstack([a2_in, a2_out])
        b2_eq = np.concatenate([b2_in, b2_out])
        a2_ub = b2_ub = None
        if rts == "vrs":
            a2_eq = np.vstack([a2_eq, np.concatenate([np.ones(n), np.zeros(m + s)])])
            b2_eq = np.append(b2_eq, 1.0)
        elif rts == "drs":
            a2_ub, b2_ub = np.concatenate([np.ones(n), np.zeros(m + s)])[None, :], np.array([1.0])
        elif rts == "irs":
            a2_ub, b2_ub = np.concatenate([-np.ones(n), np.zeros(m + s)])[None, :], np.array([-1.0])
        res2 = linprog(
            c2,
            A_ub=a2_ub,
            b_ub=b2_ub,
            A_eq=a2_eq,
            b_eq=b2_eq,
            bounds=[(0, None)] * (n + m + s),
            method="highs",
        )
        if res2.status == 0:
            lam[o] = res2.x[:n]
            slack_x[o] = res2.x[n : n + m]
            slack_y[o] = res2.x[n + m :]
        else:  # pragma: no cover - phase 2 is always feasible when phase 1 was
            lam[o] = res.x[1:]
        scores[o] = t
    return scores, lam, slack_x, slack_y


def dea(inputs, outputs, rts: str = "crs", orientation: str = "input", names=None) -> DEAResult:
    """Data envelopment analysis: how efficient is each unit compared with the best ones?

    Parameters
    ----------
    inputs : DataFrame or array, one row per unit
        What each unit uses (staff, money, beds). Must not be negative.
    outputs : DataFrame or array, one row per unit
        What each unit produces (patients treated, loans, graduates).
    rts : {"crs", "vrs", "drs", "irs"}, default "crs"
        Returns to scale. "crs" (CCR) compares every unit with every other
        whatever its size; "vrs" (BCC) compares units only with others of a
        similar size. "drs" and "irs" are the non-increasing and
        non-decreasing cases.
    orientation : {"input", "output"}, default "input"
        "input": by how much could inputs shrink for the same output?
        "output": by how much could output grow with the same inputs?
    names : list, optional
        Unit names; defaults to the index of ``inputs`` or 1, 2, 3...

    Returns
    -------
    DEAResult
        Scores between 0 and 1 (1 = efficient); for the output orientation the
        score is 1 / phi, where phi is the factor by which output could grow.
    """
    rts = str(rts).lower()
    orientation = str(orientation).lower()
    if rts not in _RTS:
        raise ValueError(f"rts must be one of {sorted(_RTS)}; got {rts!r}.")
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")
    X, xcols, idx = _as_matrix(inputs, "input")
    Y, ycols, _ = _as_matrix(outputs, "output")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"inputs have {X.shape[0]} rows but outputs have {Y.shape[0]}.")
    n = X.shape[0]
    if n < 2:
        raise ValueError("DEA needs at least two units.")
    if np.any(X.sum(axis=1) <= 0) or np.any(Y.sum(axis=1) <= 0):
        raise ValueError("every unit needs some positive input and some positive output.")
    labels = [str(v) for v in (names if names is not None else (idx if idx is not None else range(1, n + 1)))]
    if len(labels) != n:
        raise ValueError("names must have one entry per unit.")
    scores, lam, sx, sy = _dea_scores(X, Y, rts, orientation)
    eff = scores if orientation == "input" else 1.0 / scores
    peers = [", ".join(labels[j] for j in np.flatnonzero(lam[o] > 1e-8)) for o in range(n)]
    frame = pd.DataFrame({"efficiency": eff, "peers": peers}, index=labels)
    if orientation == "output":
        frame["phi"] = scores
    for j, c in enumerate(xcols):
        frame[f"slack_{c}"] = sx[:, j]
    for j, c in enumerate(ycols):
        frame[f"slack_{c}"] = sy[:, j]
    if orientation == "input":
        tx = X * scores[:, None] - sx
        ty = Y + sy
    else:
        tx = X - sx
        ty = Y * scores[:, None] + sy
    targets = pd.DataFrame(np.hstack([tx, ty]), index=labels, columns=[f"target_{c}" for c in xcols + ycols])
    scale = None
    if rts in ("crs", "vrs"):
        other = "vrs" if rts == "crs" else "crs"
        s2, *_ = _dea_scores(X, Y, other, orientation)
        e2 = s2 if orientation == "input" else 1.0 / s2
        crs_e, vrs_e = (eff, e2) if rts == "crs" else (e2, eff)
        scale = pd.Series(crs_e / vrs_e, index=labels, name="scale_efficiency")
    return DEAResult(
        frame=frame,
        lambdas=pd.DataFrame(lam, index=labels, columns=labels),
        rts=rts,
        orientation=orientation,
        scale_efficiency=scale,
        targets=targets,
    )


# ---------------------------------------------------------------------------------------------
# Stochastic frontier analysis
# ---------------------------------------------------------------------------------------------


@dataclass
class SFAResults:
    """A fitted stochastic frontier (from :func:`sfa`).

    Attributes
    ----------
    params, bse, pvalues : pandas.Series
        Frontier coefficients and the variance parameters ("sigma_v" and
        "sigma_u").
    efficiency : pandas.Series
        Technical (or cost) efficiency of each unit, E[exp(-u) | e]
        (Battese and Coelli, 1988); 1 = on the frontier.
    efficiency_jlms : pandas.Series
        exp(-E[u | e]) (Jondrow, Lovell, Materov and Schmidt, 1982).
    llf, llf_ols : float
        Log-likelihood of the frontier and of OLS (the model with no inefficiency).
    """

    params: pd.Series
    bse: pd.Series
    pvalues: pd.Series
    llf: float
    llf_ols: float
    efficiency: pd.Series
    efficiency_jlms: pd.Series
    dist: str
    cost: bool
    nobs: int
    resid: np.ndarray
    ols_skew: float
    y_name: str
    converged: bool
    cov_params_: np.ndarray = field(repr=False)

    @property
    def model(self) -> SFAResults:
        return self

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        q = stats.norm.ppf(1 - check_alpha(alpha) / 2)
        return pd.DataFrame({0: self.params - q * self.bse, 1: self.params + q * self.bse})

    @property
    def gamma(self) -> float:
        """Share of the total error variance that is inefficiency: sigma_u^2 / (sigma_u^2 + sigma_v^2)."""
        su, sv = float(self.params["sigma_u"]), float(self.params["sigma_v"])
        return su**2 / (su**2 + sv**2)

    @property
    def lambda_(self) -> float:
        """sigma_u / sigma_v."""
        return float(self.params["sigma_u"] / self.params["sigma_v"])


def _sfa_loglik(theta, y, X, sign, dist):
    k = X.shape[1]
    beta = theta[:k]
    sv = np.exp(theta[k])
    su = np.exp(theta[k + 1])
    e = sign * (y - X @ beta)  # e = v - u for production, so large negative e means inefficiency
    if dist == "half-normal":
        sigma = np.sqrt(su**2 + sv**2)
        lam = su / sv
        ll = np.log(2) - np.log(sigma) + stats.norm.logpdf(e / sigma) + stats.norm.logcdf(-e * lam / sigma)
    elif dist == "exponential":
        ll = -np.log(su) + sv**2 / (2 * su**2) + e / su + stats.norm.logcdf(-e / sv - sv / su)
    else:
        raise ValueError(f"unknown distribution {dist!r}.")
    return float(np.sum(ll))


def _conditional(e, sv, su, dist):
    """mu* and sigma* of u given e, for the efficiency formulas (Jondrow et al., 1982; Kumbhakar and Lovell, 2000)."""
    if dist == "exponential":
        return -e - sv**2 / su, np.full_like(e, sv)
    sigma2 = su**2 + sv**2
    return -e * su**2 / sigma2, np.full_like(e, su * sv / np.sqrt(sigma2))


def sfa(y, X, dist: str = "half-normal", cost: bool = False, add_constant: bool = True) -> SFAResults:
    """Stochastic frontier analysis: separate inefficiency from random luck.

    The model is y = X b + v - u for a production frontier (y = X b + v + u
    for a cost frontier), where v is symmetric noise and u >= 0 is
    inefficiency. Usually y and X are logs, so b are elasticities (a
    Cobb-Douglas frontier).

    Parameters
    ----------
    y : array-like
        Output (production) or cost, usually in logs.
    X : DataFrame or array
        Inputs (or input prices and output for a cost frontier), usually in logs.
    dist : {"half-normal", "exponential"}, default "half-normal"
        Distribution of the inefficiency u.
    cost : bool, default False
        True for a cost frontier (inefficiency raises cost).
    add_constant : bool, default True

    Returns
    -------
    SFAResults
        Pass it to :func:`plainmetrics.explain` for a plain-language reading.
    """
    from statsmodels.tools.numdiff import approx_hess

    if dist not in ("half-normal", "exponential"):
        raise ValueError(
            "dist must be 'half-normal' or 'exponential'. (The truncated normal is planned for a later version; its "
            "likelihood is often flat, and it is not yet checked to this package's standard.)"
        )
    yv = np.asarray(y, dtype=float).ravel()
    if isinstance(X, pd.Series):
        X = X.to_frame()
    names = [str(c) for c in X.columns] if isinstance(X, pd.DataFrame) else None
    Xm = np.asarray(X, dtype=float)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if names is None:
        names = [f"x{j + 1}" for j in range(Xm.shape[1])]
    if add_constant:
        Xm = np.column_stack([np.ones(Xm.shape[0]), Xm])
        names = ["const"] + names
    if Xm.shape[0] != yv.size:
        raise ValueError(f"y has {yv.size} values but X has {Xm.shape[0]} rows.")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(Xm))):
        raise ValueError("y and X must not have missing or infinite values.")
    n, k = Xm.shape
    if n < k + 10:
        raise ValueError(f"need at least {k + 10} observations; got {n}.")
    sign = -1.0 if cost else 1.0
    b_ols, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    r_ols = yv - Xm @ b_ols
    s_ols = float(np.sqrt(np.mean(r_ols**2)))
    llf_ols = float(np.sum(stats.norm.logpdf(r_ols, scale=s_ols)))
    skew = float(stats.skew(sign * r_ols))
    # Starting values: corrected OLS by method of moments (Olson, Schmidt and Waldman, 1980).
    m3 = float(np.mean((sign * r_ols - np.mean(sign * r_ols)) ** 3))
    su0 = (min(m3, -1e-6) / (np.sqrt(2 / np.pi) * (1 - 4 / np.pi))) ** (1 / 3)  # both factors negative
    sv0 = np.sqrt(max(s_ols**2 - (1 - 2 / np.pi) * su0**2, 0.25 * s_ols**2))
    b0 = b_ols.copy()
    b0[0] += sign * su0 * np.sqrt(2 / np.pi) if add_constant else 0.0
    start = list(b0) + [np.log(sv0), np.log(max(su0, 0.1 * s_ols))]
    start_arr = np.array(start)

    def nll(theta):
        val = _sfa_loglik(theta, yv, Xm, sign, dist)
        return -val if np.isfinite(val) else 1e100

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = optimize.minimize(nll, start_arr, method="BFGS", options={"gtol": 1e-8, "maxiter": 5000})
        sol = optimize.minimize(
            nll, sol.x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000}
        )
        sol = optimize.minimize(nll, sol.x, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
    theta = sol.x
    sv, su = float(np.exp(theta[k])), float(np.exp(theta[k + 1]))
    # Standard errors on the natural scale (sigma_v, sigma_u) by the delta method.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hess = approx_hess(theta, lambda t: _sfa_loglik(t, yv, Xm, sign, dist))
    try:
        cov_t = np.linalg.inv(-hess)
    except np.linalg.LinAlgError:
        cov_t = np.full((theta.size, theta.size), np.nan)
    jac = np.eye(theta.size)
    jac[k, k] = sv
    jac[k + 1, k + 1] = su
    cov = jac @ cov_t @ jac.T
    est = np.concatenate([theta[:k], [sv, su]])
    pnames = names + ["sigma_v", "sigma_u"]
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    params = pd.Series(est, index=pnames)
    bse = pd.Series(se, index=pnames)
    with np.errstate(divide="ignore", invalid="ignore"):
        pv = pd.Series(2 * stats.norm.sf(np.abs(est / se)), index=pnames)
    e = sign * (yv - Xm @ theta[:k])
    mstar, sstar = _conditional(e, sv, su, dist)
    ratio = mstar / sstar
    bc = np.exp(-mstar + 0.5 * sstar**2) * np.exp(stats.norm.logcdf(ratio - sstar) - stats.norm.logcdf(ratio))
    jlms_u = mstar + sstar * np.exp(stats.norm.logpdf(ratio) - stats.norm.logcdf(ratio))
    idx = y.index if isinstance(y, pd.Series) else pd.RangeIndex(n)
    return SFAResults(
        params=params,
        bse=bse,
        pvalues=pv,
        llf=-float(sol.fun),
        llf_ols=llf_ols,
        efficiency=pd.Series(bc, index=idx, name="efficiency"),
        efficiency_jlms=pd.Series(np.exp(-jlms_u), index=idx, name="efficiency_jlms"),
        dist=dist,
        cost=cost,
        nobs=n,
        resid=yv - Xm @ theta[:k],
        ols_skew=skew,
        y_name=str(y.name) if isinstance(y, pd.Series) and y.name is not None else "y",
        converged=bool(sol.success or np.max(np.abs(sol.jac)) < 1e-4),
        cov_params_=cov,
    )


def inefficiency_test(model: SFAResults, alpha: float = 0.05) -> Result:
    """Likelihood ratio test of "no inefficiency" (sigma_u = 0) for a stochastic frontier.

    Because sigma_u = 0 sits on the edge of what is allowed, the statistic
    follows a 50:50 mix of chi-squared(0) and chi-squared(1), so the p-value
    is half the usual one (Kodde and Palm, 1986; Coelli, 1995).
    """
    alpha = check_alpha(alpha)
    if not isinstance(model, SFAResults):
        raise TypeError("inefficiency_test() needs the result of pm.sfa().")
    lr = max(0.0, 2 * (model.llf - model.llf_ols))
    df = 1
    p = float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0
    problem = p >= alpha
    checks = M(
        "Whether the units really fall short of the frontier, or whether the gaps are just random noise that "
        "ordinary regression already describes.",
        "Apakah unit benar-benar berada di bawah frontier, atau selisihnya hanya derau acak yang sudah digambarkan "
        "regresi biasa.",
    )
    if not problem:
        verdict = M(
            "There is clear inefficiency (LR = {l}, {p}, below {a}).",
            "Ada inefisiensi yang jelas (LR = {li}, {p}, di bawah {a}).",
            l=num(lr),
            li=num_id(lr),
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "Some units are below the best practice, beyond what luck explains, so the efficiency scores mean "
            "something.",
            "Sebagian unit berada di bawah praktik terbaik, melebihi yang bisa dijelaskan keberuntungan, jadi skor "
            "efisiensi bermakna.",
        )
        nxt = M(
            "Report the efficiency scores and look at what the least efficient units have in common.",
            "Laporkan skor efisiensi dan lihat kesamaan unit-unit yang paling tidak efisien.",
        )
    else:
        verdict = M(
            "No clear sign of inefficiency (LR = {l}, {p}, not below {a}).",
            "Tidak ada tanda jelas inefisiensi (LR = {li}, {p}, tidak di bawah {a}).",
            l=num(lr),
            li=num_id(lr),
            p=pp(p),
            a=f"{alpha:g}",
        )
        meaning = M(
            "The gaps look like random noise, so the efficiency scores say little and OLS describes the data "
            "as well.",
            "Selisihnya tampak seperti derau acak, jadi skor efisiensi kurang bermakna dan OLS menggambarkan data "
            "sama baiknya.",
        )
        nxt = M(
            "Use OLS, or check the model form (for example a translog instead of Cobb-Douglas).",
            "Pakai OLS, atau periksa bentuk model (misalnya translog alih-alih Cobb-Douglas).",
        )
    return make_result(
        test="Likelihood ratio test for inefficiency (is there a frontier gap?)",
        key="sfa_inefficiency",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=lr,
        p_value=p,
        alpha=alpha,
        problem=problem,
        statistic_name="LR",
        details={"llf": model.llf, "llf_ols": model.llf_ols, "mixture_df": df},
    )


def skewness_check(model: SFAResults) -> Result:
    """Do the OLS residuals lean the way a frontier needs (Waldman, 1982)?

    For a production frontier the OLS residuals should be skewed to the left
    (negative skew), for a cost frontier to the right. The wrong sign means
    the data show no inefficiency and the frontier estimate of sigma_u is 0.
    """
    if not isinstance(model, SFAResults):
        raise TypeError("skewness_check() needs the result of pm.sfa().")
    skew = model.ols_skew
    wrong = skew >= 0
    checks = M(
        "Whether the ordinary regression residuals lean the way inefficiency would make them lean: a long tail of "
        "units below the line (above it for costs).",
        "Apakah residual regresi biasa condong ke arah yang dibuat oleh inefisiensi: ekor panjang unit di bawah garis "
        "(di atasnya untuk biaya).",
    )
    if wrong:
        verdict = M(
            "The residuals lean the wrong way (skewness {s}).",
            "Residual condong ke arah yang salah (kemencengan {si}).",
            s=num(skew),
            si=num_id(skew),
        )
        meaning = M(
            "The data show no sign of inefficiency, so the frontier will put sigma_u near zero and every unit "
            "near full efficiency.",
            "Data tidak menunjukkan tanda inefisiensi, jadi frontier akan menempatkan sigma_u mendekati nol dan "
            "setiap unit mendekati efisiensi penuh.",
        )
        nxt = M(
            "Check that cost=True or False is right, then consider OLS or DEA instead.",
            "Pastikan cost=True atau False sudah benar, lalu pertimbangkan OLS atau DEA.",
        )
    else:
        verdict = M(
            "The residuals lean the expected way (skewness {s}).",
            "Residual condong ke arah yang diharapkan (kemencengan {si}).",
            s=num(skew),
            si=num_id(skew),
        )
        meaning = M(
            "The data are consistent with some units falling short of the frontier.",
            "Data sesuai dengan adanya unit yang berada di bawah frontier.",
        )
        nxt = M("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini.")
    return make_result(
        test="Residual skewness check (does the data show a frontier gap?)",
        key="sfa_skewness",
        checks=checks,
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        statistic=skew,
        p_value=None,
        alpha=None,
        problem=wrong,
        statistic_name="skewness",
        details={"cost": model.cost},
    )


def kind_of(model) -> str | None:
    return "sfa" if isinstance(model, SFAResults) else None


def explain_sfa(model: SFAResults, alpha: float = 0.05, checks: bool = True) -> ModelReport:
    """Plain-language reading of a stochastic frontier fit."""
    ci = model.conf_int(alpha)
    coefs = []
    for name in model.params.index:
        b = float(model.params[name])
        lo, hi = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        c = ci_msg(lo, hi, alpha)
        if name == "const":
            continue
        if name == "sigma_v":
            sent = M(
                "sigma_v: the size of random luck and measurement error is {b}{c}.",
                "sigma_v: besar keberuntungan acak dan kesalahan ukur adalah {bi}{c}.",
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        elif name == "sigma_u":
            sent = M(
                "sigma_u: the size of the inefficiency is {b}{c}.",
                "sigma_u: besar inefisiensi adalah {bi}{c}.",
                b=num(b),
                bi=num_id(b),
                c=c,
            )
        else:
            word = ("cost", "biaya") if model.cost else ("output", "output")
            sent = M(
                "{n}: a 1% rise goes with about {b}% {d} frontier {w} (if both are in logs){c}.",
                "{n}: kenaikan 1% sejalan dengan {w_id} frontier sekitar {bi}% {di} (bila keduanya dalam log){c}.",
                n=name,
                b=num(abs(b)),
                bi=num_id(abs(b)),
                d="more" if b >= 0 else "less",
                di="lebih tinggi" if b >= 0 else "lebih rendah",
                w=word[0],
                w_id=word[1],
                c=c,
            )
        coefs.append(coef(name, b, lo, hi, float(model.pvalues[name]), alpha, sent))
    e = model.efficiency
    fit = [
        M(
            "Average efficiency is {m} (lowest {lo}, highest {hi}): on average a unit gets {m_pct}% of the {w} the best "
            "practice would get from the same inputs.",
            "Rata-rata efisiensi {mi} (terendah {loi}, tertinggi {hii}): rata-rata sebuah unit mendapat {m_pct_i}% dari "
            "{w_id} yang dicapai praktik terbaik dengan input yang sama.",
            m=num(e.mean()),
            mi=num_id(e.mean()),
            lo=num(e.min()),
            loi=num_id(e.min()),
            hi=num(e.max()),
            hii=num_id(e.max()),
            m_pct=num(100 * e.mean(), 0),
            m_pct_i=num_id(100 * e.mean(), 0),
            w="output" if not model.cost else "cost level",
            w_id="output" if not model.cost else "tingkat biaya",
        )
        if not model.cost
        else M(
            "Average cost efficiency is {m} (lowest {lo}): on average costs are about {x}% above the best practice.",
            "Rata-rata efisiensi biaya {mi} (terendah {loi}): rata-rata biaya sekitar {xi}% di atas praktik terbaik.",
            m=num(e.mean()),
            mi=num_id(e.mean()),
            lo=num(e.min()),
            loi=num_id(e.min()),
            x=num(100 * (1 / e.mean() - 1), 0),
            xi=num_id(100 * (1 / e.mean() - 1), 0),
        ),
        M(
            "Inefficiency makes up {g}% of the unexplained variation (gamma = {gv}); lambda = sigma_u / sigma_v = {l}.",
            "Inefisiensi membentuk {gi}% dari variasi yang tidak terjelaskan (gamma = {gvi}); lambda = sigma_u / sigma_v "
            "= {li}.",
            g=num(100 * model.gamma, 0),
            gi=num_id(100 * model.gamma, 0),
            gv=num(model.gamma),
            gvi=num_id(model.gamma),
            l=num(model.lambda_),
            li=num_id(model.lambda_),
        ),
        M(
            "Log-likelihood = {l} (OLS: {o}).",
            "Log-likelihood = {li} (OLS: {oi}).",
            l=num(model.llf),
            li=num_id(model.llf),
            o=num(model.llf_ols),
            oi=num_id(model.llf_ols),
        ),
    ]
    results: list[Result] = []
    notes: list[str] = []
    if not model.converged:
        notes.append(
            note(
                "The likelihood search did not fully converge; check the results with another distribution.",
                "Pencarian likelihood belum sepenuhnya konvergen; periksa hasilnya dengan distribusi lain.",
            )
        )
    if checks:
        results.append(skewness_check(model))
        results.append(inefficiency_test(model, alpha))
    kind_en = "cost" if model.cost else "production"
    kind_id = "biaya" if model.cost else "produksi"
    return report(
        model=M(
            f"Stochastic frontier analysis ({kind_en} frontier, {model.dist} inefficiency)",
            f"Stochastic frontier analysis (frontier {kind_id}, inefisiensi {model.dist})",
        ),
        about=M(
            "A stochastic frontier estimates the best possible {w} for given inputs and splits each unit's gap from it "
            "into random luck (v) and inefficiency (u), which DEA cannot do.",
            "Stochastic frontier mengestimasi {wi} terbaik yang mungkin untuk input tertentu dan membagi selisih tiap unit "
            "darinya menjadi keberuntungan acak (v) dan inefisiensi (u), yang tidak bisa dilakukan DEA.",
            w="output" if not model.cost else "(lowest) cost",
            wi="output" if not model.cost else "biaya (terendah)",
        ),
        reading=M(
            "With logs on both sides the coefficients are elasticities; their sum is returns to scale (1 = constant). "
            "Efficiency scores are in model.efficiency (Battese and Coelli, 1988).",
            "Dengan log di kedua sisi, koefisien adalah elastisitas; jumlahnya adalah skala hasil (1 = konstan). Skor "
            "efisiensi ada di model.efficiency (Battese dan Coelli, 1988).",
        ),
        fit=fit,
        coefs=coefs,
        results=results,
        notes=notes,
        title=f"Checks for this model (n = {model.nobs})",
    )


READERS = {"sfa": explain_sfa}
