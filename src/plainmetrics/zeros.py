"""Count models for data with many zeros: zero-inflated and hurdle models.

- :func:`zero_inflated` - some zeros come from a group that can never have
  the event ("never" zeros), others from people who could but did not this
  time. Poisson or negative binomial counts; matches R's ``pscl::zeroinfl``.
- :func:`hurdle` - one decision ("any at all?") and then a separate model
  for how many among those who cross the hurdle. Matches ``pscl::hurdle``.
- :func:`vuong` - Vuong's test for two models that are not nested, such as
  a zero-inflated Poisson against a plain Poisson. Matches the statistic that
  ``pscl::vuong`` prints.

Check: :func:`zero_overdispersion`, a likelihood ratio test of the Poisson
version of a zero model against its negative binomial version.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from ._bilingual import Spec, make_result
from ._compat import check_alpha
from ._fitting import check_formula, check_frame, plain_outcome
from ._result import Result, format_number, p_phrase

_DISTS = ("poisson", "negbin")


def _counts(data: pd.DataFrame, y_name: str) -> None:
    y = pd.to_numeric(data[y_name], errors="coerce").dropna()
    if (y < 0).any() or not np.allclose(y, np.round(y)):
        raise ValueError(f"{y_name!r} must hold counts: whole numbers 0, 1, 2 and so on.")
    if (y == 0).sum() == 0:
        raise ValueError(f"{y_name!r} has no zeros, so a zero-inflated or hurdle model has nothing to model.")


def _design(formula: str, second: str | None, data: pd.DataFrame):
    import patsy

    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    _counts(data, y_name)
    rhs2 = right if second is None else second.strip().lstrip("~").strip()
    if not rhs2:
        raise ValueError("The formula for the zero part must look like '~ x1 + x2' (or '~ 1').")
    y, X = patsy.dmatrices(f"{y_name} ~ {right}", data, return_type="dataframe", NA_action="drop")
    Z = patsy.dmatrix(rhs2, data.loc[X.index], return_type="dataframe", NA_action="raise")
    return y.iloc[:, 0], X, Z


def _numeric_cov(res):
    """Covariance from the numerical derivative of the analytic score.

    statsmodels' analytic Hessian for the zero-inflated Poisson is not exact
    in some versions; the score is, and differencing it gives standard
    errors that match R's pscl.
    """
    from statsmodels.tools.numdiff import approx_fprime

    model = res.model
    p = np.asarray(res.params, dtype=float)
    H = approx_fprime(p, model.score, centered=True)
    H = (H + H.T) / 2
    inner = copy.copy(res._results)
    inner.normalized_cov_params = np.linalg.inv(-H)
    inner._cache = {}
    model.pm_numeric_cov = True
    return type(res)(inner)


def zero_inflated(formula: str, data: pd.DataFrame, inflate: str = "~ 1", dist: str = "poisson"):
    """Fit a zero-inflated Poisson or negative binomial model in one call.

    Use it when you believe some cases can never have the event (they are
    always 0), while others follow an ordinary count. For example, some
    people never fish, and the rest catch 0, 1, 2... fish on a trip.

    Parameters
    ----------
    formula : str
        The count model, for example ``"visits ~ age + income"``.
    data : pandas.DataFrame
    inflate : str, default "~ 1"
        The model for being an "always zero" case, for example ``"~ age"``.
    dist : {"poisson", "negbin"}, default "poisson"

    Returns
    -------
    statsmodels zero-inflated results

    Notes
    -----
    Lambert (1992). Estimates and standard errors match R's
    ``pscl::zeroinfl`` (Zeileis, Kleiber & Jackman, 2008).
    """
    from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson

    data = check_frame(data)
    if dist not in _DISTS:
        raise ValueError(f"dist must be 'poisson' or 'negbin'; got {dist!r}.")
    y, X, Z = _design(formula, inflate, data)
    if dist == "poisson":
        model = ZeroInflatedPoisson(y, X, exog_infl=Z)
    else:
        model = ZeroInflatedNegativeBinomialP(y, X, exog_infl=Z, p=2)
    first = model.fit(disp=0, maxiter=5000, method="bfgs")
    res = model.fit(start_params=first.params, disp=0, maxiter=200, method="newton")
    model.formula = formula
    return _numeric_cov(res)


class Hurdle:
    """A hurdle count model: a binary model for zero versus positive, and a
    zero-truncated count model for the positive counts. The two parts are
    fitted separately, which gives the same estimates as a joint fit."""

    formula: str = ""

    def __init__(self, zero_fit, count_fit, y, X, Z, dist: str, zero_link: str):
        self.zero_fit = zero_fit
        self.count_fit = count_fit
        self.endog = np.asarray(y, dtype=float)
        self.exog = np.asarray(X, dtype=float)
        self.exog_infl = np.asarray(Z, dtype=float)
        self.exog_names = list(X.columns)
        self.zero_names = list(Z.columns)
        self.endog_names = str(y.name)
        self.dist = dist
        self.zero_link = zero_link

    def prob_positive(self, zg):
        return special.expit(zg) if self.zero_link == "logit" else special.ndtr(zg)

    def loglikeobs(self, params) -> np.ndarray:
        kc = self.exog.shape[1] + (1 if self.dist == "negbin" else 0)
        cp, zp = params[:kc], params[kc:]
        y = self.endog
        pos = y > 0
        p1 = np.clip(self.prob_positive(self.exog_infl @ zp), 1e-300, 1 - 1e-16)
        ll = np.where(pos, np.log(p1), np.log1p(-p1))
        mu = np.exp(self.exog[pos] @ cp[: self.exog.shape[1]])
        yp = y[pos]
        if self.dist == "poisson":
            f0 = np.exp(-mu)
            lc = yp * np.log(mu) - mu - special.gammaln(yp + 1)
        else:
            a = float(cp[-1])
            th = 1.0 / a
            f0 = (1 + a * mu) ** (-th)
            lc = (
                special.gammaln(yp + th)
                - special.gammaln(th)
                - special.gammaln(yp + 1)
                + th * np.log(th / (th + mu))
                + yp * np.log(mu / (th + mu))
            )
        ll[pos] += lc - np.log1p(-f0)
        return ll


class HurdleResults:
    """Results of :func:`hurdle`.

    Attributes
    ----------
    params, bse, pvalues : pandas.Series
        Count part first (``count: ...``, with ``count: alpha`` for the
        negative binomial), then the zero part (``zero: ...``).
    llf, aic, bic, nobs : float
    """

    def __init__(self, model: Hurdle):
        self.model = model
        zf, cf = model.zero_fit, model.count_fit
        cnames = [f"count: {n}" for n in model.exog_names] + (
            ["count: alpha"] if model.dist == "negbin" else []
        )
        znames = [f"zero: {n}" for n in model.zero_names]
        names = cnames + znames
        self.params = pd.Series(np.concatenate([np.asarray(cf.params), np.asarray(zf.params)]), index=names)
        self.bse = pd.Series(np.concatenate([np.asarray(cf.bse), np.asarray(zf.bse)]), index=names)
        self.tvalues = self.params / self.bse
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.tvalues)), index=names)
        kc, kz = len(cnames), len(znames)
        cov = np.zeros((kc + kz, kc + kz))
        cov[:kc, :kc] = np.asarray(cf.cov_params())
        cov[kc:, kc:] = np.asarray(zf.cov_params())
        self._cov = pd.DataFrame(cov, index=names, columns=names)
        self.llf = float(cf.llf + zf.llf)
        self.nobs = int(model.endog.size)
        self.df_model = kc + kz
        self.aic = -2 * self.llf + 2 * (kc + kz)
        self.bic = -2 * self.llf + np.log(self.nobs) * (kc + kz)

    def cov_params(self):
        return self._cov

    def conf_int(self, alpha: float = 0.05):
        q = stats.norm.ppf(1 - alpha / 2)
        return pd.DataFrame({0: self.params - q * self.bse, 1: self.params + q * self.bse})

    def summary(self) -> str:
        frame = pd.DataFrame({"coef": self.params, "std err": self.bse, "P>|z|": self.pvalues})
        return f"Hurdle model ({self.model.dist}, n = {self.nobs})\n{frame.to_string()}\nlog-likelihood {self.llf:.4f}"


def hurdle(
    formula: str, data: pd.DataFrame, zero: str | None = None, dist: str = "poisson", zero_link: str = "logit"
):
    """Fit a hurdle count model in one call.

    Use it when a zero and a positive count come from different decisions:
    first whether to do something at all, then how much. For example,
    whether to see a doctor, and then how many visits.

    Parameters
    ----------
    formula : str
        The count model, for example ``"visits ~ age + income"``.
    data : pandas.DataFrame
    zero : str, optional
        The model for crossing the hurdle (any versus none), for example
        ``"~ age"``. Defaults to the count model's predictors.
    dist : {"poisson", "negbin"}, default "poisson"
    zero_link : {"logit", "probit"}, default "logit"

    Returns
    -------
    HurdleResults

    Notes
    -----
    Mullahy (1986). The zero part is a binary model of y > 0 and the count
    part a zero-truncated Poisson or negative binomial (NB2) on y > 0.
    Estimates match R's ``pscl::hurdle`` (with ``zero.dist = "binomial"``).
    """
    import statsmodels.api as sm
    from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP, TruncatedLFPoisson

    data = check_frame(data)
    if dist not in _DISTS:
        raise ValueError(f"dist must be 'poisson' or 'negbin'; got {dist!r}.")
    if zero_link not in ("logit", "probit"):
        raise ValueError("zero_link must be 'logit' or 'probit'.")
    y, X, Z = _design(formula, zero, data)
    pos = np.asarray(y) > 0
    binary = sm.Logit if zero_link == "logit" else sm.Probit
    zero_fit = binary(pos.astype(float), Z).fit(disp=0, maxiter=200)
    if dist == "poisson":
        count_fit = TruncatedLFPoisson(y[pos], X[pos]).fit(disp=0, maxiter=500)
    else:
        count_model = TruncatedLFNegativeBinomialP(y[pos], X[pos], p=2)
        first = count_model.fit(disp=0, maxiter=2000)
        count_fit = count_model.fit(start_params=first.params, method="newton", disp=0, maxiter=200)
    model = Hurdle(zero_fit, count_fit, y, X, Z, dist, zero_link)
    model.formula = formula
    return HurdleResults(model)


# ---------------------------------------------------------------------------------------------
# Vuong test
# ---------------------------------------------------------------------------------------------

_VUONG = Spec(
    key="vuong",
    test=("Vuong test (non-nested models)", "Uji Vuong (model tidak bersarang)"),
    checks=(
        "Which of two models, {a} or {b}, is closer to the data, when neither is a special case of the other.",
        "Model mana, {a_id} atau {b_id}, yang lebih dekat dengan data, ketika tidak ada yang merupakan kasus khusus dari "
        "yang lain.",
    ),
    outcomes={
        "a_better": {
            "verdict": (
                "{a} fits clearly better than {b} (z = {z}, {p}).",
                "{a_id} jelas lebih cocok daripada {b_id} (z = {z}, {p}).",
            ),
            "meaning": (
                "The data favour {a}. {note}",
                "Data lebih mendukung {a_id}. {note_id}",
            ),
            "next_step": ("Keep {a}.", "Pertahankan {a_id}."),
        },
        "b_better": {
            "verdict": (
                "{b} fits clearly better than {a} (z = {z}, {p}).",
                "{b_id} jelas lebih cocok daripada {a_id} (z = {z}, {p}).",
            ),
            "meaning": (
                "The data favour {b}, the simpler or other model. {note}",
                "Data lebih mendukung {b_id}, model yang lebih sederhana atau model lainnya. {note_id}",
            ),
            "next_step": (
                "Prefer {b}, unless theory gives a strong reason for {a}.",
                "Utamakan {b_id}, kecuali teori memberi alasan kuat untuk {a_id}.",
            ),
        },
        "tie": {
            "verdict": (
                "Neither model fits clearly better (z = {z}, {p}).",
                "Tidak ada model yang jelas lebih cocok (z = {z}, {p}).",
            ),
            "meaning": (
                "The data cannot tell the two models apart. {note}",
                "Data tidak bisa membedakan kedua model. {note_id}",
            ),
            "next_step": (
                "Choose by theory and simplicity; the simpler model is usually the safer report.",
                "Pilih berdasarkan teori dan kesederhanaan; model yang lebih sederhana biasanya laporan yang lebih aman.",
            ),
        },
    },
    assumes=("both models are equally close to the data", "kedua model sama dekatnya dengan data"),
    writeup=(
        "z",
        "The Vuong test favoured one model over the other ({s}).",
        "The Vuong test did not clearly favour either model ({s}).",
    ),
)


def _obs_loglike(res) -> np.ndarray:
    """Log-likelihood of each observation of a fitted count model."""
    inner = res.model
    if isinstance(inner, Hurdle):
        return inner.loglikeobs(np.asarray(res.params, dtype=float))
    if type(inner).__name__ == "GLM":
        mu = np.asarray(res.fittedvalues, dtype=float)
        return np.asarray(inner.family.loglike_obs(np.asarray(inner.endog, dtype=float), mu, scale=1.0))
    if hasattr(inner, "loglikeobs"):
        return np.asarray(inner.loglikeobs(np.asarray(res.params, dtype=float)), dtype=float)
    raise TypeError("vuong() needs two fitted count models from statsmodels or plainmetrics.")


def _label(res) -> tuple[str, str]:
    inner = res.model
    name = type(inner).__name__
    if isinstance(inner, Hurdle):
        if inner.dist == "poisson":
            return "hurdle Poisson", "hurdle Poisson"
        return "hurdle negative binomial", "hurdle binomial negatif"
    if name == "GLM":
        fam = type(inner.family).__name__
        return f"{fam} GLM", f"GLM {fam}"
    return {
        "ZeroInflatedPoisson": ("zero-inflated Poisson", "Poisson zero-inflated"),
        "ZeroInflatedNegativeBinomialP": (
            "zero-inflated negative binomial",
            "binomial negatif zero-inflated",
        ),
        "ZeroInflatedGeneralizedPoisson": (
            "zero-inflated generalized Poisson",
            "Poisson tergeneralisasi zero-inflated",
        ),
        "Poisson": ("Poisson", "Poisson"),
        "NegativeBinomial": ("negative binomial", "binomial negatif"),
        "NegativeBinomialP": ("negative binomial", "binomial negatif"),
    }.get(name, (name, name))


def _k(res) -> int:
    return int(np.size(res.params))


def vuong(model_a, model_b, alpha: float = 0.05, correction: str = "none") -> Result:
    """Vuong's test of two non-nested models fitted to the same outcome.

    Parameters
    ----------
    model_a, model_b : fitted count models (statsmodels or plainmetrics)
        For example a zero-inflated Poisson and a plain Poisson.
    alpha : float, default 0.05
    correction : {"none", "aic", "bic"}, default "none"
        The statistic can be corrected for the number of parameters, as
        ``pscl::vuong`` also shows. All three versions are in ``details``.

    Returns
    -------
    Result
        A positive z favours ``model_a``; a negative z favours ``model_b``.

    Notes
    -----
    Vuong (1989). Wilson (2015) shows the test is not valid for deciding
    whether zero-inflation is needed (the models are nested at a boundary),
    so read it as a guide alongside AIC and theory, not as proof.
    """
    alpha = check_alpha(alpha)
    if correction not in ("none", "aic", "bic"):
        raise ValueError("correction must be 'none', 'aic' or 'bic'.")
    la, lb = _obs_loglike(model_a), _obs_loglike(model_b)
    if la.shape != lb.shape:
        raise ValueError("The two models must be fitted to the same rows.")
    m = la - lb
    n = m.size
    sd = float(np.std(m, ddof=1))
    if sd == 0:
        raise ValueError("The two models give the same likelihood for every row, so they cannot be compared.")
    ka, kb = _k(model_a), _k(model_b)
    raw = float(np.sqrt(n) * m.mean() / sd)
    aic = float((m.sum() - (ka - kb)) / (np.sqrt(n) * sd))
    bic = float((m.sum() - (ka - kb) * np.log(n) / 2) / (np.sqrt(n) * sd))
    z = {"none": raw, "aic": aic, "bic": bic}[correction]
    pval = float(stats.norm.sf(abs(z)))
    outcome = ("a_better" if z > 0 else "b_better") if pval < alpha else "tie"
    (a, a_id), (b, b_id) = _label(model_a), _label(model_b)
    zero_pair = any(
        type(getattr(x, "model", None)).__name__.startswith("ZeroInflated")
        or isinstance(getattr(x, "model", None), Hurdle)
        for x in (model_a, model_b)
    )
    note = (
        "For zero-inflated against plain models the Vuong test is only a guide (Wilson, 2015); compare AIC too."
        if zero_pair
        else "The p-value is one-sided, in the direction of the sign of z."
    )
    note_id = (
        "Untuk model zero-inflated melawan model biasa, uji Vuong hanya panduan (Wilson, 2015); bandingkan juga AIC."
        if zero_pair
        else "p-value bersifat satu arah, searah dengan tanda z."
    )
    problem = {"a_better": False, "b_better": True, "tie": None}[outcome]
    return make_result(
        _VUONG,
        outcome,
        params={
            "a": a,
            "b": b,
            "a_id": a_id,
            "b_id": b_id,
            "z": format_number(z),
            "p": p_phrase(pval),
            "note": note,
            "note_id": note_id,
        },
        statistic=z,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="z",
        details={"raw": raw, "aic_corrected": aic, "bic_corrected": bic, "model_a": a, "model_b": b},
    )


# ---------------------------------------------------------------------------------------------
# Overdispersion within a zero model
# ---------------------------------------------------------------------------------------------

_ZERO_OD = Spec(
    key="zero_overdispersion",
    test=(
        "Likelihood ratio test (overdispersion in the count part)",
        "Uji rasio likelihood (overdispersi pada bagian cacah)",
    ),
    checks=(
        "Whether the counts, beyond the extra zeros, still vary more than Poisson allows. It compares the "
        "Poisson version of the model with the negative binomial version.",
        "Apakah data cacah, di luar nol tambahan, masih lebih bervariasi daripada yang diizinkan Poisson. Uji ini "
        "membandingkan versi Poisson dari model dengan versi binomial negatifnya.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The counts vary more than Poisson allows, even after the zeros are modelled ({p}, below {alpha}).",
                "Data cacah lebih bervariasi daripada yang diizinkan Poisson, bahkan setelah nol dimodelkan ({p}, di "
                "bawah {alpha}).",
            ),
            "meaning": (
                "The Poisson count part understates the spread, so its standard errors are too small and its "
                "p-values too optimistic.",
                "Bagian cacah Poisson meremehkan sebaran, sehingga standard error-nya terlalu kecil dan p-value-nya "
                "terlalu optimis.",
            ),
            "next_step": (
                "Refit with dist='negbin' and report that model.",
                "Estimasi ulang dengan dist='negbin' dan laporkan model itu.",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign of extra spread in the count part ({p}, not below {alpha}).",
                "Tidak ada tanda jelas sebaran berlebih pada bagian cacah ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "Once the zeros are modelled, a Poisson count part is enough.",
                "Setelah nol dimodelkan, bagian cacah Poisson sudah cukup.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    assumes=(
        "the counts have no extra spread beyond the zeros (alpha = 0)",
        "data cacah tidak punya sebaran berlebih di luar nol (alpha = 0)",
    ),
    writeup=(
        "LR",
        "A likelihood ratio test indicated overdispersion in the count part ({s}).",
        "A likelihood ratio test gave no clear sign of overdispersion in the count part ({s}).",
    ),
)


def _zero_parts(model):
    inner = getattr(model, "model", None)
    name = type(inner).__name__
    if not (name.startswith("ZeroInflated") or isinstance(inner, Hurdle) or name == "HurdleCountModel"):
        raise TypeError(
            "Expected a zero-inflated or hurdle model, for example pm.zero_inflated('y ~ x', data=df, inflate='~ z')."
        )
    return inner


def zero_overdispersion(model, alpha: float = 0.05) -> Result:
    """Likelihood ratio test of a Poisson zero model against its negative binomial version.

    The null value alpha = 0 sits on the edge of the possible values, so the
    p-value is half the chi-squared tail (Self & Liang, 1987).
    """
    alpha = check_alpha(alpha)
    inner = _zero_parts(model)
    name = type(inner).__name__
    if name == "ZeroInflatedPoisson":
        from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

        nb = ZeroInflatedNegativeBinomialP(inner.endog, inner.exog, exog_infl=inner.exog_infl, p=2)
        start = np.append(np.asarray(model.params, dtype=float), 0.5)
        first = nb.fit(start_params=start, disp=0, maxiter=5000, method="bfgs")
        llf_nb = float(nb.fit(start_params=first.params, disp=0, maxiter=200, method="newton").llf)
    elif isinstance(inner, Hurdle) and inner.dist == "poisson":
        from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP

        pos = inner.endog > 0
        cf = TruncatedLFNegativeBinomialP(inner.endog[pos], inner.exog[pos], p=2).fit(disp=0, maxiter=2000)
        llf_nb = float(cf.llf + inner.zero_fit.llf)
    else:
        raise ValueError(
            "this check is for zero models with Poisson counts; the model already allows extra spread."
        )
    stat = max(float(2 * (llf_nb - model.llf)), 0.0)
    pval = float(0.5 * stats.chi2.sf(stat, 1)) if stat > 0 else 1.0
    problem = pval < alpha
    return make_result(
        _ZERO_OD,
        "problem" if problem else "ok",
        params={"p": p_phrase(pval), "alpha": f"{alpha:g}"},
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="LR chi-squared",
        details={"df": 1, "llf_negbin": llf_nb},
    )


# ---------------------------------------------------------------------------------------------
# Reading the models (used by plainmetrics.explain)
# ---------------------------------------------------------------------------------------------


def _n(x, digits=3):
    return format_number(x, digits)


def _split(model):
    """Count and zero parts of a zero-inflated or hurdle fit, in a common form."""
    inner = _zero_parts(model)
    names = list(getattr(model.params, "index", []))
    params = np.asarray(model.params, dtype=float)
    if isinstance(inner, Hurdle):
        kc = inner.exog.shape[1] + (1 if inner.dist == "negbin" else 0)
        count_idx = list(range(inner.exog.shape[1]))
        zero_idx = list(range(kc, kc + inner.exog_infl.shape[1]))
        alpha_idx = kc - 1 if inner.dist == "negbin" else None
        return {
            "kind": "hurdle",
            "dist": inner.dist,
            "X": inner.exog,
            "Z": inner.exog_infl,
            "x_names": inner.exog_names,
            "z_names": inner.zero_names,
            "count_idx": count_idx,
            "zero_idx": zero_idx,
            "alpha_idx": alpha_idx,
            "y": inner.endog,
            "y_name": inner.endog_names,
            "link": inner.zero_link,
            "names": names,
            "params": params,
        }
    if type(inner).__name__ == "HurdleCountModel":
        raise ValueError(
            "statsmodels' HurdleCountModel uses a count model for the zeros; use pm.hurdle(...) for the usual "
            "binary hurdle that plainmetrics can read."
        )
    kz = np.asarray(inner.exog_infl).shape[1]
    kx = np.asarray(inner.exog).shape[1]
    nb = type(inner).__name__ != "ZeroInflatedPoisson"
    x_names = [str(n) for n in inner.exog_names[kz : kz + kx]]
    z_names = [str(n).replace("inflate_", "", 1) for n in inner.exog_names[:kz]]
    return {
        "kind": "zero_inflated",
        "dist": "negbin" if nb else "poisson",
        "X": np.asarray(inner.exog, dtype=float),
        "Z": np.asarray(inner.exog_infl, dtype=float),
        "x_names": x_names,
        "z_names": z_names,
        "count_idx": list(range(kz, kz + kx)),
        "zero_idx": list(range(kz)),
        "alpha_idx": kz + kx if nb else None,
        "y": np.asarray(inner.endog, dtype=float),
        "y_name": str(inner.endog_names),
        "link": "logit",
        "names": names,
        "params": params,
    }


def _mean(parts, X, Z):
    p = parts["params"]
    mu = np.exp(X @ p[parts["count_idx"]])
    zg = Z @ p[parts["zero_idx"]]
    if parts["kind"] == "zero_inflated":
        pi = special.expit(zg)
        return (1 - pi) * mu
    p1 = special.expit(zg) if parts["link"] == "logit" else special.ndtr(zg)
    if parts["dist"] == "poisson":
        f0 = np.exp(-mu)
    else:
        a = p[parts["alpha_idx"]]
        f0 = (1 + a * mu) ** (-1 / a)
    return p1 * mu / (1 - f0)


def _zero_prob(parts, X, Z):
    """Predicted chance of a zero for each row."""
    p = parts["params"]
    mu = np.exp(X @ p[parts["count_idx"]])
    zg = Z @ p[parts["zero_idx"]]
    if parts["dist"] == "poisson":
        f0 = np.exp(-mu)
    else:
        a = p[parts["alpha_idx"]]
        f0 = (1 + a * mu) ** (-1 / a)
    if parts["kind"] == "zero_inflated":
        pi = special.expit(zg)
        return pi + (1 - pi) * f0
    p1 = special.expit(zg) if parts["link"] == "logit" else special.ndtr(zg)
    return 1 - p1


def _ame_mean(parts, name):
    """Average change in the expected count when ``name`` rises by a little (or 0 to 1)."""
    X, Z = parts["X"].copy(), parts["Z"].copy()
    jx = parts["x_names"].index(name) if name in parts["x_names"] else None
    jz = parts["z_names"].index(name) if name in parts["z_names"] else None
    col = X[:, jx] if jx is not None else Z[:, jz]
    vals = np.unique(col)
    dummy = vals.size == 2 and vals[0] == 0 and vals[1] == 1
    hi_x, lo_x, hi_z, lo_z = X.copy(), X.copy(), Z.copy(), Z.copy()
    if dummy:
        step = 1.0
        for M_hi, M_lo, j in ((hi_x, lo_x, jx), (hi_z, lo_z, jz)):
            if j is not None:
                M_hi[:, j], M_lo[:, j] = 1.0, 0.0
    else:
        h = 1e-5 * max(1.0, float(np.std(col)))
        step = 2 * h
        for M_hi, M_lo, j in ((hi_x, lo_x, jx), (hi_z, lo_z, jz)):
            if j is not None:
                M_hi[:, j] += h
                M_lo[:, j] -= h
    return float(np.mean((_mean(parts, hi_x, hi_z) - _mean(parts, lo_x, lo_z)) / step))


def read_zero_model(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a zero-inflated or hurdle model, in both languages."""
    from .categorical import _ci_pair, _evidence

    inner = _zero_parts(model)
    if type(inner).__name__.startswith("ZeroInflated") and not getattr(inner, "pm_numeric_cov", False):
        model = _numeric_cov(model)
    parts = _split(model)
    params = parts["params"]
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    y_name = parts["y_name"]
    hurdle_model = parts["kind"] == "hurdle"
    const = {"Intercept", "const"}
    coefs = []
    for i, j in enumerate(parts["count_idx"]):
        name = parts["x_names"][i]
        if name in const:
            continue
        b = params[j]
        r = float(np.exp(b))
        (ev_en, ev_id), clear = _evidence(pvals[j], alpha)
        ci_en, ci_id = _ci_pair(ci[j, 0], ci[j, 1], level, np.exp)
        who_en = (
            "among those who cross the hurdle (have at least one)"
            if hurdle_model
            else "among those who can have the event"
        )
        who_id = (
            "di antara yang melewati hurdle (punya setidaknya satu)"
            if hurdle_model
            else "di antara yang bisa mengalami kejadian"
        )
        more_en, more_id = ("higher", "lebih tinggi") if r >= 1 else ("lower", "lebih rendah")
        coefs.append(
            {
                "name": f"count: {name}",
                "estimate": float(b),
                "low": float(ci[j, 0]),
                "high": float(ci[j, 1]),
                "p_value": float(pvals[j]),
                "clear": clear,
                "sentence": (
                    f"count: {name}: {who_en}, each one-unit increase multiplies the expected {y_name} by {_n(r)}, "
                    f"that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{ev_en}",
                    f"cacah: {name}: {who_id}, setiap kenaikan satu unit mengalikan {y_name} harapan dengan {_n(r)}, "
                    f"yaitu {_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{ev_id}",
                ),
                "effect": r,
                "effect_name": "rate ratio",
                "details": {"part": "count"},
            }
        )
    for i, j in enumerate(parts["zero_idx"]):
        name = parts["z_names"][i]
        if name in const:
            continue
        b = params[j]
        (ev_en, ev_id), clear = _evidence(pvals[j], alpha)
        if parts["link"] == "logit":
            r = float(np.exp(b))
            ci_en, ci_id = _ci_pair(ci[j, 0], ci[j, 1], level, np.exp)
            more_en, more_id = ("higher", "lebih tinggi") if r >= 1 else ("lower", "lebih rendah")
            if hurdle_model:
                en = (
                    f"zero: {name}: each one-unit increase multiplies the odds of having any {y_name} at all "
                    f"(crossing the hurdle) by {_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{ev_en}"
                )
                idn = (
                    f"nol: {name}: setiap kenaikan satu unit mengalikan odds memiliki {y_name} sama sekali (melewati "
                    f"hurdle) dengan {_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{ev_id}"
                )
            else:
                en = (
                    f"zero: {name}: each one-unit increase multiplies the odds of being an 'always zero' case "
                    f"by {_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{ev_en}"
                )
                idn = (
                    f"nol: {name}: setiap kenaikan satu unit mengalikan odds menjadi kasus 'selalu nol' dengan "
                    f"{_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{ev_id}"
                )
            effect, effect_name = r, "odds ratio"
        else:
            dir_en, dir_id = ("more", "lebih") if b >= 0 else ("less", "kurang")
            en = f"zero: {name}: higher values make having any {y_name} {dir_en} likely (probit coefficient {_n(b)}).{ev_en}"
            idn = f"nol: {name}: nilai yang lebih tinggi membuat memiliki {y_name} {dir_id} mungkin (koefisien probit {_n(b)}).{ev_id}"
            effect, effect_name = None, ""
        coefs.append(
            {
                "name": f"zero: {name}",
                "estimate": float(b),
                "low": float(ci[j, 0]),
                "high": float(ci[j, 1]),
                "p_value": float(pvals[j]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": effect,
                "effect_name": effect_name,
                "details": {"part": "zero"},
            }
        )
    every = [n for n in dict.fromkeys(parts["x_names"] + parts["z_names"]) if n not in const]
    for name in every:
        eff = _ame_mean(parts, name)
        more_en, more_id = ("higher", "lebih tinggi") if eff >= 0 else ("lower", "lebih rendah")
        coefs.append(
            {
                "name": f"{name} (overall)",
                "estimate": float("nan"),
                "low": None,
                "high": None,
                "p_value": None,
                "clear": None,
                "sentence": (
                    f"{name} (overall): with both parts together, each one-unit increase goes with an average "
                    f"{y_name} about {_n(abs(eff))} {more_en}.",
                    f"{name} (keseluruhan): dengan menggabungkan kedua bagian, setiap kenaikan satu unit disertai "
                    f"{y_name} harapan sekitar {_n(abs(eff))} {more_id} secara rata-rata.",
                ),
                "effect": eff,
                "effect_name": "average marginal effect on the expected count",
                "details": {"part": "both"},
            }
        )
    y = parts["y"]
    obs0 = float(np.mean(y == 0))
    pred0 = float(np.mean(_zero_prob(parts, parts["X"], parts["Z"])))
    fit = [
        (
            f"{_n(obs0 * 100, 1)}% of the counts are zero; the model predicts {_n(pred0 * 100, 1)}%.",
            f"{_n(obs0 * 100, 1)}% data cacah bernilai nol; model memprediksi {_n(pred0 * 100, 1)}%.",
        ),
        (
            f"The AIC is {_n(model.aic)} (log-likelihood {_n(model.llf)}). Lower AIC means a better fit when you compare models of the same data.",
            f"AIC-nya {_n(model.aic)} (log-likelihood {_n(model.llf)}). AIC yang lebih kecil berarti lebih cocok saat membandingkan model untuk data yang sama.",
        ),
    ]
    if parts["alpha_idx"] is not None:
        a = float(params[parts["alpha_idx"]])
        fit.append(
            (
                f"The dispersion parameter alpha is {_n(a)} (theta = 1/alpha = {_n(1 / a)}); above 0 means the counts "
                "vary more than Poisson allows.",
                f"Parameter dispersi alpha adalah {_n(a)} (theta = 1/alpha = {_n(1 / a)}); di atas 0 berarti data "
                "cacah lebih bervariasi daripada yang diizinkan Poisson.",
            )
        )
    dist_en = "Poisson" if parts["dist"] == "poisson" else "negative binomial"
    dist_id = "Poisson" if parts["dist"] == "poisson" else "binomial negatif"
    if hurdle_model:
        name_pair = (f"Hurdle model ({dist_en} counts)", f"Model hurdle (cacah {dist_id})")
        about = (
            f"Models {y_name} in two steps: whether a case has any at all (the hurdle), and then how many among "
            "those who have at least one.",
            f"Memodelkan {y_name} dalam dua langkah: apakah suatu kasus memilikinya sama sekali (hurdle), lalu "
            "berapa banyak di antara yang punya setidaknya satu.",
        )
        reading = (
            "Zero-part odds ratios say who crosses the hurdle; count-part rate ratios say how many, once they "
            "have crossed it. The overall effects combine both.",
            "Odds ratio bagian nol menunjukkan siapa yang melewati hurdle; rate ratio bagian cacah menunjukkan "
            "berapa banyak setelah melewatinya. Efek keseluruhan menggabungkan keduanya.",
        )
    else:
        name_pair = (f"Zero-inflated {dist_en} model", f"Model {dist_id} zero-inflated")
        about = (
            f"Models {y_name} as a mix of two groups: cases that are always zero, and cases whose counts follow a "
            f"{dist_en} model and can also be zero by chance.",
            f"Memodelkan {y_name} sebagai campuran dua kelompok: kasus yang selalu nol, dan kasus yang cacahnya "
            f"mengikuti model {dist_id} dan bisa juga nol secara kebetulan.",
        )
        reading = (
            "Zero-part odds ratios say who is more likely to be an 'always zero' case; count-part rate ratios say "
            "how many among the rest. The overall effects combine both.",
            "Odds ratio bagian nol menunjukkan siapa yang lebih mungkin menjadi kasus 'selalu nol'; rate ratio "
            "bagian cacah menunjukkan berapa banyak di antara sisanya. Efek keseluruhan menggabungkan keduanya.",
        )
    return {
        "name": name_pair,
        "about": about,
        "reading": reading,
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"observed_zero_share": obs0, "predicted_zero_share": pred0},
    }


def _plain_counterpart(model):
    """The plain Poisson or negative binomial with the same count predictors."""
    import statsmodels.api as sm

    parts = _split(model)
    y, X = parts["y"], parts["X"]
    if parts["dist"] == "poisson":
        return sm.GLM(y, X, family=sm.families.Poisson()).fit()
    return sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=1000)


def _checks_zero_model(model, alpha, results, notes, run) -> None:
    run(results, notes, "Vuong test", lambda: vuong(model, _plain_counterpart(model), alpha=alpha))
    parts = _split(model)
    if parts["dist"] == "poisson":
        run(results, notes, "Overdispersion test", zero_overdispersion, model, alpha=alpha)
