"""Models for repeated or clustered outcomes: the same people, firms or schools seen several times.

- :func:`gee` - generalized estimating equations: population-average effects
  with standard errors that allow for related rows within a cluster. Matches
  R's ``geepack::geeglm``.
- :func:`re_logit` and :func:`re_probit` - random effects logit and probit
  for a yes/no outcome observed repeatedly. Matches R's ``lme4::glmer``.
- :func:`fe_logit` - fixed effects (conditional) logit for the same data,
  which removes anything about a person that never changes. Matches R's
  ``survival::clogit``.

Checks: :func:`working_correlation` (which working correlation fits best,
by QIC), :func:`gee_clusters` (are there enough clusters for the robust
standard errors?) and :func:`random_effect_test` (does a person-level
random effect matter?).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.base.model import GenericLikelihoodModel

from ._bilingual import Spec, add_labels, make_result
from ._compat import check_alpha
from ._fitting import check_column, check_formula, check_frame, plain_outcome
from ._result import Result, format_number, p_phrase

add_labels({"QIC difference": "selisih QIC", "number of clusters": "jumlah klaster"})

_FAMILIES = ("binomial", "poisson", "gaussian")
_STRUCTURES = ("independence", "exchangeable", "ar1")


def _family(name: str):
    import statsmodels.api as sm

    if name not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}; got {name!r}.")
    return {
        "binomial": sm.families.Binomial,
        "poisson": sm.families.Poisson,
        "gaussian": sm.families.Gaussian,
    }[name]()


def _structure(name: str):
    import statsmodels.api as sm

    if name not in _STRUCTURES:
        raise ValueError(f"cov_struct must be one of {_STRUCTURES}; got {name!r}.")
    if name == "independence":
        return sm.cov_struct.Independence()
    if name == "exchangeable":
        return sm.cov_struct.Exchangeable()
    return sm.cov_struct.Autoregressive(grid=False)


def gee(
    formula: str,
    data: pd.DataFrame,
    group: str,
    family: str = "binomial",
    cov_struct: str = "exchangeable",
    time: str | None = None,
):
    """Fit a GEE model (generalized estimating equations) in one call.

    Use it when each person, firm or school appears several times and you
    want the average effect across the population, with standard errors that
    allow for the rows of one cluster being related.

    Parameters
    ----------
    formula : str
        For example ``"smokes ~ age + female"``.
    data : pandas.DataFrame
        One row per observation, sorted by time within each cluster.
    group : str
        The column that says which cluster (person, firm...) a row belongs to.
    family : {"binomial", "poisson", "gaussian"}, default "binomial"
        Yes/no outcomes, counts or continuous outcomes.
    cov_struct : {"exchangeable", "independence", "ar1"}, default "exchangeable"
        The working correlation: how rows of one cluster are assumed to be
        related. "ar1" needs ``time``. The standard errors stay valid even if
        the choice is wrong; a good choice makes them smaller.
    time : str, optional
        The column with the time order (needed for "ar1").

    Returns
    -------
    statsmodels GEE results, with robust (sandwich) standard errors

    Notes
    -----
    Liang and Zeger (1986). Correlation parameters use the same divisor as
    R's ``geepack::geeglm``, so estimates match it.
    """
    import statsmodels.formula.api as smf

    data = check_frame(data)
    left, right = check_formula(formula)
    y_name = plain_outcome(left, data)
    check_column(data, group, "group")
    kwargs: dict[str, Any] = {}
    if cov_struct == "ar1":
        if time is None:
            raise ValueError("cov_struct='ar1' needs time=, the column with the time order.")
        check_column(data, time, "time")
        kwargs["time"] = pd.to_numeric(data[time], errors="raise").to_numpy()
    if family == "binomial":
        y = pd.to_numeric(data[y_name], errors="coerce").dropna()
        if not set(y.unique()) <= {0, 1}:
            raise ValueError(f"{y_name!r} must be coded 0 and 1 for family='binomial'.")
    model = smf.gee(
        f"{y_name} ~ {right}",
        groups=group,
        data=data,
        family=_family(family),
        cov_struct=_structure(cov_struct),
        **kwargs,
    )
    res = model.fit(ddof_scale=0, maxiter=500, ctol=1e-8)
    model.pm_group_name = group
    model.pm_cov_struct = cov_struct
    model.pm_time = time
    model.pm_frame = (formula, group, family, time)
    model.pm_data = data
    return res


def _gee_parts(model):
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "GEE":
        raise TypeError("Expected a fitted GEE model, for example pm.gee('y ~ x', data=df, group='id').")
    return inner


def _structure_name(inner) -> str:
    name = type(inner.cov_struct).__name__
    return {"Independence": "independence", "Exchangeable": "exchangeable", "Autoregressive": "ar1"}.get(
        name, name.lower()
    )


def qic(model) -> dict[str, float]:
    """QIC (Pan, 2001) of a GEE fit, computed as R's ``geepack::QIC`` does.

    Returns a dict with ``QIC``, ``QICu``, ``quasi_likelihood`` and ``CIC``
    (the penalty trace). Lower QIC is better.
    """
    import statsmodels.api as sm

    inner = _gee_parts(model)
    fam = type(inner.family).__name__
    y = np.asarray(inner.endog, dtype=float)
    mu = np.asarray(model.fittedvalues, dtype=float)
    if fam == "Binomial":
        quasi = float(np.sum(y * np.log(mu / (1 - mu)) + np.log(1 - mu)))
    elif fam == "Poisson":
        quasi = float(np.sum(y * np.log(mu) - mu))
    elif fam == "Gaussian":
        quasi = float(np.sum((y - mu) ** 2 / -2))
    else:
        raise ValueError(f"QIC is not defined here for the {fam} family.")
    indep = sm.GEE(
        inner.endog,
        inner.exog,
        groups=inner.groups,
        family=inner.family,
        cov_struct=sm.cov_struct.Independence(),
    ).fit(ddof_scale=0, maxiter=500, ctol=1e-8)
    a_inv = np.linalg.pinv(np.asarray(indep.cov_naive))
    trace = float(np.trace(a_inv @ np.asarray(model.cov_robust)))
    k = int(np.size(model.params))
    return {
        "QIC": -2 * (quasi - trace),
        "QICu": -2 * (quasi - k),
        "quasi_likelihood": quasi,
        "CIC": trace,
    }


_WORKCORR = Spec(
    key="working_correlation",
    test=("QIC comparison (GEE working correlation)", "Perbandingan QIC (korelasi kerja GEE)"),
    checks=(
        "Which working correlation (independence, exchangeable{ar1}) fits these data best, by QIC (lower is "
        "better; Pan, 2001). The working correlation is the model's guess of how rows of one cluster are related.",
        "Korelasi kerja mana (independence, exchangeable{ar1}) yang paling cocok dengan data ini menurut QIC (lebih "
        "kecil lebih baik; Pan, 2001). Korelasi kerja adalah tebakan model tentang bagaimana baris dalam satu "
        "klaster saling terkait.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "The {best} structure fits clearly better than the {current} structure you used (QIC {best_qic} against "
                "{current_qic}).",
                "Struktur {best} jelas lebih cocok daripada struktur {current} yang Anda pakai (QIC {best_qic} dibanding "
                "{current_qic}).",
            ),
            "meaning": (
                "Your estimates and robust standard errors are still valid: GEE does not need the right working "
                "correlation for that. A better one gives more precise estimates (smaller standard errors).",
                "Estimasi dan standard error robust Anda tetap sahih: GEE tidak butuh korelasi kerja yang benar untuk "
                "itu. Korelasi kerja yang lebih baik memberi estimasi yang lebih presisi (standard error lebih kecil).",
            ),
            "next_step": (
                "Refit with cov_struct='{best_code}' and report that model, or keep yours and say the choice was "
                "checked.",
                "Estimasi ulang dengan cov_struct='{best_code}' dan laporkan model itu, atau pertahankan model Anda "
                "dan sebutkan bahwa pilihan ini sudah diperiksa.",
            ),
        },
        "ok": {
            "verdict": (
                "The {current} structure you used fits as well as any other (QIC {current_qic}; best {best_qic}).",
                "Struktur {current} yang Anda pakai sama cocoknya dengan yang lain (QIC {current_qic}; terbaik "
                "{best_qic}).",
            ),
            "meaning": (
                "No other working correlation would make the estimates clearly more precise.",
                "Tidak ada korelasi kerja lain yang jelas akan mempertajam estimasi.",
            ),
            "next_step": (
                "No change needed. Report the working correlation you used.",
                "Tidak perlu perubahan. Laporkan korelasi kerja yang Anda pakai.",
            ),
        },
    },
    rule=(
        "a QIC lower by more than 2 counts as clearly better",
        "QIC yang lebih kecil lebih dari 2 dianggap jelas lebih baik",
    ),
)

_CLUSTERS = Spec(
    key="gee_clusters",
    test=("Number of clusters (GEE robust standard errors)", "Jumlah klaster (standard error robust GEE)"),
    checks=(
        "Whether there are enough clusters for the robust (sandwich) standard errors that GEE relies on. They "
        "work well with about 40 clusters or more.",
        "Apakah jumlah klaster cukup untuk standard error robust (sandwich) yang menjadi andalan GEE. Standard error "
        "ini bekerja baik dengan sekitar 40 klaster atau lebih.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "Only {k} clusters, fewer than about 40.",
                "Hanya {k} klaster, kurang dari sekitar 40.",
            ),
            "meaning": (
                "With few clusters the robust standard errors are too small, so effects look clearer than they "
                "are (Mancl & DeRouen, 2001).",
                "Dengan sedikit klaster, standard error robust terlalu kecil, sehingga efek tampak lebih jelas daripada "
                "seharusnya (Mancl & DeRouen, 2001).",
            ),
            "next_step": (
                "Use the bias-reduced standard errors: refit with model.model.fit(cov_type='bias_reduced'), and read "
                "p-values with caution.",
                "Gunakan standard error yang dikurangi biasnya: estimasi ulang dengan "
                "model.model.fit(cov_type='bias_reduced'), dan baca p-value dengan hati-hati.",
            ),
        },
        "ok": {
            "verdict": (
                "{k} clusters, enough for robust standard errors.",
                "{k} klaster, cukup untuk standard error robust.",
            ),
            "meaning": (
                "The robust standard errors can be trusted.",
                "Standard error robust bisa dipercaya.",
            ),
            "next_step": ("No change needed for this issue.", "Tidak perlu perubahan untuk masalah ini."),
        },
    },
    rule=("about 40 clusters or more", "sekitar 40 klaster atau lebih"),
)


def working_correlation(model, alpha: float = 0.05) -> Result:
    """Compare GEE working correlations by QIC and say whether another fits clearly better.

    Fits the same model with independence, exchangeable and (when a time
    column was given to :func:`gee`) AR(1) working correlations.
    """
    import statsmodels.api as sm

    check_alpha(alpha)
    inner = _gee_parts(model)
    current = _structure_name(inner)
    time = getattr(inner, "time", None)
    has_time = getattr(inner, "pm_time", None) is not None
    structs = ["independence", "exchangeable"] + (["ar1"] if has_time else [])
    if current not in structs:
        structs.append(current)
    table = {}
    for s in structs:
        if s == current:
            fit = model
        else:
            kw = {"time": time} if s == "ar1" else {}
            fit = sm.GEE(
                inner.endog,
                inner.exog,
                groups=inner.groups,
                family=inner.family,
                cov_struct=_structure(s),
                **kw,
            ).fit(ddof_scale=0, maxiter=500, ctol=1e-8)
            fit.model.pm_time = getattr(inner, "pm_time", None)
        table[s] = qic(fit)["QIC"]
    best = min(table, key=lambda s: table[s])
    gap = table[current] - table[best]
    problem = bool(best != current and gap > 2)
    names = {"independence": "independence", "exchangeable": "exchangeable", "ar1": "AR(1)"}
    return make_result(
        _WORKCORR,
        "problem" if problem else "ok",
        params={
            "best": names[best],
            "current": names[current],
            "best_qic": format_number(table[best]),
            "current_qic": format_number(table[current]),
            "best_code": best,
            "ar1": ", AR(1)" if has_time else "",
        },
        statistic=gap,
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="QIC difference",
        details={"qic": table, "best": best, "current": current},
    )


def gee_clusters(model) -> Result:
    """Are there enough clusters (about 40 or more) for GEE's robust standard errors?"""
    inner = _gee_parts(model)
    k = int(np.unique(np.asarray(inner.groups)).size)
    problem = k < 40
    sizes = pd.Series(np.asarray(inner.groups)).value_counts()
    return make_result(
        _CLUSTERS,
        "problem" if problem else "ok",
        params={"k": str(k)},
        statistic=float(k),
        p_value=None,
        alpha=None,
        problem=problem,
        statistic_name="number of clusters",
        details={"clusters": k, "smallest": int(sizes.min()), "largest": int(sizes.max())},
    )


# ---------------------------------------------------------------------------------------------
# Random effects logit and probit
# ---------------------------------------------------------------------------------------------


class RandomEffectsBinary(GenericLikelihoodModel):
    """Random intercept logit or probit, fitted by Gauss-Hermite quadrature.

    The last parameter is ``log(sigma_u)``, the log of the standard
    deviation of the cluster-level random intercept.
    """

    def __init__(self, endog, exog, groups, link: str = "logit", points: int = 40, **kwargs):
        if link not in ("logit", "probit"):
            raise ValueError("link must be 'logit' or 'probit'.")
        super().__init__(endog, exog, extra_params_names=["log(sigma_u)"], **kwargs)
        y = np.asarray(self.endog, dtype=float)
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("The outcome must be coded 0 and 1.")
        self.link = link
        self.groups = np.asarray(groups)
        codes, self.group_index = np.unique(self.groups, return_inverse=True)
        self.n_groups = codes.size
        nodes, weights = np.polynomial.hermite.hermgauss(int(points))
        self.nodes = nodes * np.sqrt(2.0)
        self.weights = weights / np.sqrt(np.pi)

    def _eta(self, params):
        beta, sigma = params[:-1], float(np.exp(params[-1]))
        return self.exog @ beta, sigma

    def _cdf(self, eta):
        return special.expit(eta) if self.link == "logit" else special.ndtr(eta)

    def _group_loglik(self, params):
        """Per-group log-likelihood, and the pieces the score needs."""
        xb, sigma = self._eta(params)
        eta = xb[:, None] + sigma * self.nodes[None, :]
        y = np.asarray(self.endog, dtype=float)[:, None]
        if self.link == "logit":
            logf = y * eta - np.logaddexp(0.0, eta)
            dlogf = y - special.expit(eta)
        else:
            logf = np.where(y == 1, special.log_ndtr(eta), special.log_ndtr(-eta))
            ratio_pos = np.exp(stats.norm.logpdf(eta) - special.log_ndtr(eta))
            ratio_neg = np.exp(stats.norm.logpdf(eta) - special.log_ndtr(-eta))
            dlogf = np.where(y == 1, ratio_pos, -ratio_neg)
        G = self.n_groups
        Q = self.nodes.size
        sums = np.zeros((G, Q))
        np.add.at(sums, self.group_index, logf)
        logw = np.log(self.weights)[None, :] + sums
        m = logw.max(axis=1, keepdims=True)
        lik = np.log(np.exp(logw - m).sum(axis=1)) + m[:, 0]
        post = np.exp(logw - lik[:, None])
        return lik, post, dlogf, sigma

    def loglike(self, params):
        return float(self._group_loglik(params)[0].sum())

    def loglikeobs(self, params):
        return self._group_loglik(params)[0]

    def score_obs(self, params):
        lik, post, dlogf, sigma = self._group_loglik(params)
        w = post[self.group_index]
        g_eta = (w * dlogf).sum(axis=1)
        g_s = (w * dlogf * (sigma * self.nodes)[None, :]).sum(axis=1)
        G = self.n_groups
        out = np.zeros((G, self.exog.shape[1] + 1))
        np.add.at(out, self.group_index, np.column_stack([self.exog * g_eta[:, None], g_s]))
        return out

    def score(self, params):
        return self.score_obs(params).sum(axis=0)

    def hessian(self, params):
        from statsmodels.tools.numdiff import approx_fprime

        h = approx_fprime(np.asarray(params, dtype=float), self.score, centered=True)
        return (h + h.T) / 2

    def fit(self, start_params=None, method="newton", maxiter=200, **kwargs):
        import statsmodels.api as sm

        from .censored import _wrap

        if start_params is None:
            binary = sm.Logit if self.link == "logit" else sm.Probit
            pooled = binary(self.endog, self.exog).fit(disp=0, maxiter=200)
            start_params = np.append(np.asarray(pooled.params), np.log(0.5))
        kwargs.setdefault("disp", 0)
        first = super().fit(start_params=start_params, method="bfgs", maxiter=2000, **kwargs)
        res = super().fit(start_params=first.params, method=method, maxiter=maxiter, **kwargs)
        return _wrap(res)


def _re_binary(formula: str, data: pd.DataFrame, group: str, link: str, points: int):
    import patsy

    data = check_frame(data)
    left, right = check_formula(formula)
    plain_outcome(left, data)
    check_column(data, group, "group")
    if not isinstance(points, int) or points < 5:
        raise ValueError("points must be a whole number of at least 5; 40 is the default.")
    frame = data.dropna(subset=[group])
    y, X = patsy.dmatrices(f"{left} ~ {right}", frame, return_type="dataframe", NA_action="drop")
    groups = frame.loc[X.index, group].to_numpy()
    model = RandomEffectsBinary(y, X, groups, link=link, points=points)
    model.formula = formula
    model.pm_group_name = group
    return model.fit()


def re_logit(formula: str, data: pd.DataFrame, group: str, points: int = 40):
    """Fit a random effects (random intercept) logit model in one call.

    Use it for a yes/no outcome seen several times for the same person,
    firm or school, when you want effects for a typical member of a cluster
    and the cluster's own level can be treated as a random draw.

    Parameters
    ----------
    formula : str
    data : pandas.DataFrame
    group : str
        The column that says which cluster a row belongs to.
    points : int, default 40
        Gauss-Hermite quadrature points. More is more accurate and slower.

    Returns
    -------
    fitted RandomEffectsBinary results (logit)

    Notes
    -----
    The random intercept is integrated out by Gauss-Hermite quadrature.
    Estimates match R's ``lme4::glmer(..., nAGQ = 25)``.
    """
    return _re_binary(formula, data, group, "logit", points)


def re_probit(formula: str, data: pd.DataFrame, group: str, points: int = 40):
    """Fit a random effects (random intercept) probit model in one call.

    Same as :func:`re_logit` with the normal curve. Estimates match R's
    ``lme4::glmer(..., family = binomial(link = "probit"), nAGQ = 25)``.
    """
    return _re_binary(formula, data, group, "probit", points)


def fe_logit(formula: str, data: pd.DataFrame, group: str):
    """Fit a fixed effects (conditional) logit for repeated yes/no outcomes.

    Each cluster is compared only with itself over time, so anything about
    it that never changes drops out, measured or not. Clusters whose outcome
    never changes carry no information. Same as
    :func:`plainmetrics.conditional_logit`; matches R's ``survival::clogit``.
    """
    from .categorical import conditional_logit

    return conditional_logit(formula, data, group)


_RE_TEST = Spec(
    key="random_effect",
    test=("Likelihood ratio test (random effect)", "Uji rasio likelihood (random effect)"),
    checks=(
        "Whether clusters differ in their own level of the outcome beyond what the predictors explain. In "
        "other words: is the spread of the random intercept (sigma_u) above zero?",
        "Apakah klaster berbeda dalam tingkat hasilnya sendiri di luar yang dijelaskan prediktor, yaitu apakah "
        "sebaran random intercept (sigma_u) lebih dari nol.",
    ),
    outcomes={
        "problem": {
            "verdict": (
                "Clusters clearly differ: sigma_u = {sigma} ({p}, below {alpha}). {icc_text}",
                "Klaster jelas berbeda: sigma_u = {sigma} ({p}, di bawah {alpha}). {icc_text_id}",
            ),
            "meaning": (
                "Rows from the same cluster are related, so a plain (pooled) model would give standard errors that "
                "are too small. The random effects model allows for this.",
                "Baris dari klaster yang sama saling terkait, sehingga model biasa (pooled) akan memberi standard error "
                "yang terlalu kecil. Model random effects memperhitungkan hal ini.",
            ),
            "next_step": (
                "Keep the random effects model. To check that the random effect is unrelated to the predictors, "
                "compare with a fixed effects logit (pm.fe_logit).",
                "Pertahankan model random effects. Untuk memeriksa bahwa random effect tidak terkait dengan prediktor, "
                "bandingkan dengan logit fixed effects (pm.fe_logit).",
            ),
        },
        "ok": {
            "verdict": (
                "No clear sign that clusters differ: sigma_u = {sigma} ({p}, not below {alpha}).",
                "Tidak ada tanda jelas bahwa klaster berbeda: sigma_u = {sigma} ({p}, tidak di bawah {alpha}).",
            ),
            "meaning": (
                "A pooled model would give much the same answer.",
                "Model pooled akan memberi jawaban yang kurang lebih sama.",
            ),
            "next_step": (
                "Either model is fine; many researchers keep the random effect because the design calls for it.",
                "Kedua model sama-sama layak; banyak peneliti mempertahankan random effect karena desainnya "
                "membutuhkannya.",
            ),
        },
    },
    assumes=(
        "clusters do not differ beyond the predictors (sigma_u = 0)",
        "klaster tidak berbeda di luar prediktor (sigma_u = 0)",
    ),
    writeup=(
        "LR",
        "A likelihood ratio test showed significant variation between clusters ({s}).",
        "A likelihood ratio test gave no clear sign of variation between clusters ({s}).",
    ),
)


def _re_parts(model):
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "RandomEffectsBinary":
        raise TypeError(
            "Expected a random effects logit or probit, for example pm.re_logit('y ~ x', df, group='id')."
        )
    return inner


def _icc(sigma: float, link: str) -> float:
    resid = np.pi**2 / 3 if link == "logit" else 1.0
    return sigma**2 / (sigma**2 + resid)


def random_effect_test(model, alpha: float = 0.05) -> Result:
    """Likelihood ratio test that the random intercept's spread is zero.

    The null value sits on the edge of the possible values, so the p-value is
    half the chi-squared tail (Self & Liang, 1987). Also reports the
    intraclass correlation on the latent scale.
    """
    import statsmodels.api as sm

    alpha = check_alpha(alpha)
    inner = _re_parts(model)
    binary = sm.Logit if inner.link == "logit" else sm.Probit
    pooled = binary(inner.endog, inner.exog).fit(disp=0, maxiter=200)
    stat = max(float(2 * (model.llf - pooled.llf)), 0.0)
    pval = float(0.5 * stats.chi2.sf(stat, 1)) if stat > 0 else 1.0
    sigma = float(np.exp(np.asarray(model.params)[-1]))
    icc = _icc(sigma, inner.link)
    problem = pval < alpha
    return make_result(
        _RE_TEST,
        "problem" if problem else "ok",
        params={
            "p": p_phrase(pval),
            "alpha": f"{alpha:g}",
            "sigma": format_number(sigma),
            "icc_text": f"About {format_number(icc * 100, 0)}% of the hidden variation lies between clusters (ICC = {format_number(icc)}).",
            "icc_text_id": f"Sekitar {format_number(icc * 100, 0)}% variasi tersembunyi berada di antara klaster (ICC = {format_number(icc)}).",
        },
        statistic=stat,
        p_value=pval,
        alpha=alpha,
        problem=problem,
        statistic_name="LR chi-squared",
        details={"sigma_u": sigma, "icc": icc, "llf_pooled": float(pooled.llf)},
    )


# ---------------------------------------------------------------------------------------------
# Reading the models (used by plainmetrics.explain)
# ---------------------------------------------------------------------------------------------


def _n(x, digits=3):
    return format_number(x, digits)


_CONST = {"Intercept", "const"}


def read_gee(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a GEE model, in both languages."""
    from .categorical import _ci_pair, _evidence

    inner = _gee_parts(model)
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    fam = type(inner.family).__name__
    link = type(inner.family.link).__name__
    y_name = str(inner.endog_names)
    X = np.asarray(inner.exog, dtype=float)
    eta = X @ params
    coefs = []
    for k, name in enumerate(names):
        if name in _CONST:
            continue
        b = params[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        if link == "Logit":
            r = float(np.exp(b))
            mu = special.expit(eta)
            ame = float(b * np.mean(mu * (1 - mu)))
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
            more_en, more_id = ("higher", "lebih tinggi") if r >= 1 else ("lower", "lebih rendah")
            en = (
                f"{name}: across the population, each one-unit increase multiplies the odds that {y_name} is 1 by "
                f"{_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}; on average about "
                f"{_n(abs(ame) * 100, 1)} percentage points.{ev_en}"
            )
            idn = (
                f"{name}: pada populasi, setiap kenaikan satu unit mengalikan odds bahwa {y_name} bernilai 1 dengan "
                f"{_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}; rata-rata sekitar "
                f"{_n(abs(ame) * 100, 1)} poin persentase.{ev_id}"
            )
            effect, effect_name = r, "odds ratio"
        elif link == "Log":
            r = float(np.exp(b))
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
            more_en, more_id = ("higher", "lebih tinggi") if r >= 1 else ("lower", "lebih rendah")
            en = (
                f"{name}: across the population, each one-unit increase multiplies the average {y_name} by {_n(r)}, "
                f"that is {_n(abs(r - 1) * 100, 1)}% {more_en}{ci_en}.{ev_en}"
            )
            idn = (
                f"{name}: pada populasi, setiap kenaikan satu unit mengalikan rata-rata {y_name} dengan {_n(r)}, yaitu "
                f"{_n(abs(r - 1) * 100, 1)}% {more_id}{ci_id}.{ev_id}"
            )
            effect, effect_name = r, "rate ratio"
        else:
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level)
            dir_en, dir_id = ("higher", "lebih tinggi") if b >= 0 else ("lower", "lebih rendah")
            en = (
                f"{name}: across the population, each one-unit increase goes with an average {y_name} {_n(abs(b))} "
                f"{dir_en}{ci_en}.{ev_en}"
            )
            idn = (
                f"{name}: pada populasi, setiap kenaikan satu unit disertai rata-rata {y_name} {_n(abs(b))} "
                f"{dir_id}{ci_id}.{ev_id}"
            )
            effect, effect_name = None, ""
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": effect,
                "effect_name": effect_name,
                "details": {},
            }
        )
    groups = np.asarray(inner.groups)
    k = int(np.unique(groups).size)
    struct = _structure_name(inner)
    fit = [
        (
            f"{int(inner.endog.size)} rows from {k} clusters ({getattr(inner, 'pm_group_name', 'group')}).",
            f"{int(inner.endog.size)} baris dari {k} klaster ({getattr(inner, 'pm_group_name', 'group')}).",
        )
    ]
    dep = getattr(inner.cov_struct, "dep_params", None)
    if struct != "independence" and dep is not None and np.size(dep) == 1:
        fit.append(
            (
                f"Rows of the same cluster are correlated about {_n(float(np.squeeze(dep)))} (working "
                f"correlation: {struct}).",
                f"Korelasi kerja: {struct}, estimasi korelasi {_n(float(np.squeeze(dep)))} antar baris dalam klaster "
                "yang sama.",
            )
        )
    else:
        fit.append((f"Working correlation: {struct}.", f"Korelasi kerja: {struct}."))
    if fam in ("Binomial", "Poisson", "Gaussian"):
        q = qic(model)
        fit.append(
            (
                f"QIC = {_n(q['QIC'])} (lower is better; compare it across working correlations, not across "
                "different predictors).",
                f"QIC = {_n(q['QIC'])} (lebih kecil lebih baik; bandingkan antar korelasi kerja, bukan antar set "
                "prediktor yang berbeda).",
            )
        )
    return {
        "name": (
            f"GEE (generalized estimating equations, {fam.lower()} family)",
            f"GEE (generalized estimating equations, famili {fam.lower()})",
        ),
        "about": (
            "Models the average outcome across the population when each cluster (person, firm, school) appears "
            "several times. Rows of one cluster may be related; the robust standard errors allow for that.",
            "Memodelkan rata-rata hasil pada populasi ketika setiap klaster (orang, perusahaan, sekolah) muncul "
            "beberapa kali. Baris dalam satu klaster bisa saling terkait; standard error robust memperhitungkannya.",
        ),
        "reading": (
            "These are effects for the population as a whole: how the average outcome differs between people with "
            "different values, not how one person's outcome changes. The robust standard errors stay valid even "
            "if the working correlation is wrong.",
            "Ini adalah efek rata-rata populasi: bagaimana rata-rata hasil berbeda antar orang dengan nilai yang "
            "berbeda, bukan bagaimana hasil satu orang berubah. Standard error robust tetap sahih meski korelasi "
            "kerja keliru.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"clusters": k, "working_correlation": struct},
    }


def read_re_binary(model, alpha: float) -> dict[str, Any]:
    """The plain-language reading of a random effects logit or probit, in both languages."""
    from .categorical import _ci_pair, _evidence

    inner = _re_parts(model)
    names = list(inner.exog_names)
    params = np.asarray(model.params, dtype=float)
    pvals = np.asarray(model.pvalues, dtype=float)
    ci = np.asarray(model.conf_int(alpha=alpha), dtype=float)
    level = int(round((1 - alpha) * 100))
    y_name = str(inner.endog_names)
    sigma = float(np.exp(params[-1]))
    logit = inner.link == "logit"
    coefs = []
    for k, name in enumerate(names[:-1]):
        if name in _CONST:
            continue
        b = params[k]
        (ev_en, ev_id), clear = _evidence(pvals[k], alpha)
        if logit:
            r = float(np.exp(b))
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level, np.exp)
            more_en, more_id = ("higher", "lebih tinggi") if r >= 1 else ("lower", "lebih rendah")
            en = (
                f"{name}: for the same cluster (or two clusters with the same random level), each one-unit increase "
                f"multiplies the odds that {y_name} is 1 by {_n(r)}, that is {_n(abs(r - 1) * 100, 1)}% "
                f"{more_en}{ci_en}.{ev_en}"
            )
            idn = (
                f"{name}: untuk klaster yang sama (atau dua klaster dengan tingkat acak yang sama), setiap kenaikan "
                f"satu unit mengalikan odds bahwa {y_name} bernilai 1 dengan {_n(r)}, yaitu {_n(abs(r - 1) * 100, 1)}% "
                f"{more_id}{ci_id}.{ev_id}"
            )
            effect, effect_name = r, "odds ratio (cluster-specific)"
        else:
            ci_en, ci_id = _ci_pair(ci[k, 0], ci[k, 1], level)
            dir_en, dir_id = ("up", "naik") if b >= 0 else ("down", "turun")
            en = (
                f"{name}: for the same cluster, each one-unit increase moves the hidden score behind {y_name} "
                f"{dir_en} by {_n(abs(b))} (probit coefficient{ci_en}).{ev_en}"
            )
            idn = (
                f"{name}: untuk klaster yang sama, setiap kenaikan satu unit menggeser skor tersembunyi di balik "
                f"{y_name} {dir_id} sebesar {_n(abs(b))} (koefisien probit{ci_id}).{ev_id}"
            )
            effect, effect_name = None, ""
        coefs.append(
            {
                "name": name,
                "estimate": float(b),
                "low": float(ci[k, 0]),
                "high": float(ci[k, 1]),
                "p_value": float(pvals[k]),
                "clear": clear,
                "sentence": (en, idn),
                "effect": effect,
                "effect_name": effect_name,
                "details": {},
            }
        )
    icc = _icc(sigma, inner.link)
    att = 1 / np.sqrt(1 + (0.346 if logit else 1.0) * sigma**2)
    fit = [
        (
            f"{int(inner.endog.size)} rows from {inner.n_groups} clusters ({getattr(inner, 'pm_group_name', 'group')}).",
            f"{int(inner.endog.size)} baris dari {inner.n_groups} klaster ({getattr(inner, 'pm_group_name', 'group')}).",
        ),
        (
            f"The random intercept's spread is sigma_u = {_n(sigma)}; about {_n(icc * 100, 0)}% of the hidden "
            f"variation lies between clusters (intraclass correlation {_n(icc)}).",
            f"Sebaran random intercept adalah sigma_u = {_n(sigma)}; sekitar {_n(icc * 100, 0)}% variasi tersembunyi "
            f"berada di antara klaster (korelasi intraklas {_n(icc)}).",
        ),
        (
            f"Effects for the population as a whole are smaller, about the coefficients times {_n(att)} (Zeger, "
            "Liang & Albert, 1988). Use pm.gee for those.",
            f"Efek rata-rata populasi lebih kecil: kira-kira koefisien dikali {_n(att)} (Zeger, Liang & Albert, 1988). "
            "Gunakan pm.gee untuk efek rata-rata populasi.",
        ),
        (
            f"The AIC is {_n(model.aic)} (log-likelihood {_n(model.llf)}). Lower AIC means a better fit when you compare models of the same data.",
            f"AIC-nya {_n(model.aic)} (log-likelihood {_n(model.llf)}). AIC yang lebih kecil berarti lebih cocok saat membandingkan model untuk data yang sama.",
        ),
    ]
    word = ("logit", "logit") if logit else ("probit", "probit")
    return {
        "name": (
            f"Random effects {word[0]} (random intercept)",
            f"{word[1].capitalize()} random effects (random intercept)",
        ),
        "about": (
            "Models a yes/no outcome seen several times for each cluster. Each cluster gets its own level (a random "
            "intercept), so rows from the same cluster can be alike.",
            "Memodelkan hasil ya/tidak yang terlihat beberapa kali untuk setiap klaster. Setiap klaster punya tingkatnya "
            "sendiri (random intercept), sehingga baris dari klaster yang sama bisa mirip.",
        ),
        "reading": (
            "Coefficients are cluster-specific: they compare rows with the same random level. They assume the "
            "random level is unrelated to the predictors; a fixed effects logit (pm.fe_logit) drops that assumption.",
            "Koefisien bersifat spesifik klaster: membandingkan baris dengan tingkat acak yang sama. Koefisien ini "
            "mengasumsikan tingkat acak tidak terkait dengan prediktor; logit fixed effects (pm.fe_logit) tidak "
            "memerlukan asumsi itu.",
        ),
        "fit": fit,
        "coefficients": coefs,
        "notes": [],
        "details": {"sigma_u": sigma, "icc": icc},
    }


def _checks_gee(model, alpha, results, notes, run) -> None:
    run(results, notes, "Working correlation comparison", working_correlation, model, alpha=alpha)
    run(results, notes, "Number of clusters", gee_clusters, model)


def _checks_re_binary(model, alpha, results, notes, run) -> None:
    run(results, notes, "Random effect test", random_effect_test, model, alpha=alpha)
