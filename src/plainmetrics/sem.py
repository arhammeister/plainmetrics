"""Covariance-based structural equation modelling (SEM) and confirmatory factor analysis (CFA).

A latent variable (also called a construct or factor) is something you cannot measure
directly, such as "job satisfaction", so you measure it with several questionnaire items
(its indicators). CFA asks whether the items you wrote for each construct really move
together the way your theory says. SEM adds arrows between the constructs (regressions),
such as "satisfaction affects loyalty".

>>> import plainmetrics as pm
>>> df = pm.datasets.load("holzinger_swineford_1939")
>>> fit = pm.cfa('''
...     visual  =~ x1 + x2 + x3
...     textual =~ x4 + x5 + x6
...     speed   =~ x7 + x8 + x9
... ''', df)
>>> print(fit)  # doctest: +SKIP

The estimates match R's lavaan 0.6 (``cfa()`` and ``sem()`` with their default settings):
maximum likelihood with the sample covariance divided by N, standard errors from the
expected information matrix, and lavaan's rules for which parameters are free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _config
from . import _sem_checks as _checks  # registers the advice family "sem"
from . import _sem_engine as E
from ._methods_core import MethodReport, pick
from ._sem_invariance import InvarianceResult, measurement_invariance
from ._sem_syntax import ModelSyntaxError, parse

__all__ = ["SEMResult", "InvarianceResult", "cfa", "sem", "measurement_invariance", "ModelSyntaxError"]

Text = tuple[str, str]

_ESTIMATORS = ("ML", "MLR", "MLM")
_MISSING = ("listwise", "ml")
_MISSING_ALIASES = {"listwise": "listwise", "ml": "ml", "fiml": "ml", "direct": "ml"}


# ---------------------------------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------------------------------


@dataclass
class SEMResult:
    """A fitted CFA or SEM model, with every number and a plain-language explanation.

    Use ``print(fit)`` (or ``fit.explain()``) for the reading, ``pm.advise(fit)`` for options
    when a check flags a problem, and the attributes below for the numbers.

    Attributes
    ----------
    model : str
        The model text you gave.
    kind : str
        ``"cfa"`` or ``"sem"``.
    nobs : int
        Number of rows used (after rows with missing values were dropped).
    n_dropped : int
        Rows dropped because a model variable was missing (listwise deletion).
    observed, latent : list of str
        The observed variables (data columns) and latent variables (factors) of the model.
    estimates : DataFrame
        Every parameter, like lavaan's ``parameterEstimates()``: ``lhs``, ``op``, ``rhs``,
        ``label``, ``free``, ``est``, ``se``, ``z``, ``pvalue``, ``ci.lower``, ``ci.upper``,
        ``std.lv``, ``std.all``. Defined parameters (``:=``) are in :attr:`defined`.
    standardized : DataFrame
        lavaan's ``standardizedSolution()`` (type ``std.all``): ``est.std`` with its delta-method
        ``se``, ``z``, ``pvalue`` and confidence interval.
    defined : DataFrame
        Defined parameters (``name := formula``), such as indirect effects, with delta-method
        standard errors, z, p, confidence interval and the standardised value.
    fit_measures : Series
        Chi-square, df, p, baseline chi-square, CFI, TLI, NFI, IFI, RNI, RMSEA with its 90%
        interval and p-close, SRMR, RMR, CRMR, GFI, AGFI, AIC, BIC, sample-size adjusted BIC and
        more, named as lavaan's ``fitMeasures()``.
    r2 : Series
        R-squared of every endogenous variable (indicators and predicted factors).
    modification_indices : DataFrame
        lavaan's ``modindices()``: ``mi`` (expected drop in chi-square if the parameter were
        freed), ``epc``, ``sepc.lv``, ``sepc.all``, ``sepc.nox``, sorted from the largest.
    residual_correlations : DataFrame
        Observed minus model-implied correlations (lavaan ``residuals(fit, type="cor")``).
    residual_covariances : DataFrame
        Observed minus model-implied covariances.
    implied_cov, sample_cov : DataFrame
        Model-implied and sample covariance matrices (the sample one divided by N, as lavaan).
    reliability : DataFrame
        Per factor: composite reliability omega (as ``semTools::compRelSEM``), AVE (as
        ``semTools::AVE``), the square root of AVE and the factor's largest correlation with a factor
        it is not nested with (a first-order factor and the higher-order factor it measures are
        left out of that comparison).
    htmt : DataFrame or None
        The heterotrait-monotrait ratio of correlations between factors (Henseler et al., 2015),
        as ``semTools::htmt(..., htmt2 = FALSE)``. None with fewer than two factors that have two
        or more observed items.
    htmt2 : DataFrame or None
        HTMT2 (Roemer et al., 2021), which uses geometric means; semTools' default.
    factor_correlations : DataFrame
        Model-implied correlations between the latent variables.
    mardia : dict
        Mardia's multivariate skewness and kurtosis (as ``psych::mardia``).
    vcov : DataFrame
        Covariance matrix of the free parameters.
    converged : bool
        Whether the estimation converged.
    """

    model: str
    kind: str
    data: pd.DataFrame = field(repr=False)
    nobs: int
    n_dropped: int
    observed: list[str]
    latent: list[str]
    estimator: str
    std_lv: bool
    orthogonal: bool
    level: float
    converged: bool
    iterations: int
    estimates: pd.DataFrame
    standardized: pd.DataFrame
    defined: pd.DataFrame
    fit_measures: pd.Series
    r2: pd.Series
    modification_indices: pd.DataFrame
    residual_correlations: pd.DataFrame
    residual_covariances: pd.DataFrame
    implied_cov: pd.DataFrame
    sample_cov: pd.DataFrame
    reliability: pd.DataFrame
    htmt: pd.DataFrame | None
    htmt2: pd.DataFrame | None
    factor_correlations: pd.DataFrame
    mardia: dict[str, float]
    vcov: pd.DataFrame
    indicators: dict[str, list[str]]
    _spec: Any = field(repr=False, default=None)
    _model: Any = field(repr=False, default=None)
    _theta: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _info_ok: bool = field(repr=False, default=True)
    _boot: pd.DataFrame | None = field(repr=False, default=None)
    _bollen_stine: pd.Series | None = field(repr=False, default=None)
    #: "listwise" or "ml" (full-information ML)
    missing: str = "listwise"
    #: Model-implied means of the observed variables (with missing="ml"; None otherwise)
    means: pd.Series | None = None
    _patterns: list[Any] = field(repr=False, default_factory=list)
    _mu: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _mu_h1: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    _v_full: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))
    #: Higher-order factors: omega_L1, the share of the summed items' variance explained by the
    #: higher-order factor (``semTools::compRelSEM(fit, higher=)``); empty without such factors.
    reliability_higher: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["items", "omega_l1"], dtype=float)
    )

    # -- small helpers ----------------------------------------------------------------------------
    @property
    def df(self) -> int:
        """Degrees of freedom of the model chi-square."""
        return int(self.fit_measures["df"])

    @property
    def npar(self) -> int:
        """Number of free parameters."""
        return int(self.fit_measures["npar"])

    def table(self, name: str) -> pd.DataFrame:
        """A table by name: estimates, standardized, defined, fit_measures, r2, modification_indices,
        residual_correlations, reliability, htmt, factor_correlations, loadings, regressions."""
        tables = self._tables()
        if name not in tables:
            raise KeyError(f"No table called {name!r}. Tables: {', '.join(tables)}.")
        return tables[name]

    def _tables(self) -> dict[str, pd.DataFrame]:
        out = {
            "estimates": self.estimates,
            "standardized": self.standardized,
            "defined": self.defined,
            "fit_measures": self.fit_measures.to_frame("value"),
            "r2": self.r2.to_frame("r2"),
            "modification_indices": self.modification_indices,
            "residual_correlations": self.residual_correlations,
            "reliability": self.reliability,
            "factor_correlations": self.factor_correlations,
            "loadings": self.loadings(),
            "regressions": self.regressions(),
        }
        if self.htmt is not None:
            out["htmt"] = self.htmt
        if self.htmt2 is not None:
            out["htmt2"] = self.htmt2
        if self._boot is not None:
            out["bootstrap"] = self._boot
        return out

    def residuals(self, type: str = "raw") -> pd.DataFrame:  # noqa: A002 - lavaan's argument name
        """Residuals (sample minus model-implied), as lavaan's ``residuals(fit, type=)``.

        ``"raw"``: covariance residuals. ``"cor"`` (or ``"cor.bollen"``): correlation residuals.
        ``"cor.bentler"``: covariance residuals divided by the sample standard deviations (the
        residuals behind SRMR).
        ``"normalized"``: each residual divided by the standard error of the sample covariance.
        ``"standardized"``: each residual divided by its own standard error (lavaan's default
        z-statistic); values beyond about 2.58 in absolute value point to a pair of items the model
        does not explain (Brown, 2015). ``"standardized.mplus"``: Mplus's version, which is missing
        (NaN) where its variance estimate is negative. The last three need ML on complete data
        (``estimator="ML"``, ``missing="listwise"``) and a model without observed predictors that
        only appear on the right of ``~``.
        """
        kind = str(type).lower()
        if kind == "raw":
            return self.residual_covariances.copy()
        if kind in ("cor", "cor.bollen"):
            return self.residual_correlations.copy()
        if kind == "cor.bentler":
            sd = np.sqrt(np.diag(self.sample_cov.to_numpy()))
            return self.residual_covariances / np.outer(sd, sd)
        if kind not in ("normalized", "standardized", "standardized.mplus"):
            raise ValueError(
                "type must be 'raw', 'cor', 'cor.bentler', 'normalized', 'standardized' or 'standardized.mplus'; "
                f"got {type!r}."
            )
        if self.estimator != "ML" or self.missing == "ml" or self._spec.ov_x:
            raise ValueError(
                f"type={kind!r} residuals are available for ML on complete data without observed predictors that "
                "only appear on the right of ~; use type='cor' (correlation residuals) here."
            )
        return _z_residuals(self, kind)

    def loadings(self) -> pd.DataFrame:
        """Factor loadings (rows with ``=~``), unstandardised and standardised."""
        return self._rows("=~")

    def regressions(self) -> pd.DataFrame:
        """Regression paths (rows with ``~``), unstandardised and standardised."""
        return self._rows("~")

    def covariances(self) -> pd.DataFrame:
        """Variances and covariances (rows with ``~~``)."""
        return self._rows("~~")

    def _rows(self, op: str) -> pd.DataFrame:
        cols = ["lhs", "op", "rhs", "label", "est", "se", "z", "pvalue", "ci.lower", "ci.upper"]
        tab = self.estimates.loc[self.estimates["op"] == op, cols].copy()
        std = self.standardized.loc[self.standardized["op"] == op]
        tab["std.all"] = std["est.std"].to_numpy()
        tab["std.all.se"] = std["se"].to_numpy()
        tab["std.lv"] = self.estimates.loc[self.estimates["op"] == op, "std.lv"].to_numpy()
        return tab.reset_index(drop=True)

    def standardized_solution(self, type: str = "std.all") -> pd.DataFrame:  # noqa: A002 - lavaan's name
        """Standardised estimates as lavaan's ``standardizedSolution(fit, type=...)``.

        ``type="std.all"`` (default) standardises observed and latent variables, ``"std.lv"``
        only the latent variables, ``"std.nox"`` all but the observed predictors (useful when a
        predictor is a dummy such as gender). SEs come from the delta method, as in lavaan.
        """
        if type == "std.all":
            return self.standardized.copy()
        if type in ("std.lv", "std.nox"):
            return self._std_table(type)
        raise ValueError(f"type must be 'std.all', 'std.lv' or 'std.nox', not {type!r}.")

    # -- numbers on demand ------------------------------------------------------------------------
    def factor_scores(self, data: pd.DataFrame | None = None, method: str = "regression") -> pd.DataFrame:
        """Factor scores (lavaan ``lavPredict(fit, method=)``).

        ``method="regression"`` (default): the model's best linear guess of a person's latent value
        from their item answers, ``Cov(factor, items) Sigma^-1 (items - mean)``. ``"bartlett"``:
        ``(L' T^-1 L)^-1 L' T^-1 (items - mean)`` with loadings L and residual covariances T, which
        is unbiased (each score's expected value is the true factor value) and keeps the factor
        correlations of the scores closer to the model's; it needs a model in which every factor
        is measured by observed items (no second-order factors and no observed predictors or
        outcomes). Scores are centred at 0. Pass new data with the same columns to score other
        people (rows with missing values are dropped). With ``missing="ml"`` each person is scored
        from the items they answered (rows with no answer at all are dropped), as lavaan.
        """
        meth = str(method).lower()
        if meth not in ("regression", "bartlett"):
            raise ValueError(f"method must be 'regression' or 'bartlett', got {method!r}.")
        use = self.data if data is None else _model_data(data, self.observed, self.missing)[0]
        x = use[self.observed].to_numpy(dtype=float)
        mats = self._model.matrices(self._theta)
        p = len(self.observed)
        if meth == "bartlett":
            return self._bartlett_scores(x, mats, use.index)
        if self.missing == "ml":
            out = np.zeros((x.shape[0], len(self.latent)))
            for i, row in enumerate(x):
                o = ~np.isnan(row)
                c = mats.C[p:, :p][:, o]
                out[i] = c @ np.linalg.solve(mats.Sigma[np.ix_(o, o)], row[o] - self._mu[o])
            return pd.DataFrame(out, columns=self.latent, index=use.index)
        w = mats.C[p:, :p] @ np.linalg.inv(mats.Sigma)
        mean = self.data[self.observed].to_numpy(dtype=float).mean(axis=0)
        # latent means implied by observed predictors (latent intercepts are 0, as in lavaan)
        u = np.zeros(mats.C.shape[0])
        for v in self._spec.ov_x:
            i = self.observed.index(v)
            u[i] = mean[i]
        lv_mean = (mats.B @ u)[p:]
        scores = lv_mean + (x - mean) @ w.T
        return pd.DataFrame(scores, columns=self.latent, index=use.index)

    def _bartlett_scores(self, x: np.ndarray, mats: E.Matrices, index: pd.Index) -> pd.DataFrame:
        spec = self._spec
        p = len(self.observed)
        nested = [
            par
            for par in spec.params
            if (par.op == "=~" and par.rhs in spec.latent) or (par.op == "~" and par.lhs in self.observed)
        ]
        if not self.latent or spec.ov_x or nested:
            raise ValueError(
                "Bartlett scores need a model in which every factor is measured by observed items only (no "
                "second-order factors and no observed predictors or outcomes); use method='regression'."
            )
        lam = mats.A[:p, p:]
        theta = mats.S[:p, :p]
        mean = (
            self._mu if self.missing == "ml" else self.data[self.observed].to_numpy(dtype=float).mean(axis=0)
        )
        out = np.zeros((x.shape[0], len(self.latent)))
        try:
            if self.missing == "ml":
                for i, row in enumerate(x):
                    o = ~np.isnan(row)
                    lo = lam[o]
                    ti = np.linalg.inv(theta[np.ix_(o, o)])
                    out[i] = np.linalg.solve(lo.T @ ti @ lo, lo.T @ ti @ (row[o] - mean[o]))
            else:
                ti = np.linalg.inv(theta)
                fsc = np.linalg.solve(lam.T @ ti @ lam, lam.T @ ti)
                out = (x - mean) @ fsc.T
        except np.linalg.LinAlgError as err:
            raise ValueError(
                "Bartlett scores cannot be computed: a residual variance is zero or a factor has no items with "
                "answers. Use method='regression'."
            ) from err
        return pd.DataFrame(out, columns=self.latent, index=index)

    def bootstrap(
        self, n_boot: int = 1000, seed: int | None = None, level: float | None = None, ci: str = "perc"
    ) -> pd.DataFrame:
        """Bootstrap confidence intervals for every free and defined parameter.

        The rows of the data are resampled with replacement ``n_boot`` times and the model is
        refitted each time (lavaan ``se="bootstrap"``). ``ci="perc"`` (default): the middle
        ``level`` share of the estimates (``boot.ci.type="perc"``). ``ci="bc"`` (or
        ``"bca.simple"``): the bias-corrected interval, which shifts the percentiles when the
        estimate is not the median of the draws (``boot.ci.type="bca.simple"``). Both use the
        same normal-scale interpolation between order statistics as lavaan (``norm.inter``). Draws
        that do not converge are dropped and counted. This is the usual way to test an indirect
        effect (Preacher & Hayes, 2008), because the product a*b is rarely normally distributed.

        Returns a DataFrame with ``est``, ``boot.se``, ``ci.lower``, ``ci.upper``,
        ``n_ok`` (draws used); it is also stored and shown in the explanation.
        """
        ci_kind = {"perc": "perc", "percentile": "perc", "bc": "bc", "bca.simple": "bc"}.get(str(ci).lower())
        if ci_kind is None:
            raise ValueError(
                f"ci must be 'perc' (percentile) or 'bc' (bias-corrected, 'bca.simple'); got {ci!r}."
            )
        if not isinstance(n_boot, (int, np.integer)) or n_boot < 20:
            raise ValueError("n_boot must be a whole number of at least 20; 1000 or more is usual.")
        level = self.level if level is None else _check_level(level)
        rng = np.random.default_rng(seed)
        x = self.data[self.observed].to_numpy(dtype=float)
        n = x.shape[0]
        names = self._param_names()
        draws: list[np.ndarray] = []
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, n)
            xb = x[idx]
            if self.missing == "ml":
                pats = E.missing_patterns(xb)
                if any(np.sum(~np.isnan(xb[:, j])) < 2 for j in range(xb.shape[1])):
                    continue
                mu1, cov = E.em_saturated(xb, pats, tol=1e-8, max_iter=2000)
            else:
                cov = np.cov(xb.T, ddof=0)
            if np.linalg.matrix_rank(cov) < cov.shape[0]:
                continue
            m = E.Model(self._spec, cov)
            if self.missing == "ml":
                fe = E.fiml_estimate(m, pats, self._theta.copy(), mu1, max_iter=200)
                ok, th = fe.converged, fe.theta
            else:
                est = E.estimate(m, start=self._theta.copy(), max_iter=200)
                ok, th = est.converged, est.theta
            if not ok:
                continue
            draws.append(np.concatenate([th, _defined_values(self._spec, m, th)]))
        if len(draws) < 10:
            raise RuntimeError("Fewer than 10 bootstrap draws converged; the bootstrap cannot be used here.")
        arr = np.vstack(draws)
        point = np.concatenate([self._theta, _defined_values(self._spec, self._model, self._theta)])
        lo, hi = boot_intervals(arr, point, level, ci_kind)
        # as lavaan: free parameters take the SE from the bootstrap covariance matrix with divisor n_boot,
        # defined parameters the standard deviation of their draws (divisor n_boot - 1)
        q = self._theta.size
        boot_se = np.concatenate([arr[:, :q].std(axis=0, ddof=0), arr[:, q:].std(axis=0, ddof=1)])
        tab = pd.DataFrame(
            {
                "est": point,
                "boot.se": boot_se,
                "ci.lower": lo,
                "ci.upper": hi,
                "n_ok": len(draws),
            },
            index=names,
        )
        tab.attrs.update({"n_boot": int(n_boot), "level": level, "seed": seed, "ci": ci_kind})
        self._boot = tab
        return tab

    def bollen_stine(self, n_boot: int = 1000, seed: int | None = None) -> pd.Series:
        """Bollen-Stine bootstrap p-value of the chi-square, as lavaan's ``test = "bollen.stine"``.

        The data are first transformed so that the model fits them exactly (Bollen & Stine, 1992):
        centred, then multiplied by ``S^-1/2`` and ``Sigma^1/2`` (symmetric square roots). Rows are
        resampled ``n_boot`` times and the model is refitted; the p-value is the share of bootstrap
        chi-squares larger than the observed one. It does not assume normal data, so it is the
        usual chi-square p-value reported with non-normal data in AMOS. Needs complete data
        (``missing="listwise"``) and df > 0.

        Returns a Series with ``chisq``, ``df``, ``pvalue``, ``boot.larger``, ``n_ok`` and
        ``n_boot``; it is also stored and shown in the explanation.
        """
        if not isinstance(n_boot, (int, np.integer)) or n_boot < 20:
            raise ValueError("n_boot must be a whole number of at least 20; 1000 or more is usual.")
        if self.missing == "ml":
            raise ValueError(
                "The Bollen-Stine bootstrap needs complete data (missing='listwise'), as in lavaan."
            )
        if self.df <= 0:
            raise ValueError(
                "The model has df = 0 (it reproduces the data exactly), so there is no chi-square to test."
            )
        rng = np.random.default_rng(seed)
        x = self.data[self.observed].to_numpy(dtype=float)
        n = x.shape[0]
        sig = self._model.matrices(self._theta).Sigma

        def sym_sqrt(m: np.ndarray) -> np.ndarray:
            w, v = np.linalg.eigh(m)
            return (v * np.sqrt(np.clip(w, 0, None))) @ v.T

        s_ = self.sample_cov.to_numpy()
        xt = (x - x.mean(axis=0)) @ sym_sqrt(np.linalg.inv(s_)) @ sym_sqrt(sig)
        chisq = float(self.fit_measures["chisq"])
        stats_b: list[float] = []
        for _ in range(int(n_boot)):
            xb = xt[rng.integers(0, n, n)]
            cov = np.cov(xb.T, ddof=0)
            if np.linalg.matrix_rank(cov) < cov.shape[0]:
                continue
            est = E.estimate(E.Model(self._spec, cov), start=self._theta.copy(), max_iter=200)
            if est.converged:
                stats_b.append(n * est.fmin)
        if len(stats_b) < 10:
            raise RuntimeError(
                "Fewer than 10 bootstrap draws converged; the Bollen-Stine test cannot be used here."
            )
        larger = int(np.sum(np.array(stats_b) > chisq))
        out = pd.Series(
            {
                "chisq": chisq,
                "df": float(self.df),
                "pvalue": larger / len(stats_b),
                "boot.larger": float(larger),
                "n_ok": float(len(stats_b)),
                "n_boot": float(n_boot),
            },
            name="bollen.stine",
        )
        out.attrs["seed"] = seed
        self._bollen_stine = out
        return out

    def compare(self, other: SEMResult, alpha: float = 0.05) -> Any:
        """Chi-square difference test of two nested models, as lavaan's ``anova(fit1, fit2)``.

        One model must be a restricted version of the other (for example with a parameter fixed
        to 0, two factors merged or loadings set equal), fitted to the same rows. With ML this is
        the usual likelihood-ratio test (with the RMSEA of the difference); with MLR it is the
        Satorra-Bentler (2001) scaled difference test, lavaan's default for MLR.

        Returns a :class:`~plainmetrics.Result` (key ``"sem_compare"``) whose ``details["table"]``
        has lavaan's columns ``Df``, ``AIC``, ``BIC``, ``Chisq``, ``Chisq diff``, ``RMSEA`` (ML
        only), ``Df diff`` and ``Pr(>Chisq)``.

        Raises
        ------
        TypeError
            ``other`` is not a fitted CFA/SEM model.
        ValueError
            The models use different rows or estimators, or have the same df (then they are not
            nested and AIC/BIC are the way to compare them).
        """
        return _checks.compare_models(self, other, alpha)

    def _param_names(self) -> list[str]:
        names: list[str] = []
        seen: set[int] = set()
        for par in self._spec.params:
            if par.free >= 0 and par.free not in seen:
                seen.add(par.free)
                names.append(f"{par.lhs} {par.op} {par.rhs}" if not par.label else par.label)
        return names + [d.name for d in self._spec.definitions]

    def _std_table(self, kind: str) -> pd.DataFrame:
        return _standardized_table(self._spec, self._model, self._theta, self._vcov_array(), kind, self.level)

    def _vcov_array(self) -> np.ndarray:
        return self.vcov.to_numpy()

    # -- reading -----------------------------------------------------------------------------------
    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        results = _checks.build_checks(self, alpha) if checks else []
        method = (
            ("Confirmatory factor analysis (CFA)", "Analisis faktor konfirmatori (CFA)")
            if self.kind == "cfa"
            else ("Structural equation modelling (SEM)", "Structural equation modeling (SEM)")
        )
        about = (
            (
                "CFA checks whether the questionnaire items you wrote for each construct (latent "
                "variable) really move together the way your theory says. Each item should load "
                "strongly on its own construct, and the model as a whole should reproduce the "
                "correlations in your data.",
                "CFA menguji apakah butir-butir kuesioner yang Anda susun untuk tiap konstruk "
                "(variabel laten) benar-benar bergerak bersama sesuai teori. Setiap butir sebaiknya "
                "memiliki loading yang kuat pada konstruknya sendiri, dan model secara keseluruhan "
                "harus mampu mereproduksi korelasi dalam data Anda.",
            )
            if self.kind == "cfa"
            else (
                "SEM tests a whole theory at once: how well each construct (latent variable) is "
                "measured by its items, and how the constructs affect one another (the arrows of "
                "your research model). It estimates every arrow while correcting for measurement "
                "error.",
                "SEM menguji seluruh teori sekaligus: seberapa baik setiap konstruk (variabel laten) "
                "diukur oleh butir-butirnya, dan bagaimana konstruk saling memengaruhi (panah-panah "
                "dalam model penelitian Anda). Semua panah diestimasi sekaligus dengan memperhitungkan "
                "kesalahan pengukuran.",
            )
        )
        sections = _checks.build_sections(self)
        return MethodReport(
            title=f"Checks for the {self.kind.upper()} model",
            title_id=f"Pemeriksaan model {self.kind.upper()}",
            results=results,
            notes=[],
            method=method,
            about=about,
            sections=sections,
            tables=self._tables(),
            fitted=self,
        )

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full reading as a :class:`~plainmetrics.MethodReport` (sections, tables and checks)."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading of the model and every check explained, in English or Bahasa Indonesia."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading of the model with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown (for notebooks, reports or a thesis draft)."""
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph you can adapt for a thesis (English or Indonesian)."""
        return _checks.write_up(self, _config.check_language(language or _config.language))

    # -- plots -------------------------------------------------------------------------------------
    def plot(self, kind: str = "loadings", ax: Any = None, language: str | None = None) -> Any:
        """Draw a standard plot and return the matplotlib Axes.

        ``kind="loadings"``: standardised loadings per item, coloured by factor, with lines at
        0.50 and 0.70 (Hair et al., 2019). ``kind="residuals"``: a heatmap of the residual
        correlations (observed minus model-implied); cells beyond +/-0.10 deserve a look
        (Kline, 2016). ``kind="diagram"``: the path diagram, returned as a matplotlib Figure (see
        :func:`plainmetrics.path_diagram`).
        """
        language = _config.check_language(language or _config.language)
        if kind == "diagram":
            from ._pathdiagram import path_diagram

            return path_diagram(self, language=language, ax=ax)
        import matplotlib.pyplot as plt

        if kind == "loadings":
            tab = self.loadings()
            if not len(tab):
                raise ValueError(
                    "This model has no factor loadings (no =~ lines), so there is nothing to draw; use "
                    "kind='residuals' instead."
                )
            if ax is None:
                _, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(tab) + 1)))
            labels = [f"{r.lhs}: {r.rhs}" for r in tab.itertuples()]
            colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
            fac = list(dict.fromkeys(tab["lhs"]))
            col = [colors[fac.index(f) % len(colors)] for f in tab["lhs"]]
            y = np.arange(len(tab))[::-1]
            ax.barh(y, tab["std.all"], color=col)
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            for x, style in ((0.5, ":"), (0.7, "--")):
                ax.axvline(x, color="grey", linestyle=style, linewidth=1)
            ax.set_xlim(
                min(0.0, float(np.nanmin(tab["std.all"])) - 0.05), max(1.0, float(np.nanmax(tab["std.all"])))
            )
            ax.set_xlabel(pick(("Standardised loading", "Loading terstandar"), language))
            ax.set_title(
                pick(
                    (
                        "Standardised loadings (lines at 0.50 and 0.70)",
                        "Loading terstandar (garis 0,50 dan 0,70)",
                    ),
                    language,
                )
            )
            return ax
        if kind == "residuals":
            res = self.residual_correlations
            if ax is None:
                _, ax = plt.subplots(figsize=(1 + 0.5 * len(res), 0.5 + 0.5 * len(res)))
            lim = max(0.1, float(np.nanmax(np.abs(res.to_numpy()))))
            im = ax.imshow(res.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_xticks(range(len(res)))
            ax.set_xticklabels(res.columns, rotation=90)
            ax.set_yticks(range(len(res)))
            ax.set_yticklabels(res.index)
            for i in range(len(res)):
                for j in range(len(res)):
                    v = res.iat[i, j]
                    if abs(v) >= 0.1:
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.figure.colorbar(im, ax=ax, shrink=0.8)
            ax.set_title(pick(("Residual correlations", "Korelasi residual"), language))
            return ax
        raise ValueError(f"kind must be 'loadings', 'residuals' or 'diagram', not {kind!r}.")


# ---------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------


def _z_residuals(res: SEMResult, kind: str) -> pd.DataFrame:
    """Normalized and standardized residuals, as lavaan's ``lav_residuals_acov()``."""
    obs = res.observed
    p, n = len(obs), res.nobs
    s_ = res.sample_cov.to_numpy()
    mats = res._model.matrices(res._theta)
    sig = mats.Sigma
    pairs = [(i, j) for j in range(p) for i in range(j, p)]
    rows = np.array([a for a, _ in pairs])
    cols = np.array([b for _, b in pairs])
    r = (s_ - sig)[rows, cols]
    acov_obs = E.gamma_nt(s_, rows, cols) / n  # lavaan h1.acov = "unstructured"
    if kind == "normalized":
        var = np.diag(acov_obs)
    else:
        d = res._model.dsigma(mats)[:, rows, cols].T  # Delta: (pairs, q)
        a1 = np.linalg.inv(E.gamma_nt(sig, rows, cols))  # structured h1 information
        info = d.T @ a1 @ d
        if kind == "standardized":
            q = np.eye(len(pairs)) - d @ np.linalg.pinv(info) @ d.T @ a1
            var = np.diag(q @ acov_obs @ q.T)
        else:
            var = np.diag(acov_obs) - np.einsum("ij,jk,ik->i", d, np.linalg.pinv(info) / n, d)
    scale = np.diag(acov_obs)
    z = np.full(len(pairs), np.nan)
    for a in range(len(pairs)):
        if var[a] > 1e-10 * scale[a]:
            z[a] = r[a] / np.sqrt(var[a])
        elif abs(var[a]) <= 1e-10 * scale[a] and abs(r[a]) <= 1e-6 * np.sqrt(scale[a] * n):
            z[a] = 0.0  # a residual that is zero by construction (e.g. a free residual variance)
    out = np.zeros((p, p))
    out[rows, cols] = z
    out[cols, rows] = z
    return pd.DataFrame(out, index=obs, columns=obs)


def norm_inter(t: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Quantiles of bootstrap draws by interpolation on the normal scale, as boot's/lavaan's ``norm.inter``."""
    t = np.sort(t[np.isfinite(t)])
    r = len(t)
    alpha = np.asarray(alpha, dtype=float)
    rk = (r + 1) * alpha
    k = np.trunc(rk).astype(int)
    out = np.empty(len(alpha))
    for i in range(len(alpha)):
        if k[i] <= 0:
            out[i] = t[0]
        elif k[i] >= r:
            out[i] = t[-1]
        elif k[i] == rk[i]:
            out[i] = t[k[i] - 1]
        else:
            z1 = stats.norm.ppf(alpha[i])
            z2 = stats.norm.ppf(k[i] / (r + 1))
            z3 = stats.norm.ppf((k[i] + 1) / (r + 1))
            tk, tk1 = t[k[i] - 1], t[k[i]]
            out[i] = tk + (z1 - z2) / (z3 - z2) * (tk1 - tk)
    return out


def boot_intervals(
    arr: np.ndarray, point: np.ndarray, level: float, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile or bias-corrected (lavaan ``bca.simple``) intervals for each column of the draws."""
    alpha = np.array([(1 - level) / 2, (1 + level) / 2])
    lo = np.full(arr.shape[1], np.nan)
    hi = np.full(arr.shape[1], np.nan)
    for j in range(arr.shape[1]):
        t = arr[:, j][np.isfinite(arr[:, j])]
        if kind == "perc":
            lo[j], hi[j] = norm_inter(t, alpha)
            continue
        if t.size < 2 or np.var(t) == 0:
            lo[j] = hi[j] = point[j]  # lavaan leaves the estimate when the draws do not vary
            continue
        share = np.sum(t < point[j]) / t.size
        if share <= 0 or share >= 1:
            continue  # the estimate is outside the draws: no bias correction possible
        w = stats.norm.ppf(share)
        lo[j], hi[j] = norm_inter(t, stats.norm.cdf(2 * w + stats.norm.ppf(alpha)))
    return lo, hi


def observed_under(spec: Any, factor: str) -> list[str]:
    """The observed items measured, directly or through lower-order factors, by a factor."""
    out: list[str] = []
    for v in spec.indicators.get(factor, []):
        for item in [v] if v in spec.observed else observed_under(spec, v):
            if item not in out:
                out.append(item)
    return out


def nested(spec: Any, a: str, b: str) -> bool:
    """True when one factor measures the other, directly or through lower-order factors."""

    def measures(upper: str, lower: str) -> bool:
        ind = spec.indicators.get(upper, [])
        return lower in ind or any(measures(x, lower) for x in ind if x in spec.latent)

    return measures(a, b) or measures(b, a)


def _check_level(level: float) -> float:
    if not isinstance(level, (int, float)) or not 0 < float(level) < 1:
        raise ValueError(f"level must be between 0 and 1 (for example 0.95), not {level!r}.")
    return float(level)


def _model_data(data: Any, observed: list[str], missing: str) -> tuple[pd.DataFrame, int]:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"data must be a pandas DataFrame with one column per item, got {type(data).__name__}. "
            "Read your file with pd.read_csv() or pd.read_excel() first."
        )
    if any(not isinstance(c, str) for c in data.columns):
        data = data.rename(columns=str)  # model text always names columns as text
    cols = [str(c) for c in data.columns]
    missing_cols = [v for v in observed if v not in cols]
    if missing_cols:
        raise KeyError(
            f"The data has no column(s) {', '.join(map(repr, missing_cols))}. Columns in the data: "
            f"{', '.join(cols[:40])}."
        )
    sub = data.loc[:, observed]
    bad = [c for c in observed if not pd.api.types.is_numeric_dtype(sub[c])]
    if bad:
        raise TypeError(
            f"These model variables are not numeric: {', '.join(bad)}. SEM needs numbers (for example "
            "Likert answers coded 1-5). Convert them with pd.to_numeric() or recode text answers first."
        )
    sub = sub.astype(float)
    n_all = len(sub)
    sub = sub.dropna(how="all") if missing == "ml" else sub.dropna()
    return sub, n_all - len(sub)


def _defined_values(
    spec: E.Spec, model: E.Model, theta: np.ndarray, row_values: np.ndarray | None = None
) -> np.ndarray:
    vals = model.theta_values(theta) if row_values is None else list(row_values)
    env: dict[str, float] = {}
    for lab, i in spec.labels.items():
        env[lab] = float(vals[i])
    out = []
    for d in spec.definitions:
        v = d.func(env)
        env[d.name] = v
        out.append(v)
    return np.asarray(out, dtype=float)


def _standardized_table(
    spec: E.Spec, model: E.Model, theta: np.ndarray, vcov: np.ndarray, kind: str, level: float
) -> pd.DataFrame:
    def fun(th: np.ndarray) -> np.ndarray:
        rows = E.standardize(model, th, kind)
        return np.concatenate([rows, _defined_values(spec, model, th, rows)])

    val = fun(theta)
    if theta.size and np.all(np.isfinite(vcov)):
        J = E.numerical_jacobian(fun, theta)
        cov = J @ vcov @ J.T
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    else:
        se = np.full(val.size, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    rows = [(p.lhs, p.op, p.rhs, p.label) for p in spec.params] + [
        (d.name, ":=", d.expr.replace(" ", ""), d.name) for d in spec.definitions
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        zval = np.where(se > 1e-8, val / se, np.nan)
    tab = pd.DataFrame(rows, columns=["lhs", "op", "rhs", "label"])
    tab["est.std"] = val
    tab["se"] = np.where(se > 1e-8, se, 0.0)
    tab["z"] = zval
    tab["pvalue"] = 2 * stats.norm.sf(np.abs(zval))
    tab["ci.lower"] = val - z * tab["se"]
    tab["ci.upper"] = val + z * tab["se"]
    return tab


def _fit(
    model: str,
    data: pd.DataFrame,
    *,
    kind: str,
    std_lv: bool,
    orthogonal: bool,
    estimator: str,
    missing: str,
    group: str | None,
    level: float,
) -> SEMResult:
    if not isinstance(model, str):
        raise TypeError("model must be a string in lavaan syntax, for example 'visual =~ x1 + x2 + x3'.")
    est_name = str(estimator).upper()
    if est_name not in _ESTIMATORS:
        raise ValueError(
            f"estimator={estimator!r} is not available. Use 'ML' (maximum likelihood, lavaan's default), 'MLR' "
            "(robust ML for non-normal data: Huber-White standard errors and a Yuan-Bentler scaled chi-square, as "
            "lavaan's estimator = 'MLR') or 'MLM' (robust standard errors and the Satorra-Bentler scaled "
            "chi-square, as lavaan's estimator = 'MLM')."
        )
    if str(missing).lower() not in _MISSING_ALIASES:
        raise ValueError(
            f"missing={missing!r} is not available. Use 'listwise' (drop rows with a missing model variable, "
            "lavaan's default) or 'ml' (full-information maximum likelihood, FIML: every available answer is "
            "used, as lavaan's missing = 'ml'; 'fiml' also works)."
        )
    missing = _MISSING_ALIASES[str(missing).lower()]
    if missing == "ml" and est_name in ("MLR", "MLM"):
        raise ValueError(
            f"Robust ML ({est_name}) together with missing='ml' (FIML) is not available yet. Use estimator='ML' "
            f"with missing='ml', or estimator={est_name!r} with listwise deletion."
        )
    if group is not None:
        raise NotImplementedError(
            "cfa()/sem() fit one group. To compare groups, use pm.measurement_invariance(model, df, group="
            f"{group!r}), which fits the configural, metric, scalar and strict multi-group models as lavaan; or "
            f"fit each group on its own, e.g. pm.cfa(model, df[df[{group!r}] == value])."
        )
    level = _check_level(level)
    parsed = parse(model)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"data must be a pandas DataFrame with one column per item, got {type(data).__name__}. "
            "Read your file with pd.read_csv() or pd.read_excel() first."
        )
    spec = E.build_spec(
        parsed, [str(c) for c in data.columns], std_lv=std_lv, orthogonal=orthogonal, auto_cov_y=True
    )
    fiml = missing == "ml"
    if fiml and spec.ov_x:
        raise ValueError(
            "missing='ml' (FIML) with observed predictors that only appear on the right of ~ "
            f"({', '.join(spec.ov_x)}) is not available yet. Use missing='listwise', or model the predictor as a "
            "single-item latent variable."
        )
    if est_name == "MLM" and spec.ov_x:
        raise ValueError(
            "estimator='MLM' with observed predictors that only appear on the right of ~ "
            f"({', '.join(spec.ov_x)}) is not available yet. Use estimator='MLR', which handles them as lavaan."
        )
    used, dropped = _model_data(data, spec.observed, missing)
    n = len(used)
    p = len(spec.observed)
    if n < 3:
        raise ValueError(
            f"Only {n} complete rows are left after dropping missing values; SEM needs many more."
        )
    x = used.to_numpy(dtype=float)
    patterns: list[E.Pattern] = []
    mu_h1 = np.nanmean(x, axis=0)
    if fiml:
        few = [spec.observed[j] for j in range(p) if np.sum(~np.isnan(x[:, j])) < 2]
        if few:
            raise ValueError(f"These variables have fewer than two answers: {', '.join(few)}.")
        patterns = E.missing_patterns(x)
    sd = np.nanstd(x, axis=0)
    const = [spec.observed[i] for i in range(p) if not sd[i] > 0]
    if const:
        raise ValueError(
            f"These variables have the same value in every row, so they carry no information: {', '.join(const)}. "
            "Remove them from the model."
        )
    if fiml:
        # the unrestricted ML means and covariances with missing data (EM), lavaan's "h1" sample statistics
        mu_h1, cov = E.em_saturated(x, patterns)
    else:
        cov = np.cov(x.T, ddof=0).reshape(p, p)
    if np.linalg.matrix_rank(cov) < p or n <= p:
        raise ValueError(
            "The sample covariance matrix is singular: some variables are exact copies or sums of others, or "
            f"there are fewer rows ({n}) than variables ({p}). Remove duplicate items or collect more data."
        )
    m = E.Model(spec, cov)
    est = E.estimate(m)
    theta = est.theta
    mats = est.mats
    converged, iterations = est.converged, est.iterations
    mu_hat = mu_h1.copy()
    loglik_fiml = np.nan
    if fiml:
        fe = E.fiml_estimate(m, patterns, est.theta, mu_h1)
        theta, mats, mu_hat = fe.theta, fe.mats, fe.mu
        converged, iterations, loglik_fiml = fe.converged, iterations + fe.iterations, fe.loglik
    q = spec.n_free
    ndat = p * (p + 1) // 2 - len(spec.ov_x) * (len(spec.ov_x) + 1) // 2
    df = ndat - q
    robust = est_name == "MLR"
    mlm = est_name == "MLM"
    info_mat = est.info
    xc = x - (np.nanmean(x, axis=0) if fiml else x.mean(axis=0))
    v_full = np.zeros((0, 0))
    if robust and q:
        # lavaan MLR: observed information (Hessian) and Huber-White sandwich
        info_mat = E.observed_information(m, theta)
    if fiml:
        # lavaan with missing = "ml": observed information of the FIML likelihood, means included
        info_mat = E.fiml_observed_information(m, theta, mu_hat, patterns)
    info_ok = True
    try:
        if q:
            ev = np.linalg.eigvalsh(info_mat)
            if ev.min() <= 1e-10 * max(1.0, ev.max()):
                raise np.linalg.LinAlgError
            if fiml:
                v_full = np.linalg.inv(info_mat)
                V = v_full[:q, :q]
            elif robust:
                a_inv = np.linalg.inv(info_mat)
                scores = E.casewise_scores(xc, mats.Sigma, m.dsigma(mats))
                b0 = scores.T @ scores / n
                V = a_inv @ b0 @ a_inv / n
            elif mlm:
                V = E.mlm_vcov(m, mats, xc)
            else:
                V = np.linalg.inv(n * info_mat)
        else:
            V = np.zeros((0, 0))
    except np.linalg.LinAlgError:
        info_ok = False
        V = np.full((q, q), np.nan)
        v_full = np.full((q + p, q + p), np.nan)
    se_free = np.sqrt(np.clip(np.diag(V), 0, None)) if q else np.zeros(0)
    zc = stats.norm.ppf(0.5 + level / 2)

    # parameter table
    std_lv_vals = E.standardize(m, theta, "std.lv")
    std_all_vals = E.standardize(m, theta, "std.all")
    rows = []
    for i, par in enumerate(spec.params):
        val = theta[par.free] if par.free >= 0 else par.value
        se = se_free[par.free] if par.free >= 0 else 0.0
        zval = val / se if par.free >= 0 and se > 0 else np.nan
        rows.append(
            {
                "lhs": par.lhs,
                "op": par.op,
                "rhs": par.rhs,
                "label": par.label,
                "free": par.free >= 0,
                "est": float(val),
                "se": float(se),
                "z": float(zval),
                "pvalue": float(2 * stats.norm.sf(abs(zval))) if np.isfinite(zval) else np.nan,
                "ci.lower": float(val - zc * se) if np.isfinite(se) else np.nan,
                "ci.upper": float(val + zc * se) if np.isfinite(se) else np.nan,
                "std.lv": float(std_lv_vals[i]),
                "std.all": float(std_all_vals[i]),
            }
        )
    standardized = _standardized_table(spec, m, theta, V, "std.all", level)
    if fiml:
        # lavaan's mean structure: intercepts of the observed variables (free) and latent means (fixed 0)
        t_full = np.concatenate([theta, mu_hat])

        def nu_of(t: np.ndarray) -> np.ndarray:
            return np.linalg.solve(m.matrices(t[:q]).B[:p, :p], t[q:])

        def nu_std(t: np.ndarray) -> np.ndarray:
            return nu_of(t) / np.sqrt(np.diag(m.matrices(t[:q]).Sigma))

        nu = nu_of(t_full)
        nu_s = nu_std(t_full)
        if info_ok:
            jn = E.numerical_jacobian(nu_of, t_full)
            js = E.numerical_jacobian(nu_std, t_full)
            se_nu = np.sqrt(np.clip(np.diag(jn @ v_full @ jn.T), 0, None))
            se_s = np.sqrt(np.clip(np.diag(js @ v_full @ js.T), 0, None))
        else:
            se_nu = se_s = np.full(p, np.nan)
        std_rows = []
        for j, v in enumerate(spec.observed):
            zval = nu[j] / se_nu[j] if se_nu[j] > 0 else np.nan
            zs = nu_s[j] / se_s[j] if se_s[j] > 0 else np.nan
            rows.append(
                {
                    "lhs": v,
                    "op": "~1",
                    "rhs": "",
                    "label": "",
                    "free": True,
                    "est": float(nu[j]),
                    "se": float(se_nu[j]),
                    "z": float(zval),
                    "pvalue": float(2 * stats.norm.sf(abs(zval))) if np.isfinite(zval) else np.nan,
                    "ci.lower": float(nu[j] - zc * se_nu[j]),
                    "ci.upper": float(nu[j] + zc * se_nu[j]),
                    "std.lv": float(nu[j]),
                    "std.all": float(nu_s[j]),
                }
            )
            std_rows.append(
                {
                    "lhs": v,
                    "op": "~1",
                    "rhs": "",
                    "label": "",
                    "est.std": float(nu_s[j]),
                    "se": float(se_s[j]),
                    "z": float(zs),
                    "pvalue": float(2 * stats.norm.sf(abs(zs))) if np.isfinite(zs) else np.nan,
                    "ci.lower": float(nu_s[j] - zc * se_s[j]),
                    "ci.upper": float(nu_s[j] + zc * se_s[j]),
                }
            )
        for f in spec.latent:
            zero = {"lhs": f, "op": "~1", "rhs": "", "label": ""}
            rows.append(
                zero
                | {"free": False, "est": 0.0, "se": 0.0, "z": np.nan, "pvalue": np.nan, "ci.lower": 0.0}
                | {"ci.upper": 0.0, "std.lv": 0.0, "std.all": 0.0}
            )
            std_rows.append(
                zero
                | {"est.std": 0.0, "se": 0.0, "z": np.nan, "pvalue": np.nan, "ci.lower": 0.0, "ci.upper": 0.0}
            )
        k = len(spec.params)
        standardized = pd.concat(
            [standardized.iloc[:k], pd.DataFrame(std_rows), standardized.iloc[k:]], ignore_index=True
        )
    estimates = pd.DataFrame(rows)

    # defined parameters
    if spec.definitions:
        dvals = _defined_values(spec, m, theta)
        if q and info_ok:
            J = E.numerical_jacobian(lambda th: _defined_values(spec, m, th), theta)
            dse = np.sqrt(np.clip(np.diag(J @ V @ J.T), 0, None))
        else:
            dse = np.full(dvals.size, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            dz = np.where(dse > 0, dvals / dse, np.nan)
        stdd = standardized.loc[standardized["op"] == ":="]
        defined = pd.DataFrame(
            {
                "name": [d.name for d in spec.definitions],
                "formula": [d.expr for d in spec.definitions],
                "est": dvals,
                "se": dse,
                "z": dz,
                "pvalue": 2 * stats.norm.sf(np.abs(dz)),
                "ci.lower": dvals - zc * dse,
                "ci.upper": dvals + zc * dse,
                "std.all": stdd["est.std"].to_numpy(),
            }
        )
    else:
        defined = pd.DataFrame(
            columns=["name", "formula", "est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.all"]
        )

    # fit measures
    chisq = n * est.fmin
    ox_idx = [spec.observed.index(v) for v in spec.ov_x]
    base_f = E.baseline_fmin(cov, ox_idx)
    base_df = p * (p - 1) // 2 - len(spec.ov_x) * (len(spec.ov_x) - 1) // 2
    logl = E.loglik(mats.Sigma, cov, n)
    logl_h1 = E.loglik(cov, cov, n)
    if ox_idx:
        # like lavaan with fixed.x = TRUE: the log-likelihood is conditional on the observed predictors
        cxx = cov[np.ix_(ox_idx, ox_idx)]
        logl_x = E.loglik(cxx, cxx, n)
        logl -= logl_x
        logl_h1 -= logl_x
    npar = q
    base_chisq = n * base_f
    if fiml:
        logl, logl_h1 = loglik_fiml, E.fiml_loglik(cov, mu_h1, patterns)
        chisq = 2 * (logl_h1 - logl)
        base_chisq = 2 * (logl_h1 - E.fiml_baseline_loglik(x))
        npar = q + p  # the intercepts are parameters too
    fm = E.fit_measures(
        chisq, df, n, npar, base_chisq, base_df, cov, mats.Sigma, p * (p + 1) // 2, logl, logl_h1, ox_idx
    )
    if fiml:
        fm.update(E.mean_residual_measures(cov, mats.Sigma, mu_h1, mu_hat))
    else:
        # Mplus's SRMR (lavaan "srmr_mplus"): correlation residuals off the diagonal, relative variance residuals on it
        sd_s, sd_m = np.sqrt(np.diag(cov)), np.sqrt(np.diag(mats.Sigma))
        r_res = cov / np.outer(sd_s, sd_s) - mats.Sigma / np.outer(sd_m, sd_m)
        low = np.tril_indices(p, -1)
        v_res = (np.diag(cov) - np.diag(mats.Sigma)) / np.diag(cov)
        fm["srmr_mplus"] = float(np.sqrt((np.sum(r_res[low] ** 2) + np.sum(v_res**2)) / (p * (p + 1) / 2)))
        fm["srmr_mplus_nomean"] = fm["srmr_mplus"]
    fm.update({"rmsea.ci.level": 0.90, "rmsea.close.h0": 0.05, "rmsea.notclose.h0": 0.08})
    if robust:
        if not info_ok:
            raise ValueError(
                "Robust (MLR) standard errors need an identified model; this model is not identified. "
                "Fit it with estimator='ML' to see which part is the problem."
            )
        skip = set(ox_idx)
        t1, n1 = E.h1_trace(xc, cov, skip)
        t0 = float(np.trace(a_inv @ b0)) if q else 0.0
        c = (t1 - t0) / df if df > 0 else np.nan
        # the baseline (independence) model: free variances of the non-predictor variables
        sig_b = np.diag(np.diag(cov))
        for i in ox_idx:
            for j in ox_idx:
                sig_b[i, j] = cov[i, j]
        free_b = [i for i in range(p) if i not in skip]
        d_b = np.zeros((len(free_b), p, p))
        for k, i in enumerate(free_b):
            d_b[k, i, i] = 1.0
        inv_b = np.linalg.inv(sig_b)
        mb = np.einsum("ij,kjl->kil", inv_b, d_b)
        a_b = 0.5 * np.einsum("kij,lji->kl", mb, mb)
        g_b = E.casewise_scores(xc, sig_b, d_b)
        t0b = float(np.trace(np.linalg.solve(a_b, g_b.T @ g_b / n)))
        cb = (t1 - t0b) / base_df if base_df > 0 else np.nan
        fm.update(
            E.robust_measures(chisq, df, n * base_f, base_df, c, cb, n, t1 / n1, t0 / q if q else np.nan)
        )
    if mlm:
        if not info_ok:
            raise ValueError(
                "Robust (MLM) standard errors need an identified model; this model is not identified. "
                "Fit it with estimator='ML' to see which part is the problem."
            )
        c, cb = E.mlm_scaling(m, mats, xc, cov, df, base_df)
        rob = E.robust_measures(chisq, df, n * base_f, base_df, c, cb, n, np.nan, np.nan)
        for key in ("scaling.factor.h1", "scaling.factor.h0"):
            rob.pop(key)
        fm.update(rob)
    fit_measures = pd.Series(fm, name="value")

    # R2
    r2 = {}
    names = spec.names
    endo = set()
    for par in spec.params:
        if par.op == "=~":
            endo.add(par.rhs)
        elif par.op == "~":
            endo.add(par.lhs)
    for v in names:
        if v in endo:
            i = names.index(v)
            r2[v] = float(1 - mats.S[i, i] / mats.C[i, i]) if mats.C[i, i] > 0 else np.nan
    r2_s = pd.Series(r2, name="r2", dtype=float)

    # residuals
    obs = spec.observed
    sd_s = np.sqrt(np.diag(cov))
    sd_m = np.sqrt(np.clip(np.diag(mats.Sigma), 1e-300, None))
    rescor = cov / np.outer(sd_s, sd_s) - mats.Sigma / np.outer(sd_m, sd_m)
    residual_correlations = pd.DataFrame(rescor, index=obs, columns=obs)
    residual_covariances = pd.DataFrame(cov - mats.Sigma, index=obs, columns=obs)

    # latent correlations
    lv = spec.latent
    lv_idx = [names.index(f) for f in lv]
    Clv = mats.C[np.ix_(lv_idx, lv_idx)]
    d = np.sqrt(np.clip(np.diag(Clv), 1e-300, None))
    factor_correlations = pd.DataFrame(Clv / np.outer(d, d), index=lv, columns=lv)

    # reliability and validity (factors with observed indicators only)
    rel_rows = []
    for f in lv:
        ind = spec.indicators[f]
        if not ind or any(v not in obs for v in ind):
            continue
        ii = [obs.index(v) for v in ind]
        fi = names.index(f)
        lam = mats.A[ii, fi]
        psi = mats.C[fi, fi]
        omega = float(lam.sum() ** 2 * psi / cov[np.ix_(ii, ii)].sum())
        ave = float((lam**2).sum() * psi / np.trace(cov[np.ix_(ii, ii)]))
        others = factor_correlations.loc[f].drop([f, *[g for g in lv if g != f and nested(spec, f, g)]]).abs()
        rel_rows.append(
            {
                "factor": f,
                "items": len(ind),
                "omega": omega,
                "ave": ave,
                "sqrt_ave": float(np.sqrt(ave)) if ave >= 0 else np.nan,
                "max_r": float(others.max()) if len(others) else np.nan,
                "max_r_with": str(others.idxmax()) if len(others) else "",
            }
        )
    reliability = pd.DataFrame(
        rel_rows, columns=["factor", "items", "omega", "ave", "sqrt_ave", "max_r", "max_r_with"]
    ).set_index("factor")
    # higher-order factors (measured by factors only): omega_L1 as semTools::compRelSEM(higher=)
    high_rows = []
    for f in lv:
        ind = spec.indicators[f]
        if not ind or not all(v in lv for v in ind):
            continue
        items = observed_under(spec, f)
        if not items:
            continue
        ii = [obs.index(v) for v in items]
        fi = names.index(f)
        total = mats.B[ii, fi]
        high_rows.append(
            {
                "factor": f,
                "items": float(len(items)),
                "omega_l1": float(total.sum() ** 2 * mats.C[fi, fi] / cov[np.ix_(ii, ii)].sum()),
            }
        )
    reliability_higher = (
        pd.DataFrame(high_rows).set_index("factor")
        if high_rows
        else pd.DataFrame(columns=["items", "omega_l1"], dtype=float)
    )
    complete = used.dropna()  # semTools::htmt and psych::mardia use complete rows (listwise)
    htmt = _htmt(complete, spec)
    htmt2 = _htmt(complete, spec, geometric=True)

    # lavaan reports the same (expected-information) modification indices for ML and MLR
    mi = (
        _modindices(spec, m, theta, est.info, n, std_lv_vals, mats, (patterns, mu_hat) if fiml else None)
        if info_ok and q
        else _empty_mi()
    )
    vcov = pd.DataFrame(V, index=_names_free(spec), columns=_names_free(spec))
    xcomp = complete.to_numpy(dtype=float)
    mardia = (
        E.mardia(xcomp)
        if len(xcomp) > p + 1
        else {
            k: float("nan")
            for k in (
                "b1p",
                "b2p",
                "skew",
                "df",
                "p_skew",
                "small_skew",
                "p_small",
                "kurtosis",
                "p_kurt",
                "n",
                "p",
            )
        }
    )

    return SEMResult(
        model=model,
        kind=kind,
        data=used,
        nobs=n,
        n_dropped=dropped,
        observed=list(obs),
        latent=list(lv),
        estimator=est_name,
        std_lv=std_lv,
        orthogonal=orthogonal,
        level=level,
        converged=converged,
        iterations=iterations,
        estimates=estimates,
        standardized=standardized,
        defined=defined,
        fit_measures=fit_measures,
        r2=r2_s,
        modification_indices=mi,
        residual_correlations=residual_correlations,
        residual_covariances=residual_covariances,
        implied_cov=pd.DataFrame(mats.Sigma, index=obs, columns=obs),
        sample_cov=pd.DataFrame(cov, index=obs, columns=obs),
        reliability=reliability,
        reliability_higher=reliability_higher,
        htmt=htmt,
        htmt2=htmt2,
        factor_correlations=factor_correlations,
        mardia=mardia,
        vcov=vcov,
        indicators={f: list(v) for f, v in spec.indicators.items()},
        _spec=spec,
        _model=m,
        _theta=theta,
        _info_ok=info_ok,
        missing=missing,
        means=pd.Series(mu_hat, index=obs, name="mean") if fiml else None,
        _patterns=patterns,
        _mu=mu_hat,
        _mu_h1=mu_h1,
        _v_full=v_full,
    )


def _names_free(spec: E.Spec) -> list[str]:
    names: list[str] = []
    seen: set[int] = set()
    for par in spec.params:
        if par.free >= 0 and par.free not in seen:
            seen.add(par.free)
            names.append(f"{par.lhs}{par.op}{par.rhs}")
    return names


def _htmt(data: pd.DataFrame, spec: E.Spec, geometric: bool = False) -> pd.DataFrame | None:
    """HTMT as semTools::htmt(htmt2 = FALSE), or HTMT2 (geometric means) as htmt(htmt2 = TRUE)."""
    facs = [
        f
        for f in spec.latent
        if len(spec.indicators[f]) >= 2 and all(v in spec.observed for v in spec.indicators[f])
    ]
    if len(facs) < 2:
        return None
    r = data.corr().abs()
    mono = {}
    for f in facs:
        ind = spec.indicators[f]
        block = r.loc[ind, ind].to_numpy()
        vals = block[np.triu_indices(len(ind), 1)]
        mono[f] = float(np.exp(np.mean(np.log(vals)))) if geometric else float(vals.mean())
    out = pd.DataFrame(np.eye(len(facs)), index=facs, columns=facs)
    for i, a in enumerate(facs):
        for b in facs[i + 1 :]:
            hv = r.loc[spec.indicators[a], spec.indicators[b]].to_numpy()
            het = float(np.exp(np.mean(np.log(hv)))) if geometric else float(hv.mean())
            v = het / np.sqrt(mono[a] * mono[b])
            out.loc[a, b] = v
            out.loc[b, a] = v
    return out


def _empty_mi() -> pd.DataFrame:
    return pd.DataFrame(columns=["lhs", "op", "rhs", "mi", "epc", "sepc.lv", "sepc.all", "sepc.nox"])


def _modindices(
    spec: E.Spec,
    model: E.Model,
    theta: np.ndarray,
    info: np.ndarray,
    n: int,
    std_lv_vals: np.ndarray,
    mats: E.Matrices,
    fiml: tuple[list[E.Pattern], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Modification indices as lavaan's modindices() (score test with the expected information;
    with missing data the expected information and the gradient of the FIML likelihood)."""
    names = spec.names
    obs = spec.observed
    lv = spec.latent
    ov_x = set(spec.ov_x)
    ov_nox = [v for v in obs if v not in ov_x]
    eqs: list[str] = []
    for par in spec.params:
        if par.op == "~":
            for v in (par.lhs, par.rhs):
                if v not in eqs:
                    eqs.append(v)
    ov_ind = {v for vs in spec.indicators.values() for v in vs if v in obs}
    existing = set()
    for par in spec.params:
        if par.free < 0 and not par.exo and par.value == 0.0:
            continue  # orthogonal=True zeros are not in lavaan's parameter table
        if par.op == "~~":
            existing.add(("~~", *E._pair(par.lhs, par.rhs)))
        else:
            existing.add((par.op, par.lhs, par.rhs))
    cands: list[tuple[str, str, str]] = []
    for f in lv:
        for v in ov_nox:
            if v in eqs:
                continue
            if ("=~", f, v) not in existing:
                cands.append((f, "=~", v))
    ov_other = [v for v in obs if v not in ov_ind and v not in ov_x and v not in eqs]
    for i, a in enumerate(ov_nox):
        for b in ov_nox[:i]:
            if a in ov_other or b in ov_other:
                continue
            if ("~~", *E._pair(a, b)) not in existing:
                cands.append((b, "~~", a))
    for i, a in enumerate(lv):
        for b in lv[:i]:
            if ("~~", *E._pair(a, b)) not in existing:
                cands.append((b, "~~", a))
    for y in eqs:
        if y in ov_x:
            continue
        for x_ in eqs:
            if x_ == y or (y in ov_ind and x_ in lv):
                continue
            if ("~", y, x_) not in existing:
                cands.append((y, "~", x_))
    if not cands:
        return _empty_mi()
    inv = np.linalg.inv(mats.Sigma)
    W = inv - inv @ model.cov @ inv
    dfree = model.dsigma(mats)
    Mf = np.einsum("ij,kjl->kil", inv, dfree)
    info_inv = np.linalg.inv(info)
    sd = np.sqrt(np.clip(np.diag(mats.C), 0, None))
    ox_idx = {names.index(v) for v in ov_x}
    rows = []
    located = []
    for lhs, op, rhs in cands:
        if op == "=~":
            located.append((lhs, op, rhs, "A", names.index(rhs), names.index(lhs)))
        elif op == "~":
            located.append((lhs, op, rhs, "A", names.index(lhs), names.index(rhs)))
        else:
            located.append((lhs, op, rhs, "S", names.index(lhs), names.index(rhs)))
    if fiml is not None:
        pats, mu = fiml
        p = len(obs)
        q = theta.size
        d_c = np.stack([model.dsigma_entry(mats, mat, r, c) for _, _, _, mat, r, c in located])
        d_all = np.concatenate([d_c, dfree, np.zeros((p, p, p))], axis=0)
        dmu_all = np.zeros((len(located) + q + p, p))
        dmu_all[len(located) + q :, :] = np.eye(p)
        info_all = E.fiml_expected_information(mats.Sigma, d_all, dmu_all, pats)
        k0 = len(located)
        info_inv = np.linalg.inv(info_all[k0:, k0:])
        scores_c = E.fiml_gradient(mats.Sigma, mu, d_c, pats)[0]
    for k, (lhs, op, rhs, mat, r, c) in enumerate(located):
        dk = model.dsigma_entry(mats, mat, r, c)
        if fiml is not None:
            i_kk = info_all[k, k]
            i_kt = info_all[k, k0:]
        else:
            Mk = inv @ dk
            i_kk = 0.5 * np.sum(Mk * Mk.T)
            i_kt = 0.5 * np.einsum("ij,lji->l", Mk, Mf)
        v = i_kk - i_kt @ info_inv @ i_kt
        if fiml is not None:
            # totals over the cases: MI = score^2 / V, EPC = score / V
            if v / n < np.finfo(float).eps ** (1 / 3):
                continue
            score = float(scores_c[k])
            mi = score**2 / v
            epc = score / v
        else:
            if v < np.finfo(float).eps ** (1 / 3):
                continue
            score = -0.5 * float(np.sum(W * dk.T))
            mi = n * score**2 / v
            epc = score / v
        # standardise the EPC as lavaan (cov.std: residual covariances become correlations)
        if mat == "A":
            s_lv = (sd[c] if c >= len(obs) else 1.0) / (sd[r] if r >= len(obs) else 1.0)
            s_all = sd[c] / sd[r]
            s_nox = (1.0 if c in ox_idx else sd[c]) / (1.0 if r in ox_idx else sd[r])
        else:
            vr, vc = mats.S[r, r], mats.S[c, c]
            s_all = 1 / np.sqrt(vr * vc) if vr > 0 and vc > 0 else np.nan
            s_lv = s_all if r >= len(obs) else 1.0
            s_nox = 1.0 if (r in ox_idx and c in ox_idx) else s_all
        rows.append(
            {
                "lhs": lhs,
                "op": op,
                "rhs": rhs,
                "mi": mi,
                "epc": epc,
                "sepc.lv": epc * s_lv,
                "sepc.all": epc * s_all,
                "sepc.nox": epc * s_nox,
            }
        )
    del std_lv_vals
    if not rows:
        return _empty_mi()
    return pd.DataFrame(rows).sort_values("mi", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------------------------------


def cfa(
    model: str,
    data: pd.DataFrame,
    *,
    std_lv: bool = False,
    orthogonal: bool = False,
    estimator: str = "ML",
    missing: str = "listwise",
    group: str | None = None,
    level: float = 0.95,
) -> SEMResult:
    """Confirmatory factor analysis (CFA), as lavaan's ``cfa()``.

    Parameters
    ----------
    model : str
        The model in lavaan syntax, for example::

            visual  =~ x1 + x2 + x3
            textual =~ x4 + x5 + x6

        Supported: ``=~`` (measured by), ``~`` (regression), ``~~`` (variance or covariance,
        such as a residual covariance ``x1 ~~ x4``), fixed values ``1*x1`` and ``0*x1``, ``NA*x1``
        (free a parameter), labels ``a*x1`` (the same label twice makes two parameters equal),
        defined parameters ``ind := a*b``, comments with ``#``, and ``;`` between statements.
    data : DataFrame
        One row per respondent, one column per observed variable.
    std_lv : bool, default False
        False: each factor gets its scale from its first item (first loading fixed to 1, the
        "marker variable"). True: every factor variance is fixed to 1 and all loadings are free.
        Fit and standardised results are the same either way.
    orthogonal : bool, default False
        True fixes the covariances between the exogenous factors to zero.
    estimator : {"ML", "MLR", "MLM"}
        ``"ML"``: maximum likelihood with standard errors from the expected information (lavaan's
        default). ``"MLR"``: robust ML for non-normal data (such as Likert items), as lavaan's
        ``estimator = "MLR"``: the same estimates with Huber-White (sandwich) standard errors from the
        observed information, the Yuan-Bentler scaled chi-square (Mplus variant) and the scaled and
        robust CFI, TLI and RMSEA (``cfi.robust``, ``rmsea.robust``, ...) in ``fit_measures``. The
        checks then read the scaled chi-square and the robust indices. ``"MLM"``: as lavaan's
        ``estimator = "MLM"``: robust standard errors from the expected information and the
        distribution-free covariance of the sample covariances, the Satorra-Bentler scaled
        chi-square, and the same scaled and robust indices (complete data only; not with observed
        predictors that appear only on the right of ``~``).
    missing : {"listwise", "ml"}
        ``"listwise"``: rows with a missing model variable are dropped (lavaan's default).
        ``"ml"`` (also ``"fiml"``): full-information maximum likelihood, which uses every available
        answer (lavaan's ``missing = "ml"``): the intercepts become parameters, the chi-square is
        against the EM-estimated unrestricted model, standard errors come from the observed
        information, and residuals, omega and AVE use the EM means and covariances. Not available
        with ``estimator="MLR"``/``"MLM"`` or with observed predictors that appear only on the right
        of ``~``.
    group : None
        Multi-group models are fitted with :func:`measurement_invariance`; passing a column raises
        an error that says so.
    level : float, default 0.95
        Confidence level of the intervals.

    Returns
    -------
    SEMResult
        Print it for the plain-language reading; see its attributes for all numbers.

    Raises
    ------
    ModelSyntaxError
        The model text could not be read (the message names the line and the fix).
    KeyError
        A variable in the model is not a column of the data (the message lists the columns).
    TypeError, ValueError
        Non-numeric variables, constant variables, a singular covariance matrix, an unknown
        estimator or missing-data option, or a bad ``level``.
    NotImplementedError
        ``group`` was given.
    """
    return _fit(
        model,
        data,
        kind="cfa",
        std_lv=std_lv,
        orthogonal=orthogonal,
        estimator=estimator,
        missing=missing,
        group=group,
        level=level,
    )


def sem(
    model: str,
    data: pd.DataFrame,
    *,
    std_lv: bool = False,
    orthogonal: bool = False,
    estimator: str = "ML",
    missing: str = "listwise",
    group: str | None = None,
    level: float = 0.95,
) -> SEMResult:
    """Structural equation model (SEM), as lavaan's ``sem()``.

    Takes the same arguments as :func:`cfa`. Use ``~`` for the arrows between constructs, for
    example ``loyalty ~ satisfaction + trust``, and ``:=`` with labels for indirect effects::

        dem60 ~ a*ind60
        dem65 ~ c*ind60 + b*dem60
        indirect := a*b
        total := c + a*b

    Observed predictors (columns used only on the right of ``~``) keep their sample variances
    and covariances, as lavaan does by default (``fixed.x = TRUE``).
    """
    return _fit(
        model,
        data,
        kind="sem",
        std_lv=std_lv,
        orthogonal=orthogonal,
        estimator=estimator,
        missing=missing,
        group=group,
        level=level,
    )
