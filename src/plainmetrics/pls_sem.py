"""PLS-SEM: partial least squares structural equation modelling, explained in plain language.

PLS-SEM estimates how well a set of questionnaire items measure each
construct (the *measurement* or *outer* model) and how the constructs affect
each other (the *structural* or *inner* model). It is the method of choice in
many marketing and management theses, following the primer by Hair, Hult,
Ringle and Sarstedt (2022).

>>> import plainmetrics as pm
>>> df = pm.datasets.load("corp_rep")
>>> fit = pm.pls_sem(
...     df,
...     '''
...     COMP =~ comp_1 + comp_2 + comp_3
...     LIKE =~ like_1 + like_2 + like_3
...     CUSA =~ cusa
...     CUSL =~ cusl_1 + cusl_2 + cusl_3
...     CUSA ~ COMP + LIKE
...     CUSL ~ COMP + LIKE + CUSA
...     ''',
...     bootstrap=1000,
...     seed=1,
... )  # doctest: +SKIP
>>> print(fit)  # doctest: +SKIP

The numbers match R seminr 2.6.0 (``estimate_pls`` with ``composite()``
constructs) to about 1e-10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _config
from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg
from ._i18n import LABELS as _I18N_LABELS
from ._methods_core import MethodReport, Section, Text, bi_result, pick, register_advice
from ._pls_sem_core import (
    Boot,
    Layout,
    PLSError,
    Spec,
    boot_summary,
    bootstrap,
    build_spec,
    estimate,
    frame_numeric,
    htmt,
    impute,
    item_vifs,
    plspredict,
    run_model,
    simple_paths,
    total_effects,
)
from ._result import p_phrase

__all__ = ["PLSPredictResult", "PLSSEMResult", "pls_sem"]

# ---------------------------------------------------------------------------------------------------
# Sources and thresholds
# ---------------------------------------------------------------------------------------------------

_SOURCES = {
    "hair_pls2022": (
        "Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). A Primer on Partial Least Squares "
        "Structural Equation Modeling (PLS-SEM) (3rd ed.). Sage."
    ),
    "hair_risher2019": (
        "Hair, J. F., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When to use and how to report the "
        "results of PLS-SEM. European Business Review, 31(1), 2-24."
    ),
    "hair_silver2011": (
        "Hair, J. F., Ringle, C. M., & Sarstedt, M. (2011). PLS-SEM: Indeed a silver bullet. Journal of "
        "Marketing Theory and Practice, 19(2), 139-152."
    ),
    "henseler_htmt2015": (
        "Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity "
        "in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), "
        "115-135."
    ),
    "fornell_larcker1981": (
        "Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable "
        "variables and measurement error. Journal of Marketing Research, 18(1), 39-50."
    ),
    "franke_sarstedt2019": (
        "Franke, G., & Sarstedt, M. (2019). Heuristics versus statistics in discriminant validity testing: A "
        "comparison of four procedures. Internet Research, 29(3), 430-447."
    ),
    "dijkstra_henseler2015": (
        "Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path modeling. MIS Quarterly, "
        "39(2), 297-316."
    ),
    "cenfetelli2009": (
        "Cenfetelli, R. T., & Bassellier, G. (2009). Interpretation of formative measurement in information "
        "systems research. MIS Quarterly, 33(4), 689-707."
    ),
    "kock_hadaya2018": (
        "Kock, N., & Hadaya, P. (2018). Minimum sample size estimation in PLS-SEM: The inverse square root and "
        "gamma-exponential methods. Information Systems Journal, 28(1), 227-261."
    ),
    "cohen1988": "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Lawrence Erlbaum.",
    "zhao2010": (
        "Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about "
        "mediation analysis. Journal of Consumer Research, 37(2), 197-206."
    ),
    "lohmoller1989": "Lohmöller, J.-B. (1989). Latent Variable Path Modeling with Partial Least Squares. Physica.",
    "shmueli2019": (
        "Shmueli, G., Sarstedt, M., Hair, J. F., Cheah, J.-H., Ting, H., Vaithilingam, S., & Ringle, C. M. (2019). "
        "Predictive model assessment in PLS-SEM: Guidelines for using PLSpredict. European Journal of Marketing, "
        "53(11), 2322-2347."
    ),
    "shmueli2016": (
        "Shmueli, G., Ray, S., Velasquez Estrada, J. M., & Chatla, S. B. (2016). The elephant in the room: "
        "Predictive performance of PLS models. Journal of Business Research, 69(10), 4552-4564."
    ),
    "sarstedt_hoc2019": (
        "Sarstedt, M., Hair, J. F., Cheah, J.-H., Becker, J.-M., & Ringle, C. M. (2019). How to specify, estimate, "
        "and validate higher-order constructs in PLS-SEM. Australasian Marketing Journal, 27(3), 197-211."
    ),
    "tenenhaus2005": (
        "Tenenhaus, M., Esposito Vinzi, V., Chatelin, Y.-M., & Lauro, C. (2005). PLS path modeling. "
        "Computational Statistics & Data Analysis, 48(1), 159-205."
    ),
}
_CITES = {
    "hair_pls2022": "Hair et al., 2022",
    "hair_risher2019": "Hair, Risher et al., 2019",
    "hair_silver2011": "Hair et al., 2011",
    "henseler_htmt2015": "Henseler et al., 2015",
    "fornell_larcker1981": "Fornell & Larcker, 1981",
    "franke_sarstedt2019": "Franke & Sarstedt, 2019",
    "dijkstra_henseler2015": "Dijkstra & Henseler, 2015",
    "cenfetelli2009": "Cenfetelli & Bassellier, 2009",
    "kock_hadaya2018": "Kock & Hadaya, 2018",
    "cohen1988": "Cohen, 1988",
    "zhao2010": "Zhao et al., 2010",
    "lohmoller1989": "Lohmöller, 1989",
    "tenenhaus2005": "Tenenhaus et al., 2005",
    "sarstedt_hoc2019": "Sarstedt et al., 2019",
    "shmueli2019": "Shmueli et al., 2019",
    "shmueli2016": "Shmueli et al., 2016",
}
for _k, _v in _SOURCES.items():
    SOURCES.setdefault(_k, _v)
    CITE.setdefault(_k, _CITES[_k])
_STAT_NAMES_ID = {
    "smallest detectable path": "jalur terkecil yang terdeteksi",
    "lowest loading": "loading terendah",
    "lowest rho_C": "rho_C terendah",
    "lowest AVE": "AVE terendah",
    "highest HTMT": "HTMT tertinggi",
    "highest VIF": "VIF tertinggi",
    "lowest R2": "R2 terendah",
    "lowest Q2_predict": "Q2_predict terendah",
}
for _k, _v in _STAT_NAMES_ID.items():
    _I18N_LABELS.setdefault("id", {}).setdefault(_k, _v)
ISSUES.setdefault(
    "pls_sem", ("PLS-SEM measurement and structural model", "Model pengukuran dan struktural PLS-SEM")
)

LOADING_OK = 0.708
LOADING_DROP = 0.40
REL_LOW = 0.70
REL_HIGH = 0.95
AVE_OK = 0.50
HTMT_STRICT = 0.85
HTMT_LIBERAL = 0.90
VIF_WATCH = 3.0
VIF_PROBLEM = 5.0
FORMATIVE_LOADING = 0.50

_WEIGHTING = {"path": "path", "centroid": "centroid", "factor": "factor", "factorial": "factor"}
_MISSING = ("mean", "drop", "raise")


def _n(x: float | None, d: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.{d}f}"


# ---------------------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------------------


@dataclass
class PLSSEMResult:
    """A fitted PLS-SEM model with every number as a table.

    Use ``print(fit)`` (or :meth:`explain`) for the plain reading,
    :func:`plainmetrics.advise` for the decisions, and the attributes below
    for your own tables. Every table is a :class:`pandas.DataFrame`.

    Attributes
    ----------
    constructs : list of str
        Constructs in the model, in the order of the measurement model.
    items : dict
        The indicators (columns) of each construct.
    modes : dict
        ``"A"`` (reflective, correlation weights), ``"B"`` (formative,
        regression weights) or ``"single"`` for each construct.
    structural : list of (str, str)
        The paths, as (from, to).
    nobs : int
        Number of rows used.
    weighting : str
        Inner weighting scheme: ``"path"``, ``"centroid"`` or ``"factor"``.
    iterations : int
        Iterations the PLS algorithm needed (counted as seminr does).
    converged : bool
        Whether the outer weights settled within ``max_iter`` iterations.
    loadings, weights : DataFrame
        Outer loadings and outer weights, items by constructs (0 where an
        item does not belong to a construct), as seminr shows them.
    outer : DataFrame
        One row per indicator: construct, mode, loading, weight, indicator
        reliability (loading squared) and VIF among the items of its
        construct; with the bootstrap, the SE, t, p and confidence interval
        of each loading and weight.
    reliability : DataFrame
        Cronbach's alpha, rho_A, rho_C (composite reliability) and AVE per
        construct. Formative constructs get NaN: these measures assume
        reflective items (Hair et al., 2022, ch. 5).
    cross_loadings : DataFrame
        Correlation of every indicator with every construct score.
    fornell_larcker : DataFrame
        Square root of AVE on the diagonal and construct correlations below it.
    htmt : DataFrame
        Heterotrait-monotrait ratio (lower triangle).
    htmt_ci : DataFrame or None
        Each HTMT with its bootstrap mean, SD, two-sided percentile interval
        at ``ci`` and the one-sided 95% upper bound (the 95th percentile).
    construct_correlations : DataFrame
        Correlations of the construct scores.
    paths : DataFrame
        One row per path: estimate, f-squared and, with the bootstrap, mean,
        SE, t, p (normal curve), p_boot (seminr's percentile p-value),
        ``ci_low``, ``ci_high`` and ``significant`` (the interval leaves out 0).
    path_matrix : DataFrame
        Path coefficients as a from-by-to matrix.
    r2 : DataFrame
        R-squared, adjusted R-squared, AIC and BIC (seminr's formulas) per
        endogenous construct.
    inner_vif : DataFrame
        VIF of the predictors of each endogenous construct.
    total_effects, total_indirect : DataFrame
        Total and total indirect effects (with bootstrap columns).
    indirect_effects : DataFrame
        Every specific indirect effect (a chain of two or more paths) with
        its bootstrap interval and, where the bootstrap ran, the type of
        mediation of Zhao, Lynch and Chen (2010).
    scores : DataFrame
        Standardized construct scores, one row per case.
    min_sample : dict
        Inverse square root minimum sample size (Kock & Hadaya, 2018).
    interactions, simple_slopes : dict, DataFrame
        Interaction terms ("A*B" -> (A, B)) and the slope of A at the
        moderator's mean and +/- 1 SD.
    hoc, first_stage : dict, PLSSEMResult or None
        Higher-order constructs and the first-stage model.
    prediction : PLSPredictResult or None
        Set by :meth:`plspredict`.
    n_boot, n_boot_failed : int
        Bootstrap resamples used and dropped.
    """

    constructs: list[str]
    items: dict[str, list[str]]
    modes: dict[str, str]
    structural: list[tuple[str, str]]
    nobs: int
    weighting: str
    iterations: int
    converged: bool
    max_iter: int
    loadings: pd.DataFrame
    weights: pd.DataFrame
    outer: pd.DataFrame
    reliability: pd.DataFrame
    cross_loadings: pd.DataFrame
    fornell_larcker: pd.DataFrame
    htmt: pd.DataFrame
    construct_correlations: pd.DataFrame
    paths: pd.DataFrame
    path_matrix: pd.DataFrame
    r2: pd.DataFrame
    inner_vif: pd.DataFrame
    total_effects: pd.DataFrame
    total_indirect: pd.DataFrame
    indirect_effects: pd.DataFrame
    scores: pd.DataFrame
    min_sample: dict[str, Any]
    missing: str
    missing_counts: pd.Series
    n_dropped: int = 0
    unused_constructs: list[str] = field(default_factory=list)
    htmt_ci: pd.DataFrame | None = None
    ci: float = 0.95
    n_boot: int = 0
    n_boot_failed: int = 0
    seed: int | None = None
    boot: Boot | None = field(default=None, repr=False)
    #: PLSpredict results, after :meth:`plspredict` has run (also shown in the reading and checks).
    prediction: PLSPredictResult | None = None
    tol: float = 1e-7
    #: Higher-order constructs and their lower-order constructs (disjoint two-stage approach).
    hoc: dict[str, list[str]] = field(default_factory=dict)
    #: Interaction terms (moderation): name "A*B" -> (independent variable, moderator).
    interactions: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: Simple slopes of each moderated path at the moderator's mean and +/- 1 SD (empty without interactions).
    simple_slopes: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: The first-stage model (lower-order constructs in place of each higher-order construct), or None.
    first_stage: PLSSEMResult | None = None
    _x: np.ndarray | None = field(default=None, repr=False)
    _spec: Spec | None = field(default=None, repr=False)
    #: Q-squared by blindfolding, after :meth:`blindfolding` has run (added in 0.5.0).
    q2: pd.DataFrame | None = None
    #: Paths, total and indirect effects with BCa interval columns, after :meth:`bca` has run (added in 0.5.0).
    bca_paths: pd.DataFrame | None = None
    bca_total: pd.DataFrame | None = None
    bca_indirect: pd.DataFrame | None = None

    # -- accessors ---------------------------------------------------------------------------------
    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """Every table by name."""
        out = {
            "outer": self.outer,
            "loadings": self.loadings,
            "weights": self.weights,
            "reliability": self.reliability,
            "cross_loadings": self.cross_loadings,
            "fornell_larcker": self.fornell_larcker,
            "htmt": self.htmt,
            "construct_correlations": self.construct_correlations,
            "paths": self.paths,
            "path_matrix": self.path_matrix,
            "r2": self.r2,
            "inner_vif": self.inner_vif,
            "total_effects": self.total_effects,
            "total_indirect": self.total_indirect,
            "indirect_effects": self.indirect_effects,
            "scores": self.scores,
        }
        if self.htmt_ci is not None:
            out["htmt_ci"] = self.htmt_ci
        return out

    def table(self, name: str) -> pd.DataFrame:
        """One table by name, for example ``fit.table("reliability")``."""
        tabs = self.tables
        if name not in tabs:
            raise KeyError(f"No table called {name!r}. Tables: {', '.join(tabs)}.")
        return tabs[name]

    @property
    def reflective(self) -> list[str]:
        """Constructs measured reflectively with two or more items."""
        return [c for c in self.constructs if self.modes[c] == "A"]

    @property
    def formative(self) -> list[str]:
        """Constructs measured formatively (mode B)."""
        return [c for c in self.constructs if self.modes[c] == "B"]

    @property
    def endogenous(self) -> list[str]:
        """Constructs that at least one path points to."""
        return list(self.r2.index)

    @property
    def bootstrapped(self) -> bool:
        return self.n_boot > 0

    # -- reading -----------------------------------------------------------------------------------
    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        return _build_report(self, checks=checks)

    def report(self, checks: bool = True) -> MethodReport:
        """The plain reading with the checks, as a :class:`~plainmetrics.MethodReport`."""
        return self._pm_report(checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading, then every check explained in full."""
        return self.report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading, then one line per check."""
        return self.report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        return self.report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self.report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def __repr__(self) -> str:
        return (
            f"PLSSEMResult(constructs={len(self.constructs)}, paths={len(self.structural)}, nobs={self.nobs}, "
            f"weighting={self.weighting!r}, bootstrap={self.n_boot})"
        )

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph you can adapt for a thesis."""
        return _write_up(self, _config.check_language(language or _config.language))

    def plspredict(
        self, folds: int | None = 10, repeats: int = 10, seed: int | None = None, technique: str = "DA"
    ) -> PLSPredictResult:
        """Out-of-sample predictive power with PLSpredict (Shmueli et al., 2016; 2019).

        The data are split into ``folds`` parts; each part is predicted by a
        model estimated on the other parts, and this is repeated ``repeats``
        times with new random splits (Hair et al., 2022, use 10 folds and 10
        repeats). For every indicator of an endogenous construct it reports
        Q2_predict (above 0 means PLS predicts better than the mean of the
        training data), and the RMSE and MAE of PLS next to a linear
        regression benchmark (LM).

        Parameters
        ----------
        folds : int or None, default 10
            Number of folds; ``None`` is leave-one-out (seminr's default, no
            randomness, so ``repeats`` is ignored).
        repeats : int, default 10
            Number of random repetitions of the k-fold split.
        seed : int or None
            Seed for the random splits.
        technique : {"DA", "EA"}, default "DA"
            "DA" predicts each construct from its direct antecedents
            (seminr's default); "EA" from the exogenous constructs only
            (the original proposal of Shmueli et al., 2016).

        Returns
        -------
        PLSPredictResult
            Also stored as ``fit.prediction``, so ``print(fit)`` and
            :func:`plainmetrics.advise` include it.

        Raises
        ------
        ValueError
            For folds below 2 or above the number of rows, repeats below 1,
            or an unknown technique.
        """
        if self._x is None or self._spec is None:  # pragma: no cover - always set by pls_sem()
            raise ValueError("This result has no data attached; refit it with pm.pls_sem().")
        if self.hoc:
            raise ValueError(
                "PLSpredict has no published solution for higher-order constructs (seminr refuses it too). Run it "
                "on the first-stage model instead: fit.first_stage.plspredict()."
            )
        if self.interactions:
            raise ValueError(
                "PLSpredict is not available for models with interaction terms here. Run it on the same model "
                "without the interaction term (the main-effects model)."
            )
        if folds is not None and (
            isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or not 2 <= folds <= self.nobs
        ):
            raise ValueError(
                f"folds must be a whole number from 2 to {self.nobs} (or None for leave-one-out), not {folds!r}."
            )
        if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
            raise ValueError(f"repeats must be a positive whole number, not {repeats!r}.")
        tech = str(technique).upper()
        if tech not in ("DA", "EA"):
            raise ValueError(
                f"technique must be 'DA' (direct antecedents) or 'EA' (earliest antecedents), not {technique!r}."
            )
        lay = Layout.of(self._spec)
        try:
            pr = plspredict(
                self._x, lay, self.weighting, self.max_iter, self.tol, folds, int(repeats), seed, tech
            )
        except (PLSError, np.linalg.LinAlgError) as err:
            raise ValueError(
                "A cross-validation fold could not be estimated (an item has no variation in some training "
                "folds). Use fewer folds."
            ) from err
        self.prediction = _prediction_result(self, pr, tech, seed)
        return self.prediction

    def fit_indices(self) -> Any:
        """Model fit: SRMR and d_ULS of the saturated and the estimated model (added in 0.5.0).

        The SRMR compares the observed indicator correlations with the ones
        the model implies (reflective constructs as common factors,
        formative blocks as observed), as R cSEM's ``calculateSRMR``. Below
        0.08 is good and below 0.10 acceptable (Henseler et al., 2016). In
        PLS-SEM it supports, but does not replace, the other checks.

        Returns
        -------
        MsgResult
            Print it for the reading; ``details["table"]`` holds SRMR and
            d_ULS for both models.

        Raises
        ------
        ValueError
            For models with higher-order constructs or interaction terms.
        """
        from ._pls_extras import fit_indices

        return fit_indices(self)

    def blindfolding(self, omission: int = 7, by: str = "data points") -> Any:
        """Q-squared (Stone-Geisser) by blindfolding for each reflective outcome (added in 0.5.0).

        Every ``omission``-th answer of the outcome's items is hidden in turn
        and replaced by the item mean, the model is re-estimated, and the
        hidden answers are predicted from the construct's predictors
        (cross-validated redundancy). Q-squared above 0 means predictive
        relevance; 0.25 and 0.50 mark medium and large (Hair et al., 2019).
        Numbers match R semPLS ``qSquared`` with mean replacement.

        Parameters
        ----------
        omission : int, default 7
            Omission distance D (5 to 12 is usual).
        by : {"data points", "cases"}, default "data points"
            Hide single answers counted through the item columns, or whole
            rows of the construct's items.

        Returns
        -------
        MsgResult
            Print it for the reading; ``details["table"]`` (also ``fit.q2``)
            holds Q-squared, SSE and SSO per construct.
        """
        from ._pls_extras import blindfolding

        return blindfolding(self, omission, by)

    def bca(self, ci: float | None = None) -> Any:
        """BCa bootstrap intervals for paths, total and indirect effects (added in 0.5.0).

        Uses the bootstrap draws already made plus a jackknife (one refit
        per case) for the acceleration, as R ``boot::boot.ci(type = "bca")``.
        The tables with ``bca_low``, ``bca_high`` and ``bca_significant``
        are stored as ``fit.bca_paths``, ``fit.bca_total`` and
        ``fit.bca_indirect``.

        Parameters
        ----------
        ci : float or None
            Coverage; ``None`` uses the ``ci`` of the fit.
        """
        from ._pls_extras import bca

        return bca(self, ci)

    def plot(self, kind: str = "paths", ax: Any = None, figsize: tuple[float, float] | None = None) -> Any:
        """Draw a standard PLS-SEM plot and return the matplotlib Figure.

        ``kind`` is ``"paths"`` (path coefficients with their confidence
        intervals), ``"loadings"`` (outer loadings against the 0.708 and
        0.40 lines), ``"weights"`` (outer weights of formative items) or
        ``"htmt"`` (a heatmap of HTMT against 0.85 / 0.90). ``kind="diagram"`` draws the path diagram
        (see :func:`plainmetrics.path_diagram`).
        """
        if kind == "diagram":
            from ._pathdiagram import path_diagram

            return path_diagram(self, figsize=figsize, ax=ax)
        return _plot(self, kind, ax, figsize)


@dataclass
class PLSPredictResult:
    """PLSpredict: how well the model predicts new cases (Shmueli et al., 2019).

    Attributes
    ----------
    metrics : DataFrame
        One row per indicator of an endogenous construct: ``construct``,
        ``q2_predict``, ``rmse_pls``, ``mae_pls``, ``rmse_lm``, ``mae_lm``,
        ``pls_lower_rmse``, ``pls_lower_mae`` and ``error_skew`` (skewness of
        the PLS prediction errors; when errors are very skewed, compare MAE
        instead of RMSE).
    power : DataFrame
        One row per endogenous construct: how many of its indicators PLS
        predicts better than LM (by RMSE) and the verdict of Shmueli et al.
        (2019): ``"high"``, ``"medium"``, ``"low"``, ``"none"`` or
        ``"no_relevance"`` (some Q2_predict at or below 0).
    folds, repeats : int
        The cross-validation used (``folds`` equals the sample size for leave-one-out).
    technique : str
        "DA" or "EA".
    predictions : DataFrame
        The averaged out-of-sample PLS predictions of each indicator.
    """

    metrics: pd.DataFrame
    power: pd.DataFrame
    folds: int
    repeats: int
    technique: str
    seed: int | None
    predictions: pd.DataFrame


_POWER_WORD: dict[str, Text] = {
    "high": ("high predictive power", "daya prediksi tinggi"),
    "medium": ("medium predictive power", "daya prediksi sedang"),
    "low": ("low predictive power", "daya prediksi rendah"),
    "none": ("no predictive power beyond the LM benchmark", "tidak ada daya prediksi melebihi pembanding LM"),
    "no_relevance": (
        "no predictive relevance (Q2_predict at or below 0)",
        "tidak ada relevansi prediktif (Q2_predict 0 atau kurang)",
    ),
}


def _prediction_result(fit: PLSSEMResult, pr: Any, technique: str, seed: int | None) -> PLSPredictResult:
    from scipy import stats

    owner = {i: c for c in fit.constructs for i in fit.items[c]}
    rows = []
    for k, item in enumerate(pr.items):
        e_pls = pr.actual[:, k] - pr.pls[:, k]
        e_lm = pr.actual[:, k] - pr.lm[:, k]
        e_naive = pr.actual[:, k] - pr.naive[:, k]
        rmse_pls = float(np.sqrt(np.mean(e_pls**2)))
        rmse_lm = float(np.sqrt(np.mean(e_lm**2)))
        mae_pls = float(np.mean(np.abs(e_pls)))
        mae_lm = float(np.mean(np.abs(e_lm)))
        rows.append(
            {
                "construct": owner[item],
                "item": item,
                "q2_predict": float(1 - np.sum(e_pls**2) / np.sum(e_naive**2)),
                "rmse_pls": rmse_pls,
                "rmse_lm": rmse_lm,
                "mae_pls": mae_pls,
                "mae_lm": mae_lm,
                "pls_lower_rmse": bool(rmse_pls < rmse_lm),
                "pls_lower_mae": bool(mae_pls < mae_lm),
                "error_skew": float(stats.skew(e_pls)),
            }
        )
    metrics = pd.DataFrame(rows).set_index("item")
    prow = []
    for c, g in metrics.groupby("construct", sort=False):
        better = int(g["pls_lower_rmse"].sum())
        k = len(g)
        if (g["q2_predict"] <= 0).any():
            verdict = "no_relevance"
        elif better == k:
            verdict = "high"
        elif better > k / 2:
            verdict = "medium"
        elif better > 0:
            verdict = "low"
        else:
            verdict = "none"
        prow.append(
            {
                "construct": c,
                "n_items": k,
                "pls_better_rmse": better,
                "pls_better_mae": int(g["pls_lower_mae"].sum()),
                "min_q2_predict": float(g["q2_predict"].min()),
                "verdict": verdict,
            }
        )
    power = pd.DataFrame(prow).set_index("construct")
    preds = pd.DataFrame(pr.pls, columns=pr.items)
    return PLSPredictResult(
        metrics=metrics,
        power=power,
        folds=int(pr.folds),
        repeats=int(pr.repeats),
        technique=technique,
        seed=seed,
        predictions=preds,
    )


# ---------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------


def _check_args(weighting: str, bootstrap_n: int, ci: float, max_iter: int, tol: float, missing: str) -> str:
    key = str(weighting).lower()
    if key not in _WEIGHTING:
        raise ValueError(f"weighting must be 'path', 'centroid' or 'factor', not {weighting!r}.")
    if isinstance(bootstrap_n, bool) or not isinstance(bootstrap_n, (int, np.integer)) or bootstrap_n < 0:
        raise ValueError(
            f"bootstrap must be a whole number of resamples (0 to skip, 5000 recommended), not {bootstrap_n!r}."
        )
    if 0 < bootstrap_n < 50:
        raise ValueError(
            f"bootstrap={bootstrap_n} is too few resamples to trust; use at least 50 (5000 for a thesis)."
        )
    if not (0 < ci < 1):
        raise ValueError(f"ci must be between 0 and 1, such as 0.95, not {ci!r}.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive whole number, not {max_iter!r}.")
    if not (tol > 0):
        raise ValueError(f"tol must be a small positive number such as 1e-7, not {tol!r}.")
    if missing not in _MISSING:
        raise ValueError(f"missing must be 'mean', 'drop' or 'raise', not {missing!r}.")
    return _WEIGHTING[key]


def pls_sem(
    data: pd.DataFrame,
    measurement: str | dict[str, Any],
    structural: str | dict[str, Any] | list[tuple[str, str]] | None = None,
    *,
    weighting: str = "path",
    bootstrap: int = 5000,
    ci: float = 0.95,
    seed: int | None = None,
    max_iter: int = 300,
    tol: float = 1e-7,
    missing: str = "mean",
) -> PLSSEMResult:
    """Fit a PLS-SEM model and explain it.

    Parameters
    ----------
    data : DataFrame
        One row per respondent, one column per indicator (questionnaire item).
    measurement : str or dict
        The measurement (outer) model. As text, one construct per line:
        ``"Image =~ IMAG1 + IMAG2 + IMAG3"`` for reflective items (mode A)
        and ``"Quality <~ q1 + q2 + q3"`` for formative items (mode B).
        Lines may be separated by new lines or ``;``, and ``#`` starts a
        comment. The text may also hold the structural lines (``~``). As a
        dict: ``{"Image": ["IMAG1", "IMAG2"], "Quality": {"items": ["q1",
        "q2"], "mode": "B"}}``. A construct with one item is a single-item
        construct.
    structural : str, dict, list of pairs or None
        The paths between constructs: ``"Satisfaction ~ Image + Expectation"``
        (several lines or ``;``), ``{"Satisfaction": ["Image", "Expectation"]}``
        or ``[("Image", "Satisfaction")]``. ``None`` when the measurement
        text already holds the ``~`` lines. A predictor ``A:B`` (or ``A*B``)
        is the interaction of constructs A and B (moderation, two-stage
        approach); a construct whose items are other constructs
        (``"Perception =~ Quality + Value"``) is a higher-order construct
        (disjoint two-stage approach).
    weighting : {"path", "centroid", "factor"}, default "path"
        Inner weighting scheme. "path" is the default of seminr and SmartPLS
        and is recommended by Hair et al. (2022); the three give very similar
        results.
    bootstrap : int, default 5000
        Number of bootstrap resamples for standard errors, p-values and
        confidence intervals (Hair et al., 2022, recommend 5,000). 0 skips
        the bootstrap; then no significance is reported.
    ci : float, default 0.95
        Coverage of the two-sided percentile confidence intervals.
    seed : int or None
        Seed for the bootstrap, so results can be repeated exactly.
    max_iter : int, default 300
        Maximum number of iterations of the PLS algorithm.
    tol : float, default 1e-7
        The algorithm stops when the outer weights change by less than this
        (sum of absolute changes), as in seminr.
    missing : {"mean", "drop", "raise"}, default "mean"
        Missing answers: replace by the item mean (seminr and SmartPLS
        default), drop the rows that have any, or raise an error.

    Returns
    -------
    PLSSEMResult
        Print it for the plain explanation; every number is a DataFrame
        attribute.

    Raises
    ------
    KeyError
        An indicator is not a column of ``data`` (the message lists the columns).
    TypeError
        ``data`` is not a DataFrame, or an indicator column is not numeric.
    ValueError
        The model text cannot be read, a construct is used but not defined,
        an indicator is used twice, the model has a loop, there are no
        paths, an argument is out of range, an item does not vary, or a
        formative construct has perfectly collinear items.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one column per indicator.")
    scheme = _check_args(weighting, bootstrap, ci, max_iter, tol, missing)
    spec = build_spec(measurement, structural, [str(c) for c in data.columns])
    if len(data) < 3:
        raise ValueError(f"PLS-SEM needs more rows than this ({len(data)}).")
    first = spec.first_stage() if spec.hoc else None
    base = first if first is not None else (spec.without_interactions() if spec.interactions else spec)
    items = base.all_items
    raw = frame_numeric(data, items)
    na = np.isnan(raw)
    missing_counts = pd.Series(na.sum(axis=0), index=items, name="missing")
    n_dropped = 0
    if na.any():
        if missing == "raise":
            bad = [f"{i} ({int(k)})" for i, k in missing_counts.items() if k]
            raise ValueError(
                f"These indicators have missing values: {', '.join(bad)}. Use missing='mean' (replace by the item "
                "mean) or missing='drop' (drop those rows)."
            )
        if missing == "drop":
            keep = ~na.any(axis=1)
            n_dropped = int((~keep).sum())
            raw = raw[keep]
            if raw.shape[0] < 3:
                raise ValueError("After dropping rows with missing values fewer than 3 rows are left.")
    empty = [i for i, col in zip(items, raw.T, strict=True) if np.isnan(col).all()]
    if empty:
        raise ValueError(f"These indicators have no answers at all: {', '.join(empty)}.")
    x = impute(raw)
    flat = [i for i, s in zip(items, x.std(axis=0), strict=True) if s == 0]
    if flat:
        raise ValueError(
            f"These indicators have the same value for everyone, so they carry no information: {', '.join(flat)}. "
            "Remove them from the model."
        )
    for c in base.constructs:
        blk = [items.index(i) for i in base.items[c]]
        if base.modes[c] == "B" and np.linalg.matrix_rank(np.corrcoef(x[:, blk], rowvar=False)) < len(blk):
            raise ValueError(
                f"The formative construct {c} has perfectly collinear items (one item is a sum or copy of the "
                "others), so its weights cannot be estimated. Remove the duplicate item."
            )

    def fit_fn(xb: np.ndarray) -> Any:
        return run_model(xb, items, spec, scheme, max_iter, tol)[0]

    try:
        fit, x2, fit1 = run_model(x, items, spec, scheme, max_iter, tol)
    except (PLSError, np.linalg.LinAlgError) as err:
        raise ValueError(
            "The model could not be estimated. A common cause is a formative construct whose items are perfectly "
            "collinear (one item is a sum or copy of others). Check the outer VIFs or remove a duplicate item."
        ) from err
    lay = Layout.of(spec)
    boot = boot1 = None
    if bootstrap > 0:
        boot = _bootstrap(raw, lay, fit_fn, int(bootstrap), seed)
    result = _assemble(
        spec,
        lay,
        fit,
        x2,
        boot,
        scheme,
        ci,
        seed,
        max_iter,
        tol,
        missing,
        missing_counts,
        n_dropped,
        x,
        items,
    )
    if first is not None and fit1 is not None:
        lay1 = Layout.of(first)
        if bootstrap > 0:
            boot1 = _bootstrap(
                raw, lay1, lambda xb: estimate(xb, lay1, scheme, max_iter, tol), int(bootstrap), seed
            )
        result.first_stage = _assemble(
            first,
            lay1,
            fit1,
            x,
            boot1,
            scheme,
            ci,
            seed,
            max_iter,
            tol,
            missing,
            missing_counts,
            n_dropped,
            x,
            items,
        )
        result.hoc = {h: list(v) for h, v in spec.hoc.items()}
    if spec.interactions:
        result.interactions = dict(spec.interactions)
        result.simple_slopes = _simple_slopes(result)
    return result


def _simple_slopes(fit: PLSSEMResult) -> pd.DataFrame:
    """Slope of the independent variable at moderator levels -1, 0 and +1 SD: b_iv + b_int * level."""
    rows = []
    idx = {c: k for k, c in enumerate(fit.constructs)}
    pm_ = fit.path_matrix
    for name, (iv, mod) in fit.interactions.items():
        for y in [b for a, b in fit.structural if a == name]:
            for level in (-1.0, 0.0, 1.0):
                slope = float(pm_.loc[iv, y] + pm_.loc[name, y] * level)
                row: dict[str, Any] = {
                    "interaction": name,
                    "predictor": iv,
                    "moderator": mod,
                    "outcome": y,
                    "moderator_sd": level,
                    "slope": slope,
                }
                if fit.boot is not None:
                    draws = fit.boot.paths[:, idx[iv], idx[y]] + fit.boot.paths[:, idx[name], idx[y]] * level
                    lo, hi = np.quantile(draws, [(1 - fit.ci) / 2, 1 - (1 - fit.ci) / 2])
                    row.update({"ci_low": float(lo), "ci_high": float(hi)})
                rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap(raw: np.ndarray, lay: Layout, fit_fn: Any, n: int, seed: int | None) -> Boot:
    try:
        return bootstrap(raw, lay, fit_fn, n, seed)
    except PLSError as err:
        raise ValueError(str(err)) from err


def _assemble(
    spec: Spec,
    lay: Layout,
    fit: Any,
    x: np.ndarray,
    boot: Boot | None,
    scheme: str,
    ci: float,
    seed: int | None,
    max_iter: int,
    tol: float,
    missing: str,
    missing_counts: pd.Series,
    n_dropped: int,
    x_raw: np.ndarray,
    raw_cols: list[str],
) -> PLSSEMResult:
    cons = spec.constructs
    items = spec.all_items
    idx = {c: k for k, c in enumerate(cons)}
    n = x.shape[0]
    modes = {c: ("single" if len(spec.items[c]) == 1 else spec.modes[c]) for c in cons}
    loadings = pd.DataFrame(fit.loadings, index=items, columns=cons)
    weights = pd.DataFrame(fit.weights, index=items, columns=cons)
    vifs = item_vifs(fit.z, lay)
    rows = []
    for c in cons:
        k = idx[c]
        for item_pos in lay.blocks[k]:
            item = items[item_pos]
            lam = float(fit.loadings[item_pos, k])
            w = float(fit.weights[item_pos, k])
            row: dict[str, Any] = {
                "construct": c,
                "item": item,
                "mode": modes[c],
                "loading": lam,
                "weight": w,
                "indicator_reliability": lam**2,
                "vif": float(vifs[item_pos]),
            }
            if boot is not None:
                for name, est, arr in (("loading", lam, boot.loadings), ("weight", w, boot.weights)):
                    s = boot_summary(est, arr[:, item_pos, k], ci)
                    row.update({f"{name}_{key}": val for key, val in s.items() if key != "boot_mean"})
            rows.append(row)
    outer = pd.DataFrame(rows)

    # reliability (seminr reliability(): standardized alpha, rho_A, rho_C, AVE)
    r_items = np.corrcoef(x, rowvar=False)
    rel_rows = []
    for c in cons:
        k = idx[c]
        blk = lay.blocks[k]
        lam = fit.loadings[blk, k]
        if modes[c] == "single":
            alpha = rho_a = rho_c = ave = 1.0
        elif modes[c] == "B":
            alpha = rho_a = rho_c = ave = float("nan")
        else:
            sub = r_items[np.ix_(blk, blk)]
            kk = len(blk)
            alpha = kk / (kk - 1) * (1 - np.trace(sub) / sub.sum())
            w = fit.weights[blk, k]
            s_off = sub - np.diag(np.diag(sub))
            ww = np.outer(w, w)
            ww_off = ww - np.diag(np.diag(ww))
            rho_a = float((w @ w) ** 2 * (w @ s_off @ w) / (w @ ww_off @ w))
            rho_c = float(lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam**2).sum()))
            ave = float((lam**2).mean())
        rel_rows.append(
            {
                "construct": c,
                "mode": modes[c],
                "n_items": len(blk),
                "alpha": float(alpha),
                "rho_a": rho_a,
                "rho_c": rho_c,
                "ave": ave,
            }
        )
    reliability = pd.DataFrame(rel_rows).set_index("construct")

    scores = pd.DataFrame(fit.scores, columns=cons)
    cc = np.corrcoef(fit.scores, rowvar=False)
    corr = pd.DataFrame(cc, index=cons, columns=cons)
    cross = pd.DataFrame((fit.z.T @ fit.scores) / (n - 1), index=items, columns=cons)
    flv = cc.copy()
    flv[np.triu_indices(len(cons), 1)] = np.nan
    fl = pd.DataFrame(flv, index=cons, columns=cons)
    for c in cons:
        ave = reliability.loc[c, "ave"]
        fl.loc[c, c] = np.sqrt(ave) if np.isfinite(ave) else np.nan
    h = pd.DataFrame(htmt(fit.z, lay), index=cons, columns=cons)
    htmt_ci = None
    if boot is not None:
        hrows = []
        for i, a in enumerate(cons):
            for j in range(i):
                draws = boot.htmt[:, i, j]
                s = boot_summary(float(h.iloc[i, j]), draws, ci)
                hrows.append(
                    {
                        "construct_1": cons[j],
                        "construct_2": a,
                        "htmt": float(h.iloc[i, j]),
                        "boot_mean": s["boot_mean"],
                        "se": s["se"],
                        "ci_low": s["ci_low"],
                        "ci_high": s["ci_high"],
                        "upper_95": float(np.quantile(draws[np.isfinite(draws)], 0.95)),
                    }
                )
        htmt_ci = pd.DataFrame(hrows)

    # structural model
    path_matrix = pd.DataFrame(fit.paths, index=cons, columns=cons)
    r2_rows = []
    for j in lay.endogenous:
        r2v = float(fit.r2[j])
        k_pred = len(lay.preds[j])
        sse = (1 - r2v) * (n - 1)  # scores have variance 1
        r2_rows.append(
            {
                "construct": cons[j],
                "r2": r2v,
                "adj_r2": 1 - (1 - r2v) * (n - 1) / (n - k_pred - 1),
                "n_predictors": k_pred,
                "aic": 2 * (k_pred + 1) + n * np.log(sse / n),
                "bic": n * np.log(sse / n) + (k_pred + 1) * np.log(n),
            }
        )
    r2 = pd.DataFrame(r2_rows).set_index("construct")
    f2 = _f_squared(spec, fit, x_raw, raw_cols, scheme, max_iter, tol)
    prow = []
    for a, b in spec.paths:
        est = float(fit.paths[idx[a], idx[b]])
        row = {"from": a, "to": b, "estimate": est}
        if boot is not None:
            row.update(boot_summary(est, boot.paths[:, idx[a], idx[b]], ci))
            row["significant"] = bool(row["ci_low"] > 0 or row["ci_high"] < 0)
        row["f2"] = f2[(a, b)]
        prow.append(row)
    paths = pd.DataFrame(prow)

    vrows = []
    for j in lay.endogenous:
        p = lay.preds[j]
        if len(p) == 1:
            vrows.append({"outcome": cons[j], "predictor": cons[p[0]], "vif": float("nan")})
            continue
        inv = np.linalg.pinv(cc[np.ix_(p, p)])
        for q, v in zip(p, np.diag(inv), strict=True):
            vrows.append({"outcome": cons[j], "predictor": cons[q], "vif": float(v)})
    inner_vif = pd.DataFrame(vrows, columns=["outcome", "predictor", "vif"])

    te = total_effects(fit.paths)
    ti = te - fit.paths
    trows, irows = [], []
    for ia in range(len(cons)):
        for ib in range(len(cons)):
            if abs(te[ia, ib]) > 0:
                trow: dict[str, Any] = {"from": cons[ia], "to": cons[ib], "estimate": float(te[ia, ib])}
                if boot is not None:
                    trow.update(boot_summary(float(te[ia, ib]), boot.total[:, ia, ib], ci))
                trows.append(trow)
            if abs(ti[ia, ib]) > 0:
                irow: dict[str, Any] = {"from": cons[ia], "to": cons[ib], "estimate": float(ti[ia, ib])}
                if boot is not None:
                    irow.update(
                        boot_summary(float(ti[ia, ib]), boot.total[:, ia, ib] - boot.paths[:, ia, ib], ci)
                    )
                irows.append(irow)
    total = pd.DataFrame(trows, columns=["from", "to", "estimate"] if not trows else None)
    total_ind = pd.DataFrame(irows, columns=["from", "to", "estimate"] if not irows else None)

    srows = []
    for chain in simple_paths(lay):
        est = float(np.prod([fit.paths[chain[i], chain[i + 1]] for i in range(len(chain) - 1)]))
        first, last = cons[chain[0]], cons[chain[-1]]
        srow: dict[str, Any] = {
            "effect": " -> ".join(cons[c] for c in chain),
            "from": first,
            "through": " -> ".join(cons[c] for c in chain[1:-1]),
            "to": last,
            "estimate": est,
        }
        if boot is not None:
            draws = np.prod([boot.paths[:, chain[i], chain[i + 1]] for i in range(len(chain) - 1)], axis=0)
            srow.update(boot_summary(est, draws, ci))
            srow["significant"] = bool(srow["ci_low"] > 0 or srow["ci_high"] < 0)
            direct = (first, last) in set(spec.paths)
            srow["mediation"] = _mediation_type(srow, paths, direct, first, last)
        srows.append(srow)
    indirect = pd.DataFrame(
        srows, columns=["effect", "from", "through", "to", "estimate"] if not srows else None
    )

    absp = paths["estimate"].abs()
    weakest = paths.loc[absp.idxmin()]
    biggest_arrows = max(
        [len(lay.preds[j]) for j in lay.endogenous]
        + [len(spec.items[c]) for c in cons if spec.modes[c] == "B"]
    )
    min_sample = {
        "detectable_path": 2.486 / np.sqrt(n),
        "weakest_path": (str(weakest["from"]), str(weakest["to"])),
        "weakest_estimate": float(weakest["estimate"]),
        "n_min_for_0.10": float(np.ceil((2.486 / 0.10) ** 2)),
        "n_min_for_0.20": float(np.ceil((2.486 / 0.20) ** 2)),
        "ten_times_rule": 10 * biggest_arrows,
        "nobs": n,
    }
    return PLSSEMResult(
        constructs=cons,
        items={c: list(spec.items[c]) for c in cons},
        modes=modes,
        structural=list(spec.paths),
        nobs=n,
        weighting=scheme,
        iterations=int(fit.iterations),
        converged=bool(fit.converged),
        max_iter=max_iter,
        loadings=loadings,
        weights=weights,
        outer=outer,
        reliability=reliability,
        cross_loadings=cross,
        fornell_larcker=fl,
        htmt=h,
        construct_correlations=corr,
        paths=paths,
        path_matrix=path_matrix,
        r2=r2,
        inner_vif=inner_vif,
        total_effects=total,
        total_indirect=total_ind,
        indirect_effects=indirect,
        scores=scores,
        min_sample=min_sample,
        missing=missing,
        missing_counts=missing_counts,
        n_dropped=n_dropped,
        unused_constructs=list(spec.unused),
        htmt_ci=htmt_ci,
        ci=ci,
        n_boot=0 if boot is None else int(boot.paths.shape[0]),
        n_boot_failed=0 if boot is None else int(boot.failed),
        seed=seed,
        boot=boot,
        tol=tol,
        _x=x,
        _spec=spec,
    )


def _mediation_type(row: dict[str, Any], paths: pd.DataFrame, direct: bool, a: str, b: str) -> str:
    """Zhao, Lynch and Chen (2010) types, as used by Hair et al. (2022, ch. 7)."""
    ind_sig = row["significant"]
    if not direct:
        return "indirect-only (no direct path in the model)" if ind_sig else "no mediation"
    d = paths[(paths["from"] == a) & (paths["to"] == b)].iloc[0]
    dir_sig = bool(d["significant"])
    if ind_sig and dir_sig:
        same = np.sign(d["estimate"]) == np.sign(row["estimate"])
        return "complementary (partial mediation)" if same else "competitive (partial mediation)"
    if ind_sig:
        return "indirect-only (full mediation)"
    if dir_sig:
        return "direct-only (no mediation)"
    return "no effect"


def _f_squared(
    spec: Spec, fit: Any, x: np.ndarray, cols: list[str], scheme: str, max_iter: int, tol: float
) -> dict[tuple[str, str], float]:
    """f2 = (R2 with the path - R2 without it) / (1 - R2 with it), refitting the model (seminr fSquared)."""
    out: dict[tuple[str, str], float] = {}
    idx = {c: k for k, c in enumerate(spec.constructs)}
    for a, b in spec.paths:
        r2_with = float(fit.r2[idx[b]])
        if any(a in parts and (name, b) in spec.paths for name, parts in spec.interactions.items()):
            # seminr: dropping one part of an interaction cannot be estimated, so f2 is not defined
            out[(a, b)] = float("nan")
            continue
        if len(spec.constructs) == 2:
            out[(a, b)] = r2_with / (1 - r2_with)
            continue
        small = spec.without((a, b))
        if not any(t == b for _, t in small.paths):
            r2_without = 0.0
        else:
            try:
                fit2 = run_model(x, cols, small, scheme, max_iter, tol)[0]
                r2_without = float(fit2.r2[small.constructs.index(b)])
            except (PLSError, np.linalg.LinAlgError):  # pragma: no cover - the full model already ran
                out[(a, b)] = float("nan")
                continue
        out[(a, b)] = (r2_with - r2_without) / (1 - r2_with)
    return out


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------

KEYS = [
    "pls_convergence",
    "pls_sample_size",
    "pls_loadings",
    "pls_reliability",
    "pls_ave",
    "pls_fornell_larcker",
    "pls_htmt",
    "pls_cross_loadings",
    "pls_outer_vif",
    "pls_formative_weights",
    "pls_inner_vif",
    "pls_paths",
    "pls_r2",
    "pls_f2",
    "pls_indirect",
    "pls_predict",
    "pls_hoc_first_stage",
    "pls_moderation",
]


def _check_convergence(fit: PLSSEMResult) -> Any:
    ok = fit.converged
    return bi_result(
        key="pls_convergence",
        outcome="converged" if ok else "not_converged",
        test=("PLS algorithm convergence", "Konvergensi algoritma PLS"),
        checks=(
            "Did the PLS algorithm settle on stable outer weights?",
            "Apakah algoritma PLS sampai pada bobot luar (outer weight) yang stabil?",
        ),
        verdict=(
            (
                f"Yes: it settled after {fit.iterations} iterations (the limit was {fit.max_iter}).",
                f"Ya: stabil setelah {fit.iterations} iterasi (batasnya {fit.max_iter}).",
            )
            if ok
            else (
                f"No: the weights were still changing after {fit.max_iter} iterations.",
                f"Tidak: bobot masih berubah setelah {fit.max_iter} iterasi.",
            )
        ),
        meaning=(
            ("The estimates are a proper PLS solution.", "Estimasinya adalah solusi PLS yang sah.")
            if ok
            else (
                "The numbers below are not a finished solution and should not be reported.",
                "Angka di bawah belum merupakan solusi akhir dan jangan dilaporkan.",
            )
        ),
        next_step=(
            ("Nothing to do.", "Tidak perlu tindakan.")
            if ok
            else (
                "Raise max_iter (for example max_iter=1000), check for items with very little variation, and "
                "check formative constructs for near-duplicate items (outer VIF). Hair et al. (2022) note that "
                "the algorithm almost always converges, so non-convergence usually points to a data problem.",
                "Naikkan max_iter (misalnya max_iter=1000), periksa item yang hampir tidak bervariasi, dan periksa "
                "konstruk formatif yang punya item hampir kembar (outer VIF). Hair dkk. (2022) mencatat algoritma "
                "ini hampir selalu konvergen, jadi kegagalan biasanya menandakan masalah data.",
            )
        ),
        problem=not ok,
        statistic=None,
        details={"iterations": fit.iterations, "max_iter": fit.max_iter, "nobs": fit.nobs},
    )


def _check_sample(fit: PLSSEMResult) -> Any:
    ms = fit.min_sample
    n = fit.nobs
    detect = ms["detectable_path"]
    small = fit.paths[fit.paths["estimate"].abs() < detect]
    if fit.bootstrapped:
        small = small[~small["significant"]]
    lst = [f"{r['from']} -> {r['to']} ({_n(r['estimate'])})" for _, r in small.iterrows()]
    ok = small.empty
    verdict: Text = (
        f"With {n} cases, paths of {_n(detect)} or larger can be detected with 80% power at the 5% level "
        f"(Kock & Hadaya, 2018: minimum n = (2.486 / path)^2). "
        + (
            "Every path in the model is either larger than that or significant."
            if ok
            else f"Smaller and not significant: {', '.join(lst)}."
        ),
        f"Dengan {n} kasus, jalur sebesar {_n(detect)} atau lebih dapat terdeteksi dengan power 80% pada taraf 5% "
        f"(Kock & Hadaya, 2018: n minimum = (2,486 / jalur)^2). "
        + (
            "Setiap jalur dalam model lebih besar dari itu atau sudah signifikan."
            if ok
            else f"Lebih kecil dan tidak signifikan: {', '.join(lst)}."
        ),
    )
    return bi_result(
        key="pls_sample_size",
        outcome="enough" if ok else "small_paths",
        test=(
            "Sample size and power (inverse square root method)",
            "Ukuran sampel dan power (metode inverse square root)",
        ),
        checks=(
            "How small a path can this sample detect reliably?",
            "Seberapa kecil jalur yang masih dapat dideteksi dengan andal oleh sampel ini?",
        ),
        verdict=verdict,
        meaning=(
            (
                f"The sample is big enough for the effects in this model. For reference, a path of 0.20 needs "
                f"{int(ms['n_min_for_0.20'])} cases and a path of 0.10 needs {int(ms['n_min_for_0.10'])}. The old "
                f"'10-times rule' ({ms['ten_times_rule']} cases here) is known to be too weak a guide.",
                f"Sampel cukup besar untuk efek-efek dalam model ini. Sebagai acuan, jalur 0,20 memerlukan "
                f"{int(ms['n_min_for_0.20'])} kasus dan jalur 0,10 memerlukan {int(ms['n_min_for_0.10'])}. 'Aturan 10 "
                f"kali' yang lama ({ms['ten_times_rule']} kasus di sini) sudah diketahui terlalu lemah sebagai pedoman.",
            )
            if ok
            else (
                "These paths are too small for this sample to detect reliably, so 'not significant' may only mean "
                f"'too few cases', not 'no effect'. A path of 0.10 needs {int(ms['n_min_for_0.10'])} cases. The old "
                f"'10-times rule' ({ms['ten_times_rule']} here) is too weak a guide (Kock & Hadaya, 2018).",
                "Jalur-jalur ini terlalu kecil untuk dideteksi dengan andal oleh sampel ini, jadi 'tidak signifikan' "
                f"bisa saja hanya berarti 'kasusnya terlalu sedikit', bukan 'tidak ada pengaruh'. Jalur 0,10 memerlukan "
                f"{int(ms['n_min_for_0.10'])} kasus. 'Aturan 10 kali' ({ms['ten_times_rule']} di sini) terlalu lemah "
                "sebagai pedoman (Kock & Hadaya, 2018).",
            )
        ),
        next_step=(
            (
                "Report the sample size with the inverse square root method.",
                "Laporkan kecukupan sampel dengan metode inverse square root.",
            )
            if ok
            else (
                "When you discuss these paths, say the study may lack power for effects this small instead of "
                "claiming there is no effect. In future, plan the sample from the smallest effect you expect.",
                "Saat membahas jalur-jalur ini, katakan bahwa penelitian mungkin kurang power untuk efek sekecil itu, "
                "alih-alih menyimpulkan tidak ada pengaruh. Ke depan, rencanakan sampel dari efek terkecil yang Anda "
                "harapkan.",
            )
        ),
        problem=False if ok else None,
        statistic=detect,
        statistic_name="smallest detectable path",
        details={**ms, "nobs": n},
    )


def _check_loadings(fit: PLSSEMResult) -> Any:
    o = fit.outer[fit.outer["mode"] == "A"]
    if o.empty:
        return None
    drop = o[o["loading"].abs() < LOADING_DROP]
    weak = o[(o["loading"].abs() >= LOADING_DROP) & (o["loading"].abs() < LOADING_OK)]
    lo = o.loc[o["loading"].abs().idxmin()]
    if not len(drop) and not len(weak):
        verdict: Text = (
            f"Every reflective indicator loads 0.708 or more (lowest: {lo['item']} on {lo['construct']}, "
            f"{_n(lo['loading'])}).",
            f"Semua indikator reflektif punya loading 0,708 atau lebih (terendah: {lo['item']} pada "
            f"{lo['construct']}, {_n(lo['loading'])}).",
        )
        meaning: Text = (
            "Each construct explains at least half of the variation of each of its items (0.708 squared is 0.50).",
            "Setiap konstruk menjelaskan sedikitnya separuh variasi tiap itemnya (0,708 kuadrat = 0,50).",
        )
        nxt: Text = ("Nothing to do.", "Tidak perlu tindakan.")
        outcome = "ok"
        problem: bool | None = False
    else:
        w = [f"{r['item']} ({r['construct']}, {_n(r['loading'])})" for _, r in weak.iterrows()]
        d = [f"{r['item']} ({r['construct']}, {_n(r['loading'])})" for _, r in drop.iterrows()]
        en, idt = [], []
        if d:
            en.append(f"{len(d)} indicator(s) load below 0.40: {', '.join(d)}.")
            idt.append(f"{len(d)} indikator punya loading di bawah 0,40: {', '.join(d)}.")
        if w:
            en.append(f"{len(w)} indicator(s) load between 0.40 and 0.708: {', '.join(w)}.")
            idt.append(f"{len(w)} indikator punya loading antara 0,40 dan 0,708: {', '.join(w)}.")
        verdict = (" ".join(en), " ".join(idt))
        meaning = (
            "A loading is the correlation of an item with its construct; squared, it is the share of the item's "
            "variation the construct explains (indicator reliability). Below 0.708 the item carries more noise "
            "than construct. Hair et al. (2022, ch. 4) suggest: always remove items below 0.40; for items between "
            "0.40 and 0.708, remove one only if that lifts the construct's AVE or composite reliability above "
            "the threshold, and only if the item is not needed for the meaning (content validity) of the construct.",
            "Loading adalah korelasi item dengan konstruknya; kuadratnya adalah porsi variasi item yang dijelaskan "
            "konstruk (indicator reliability). Di bawah 0,708 item itu lebih banyak berisi gangguan (noise) daripada "
            "konstruk. Hair dkk. (2022, bab 4) menyarankan: item di bawah 0,40 selalu dibuang; item antara 0,40 dan "
            "0,708 dibuang hanya bila itu menaikkan AVE atau composite reliability konstruk melewati batasnya, dan "
            "hanya bila item itu tidak diperlukan untuk makna konstruk (validitas isi).",
        )
        nxt = (
            "Look at the AVE and rho_C of the constructs named above. If they already pass, keep the weaker items "
            "and report them; if not, try the model without the weakest item and compare (pm.advise(fit) weighs "
            "the options).",
            "Lihat AVE dan rho_C dari konstruk di atas. Bila sudah lolos, pertahankan item yang lebih lemah dan "
            "laporkan; bila belum, coba model tanpa item terlemah lalu bandingkan (pm.advise(fit) menimbang "
            "pilihannya).",
        )
        outcome = "drop" if d else "weak"
        problem = True if d else None
        if w and not d:
            aves = fit.reliability.loc[sorted(set(weak["construct"])), "ave"]
            problem = True if (aves < AVE_OK).any() else None
    return bi_result(
        key="pls_loadings",
        outcome=outcome,
        test=("Indicator loadings (indicator reliability)", "Loading indikator (indicator reliability)"),
        checks=(
            "Does each reflective item load 0.708 or more on its construct (Hair et al., 2022)?",
            "Apakah setiap item reflektif punya loading 0,708 atau lebih pada konstruknya (Hair dkk., 2022)?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(lo["loading"]),
        statistic_name="lowest loading",
        how_to_read=(
            "0.708 or more is good; 0.40-0.708 is weak (keep or drop depending on AVE/CR and content); below 0.40 "
            "remove the item.",
            "0,708 atau lebih itu baik; 0,40-0,708 lemah (pertahankan atau buang tergantung AVE/CR dan isi); di "
            "bawah 0,40 buang itemnya.",
        ),
        details={
            "weak": weak[["construct", "item", "loading"]].to_dict("records"),
            "drop": drop[["construct", "item", "loading"]].to_dict("records"),
            "nobs": fit.nobs,
        },
    )


def _check_reliability(fit: PLSSEMResult) -> Any:
    rel = fit.reliability.loc[fit.reflective]
    if rel.empty:
        return None
    low, high = [], []
    for c, r in rel.iterrows():
        for col, name in (("alpha", "alpha"), ("rho_a", "rho_A"), ("rho_c", "rho_C")):
            v = r[col]
            if v < REL_LOW:
                low.append(f"{c} {name} = {_n(v)}")
            elif v > REL_HIGH:
                high.append(f"{c} {name} = {_n(v)}")
    lo = rel["rho_c"].idxmin()
    if not low and not high:
        verdict: Text = (
            "All reflective constructs have Cronbach's alpha, rho_A and rho_C between 0.70 and 0.95 "
            f"(lowest rho_C: {lo}, {_n(rel.loc[lo, 'rho_c'])}).",
            f"Semua konstruk reflektif punya Cronbach's alpha, rho_A dan rho_C antara 0,70 dan 0,95 (rho_C "
            f"terendah: {lo}, {_n(rel.loc[lo, 'rho_c'])}).",
        )
        meaning: Text = (
            "The items of each construct agree with each other well, without being near copies of each other.",
            "Item-item dalam tiap konstruk saling sejalan dengan baik, tanpa menjadi salinan satu sama lain.",
        )
        nxt: Text = ("Nothing to do.", "Tidak perlu tindakan.")
        problem: bool | None = False
        outcome = "ok"
    else:
        en, idt = [], []
        if low:
            en.append(f"Below 0.70: {', '.join(low)}.")
            idt.append(f"Di bawah 0,70: {', '.join(low)}.")
        if high:
            en.append(f"Above 0.95: {', '.join(high)}.")
            idt.append(f"Di atas 0,95: {', '.join(high)}.")
        verdict = (" ".join(en), " ".join(idt))
        meaning = (
            "Internal consistency reliability says how well the items of a construct agree. Cronbach's alpha is "
            "a lower bound and rho_C (composite reliability) an upper bound; rho_A (Dijkstra & Henseler, 2015) "
            "usually lies between them and is the best single estimate. Hair et al. (2022) ask for 0.70 or more "
            "(0.60-0.70 can pass in exploratory research). Above 0.95 the items are so alike that they may be "
            "the same question asked twice, which also inflates the correlation of errors.",
            "Reliabilitas konsistensi internal menunjukkan seberapa sejalan item-item suatu konstruk. Cronbach's "
            "alpha adalah batas bawah dan rho_C (composite reliability) batas atas; rho_A (Dijkstra & Henseler, "
            "2015) biasanya di antaranya dan merupakan perkiraan tunggal terbaik. Hair dkk. (2022) meminta 0,70 "
            "atau lebih (0,60-0,70 masih bisa diterima pada penelitian eksploratori). Di atas 0,95 item-itemnya "
            "terlalu mirip, seolah pertanyaan yang sama diulang.",
        )
        nxt = (
            "For low values, look for weak loadings in that construct (see the loadings check). For values above "
            "0.95, look for items with almost the same wording and consider removing one.",
            "Untuk nilai rendah, cari loading yang lemah di konstruk itu (lihat pemeriksaan loading). Untuk nilai di "
            "atas 0,95, cari item dengan kalimat hampir sama dan pertimbangkan membuang salah satunya.",
        )
        rc_low = (rel["rho_c"] < REL_LOW).any()
        problem = True if (rc_low or (rel["rho_c"] > REL_HIGH).any()) else None
        outcome = "low" if low else "high"
    return bi_result(
        key="pls_reliability",
        outcome=outcome,
        test=(
            "Internal consistency reliability (alpha, rho_A, rho_C)",
            "Reliabilitas konsistensi internal (alpha, rho_A, rho_C)",
        ),
        checks=(
            "Are Cronbach's alpha, rho_A and composite reliability between 0.70 and 0.95 for each reflective construct?",
            "Apakah Cronbach's alpha, rho_A dan composite reliability antara 0,70 dan 0,95 untuk tiap konstruk reflektif?",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(rel["rho_c"].min()),
        statistic_name="lowest rho_C",
        how_to_read=(
            "0.70-0.90 is satisfactory, 0.90-0.95 high but fine, above 0.95 too similar, below 0.70 too low.",
            "0,70-0,90 memuaskan, 0,90-0,95 tinggi tetapi wajar, di atas 0,95 terlalu mirip, di bawah 0,70 terlalu rendah.",
        ),
        details={"low": low, "high": high, "nobs": fit.nobs},
    )


def _check_ave(fit: PLSSEMResult) -> Any:
    rel = fit.reliability.loc[fit.reflective]
    if rel.empty:
        return None
    bad = rel[rel["ave"] < AVE_OK]
    lo = rel["ave"].idxmin()
    if bad.empty:
        verdict: Text = (
            f"Every reflective construct has AVE of 0.50 or more (lowest: {lo}, {_n(rel.loc[lo, 'ave'])}).",
            f"Semua konstruk reflektif punya AVE 0,50 atau lebih (terendah: {lo}, {_n(rel.loc[lo, 'ave'])}).",
        )
        nxt: Text = ("Nothing to do.", "Tidak perlu tindakan.")
    else:
        names = [f"{c} ({_n(v)})" for c, v in bad["ave"].items()]
        verdict = (
            f"AVE is below 0.50 for {', '.join(names)}.",
            f"AVE di bawah 0,50 untuk {', '.join(names)}.",
        )
        nxt = (
            "Look at the weakest loadings of these constructs. Removing an item between 0.40 and 0.708 can lift "
            "the AVE above 0.50, if the item is not needed for the meaning of the construct.",
            "Lihat loading terlemah dari konstruk-konstruk ini. Membuang item dengan loading 0,40-0,708 dapat "
            "menaikkan AVE di atas 0,50, asalkan item itu tidak diperlukan untuk makna konstruknya.",
        )
    return bi_result(
        key="pls_ave",
        outcome="ok" if bad.empty else "low",
        test=("Convergent validity (AVE)", "Validitas konvergen (AVE)"),
        checks=(
            "Does each reflective construct explain at least half of the variation of its items (AVE of 0.50 or more)?",
            "Apakah tiap konstruk reflektif menjelaskan sedikitnya separuh variasi item-itemnya (AVE 0,50 atau lebih)?",
        ),
        verdict=verdict,
        meaning=(
            "AVE (average variance extracted) is the mean of the squared loadings: the share of each item's "
            "variation that the construct explains, on average. Below 0.50 the items hold more error than "
            "construct (Fornell & Larcker, 1981; Hair et al., 2022).",
            "AVE (average variance extracted) adalah rata-rata kuadrat loading: rata-rata porsi variasi tiap item "
            "yang dijelaskan konstruk. Di bawah 0,50 item lebih banyak berisi galat daripada konstruk (Fornell & "
            "Larcker, 1981; Hair dkk., 2022).",
        ),
        next_step=nxt,
        problem=not bad.empty,
        statistic=float(rel["ave"].min()),
        statistic_name="lowest AVE",
        how_to_read=("0.50 or more passes.", "0,50 atau lebih berarti lolos."),
        details={"low": bad["ave"].to_dict(), "nobs": fit.nobs},
    )


def _htmt_max(fit: PLSSEMResult) -> tuple[float, str, str]:
    """The highest HTMT among reflective and single-item constructs, with its row and column construct."""
    refl = _reflective_like(fit)
    vals = fit.htmt.loc[refl, refl].to_numpy(dtype=float)
    i, j = np.unravel_index(int(np.nanargmax(vals)), vals.shape)
    return float(vals[i, j]), refl[i], refl[j]


def _reflective_like(fit: PLSSEMResult) -> list[str]:
    return [c for c in fit.constructs if fit.modes[c] in ("A", "single") and c not in fit.interactions]


def _check_fl(fit: PLSSEMResult) -> Any:
    refl = _reflective_like(fit)
    multi = [c for c in refl if fit.modes[c] == "A"]
    if not multi or len(refl) < 2:
        return None
    corr = fit.construct_correlations
    bad = []
    for c in multi:
        root = float(np.sqrt(fit.reliability.loc[c, "ave"]))
        for d in refl:
            if d != c and abs(corr.loc[c, d]) >= root:
                bad.append((c, d, root, float(corr.loc[c, d])))
    if not bad:
        verdict: Text = (
            "For every reflective construct the square root of its AVE is larger than its correlations with the "
            "other constructs.",
            "Untuk setiap konstruk reflektif, akar kuadrat AVE-nya lebih besar daripada korelasinya dengan konstruk lain.",
        )
    else:
        txt = [f"{c} (sqrt AVE {_n(r)}) vs {d} (r = {_n(v)})" for c, d, r, v in bad]
        verdict = (
            f"The criterion fails for {'; '.join(txt)}.",
            f"Kriteria ini gagal untuk {'; '.join(txt).replace('vs', 'dengan')}.",
        )
    return bi_result(
        key="pls_fornell_larcker",
        outcome="ok" if not bad else "violated",
        test=("Fornell-Larcker criterion", "Kriteria Fornell-Larcker"),
        checks=(
            "Does each construct share more variance with its own items than with any other construct?",
            "Apakah tiap konstruk berbagi variasi lebih banyak dengan item-itemnya sendiri daripada dengan konstruk lain?",
        ),
        verdict=verdict,
        meaning=(
            "This is the classic test of discriminant validity (that constructs are truly different). Henseler et "
            "al. (2015) showed it often misses problems, so use HTMT as the main test and report this one as a "
            "supplement.",
            "Ini uji klasik validitas diskriminan (bahwa konstruk-konstruk benar-benar berbeda). Henseler dkk. (2015) "
            "menunjukkan uji ini sering gagal menangkap masalah, jadi gunakan HTMT sebagai uji utama dan laporkan "
            "uji ini sebagai pelengkap.",
        ),
        next_step=(
            (
                "Report the table; rely on HTMT for the decision.",
                "Laporkan tabelnya; ambil keputusan berdasarkan HTMT.",
            )
            if not bad
            else (
                "Check HTMT for these pairs. If HTMT also flags them, see pm.advise(fit) for the options.",
                "Periksa HTMT untuk pasangan ini. Bila HTMT juga menandainya, lihat pilihan di pm.advise(fit).",
            )
        ),
        problem=bool(bad),
        how_to_read=(
            "Diagonal (square root of AVE) should be bigger than every number in its row and column.",
            "Angka diagonal (akar kuadrat AVE) harus lebih besar dari setiap angka di baris dan kolomnya.",
        ),
        details={"violations": [(c, d) for c, d, _, _ in bad], "nobs": fit.nobs},
    )


def _check_htmt(fit: PLSSEMResult) -> Any:
    refl = _reflective_like(fit)
    if len(refl) < 2:
        return None
    rows = []
    cons = fit.constructs
    for i, a in enumerate(cons):
        for j in range(i):
            b = cons[j]
            if a in refl and b in refl:
                v = float(fit.htmt.iloc[i, j])
                up = float("nan")
                if fit.htmt_ci is not None:
                    hit = fit.htmt_ci[(fit.htmt_ci["construct_1"] == b) & (fit.htmt_ci["construct_2"] == a)]
                    up = float(hit["upper_95"].iloc[0])
                rows.append((b, a, v, up))
    use_up = fit.htmt_ci is not None
    top = max(rows, key=lambda r: r[2])
    crit = [r for r in rows if (r[3] if use_up else r[2]) >= HTMT_LIBERAL]
    watch = [r for r in rows if r not in crit and (r[3] if use_up else r[2]) >= HTMT_STRICT]

    def fmt(r: tuple[str, str, float, float], language: str) -> str:
        if use_up:
            word = "batas atas 95%" if language == "id" else "upper 95% bound"
            return f"{r[0]}-{r[1]} ({_n(r[2])}, {word} {_n(r[3])})"
        return f"{r[0]}-{r[1]} ({_n(r[2])})"

    basis_en = "the upper bound of the one-sided 95% bootstrap interval" if use_up else "the HTMT value"
    basis_id = "batas atas interval bootstrap satu sisi 95%" if use_up else "nilai HTMT"
    if not crit and not watch:
        verdict: Text = (
            f"All HTMT values are clearly below 0.85 (judged by {basis_en}); the highest is "
            f"{fmt(top, 'en')}.",
            f"Semua nilai HTMT jelas di bawah 0,85 (dinilai dari {basis_id}); yang tertinggi {fmt(top, 'id')}.",
        )
        problem: bool | None = False
        outcome = "ok"
    else:
        en, idt = [], []
        if crit:
            en.append(f"At or above 0.90: {', '.join(fmt(r, 'en') for r in crit)}.")
            idt.append(f"Sama dengan atau di atas 0,90: {', '.join(fmt(r, 'id') for r in crit)}.")
        if watch:
            en.append(f"Between 0.85 and 0.90: {', '.join(fmt(r, 'en') for r in watch)}.")
            idt.append(f"Antara 0,85 dan 0,90: {', '.join(fmt(r, 'id') for r in watch)}.")
        verdict = (" ".join(en) + f" (judged by {basis_en}).", " ".join(idt) + f" (dinilai dari {basis_id}).")
        problem = True if crit else None
        outcome = "critical" if crit else "watch"
    return bi_result(
        key="pls_htmt",
        outcome=outcome,
        test=("Discriminant validity (HTMT)", "Validitas diskriminan (HTMT)"),
        checks=(
            "Are the constructs different enough from each other (HTMT below 0.85, or 0.90 for very similar concepts)?",
            "Apakah konstruk-konstruk cukup berbeda satu sama lain (HTMT di bawah 0,85, atau 0,90 untuk konsep yang "
            "sangat mirip)?",
        ),
        verdict=verdict,
        meaning=(
            "HTMT (heterotrait-monotrait ratio) compares how strongly items of two different constructs correlate "
            "with how strongly items of the same construct correlate. A value near 1 means the two constructs "
            "behave like one. Henseler et al. (2015) suggest 0.85 for clearly distinct concepts and 0.90 for "
            "similar ones (such as satisfaction and loyalty); Franke and Sarstedt (2019) and Hair et al. (2022) "
            "recommend judging the upper bound of the bootstrap interval rather than the value alone.",
            "HTMT (heterotrait-monotrait ratio) membandingkan seberapa kuat item dari dua konstruk berbeda saling "
            "berkorelasi dengan seberapa kuat item dari konstruk yang sama berkorelasi. Nilai mendekati 1 berarti "
            "dua konstruk itu berperilaku seperti satu. Henseler dkk. (2015) menyarankan 0,85 untuk konsep yang "
            "jelas berbeda dan 0,90 untuk konsep yang mirip (misalnya kepuasan dan loyalitas); Franke dan Sarstedt "
            "(2019) serta Hair dkk. (2022) menyarankan menilai batas atas interval bootstrap, bukan nilainya saja.",
        ),
        next_step=(
            (
                "Report the HTMT table (with its intervals when you bootstrapped).",
                "Laporkan tabel HTMT (beserta intervalnya bila Anda menjalankan bootstrap).",
            )
            if problem is False
            else (
                "Decide whether the two constructs are conceptually close (then 0.90 applies) or distinct (0.85). "
                "If the problem stays, look for items that load highly on both constructs (cross-loadings), "
                "reword or remove them, or consider merging the constructs; pm.advise(fit) weighs these options.",
                "Putuskan apakah kedua konstruk secara konsep berdekatan (berlaku 0,90) atau berbeda (0,85). Bila "
                "masalah tetap ada, cari item yang loading-nya tinggi pada kedua konstruk (cross-loading), ubah "
                "kalimatnya atau buang, atau pertimbangkan menggabungkan konstruknya; pm.advise(fit) menimbang "
                "pilihan-pilihan ini.",
            )
        ),
        problem=problem,
        statistic=float(top[2]),
        statistic_name="highest HTMT",
        how_to_read=(
            "Below 0.85 is clearly fine; 0.85-0.90 is fine only for conceptually similar constructs; 0.90 or more "
            "is a problem.",
            "Di bawah 0,85 jelas baik; 0,85-0,90 hanya baik untuk konstruk yang konsepnya mirip; 0,90 atau lebih "
            "bermasalah.",
        ),
        details={
            "critical": [(a, b) for a, b, _, _ in crit],
            "watch": [(a, b) for a, b, _, _ in watch],
            "used_upper_bound": use_up,
            "nobs": fit.nobs,
        },
    )


def _check_cross(fit: PLSSEMResult) -> Any:
    refl = _reflective_like(fit)
    multi = [c for c in refl if fit.modes[c] == "A"]
    if not multi or len(refl) < 2:
        return None
    bad = []
    cl = fit.cross_loadings
    for c in multi:
        for item in fit.items[c]:
            own = abs(cl.loc[item, c])
            for d in refl:
                if d != c and abs(cl.loc[item, d]) >= own:
                    bad.append((item, c, d, float(cl.loc[item, c]), float(cl.loc[item, d])))
    if not bad:
        verdict: Text = (
            "Every reflective item correlates more with its own construct than with any other construct.",
            "Setiap item reflektif berkorelasi lebih tinggi dengan konstruknya sendiri daripada dengan konstruk lain.",
        )
    else:
        txt = [f"{i} ({c} {_n(a)}, {d} {_n(b)})" for i, c, d, a, b in bad]
        verdict = (
            f"These items correlate as much or more with another construct: {', '.join(txt)}.",
            f"Item berikut berkorelasi sama atau lebih tinggi dengan konstruk lain: {', '.join(txt)}.",
        )
    return bi_result(
        key="pls_cross_loadings",
        outcome="ok" if not bad else "cross",
        test=("Cross-loadings", "Cross-loading"),
        checks=(
            "Does each item belong most clearly to its own construct?",
            "Apakah setiap item paling jelas menjadi milik konstruknya sendiri?",
        ),
        verdict=verdict,
        meaning=(
            "A cross-loading is the correlation of an item with another construct. An item that fits another "
            "construct as well as its own blurs the difference between the two. This check is weak on its own "
            "(Henseler et al., 2015), but it helps find which item causes an HTMT problem.",
            "Cross-loading adalah korelasi item dengan konstruk lain. Item yang sama cocoknya dengan konstruk lain "
            "mengaburkan perbedaan antara keduanya. Pemeriksaan ini lemah bila berdiri sendiri (Henseler dkk., "
            "2015), tetapi membantu menemukan item mana yang menyebabkan masalah HTMT.",
        ),
        next_step=(
            ("Nothing to do.", "Tidak perlu tindakan.")
            if not bad
            else (
                "Read the wording of these items: do they also ask about the other construct? Consider rewording or "
                "removing them, and check HTMT again.",
                "Baca kalimat item-item ini: apakah juga menanyakan konstruk lain? Pertimbangkan mengubah kalimatnya "
                "atau membuangnya, lalu periksa HTMT lagi.",
            )
        ),
        problem=bool(bad),
        details={"cross": [(i, c, d) for i, c, d, _, _ in bad], "nobs": fit.nobs},
    )


def _check_outer_vif(fit: PLSSEMResult) -> Any:
    o = fit.outer[fit.outer["mode"] == "B"]
    if o.empty:
        return None
    high = o[o["vif"] >= VIF_PROBLEM]
    mid = o[(o["vif"] >= VIF_WATCH) & (o["vif"] < VIF_PROBLEM)]
    top = o.loc[o["vif"].idxmax()]
    if high.empty and mid.empty:
        verdict: Text = (
            f"All formative indicators have VIF below {VIF_WATCH:g} (highest: {top['item']}, {_n(top['vif'], 2)}).",
            f"Semua indikator formatif punya VIF di bawah 3 (tertinggi: {top['item']}, {_n(top['vif'], 2)}).",
        )
    else:
        h = [f"{r['item']} ({r['construct']}, {_n(r['vif'], 2)})" for _, r in high.iterrows()]
        m = [f"{r['item']} ({r['construct']}, {_n(r['vif'], 2)})" for _, r in mid.iterrows()]
        en = ([f"VIF of {VIF_PROBLEM:g} or more: {', '.join(h)}."] if h else []) + (
            [f"VIF between {VIF_WATCH:g} and {VIF_PROBLEM:g}: {', '.join(m)}."] if m else []
        )
        idt = ([f"VIF 5 atau lebih: {', '.join(h)}."] if h else []) + (
            [f"VIF antara 3 dan 5: {', '.join(m)}."] if m else []
        )
        verdict = (" ".join(en), " ".join(idt))
    return bi_result(
        key="pls_outer_vif",
        outcome="ok" if high.empty and mid.empty else ("high" if not high.empty else "watch"),
        test=(
            "Collinearity of formative indicators (outer VIF)",
            "Kolinearitas indikator formatif (outer VIF)",
        ),
        checks=(
            "Do the items of a formative construct overlap so much that their weights become unstable?",
            "Apakah item-item konstruk formatif tumpang tindih begitu besar sehingga bobotnya tidak stabil?",
        ),
        verdict=verdict,
        meaning=(
            "In a formative construct each item adds its own part of the construct, and its weight comes from a "
            "regression. VIF (variance inflation factor) tells how much an item is predicted by the other items "
            "of the same construct. Hair et al. (2022) treat 5 or more as critical and 3-5 as possibly a problem: "
            "weights can then shrink, become non-significant or even flip sign.",
            "Pada konstruk formatif, tiap item menyumbang bagiannya sendiri dan bobotnya berasal dari regresi. VIF "
            "(variance inflation factor) menunjukkan seberapa besar suatu item diprediksi oleh item lain dalam "
            "konstruk yang sama. Hair dkk. (2022) menganggap 5 atau lebih kritis dan 3-5 mungkin bermasalah: bobot "
            "bisa mengecil, tidak signifikan, atau bahkan berbalik tanda.",
        ),
        next_step=(
            ("Nothing to do.", "Tidak perlu tindakan.")
            if high.empty and mid.empty
            else (
                "Read the items with high VIF: do two of them say nearly the same thing? Consider removing one, or "
                "combining them into one item, only if the construct's content stays complete.",
                "Baca item dengan VIF tinggi: apakah dua di antaranya menyatakan hal yang hampir sama? Pertimbangkan "
                "membuang salah satu atau menggabungkannya menjadi satu item, asalkan isi konstruk tetap lengkap.",
            )
        ),
        problem=True if not high.empty else (None if not mid.empty else False),
        statistic=float(top["vif"]),
        statistic_name="highest VIF",
        how_to_read=(
            "Below 3 is good; 3-5 worth a look; 5 or more critical.",
            "Di bawah 3 baik; 3-5 perlu dilihat; 5 atau lebih kritis.",
        ),
        details={"high": high["item"].tolist(), "watch": mid["item"].tolist(), "nobs": fit.nobs},
    )


def _check_formative_weights(fit: PLSSEMResult) -> Any:
    o = fit.outer[fit.outer["mode"] == "B"]
    if o.empty:
        return None
    if not fit.bootstrapped:
        return bi_result(
            key="pls_formative_weights",
            outcome="no_bootstrap",
            test=("Significance of formative weights", "Signifikansi bobot formatif"),
            checks=(
                "Does each formative item add to its construct?",
                "Apakah tiap item formatif berkontribusi pada konstruknya?",
            ),
            verdict=(
                "Not tested: the bootstrap was skipped (bootstrap=0).",
                "Tidak diuji: bootstrap dilewati (bootstrap=0).",
            ),
            meaning=(
                "Without the bootstrap there are no standard errors for the weights.",
                "Tanpa bootstrap tidak ada standard error untuk bobot.",
            ),
            next_step=("Run pm.pls_sem(..., bootstrap=5000).", "Jalankan pm.pls_sem(..., bootstrap=5000)."),
            problem=None,
            details={"nobs": fit.nobs},
        )
    ns = o[(o["weight_ci_low"] <= 0) & (o["weight_ci_high"] >= 0)]
    keep = ns[ns["loading"].abs() >= FORMATIVE_LOADING]
    weak = ns[ns["loading"].abs() < FORMATIVE_LOADING]
    pct = int(round(fit.ci * 100))
    if ns.empty:
        verdict: Text = (
            f"Every formative weight is significant (its {pct}% interval leaves out zero).",
            f"Semua bobot formatif signifikan (interval {pct}%-nya tidak memuat nol).",
        )
    else:
        en, idt = [], []
        if len(keep):
            t = [f"{r['item']} ({r['construct']}, loading {_n(r['loading'])})" for _, r in keep.iterrows()]
            en.append(f"Non-significant weight but loading of 0.50 or more: {', '.join(t)}.")
            idt.append(f"Bobot tidak signifikan tetapi loading 0,50 atau lebih: {', '.join(t)}.")
        if len(weak):
            t = [f"{r['item']} ({r['construct']}, loading {_n(r['loading'])})" for _, r in weak.iterrows()]
            en.append(f"Non-significant weight and loading below 0.50: {', '.join(t)}.")
            idt.append(f"Bobot tidak signifikan dan loading di bawah 0,50: {', '.join(t)}.")
        verdict = (" ".join(en), " ".join(idt))
    return bi_result(
        key="pls_formative_weights",
        outcome="ok" if ns.empty else ("weak" if len(weak) else "keep"),
        test=("Significance of formative weights", "Signifikansi bobot formatif"),
        checks=(
            "Does each formative item add to its construct (weight significant, or at least a loading of 0.50)?",
            "Apakah tiap item formatif berkontribusi pada konstruknya (bobot signifikan, atau setidaknya loading 0,50)?",
        ),
        verdict=verdict,
        meaning=(
            "A formative weight is an item's own (relative) contribution; its loading is its total (absolute) "
            "contribution. Hair et al. (2022, ch. 5), following Cenfetelli and Bassellier (2009), keep an item with "
            "a non-significant weight when its loading is 0.50 or more; with a loading below 0.50 and a "
            "non-significant loading too, the item may be removed, but only if theory and content allow.",
            "Bobot formatif adalah kontribusi relatif suatu item; loading-nya adalah kontribusi absolutnya. Hair dkk. "
            "(2022, bab 5), mengikuti Cenfetelli dan Bassellier (2009), mempertahankan item dengan bobot tidak "
            "signifikan bila loading-nya 0,50 atau lebih; bila loading di bawah 0,50 dan loading-nya juga tidak "
            "signifikan, item boleh dibuang, tetapi hanya bila teori dan isi konstruk mengizinkan.",
        ),
        next_step=(
            ("Report the weights with their intervals.", "Laporkan bobot beserta intervalnya.")
            if weak.empty
            else (
                "For each item with a weak loading, check whether its loading is significant (fit.outer, "
                "loading_ci_low/high) and whether the construct loses part of its meaning without it. Formative "
                "items are not interchangeable, so removing one changes what the construct is.",
                "Untuk tiap item dengan loading lemah, periksa apakah loading-nya signifikan (fit.outer, "
                "loading_ci_low/high) dan apakah konstruk kehilangan sebagian maknanya tanpa item itu. Item formatif "
                "tidak dapat saling menggantikan, jadi membuang satu item mengubah apa yang diukur konstruk.",
            )
        ),
        problem=bool(len(weak)),
        details={
            "not_significant": ns["item"].tolist(),
            "weak_loading": weak["item"].tolist(),
            "nobs": fit.nobs,
        },
    )


def _check_inner_vif(fit: PLSSEMResult) -> Any:
    v = fit.inner_vif.dropna(subset=["vif"])
    if v.empty:
        return None
    high = v[v["vif"] >= VIF_PROBLEM]
    mid = v[(v["vif"] >= VIF_WATCH) & (v["vif"] < VIF_PROBLEM)]
    top = v.loc[v["vif"].idxmax()]
    if high.empty and mid.empty:
        verdict: Text = (
            f"All predictor VIFs in the structural model are below {VIF_WATCH:g} (highest: {top['predictor']} -> "
            f"{top['outcome']}, {_n(top['vif'], 2)}).",
            f"Semua VIF prediktor dalam model struktural di bawah 3 (tertinggi: {top['predictor']} -> "
            f"{top['outcome']}, {_n(top['vif'], 2)}).",
        )
    else:
        t = [
            f"{r['predictor']} -> {r['outcome']} ({_n(r['vif'], 2)})"
            for _, r in v[v["vif"] >= VIF_WATCH].iterrows()
        ]
        verdict = (
            f"Predictors with VIF of 3 or more: {', '.join(t)}.",
            f"Prediktor dengan VIF 3 atau lebih: {', '.join(t)}.",
        )
    return bi_result(
        key="pls_inner_vif",
        outcome="ok" if high.empty and mid.empty else ("high" if len(high) else "watch"),
        test=(
            "Collinearity in the structural model (inner VIF)",
            "Kolinearitas dalam model struktural (inner VIF)",
        ),
        checks=(
            "Do the constructs that predict the same outcome overlap too much?",
            "Apakah konstruk-konstruk yang memprediksi hasil yang sama terlalu tumpang tindih?",
        ),
        verdict=verdict,
        meaning=(
            "Path coefficients are regression weights, so strongly overlapping predictors share credit and their "
            "paths become unstable. Hair et al. (2022, ch. 6) treat VIF of 5 or more as critical and 3-5 as "
            "possibly a problem.",
            "Koefisien jalur adalah bobot regresi, sehingga prediktor yang sangat tumpang tindih berbagi andil dan "
            "jalurnya menjadi tidak stabil. Hair dkk. (2022, bab 6) menganggap VIF 5 atau lebih kritis dan 3-5 "
            "mungkin bermasalah.",
        ),
        next_step=(
            ("Nothing to do.", "Tidak perlu tindakan.")
            if high.empty and mid.empty
            else (
                "Check HTMT between these predictors. If they measure nearly the same thing, consider merging them "
                "into one construct or a higher-order construct, or dropping one with a theoretical reason.",
                "Periksa HTMT antara prediktor-prediktor ini. Bila mengukur hal yang hampir sama, pertimbangkan "
                "menggabungkannya menjadi satu konstruk atau konstruk tingkat tinggi (higher-order), atau membuang "
                "salah satunya dengan alasan teoretis.",
            )
        ),
        problem=True if len(high) else (None if len(mid) else False),
        statistic=float(top["vif"]),
        statistic_name="highest VIF",
        how_to_read=(
            "Below 3 is good; 3-5 worth a look; 5 or more critical.",
            "Di bawah 3 baik; 3-5 perlu dilihat; 5 atau lebih kritis.",
        ),
        details={"nobs": fit.nobs},
    )


def _check_paths(fit: PLSSEMResult) -> Any:
    p = fit.paths
    pct = int(round(fit.ci * 100))
    if not fit.bootstrapped:
        return bi_result(
            key="pls_paths",
            outcome="no_bootstrap",
            test=("Significance of path coefficients", "Signifikansi koefisien jalur"),
            checks=("Which paths are different from zero?", "Jalur mana yang berbeda dari nol?"),
            verdict=(
                "Not tested: the bootstrap was skipped (bootstrap=0).",
                "Tidak diuji: bootstrap dilewati (bootstrap=0).",
            ),
            meaning=(
                "PLS-SEM makes no assumption about the distribution of the data, so significance comes from the "
                "bootstrap: the model is refitted on many resamples of the rows.",
                "PLS-SEM tidak mengasumsikan bentuk distribusi data, sehingga signifikansi diperoleh dari bootstrap: "
                "model diestimasi ulang pada banyak sampel ulang baris data.",
            ),
            next_step=(
                "Run pm.pls_sem(..., bootstrap=5000) before testing hypotheses.",
                "Jalankan pm.pls_sem(..., bootstrap=5000) sebelum menguji hipotesis.",
            ),
            problem=None,
            details={"nobs": fit.nobs},
        )
    sig = p[p["significant"]]
    ns = p[~p["significant"]]
    s_en = [f"{r['from']} -> {r['to']} ({_n(r['estimate'])}, {_ci_txt(r)})" for _, r in sig.iterrows()]
    n_en = [f"{r['from']} -> {r['to']} ({_n(r['estimate'])}, {_ci_txt(r)})" for _, r in ns.iterrows()]
    en = ([f"Significant at {pct}%: {', '.join(s_en)}."] if s_en else []) + (
        [f"Not significant: {', '.join(n_en)}."] if n_en else []
    )
    idt = ([f"Signifikan pada {pct}%: {', '.join(s_en)}."] if s_en else []) + (
        [f"Tidak signifikan: {', '.join(n_en)}."] if n_en else []
    )
    return bi_result(
        key="pls_paths",
        outcome="all_significant" if ns.empty else ("none_significant" if sig.empty else "some_significant"),
        test=("Significance of path coefficients", "Signifikansi koefisien jalur"),
        checks=(
            f"Which paths are different from zero ({pct}% bootstrap percentile interval, {fit.n_boot} resamples)?",
            f"Jalur mana yang berbeda dari nol (interval persentil bootstrap {pct}%, {fit.n_boot} sampel ulang)?",
        ),
        verdict=(" ".join(en), " ".join(idt)),
        meaning=(
            "A path coefficient is a standardized effect: how many standard deviations the outcome moves when the "
            "predictor moves one, holding the other predictors fixed. A path is significant when its bootstrap "
            "interval leaves out zero (Hair et al., 2022, ch. 6). A non-significant path is a finding, not an "
            "error: the data do not support that hypothesis.",
            "Koefisien jalur adalah efek terstandar: berapa simpangan baku hasil bergerak bila prediktor bergerak "
            "satu simpangan baku, dengan prediktor lain tetap. Jalur signifikan bila interval bootstrap-nya tidak "
            "memuat nol (Hair dkk., 2022, bab 6). Jalur yang tidak signifikan adalah temuan, bukan kesalahan: data "
            "tidak mendukung hipotesis itu.",
        ),
        next_step=(
            "Report each path with its coefficient, t value, p value and interval, and accept or reject each "
            "hypothesis on that basis.",
            "Laporkan setiap jalur dengan koefisien, nilai t, nilai p dan intervalnya, lalu terima atau tolak tiap "
            "hipotesis berdasarkan itu.",
        ),
        problem=False,
        how_to_read=(
            "t above 1.96 (p below 0.05) or an interval without zero means significant at 5%.",
            "t di atas 1,96 (p di bawah 0,05) atau interval yang tidak memuat nol berarti signifikan pada 5%.",
        ),
        details={
            "significant": list(zip(sig["from"], sig["to"], strict=True)),
            "not_significant": list(zip(ns["from"], ns["to"], strict=True)),
            "nobs": fit.nobs,
        },
    )


def _ci_txt(r: Any) -> str:
    return f"[{_n(r['ci_low'])}, {_n(r['ci_high'])}]"


def _r2_word(v: float) -> Text:
    if v >= 0.75:
        return ("substantial", "substansial")
    if v >= 0.50:
        return ("moderate", "moderat")
    if v >= 0.25:
        return ("weak", "lemah")
    return ("very weak", "sangat lemah")


def _check_r2(fit: PLSSEMResult) -> Any:
    r2 = fit.r2
    en = [f"{c} {_n(v)} ({_r2_word(v)[0]})" for c, v in r2["r2"].items()]
    idt = [f"{c} {_n(v)} ({_r2_word(v)[1]})" for c, v in r2["r2"].items()]
    low = r2[r2["r2"] < 0.25]
    return bi_result(
        key="pls_r2",
        outcome="ok" if low.empty else "low",
        test=("Explanatory power (R-squared)", "Daya jelas (R-squared)"),
        checks=(
            "How much of the variation of each outcome do its predictors explain?",
            "Seberapa besar variasi tiap konstruk hasil yang dijelaskan oleh prediktornya?",
        ),
        verdict=(f"R-squared: {', '.join(en)}.", f"R-squared: {', '.join(idt)}."),
        meaning=(
            "R-squared is the share of an outcome's variation explained by the constructs that point to it. Hair "
            "et al. (2011; 2022) describe 0.75, 0.50 and 0.25 as substantial, moderate and weak, but what counts "
            "as good depends on the field: in consumer behaviour 0.20 can be high.",
            "R-squared adalah porsi variasi konstruk hasil yang dijelaskan oleh konstruk yang mengarah kepadanya. "
            "Hair dkk. (2011; 2022) menyebut 0,75, 0,50 dan 0,25 sebagai substansial, moderat dan lemah, tetapi "
            "ukuran 'baik' bergantung pada bidangnya: dalam perilaku konsumen 0,20 bisa tergolong tinggi.",
        ),
        next_step=(
            (
                "Report R-squared (and adjusted R-squared) for each outcome.",
                "Laporkan R-squared (dan adjusted R-squared) untuk tiap konstruk hasil.",
            )
            if low.empty
            else (
                "Compare these values with studies on the same topic. A low R-squared is not a model error, but "
                "it may mean important drivers are missing; only add predictors that theory supports.",
                "Bandingkan nilai ini dengan penelitian sejenis. R-squared yang rendah bukan kesalahan model, tetapi "
                "bisa berarti ada pendorong penting yang belum dimasukkan; tambahkan prediktor hanya bila didukung teori.",
            )
        ),
        problem=False if low.empty else None,
        statistic=float(r2["r2"].min()),
        statistic_name="lowest R2",
        how_to_read=(
            "0.75 substantial, 0.50 moderate, 0.25 weak (Hair et al., 2011).",
            "0,75 substansial, 0,50 moderat, 0,25 lemah (Hair dkk., 2011).",
        ),
        details={"r2": r2["r2"].to_dict(), "nobs": fit.nobs},
    )


def _f2_word(v: float) -> Text:
    if v >= 0.35:
        return ("large", "besar")
    if v >= 0.15:
        return ("medium", "sedang")
    if v >= 0.02:
        return ("small", "kecil")
    return ("no effect", "tidak ada efek")


def _f2_label(fit: PLSSEMResult, r: Any) -> Text:
    """Words for an f-squared value: Cohen's for main effects, Kenny's (via Hair et al., 2022) for interactions."""
    if not np.isfinite(r["f2"]):
        return (
            "not defined for a part of an interaction term",
            "tidak terdefinisi untuk bagian dari interaction term",
        )
    if r["from"] in fit.interactions:
        return _f2_mod_word(r["f2"])
    return _f2_word(r["f2"])


def _check_f2(fit: PLSSEMResult) -> Any:
    p = fit.paths
    en = [f"{r['from']} -> {r['to']} {_n(r['f2'])} ({_f2_label(fit, r)[0]})" for _, r in p.iterrows()]
    idt = [f"{r['from']} -> {r['to']} {_n(r['f2'])} ({_f2_label(fit, r)[1]})" for _, r in p.iterrows()]
    return bi_result(
        key="pls_f2",
        outcome="info",
        test=("Effect sizes (f-squared)", "Ukuran efek (f-squared)"),
        checks=(
            "How much R-squared does each predictor add to its outcome?",
            "Seberapa besar tambahan R-squared yang diberikan tiap prediktor pada konstruk hasilnya?",
        ),
        verdict=(f"f-squared: {', '.join(en)}.", f"f-squared: {', '.join(idt)}."),
        meaning=(
            "f-squared is the drop in R-squared when one predictor is removed (and the model refitted), relative to "
            "the unexplained part. Cohen (1988) calls 0.02, 0.15 and 0.35 small, medium and large.",
            "f-squared adalah penurunan R-squared bila satu prediktor dikeluarkan (dan model diestimasi ulang), "
            "relatif terhadap bagian yang tidak terjelaskan. Cohen (1988) menyebut 0,02, 0,15 dan 0,35 sebagai "
            "kecil, sedang dan besar.",
        ),
        next_step=(
            "Report f-squared next to each path coefficient.",
            "Laporkan f-squared di samping setiap koefisien jalur.",
        ),
        problem=False,
        how_to_read=(
            "0.02 small, 0.15 medium, 0.35 large (Cohen, 1988).",
            "0,02 kecil, 0,15 sedang, 0,35 besar (Cohen, 1988).",
        ),
        details={
            "f2": {f"{a} -> {b}": v for a, b, v in zip(p["from"], p["to"], p["f2"], strict=True)},
            "nobs": fit.nobs,
        },
    )


_MED_ID = {
    "complementary (partial mediation)": "komplementer (mediasi parsial)",
    "competitive (partial mediation)": "kompetitif (mediasi parsial)",
    "indirect-only (full mediation)": "hanya tidak langsung (mediasi penuh)",
    "indirect-only (no direct path in the model)": "hanya tidak langsung (tidak ada jalur langsung dalam model)",
    "direct-only (no mediation)": "hanya langsung (tidak ada mediasi)",
    "no effect": "tidak ada efek",
    "no mediation": "tidak ada mediasi",
}


def _check_indirect(fit: PLSSEMResult) -> Any:
    ie = fit.indirect_effects
    if ie.empty or not fit.bootstrapped:
        return None
    sig = ie[ie["significant"]].copy()
    sig = sig.reindex(sig["estimate"].abs().sort_values(ascending=False).index)
    shown = sig.head(8)
    more = len(sig) - len(shown)
    n_ns = int((~ie["significant"]).sum())
    en = [f"{r['effect']} {_n(r['estimate'])} {_ci_txt(r)}: {r['mediation']}" for _, r in shown.iterrows()]
    idt = [
        f"{r['effect']} {_n(r['estimate'])} {_ci_txt(r)}: {_MED_ID[r['mediation']]}"
        for _, r in shown.iterrows()
    ]
    if en:
        v_en = f"Significant indirect effects: {'; '.join(en)}."
        v_id = f"Efek tidak langsung yang signifikan: {'; '.join(idt)}."
    else:
        v_en = "No specific indirect effect is significant."
        v_id = "Tidak ada efek tidak langsung spesifik yang signifikan."
    if more:
        v_en += f" And {more} more significant chains."
        v_id += f" Ditambah {more} rantai signifikan lainnya."
    if n_ns:
        v_en += f" {n_ns} chain(s) are not significant (all in fit.indirect_effects)."
        v_id += f" {n_ns} rantai tidak signifikan (semuanya ada di fit.indirect_effects)."
    return bi_result(
        key="pls_indirect",
        outcome="info",
        test=("Specific indirect effects (mediation)", "Efek tidak langsung spesifik (mediasi)"),
        checks=(
            "Does a construct affect an outcome through another construct (a mediator)?",
            "Apakah suatu konstruk memengaruhi hasil melalui konstruk lain (mediator)?",
        ),
        verdict=(v_en, v_id),
        meaning=(
            "An indirect effect is the product of the paths along a chain. It is significant when its bootstrap "
            "interval leaves out zero; no normal distribution is assumed, unlike the Sobel test. The type of "
            "mediation follows Zhao, Lynch and Chen (2010), as in Hair et al. (2022, ch. 7): 'complementary' and "
            "'competitive' mean the direct path is also significant (same or opposite sign), 'indirect-only' means "
            "only the indirect effect is.",
            "Efek tidak langsung adalah hasil kali jalur-jalur sepanjang suatu rantai. Efek itu signifikan bila "
            "interval bootstrap-nya tidak memuat nol; tidak ada asumsi distribusi normal, berbeda dengan uji Sobel. "
            "Jenis mediasinya mengikuti Zhao, Lynch dan Chen (2010), seperti di Hair dkk. (2022, bab 7): "
            "'komplementer' dan 'kompetitif' berarti jalur langsungnya juga signifikan (tanda sama atau berlawanan), "
            "'hanya tidak langsung' berarti hanya efek tidak langsungnya yang signifikan.",
        ),
        next_step=(
            "Report the indirect effects that match your mediation hypotheses, with their intervals and type of mediation.",
            "Laporkan efek tidak langsung yang sesuai dengan hipotesis mediasi Anda, beserta interval dan jenis mediasinya.",
        ),
        problem=False,
        details={"significant": sig["effect"].tolist(), "nobs": fit.nobs},
    )


def _check_predict(fit: PLSSEMResult) -> Any:
    pr = fit.prediction
    if pr is None:
        return None
    pw = pr.power
    en = [
        f"{c}: {_POWER_WORD[r['verdict']][0]} (PLS beats LM on {r['pls_better_rmse']} of {r['n_items']} items)"
        for c, r in pw.iterrows()
    ]
    idt = [
        f"{c}: {_POWER_WORD[r['verdict']][1]} (PLS mengungguli LM pada {r['pls_better_rmse']} dari {r['n_items']} item)"
        for c, r in pw.iterrows()
    ]
    weak = pw[pw["verdict"].isin(["low", "none", "no_relevance"])]
    cv_en = (
        "leave-one-out"
        if pr.repeats == 1 and pr.folds == fit.nobs
        else f"{pr.folds}-fold, {pr.repeats} repeats"
    )
    cv_id = (
        "leave-one-out"
        if pr.repeats == 1 and pr.folds == fit.nobs
        else f"{pr.folds} fold, {pr.repeats} pengulangan"
    )
    skewed = pr.metrics[pr.metrics["error_skew"].abs() > 1].index.tolist()
    skew_en = (
        f" The prediction errors of {', '.join(skewed)} are skewed; compare MAE for these items (see fit.prediction.metrics)."
        if skewed
        else ""
    )
    skew_id = (
        f" Galat prediksi {', '.join(skewed)} menceng; bandingkan MAE untuk item ini (lihat fit.prediction.metrics)."
        if skewed
        else ""
    )
    return bi_result(
        key="pls_predict",
        outcome="ok" if weak.empty else "weak",
        test=("Predictive power (PLSpredict)", "Daya prediksi (PLSpredict)"),
        checks=(
            f"Does the model predict new cases better than simple benchmarks ({cv_en}, technique {pr.technique})?",
            f"Apakah model memprediksi kasus baru lebih baik daripada pembanding sederhana ({cv_id}, teknik {pr.technique})?",
        ),
        verdict=("; ".join(en) + "." + skew_en, "; ".join(idt) + "." + skew_id),
        meaning=(
            "R-squared shows how well the model explains the data it was fitted on; PLSpredict shows how well it "
            "predicts cases it has not seen. Q2_predict above 0 means PLS beats the plain average of the training "
            "data. Shmueli et al. (2019) then compare the prediction error (RMSE, or MAE when errors are very "
            "skewed) with a linear regression of the same items: PLS better on all items means high predictive "
            "power, on most medium, on a minority low, on none no predictive power.",
            "R-squared menunjukkan seberapa baik model menjelaskan data yang dipakai untuk mengestimasinya; "
            "PLSpredict menunjukkan seberapa baik model memprediksi kasus yang belum pernah dilihatnya. Q2_predict "
            "di atas 0 berarti PLS lebih baik daripada rata-rata data latih. Shmueli dkk. (2019) lalu membandingkan "
            "galat prediksi (RMSE, atau MAE bila galatnya sangat menceng) dengan regresi linear atas item yang "
            "sama: PLS lebih baik pada semua item berarti daya prediksi tinggi, pada sebagian besar sedang, pada "
            "sebagian kecil rendah, dan pada tidak satu pun berarti tidak ada daya prediksi.",
        ),
        next_step=(
            (
                "Report Q2_predict and the RMSE comparison for your key outcome construct.",
                "Laporkan Q2_predict dan perbandingan RMSE untuk konstruk hasil utama Anda.",
            )
            if weak.empty
            else (
                "Report it honestly: a model can explain well and still predict poorly. Focus on the key outcome "
                "construct of your study when you discuss predictive power.",
                "Laporkan apa adanya: model bisa menjelaskan dengan baik tetapi tetap lemah dalam memprediksi. "
                "Fokuskan pembahasan daya prediksi pada konstruk hasil utama penelitian Anda.",
            )
        ),
        problem=False if weak.empty else None,
        statistic=float(pw["min_q2_predict"].min()),
        statistic_name="lowest Q2_predict",
        how_to_read=(
            "Q2_predict above 0 is needed; then fewer RMSE wins for PLS than for LM means weaker predictive power.",
            "Q2_predict harus di atas 0; setelah itu, makin sedikit item dengan RMSE PLS lebih kecil dari LM, makin "
            "lemah daya prediksinya.",
        ),
        details={"power": pw["verdict"].to_dict(), "nobs": fit.nobs},
    )


def _check_hoc(fit: PLSSEMResult) -> Any:
    fs = fit.first_stage
    if fs is None:
        return None
    locs = [loc for v in fit.hoc.values() for loc in v]
    o = fs.outer[fs.outer["construct"].isin(locs)]
    refl = [c for c in locs if fs.modes[c] == "A"]
    rel = fs.reliability.loc[refl] if refl else fs.reliability.iloc[0:0]
    o_a = o[o["mode"] == "A"]
    drop = o_a[o_a["loading"].abs() < LOADING_DROP]["item"].tolist()
    weak = o_a[(o_a["loading"].abs() >= LOADING_DROP) & (o_a["loading"].abs() < LOADING_OK)]["item"].tolist()
    low_ave = rel[rel["ave"] < AVE_OK].index.tolist()
    bad_rc = rel[(rel["rho_c"] < REL_LOW) | (rel["rho_c"] > REL_HIGH)].index.tolist()
    o_b = o[o["mode"] == "B"]
    vif_hi = o_b[o_b["vif"] >= VIF_PROBLEM]["item"].tolist()
    vif_mid = o_b[(o_b["vif"] >= VIF_WATCH) & (o_b["vif"] < VIF_PROBLEM)]["item"].tolist()
    en: list[str] = []
    idt: list[str] = []
    if drop:
        en.append(f"loadings below 0.40: {', '.join(drop)}")
        idt.append(f"loading di bawah 0,40: {', '.join(drop)}")
    if weak:
        en.append(f"loadings between 0.40 and 0.708: {', '.join(weak)}")
        idt.append(f"loading antara 0,40 dan 0,708: {', '.join(weak)}")
    if low_ave:
        en.append(f"AVE below 0.50: {', '.join(low_ave)}")
        idt.append(f"AVE di bawah 0,50: {', '.join(low_ave)}")
    if bad_rc:
        en.append(f"rho_C outside 0.70-0.95: {', '.join(bad_rc)}")
        idt.append(f"rho_C di luar 0,70-0,95: {', '.join(bad_rc)}")
    if vif_hi or vif_mid:
        en.append(f"formative VIF of 3 or more: {', '.join(vif_hi + vif_mid)}")
        idt.append(f"VIF formatif 3 atau lebih: {', '.join(vif_hi + vif_mid)}")
    hocs_en = "; ".join(f"{h} = {' + '.join(v)}" for h, v in fit.hoc.items())
    if not en:
        verdict: Text = (
            f"The lower-order constructs ({', '.join(locs)}) are measured well in the first stage.",
            f"Konstruk tingkat rendah ({', '.join(locs)}) terukur dengan baik pada tahap pertama.",
        )
    else:
        verdict = (
            "In the first stage, the lower-order constructs show " + "; ".join(en) + ".",
            "Pada tahap pertama, konstruk tingkat rendah menunjukkan " + "; ".join(idt) + ".",
        )
    serious = bool(drop or low_ave or bad_rc or vif_hi)
    return bi_result(
        key="pls_hoc_first_stage",
        outcome="ok" if not en else ("problem" if serious else "watch"),
        test=(
            "Lower-order constructs of the higher-order model",
            "Konstruk tingkat rendah dari model tingkat tinggi",
        ),
        checks=(
            f"Are the lower-order constructs measured well ({hocs_en})?",
            f"Apakah konstruk tingkat rendah terukur dengan baik ({hocs_en})?",
        ),
        verdict=verdict,
        meaning=(
            "A higher-order construct is built from the scores of its lower-order constructs (the disjoint "
            "two-stage approach). The first stage estimates the model with the lower-order constructs in place of "
            "the higher-order one; their measurement is judged there with the usual rules (loadings, reliability, "
            "AVE or VIF), and the higher-order construct itself in the second stage (Sarstedt et al., 2019).",
            "Konstruk tingkat tinggi dibentuk dari skor konstruk tingkat rendahnya (pendekatan dua tahap terpisah, "
            "disjoint two-stage). Tahap pertama mengestimasi model dengan konstruk tingkat rendah menggantikan "
            "konstruk tingkat tinggi; pengukurannya dinilai di sana dengan aturan biasa (loading, reliabilitas, AVE "
            "atau VIF), dan konstruk tingkat tinggi itu sendiri dinilai pada tahap kedua (Sarstedt dkk., "
            "2019).",
        ),
        next_step=(
            (
                "Report the first-stage measurement (fit.first_stage) with the second-stage results.",
                "Laporkan hasil pengukuran tahap pertama (fit.first_stage) bersama hasil tahap kedua.",
            )
            if not en
            else (
                "Look at fit.first_stage (print it for the full reading) and fix the lower-order measurement first, "
                "as you would for any construct.",
                "Lihat fit.first_stage (cetak untuk pembacaan lengkap) dan perbaiki pengukuran tingkat rendah lebih "
                "dulu, seperti untuk konstruk lain.",
            )
        ),
        problem=True if serious else (None if en else False),
        details={"lower_order": locs, "nobs": fit.nobs},
    )


def _check_moderation(fit: PLSSEMResult) -> Any:
    if not fit.interactions:
        return None
    pct = int(round(fit.ci * 100))
    en: list[str] = []
    idt: list[str] = []
    for name, (iv, mod) in fit.interactions.items():
        for _, r in fit.paths[fit.paths["from"] == name].iterrows():
            y = r["to"]
            ss = fit.simple_slopes
            g = ss[(ss["interaction"] == name) & (ss["outcome"] == y)].set_index("moderator_sd")["slope"]
            sig_en = sig_id = ""
            if fit.bootstrapped:
                sig_en = f", {pct}% CI {_ci_txt(r)}, " + (
                    "significant" if r["significant"] else "not significant"
                )
                sig_id = f", IK {pct}% {_ci_txt(r)}, " + (
                    "signifikan" if r["significant"] else "tidak signifikan"
                )
            word = _f2_mod_word(r["f2"])
            en.append(
                f"{name} -> {y}: {_n(r['estimate'])}{sig_en}; f-squared {_n(r['f2'])} ({word[0]}). The effect of {iv} on "
                f"{y} is {_n(g.loc[-1.0])} when {mod} is 1 SD below its mean, {_n(g.loc[0.0])} at the mean and "
                f"{_n(g.loc[1.0])} at 1 SD above"
            )
            idt.append(
                f"{name} -> {y}: {_n(r['estimate'])}{sig_id}; f-squared {_n(r['f2'])} ({word[1]}). Pengaruh {iv} terhadap "
                f"{y} adalah {_n(g.loc[-1.0])} bila {mod} 1 SD di bawah rata-ratanya, {_n(g.loc[0.0])} pada rata-rata, "
                f"dan {_n(g.loc[1.0])} pada 1 SD di atasnya"
            )
    return bi_result(
        key="pls_moderation",
        outcome="info" if fit.bootstrapped else "no_bootstrap",
        test=("Moderation (interaction terms)", "Moderasi (interaction term)"),
        checks=(
            "Does a moderator change the strength of an effect?",
            "Apakah moderator mengubah kekuatan suatu pengaruh?",
        ),
        verdict=("; ".join(en) + ".", "; ".join(idt) + "."),
        meaning=(
            "An interaction term is the product of the scores of the predictor and the moderator from a first "
            "model without it (the two-stage approach, recommended by Hair et al., 2022, ch. 7). Its path says how "
            "much the effect of the predictor changes when the moderator rises by one standard deviation; the simple "
            "slopes show the effect at low, average and high values of the moderator. Interaction effects are "
            "usually small: Hair et al. (2022), following Kenny, use 0.005, 0.01 and 0.025 as small, medium and "
            "large f-squared.",
            "Interaction term adalah hasil kali skor prediktor dan moderator dari model pertama tanpa interaksi "
            "(pendekatan dua tahap, yang disarankan Hair dkk., 2022, bab 7). Jalurnya menunjukkan seberapa besar "
            "pengaruh prediktor berubah bila moderator naik satu simpangan baku; simple slope menunjukkan pengaruh itu "
            "pada nilai moderator yang rendah, rata-rata dan tinggi. Efek interaksi biasanya kecil: Hair dkk. (2022), "
            "mengikuti Kenny, memakai 0,005, 0,01 dan 0,025 sebagai f-squared kecil, sedang dan besar.",
        ),
        next_step=(
            (
                "Report the interaction path with its interval and f-squared, and show the simple slopes "
                "(fit.plot('slopes')) to describe how the moderator changes the effect.",
                "Laporkan jalur interaksi beserta interval dan f-squared-nya, dan tampilkan simple slope "
                "(fit.plot('slopes')) untuk menjelaskan bagaimana moderator mengubah pengaruhnya.",
            )
            if fit.bootstrapped
            else (
                "Run pm.pls_sem(..., bootstrap=5000) to test whether the interaction is significant.",
                "Jalankan pm.pls_sem(..., bootstrap=5000) untuk menguji apakah interaksinya signifikan.",
            )
        ),
        problem=False if fit.bootstrapped else None,
        details={"interactions": dict(fit.interactions), "nobs": fit.nobs},
    )


def _f2_mod_word(v: float) -> Text:
    if not np.isfinite(v):
        return ("not defined", "tidak terdefinisi")
    if v >= 0.025:
        return ("large for an interaction", "besar untuk interaksi")
    if v >= 0.01:
        return ("medium for an interaction", "sedang untuk interaksi")
    if v >= 0.005:
        return ("small for an interaction", "kecil untuk interaksi")
    return ("very small", "sangat kecil")


def _checks(fit: PLSSEMResult) -> list[Any]:
    out = [
        _check_convergence(fit),
        _check_sample(fit),
        _check_loadings(fit),
        _check_reliability(fit),
        _check_ave(fit),
        _check_htmt(fit),
        _check_fl(fit),
        _check_cross(fit),
        _check_outer_vif(fit),
        _check_formative_weights(fit),
        _check_inner_vif(fit),
        _check_paths(fit),
        _check_r2(fit),
        _check_f2(fit),
        _check_indirect(fit),
        _check_predict(fit),
        _check_hoc(fit),
        _check_moderation(fit),
    ]
    return [r for r in out if r is not None]


# ---------------------------------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------------------------------

_ABOUT: Text = (
    "PLS-SEM (partial least squares structural equation modelling) builds a score for each construct from its "
    "questionnaire items, checks that the items measure their construct well (the measurement or 'outer' "
    "model), and then estimates how the constructs affect each other (the structural or 'inner' model). It "
    "needs no normal distribution, works with modest samples and is the standard approach of Hair et al. (2022).",
    "PLS-SEM (partial least squares structural equation modelling) membentuk skor tiap konstruk dari item-item "
    "kuesionernya, memeriksa apakah item-item itu mengukur konstruknya dengan baik (model pengukuran atau "
    "'outer model'), lalu mengestimasi bagaimana konstruk saling memengaruhi (model struktural atau 'inner "
    "model'). Metode ini tidak memerlukan distribusi normal, cocok untuk sampel yang tidak terlalu besar, dan "
    "merupakan pendekatan baku Hair dkk. (2022).",
)


def _sections(fit: PLSSEMResult) -> list[Section]:
    secs: list[Section] = []
    scheme_word = {
        "path": ("path", "path"),
        "centroid": ("centroid", "centroid"),
        "factor": ("factor", "factor"),
    }[fit.weighting]
    lines: list[Text | Msg] = [
        (
            f"{fit.nobs} respondents, {len(fit.constructs)} constructs and {len(fit.structural)} paths; "
            f"{scheme_word[0]} weighting; the algorithm "
            + (f"converged in {fit.iterations} iterations." if fit.converged else "did NOT converge."),
            f"{fit.nobs} responden, {len(fit.constructs)} konstruk dan {len(fit.structural)} jalur; pembobotan "
            f"{scheme_word[1]}; algoritma "
            + (f"konvergen dalam {fit.iterations} iterasi." if fit.converged else "TIDAK konvergen."),
        )
    ]
    n_miss = int(fit.missing_counts.sum())
    if n_miss:
        top = fit.missing_counts[fit.missing_counts > 0]
        lst = ", ".join(f"{i} ({int(k)})" for i, k in top.items())
        if fit.missing == "mean":
            lines.append(
                (
                    f"{n_miss} missing answers were replaced by the item mean: {lst}.",
                    f"{n_miss} jawaban kosong diganti dengan rata-rata itemnya: {lst}.",
                )
            )
        else:
            lines.append(
                (
                    f"{fit.n_dropped} rows with missing answers were dropped ({lst}).",
                    f"{fit.n_dropped} baris dengan jawaban kosong dibuang ({lst}).",
                )
            )
    if fit.unused_constructs:
        lines.append(
            (
                f"Not in any path, so left out: {', '.join(fit.unused_constructs)}.",
                f"Tidak ada di jalur mana pun, jadi tidak diikutkan: {', '.join(fit.unused_constructs)}.",
            )
        )
    for name, (iv, mod) in fit.interactions.items():
        lines.append(
            (
                f"{name} is the interaction of {iv} and {mod} (two-stage approach): its path shows how {mod} changes "
                f"the effect of {iv}. Its single item is the product of the two first-stage scores, so its loading "
                "equals the standard deviation of that product, as in seminr.",
                f"{name} adalah interaksi {iv} dan {mod} (pendekatan dua tahap): jalurnya menunjukkan bagaimana {mod} "
                f"mengubah pengaruh {iv}. Item tunggalnya adalah hasil kali kedua skor tahap pertama, sehingga "
                "loading-nya sama dengan simpangan baku hasil kali itu, seperti di seminr.",
            )
        )
    for h, v in fit.hoc.items():
        lines.append(
            (
                f"{h} is a higher-order construct built from {' and '.join(v)}: their first-stage scores are its "
                "items (disjoint two-stage approach; first stage in fit.first_stage).",
                f"{h} adalah konstruk tingkat tinggi yang dibentuk dari {' dan '.join(v)}: skor tahap pertama "
                "keduanya menjadi itemnya (pendekatan dua tahap terpisah; tahap pertama ada di fit.first_stage).",
            )
        )
    if fit.bootstrapped:
        seed = "" if fit.seed is None else f" (seed {fit.seed})"
        fail = ""
        fail_id = ""
        if fit.n_boot_failed:
            fail = f"; {fit.n_boot_failed} resamples could not be estimated and were dropped"
            fail_id = f"; {fit.n_boot_failed} sampel ulang tidak dapat diestimasi dan dibuang"
        lines.append(
            (
                f"Significance from {fit.n_boot} bootstrap resamples{seed}{fail}; intervals are {int(round(fit.ci * 100))}% percentile intervals.",
                f"Signifikansi dari {fit.n_boot} sampel ulang bootstrap{seed}{fail_id}; interval yang dipakai adalah "
                f"interval persentil {int(round(fit.ci * 100))}%.",
            )
        )
    else:
        lines.append(
            (
                "The bootstrap was skipped (bootstrap=0), so no p-values or intervals are shown.",
                "Bootstrap dilewati (bootstrap=0), jadi tidak ada nilai p atau interval.",
            )
        )
    model = pd.DataFrame(
        {
            "mode": [fit.modes[c] for c in fit.constructs],
            "items": [", ".join(fit.items[c]) for c in fit.constructs],
        },
        index=fit.constructs,
    )
    secs.append(
        Section(("The data and the model", "Data dan model"), lines, model, {"mode": "mode", "items": "item"})
    )

    refl = fit.outer[fit.outer["mode"].isin(["A", "single"])]
    if fit.reflective:
        o = fit.outer[fit.outer["mode"] == "A"]
        lo = o.loc[o["loading"].abs().idxmin()]
        rel = fit.reliability.loc[fit.reflective]
        lines = [
            (
                "A loading is the correlation of an item with its construct; 0.708 or more means the construct "
                "explains at least half of the item (Hair et al., 2022).",
                "Loading adalah korelasi item dengan konstruknya; 0,708 atau lebih berarti konstruk menjelaskan "
                "sedikitnya separuh item tersebut (Hair dkk., 2022).",
            ),
            (
                f"The weakest reflective item is {lo['item']} ({lo['construct']}) with a loading of {_n(lo['loading'])}.",
                f"Item reflektif terlemah adalah {lo['item']} ({lo['construct']}) dengan loading {_n(lo['loading'])}.",
            ),
            (
                f"Composite reliability (rho_C) runs from {_n(rel['rho_c'].min())} to {_n(rel['rho_c'].max())} and AVE "
                f"from {_n(rel['ave'].min())} to {_n(rel['ave'].max())}; rho_C should be 0.70-0.95 and AVE 0.50 or more.",
                f"Composite reliability (rho_C) berkisar {_n(rel['rho_c'].min())} sampai {_n(rel['rho_c'].max())} dan AVE "
                f"{_n(rel['ave'].min())} sampai {_n(rel['ave'].max())}; rho_C sebaiknya 0,70-0,95 dan AVE 0,50 atau lebih.",
            ),
        ]
        tab = refl[["construct", "item", "loading", "indicator_reliability"]].set_index("item")
        secs.append(
            Section(
                (
                    "Reflective measurement: how well each construct is measured",
                    "Pengukuran reflektif: seberapa baik tiap konstruk terukur",
                ),
                lines,
                tab,
                {"construct": "konstruk", "indicator_reliability": "reliabilitas_indikator"},
            )
        )
        rtab = fit.reliability.drop(columns=["mode"]).rename_axis(None)
        secs.append(
            Section(
                ("Reliability and convergent validity", "Reliabilitas dan validitas konvergen"),
                [
                    (
                        "Cronbach's alpha (lower bound), rho_A (best single estimate) and rho_C (upper bound) show how "
                        "well the items of a construct agree; AVE (average variance extracted) is the mean squared "
                        "loading. Single-item constructs show 1 and formative constructs n/a, because these measures "
                        "do not apply to them.",
                        "Cronbach's alpha (batas bawah), rho_A (perkiraan tunggal terbaik) dan rho_C (batas atas) "
                        "menunjukkan seberapa sejalan item suatu konstruk; AVE (average variance extracted) adalah "
                        "rata-rata kuadrat loading. Konstruk item tunggal bernilai 1 dan konstruk formatif n/a, karena "
                        "ukuran ini tidak berlaku bagi keduanya.",
                    )
                ],
                rtab,
                {"n_items": "jumlah_item"},
            )
        )
    refl_like = _reflective_like(fit)
    if len(refl_like) >= 2:
        sub = fit.htmt.loc[refl_like, refl_like]
        hval, hrow, hcol = _htmt_max(fit)
        lines = [
            (
                "Discriminant validity means the constructs are really different from each other. HTMT below 0.85 "
                "(0.90 for very similar concepts) passes (Henseler et al., 2015).",
                "Validitas diskriminan berarti konstruk-konstruk benar-benar berbeda satu sama lain. HTMT di bawah "
                "0,85 (0,90 untuk konsep yang sangat mirip) berarti lolos (Henseler dkk., 2015).",
            ),
            (
                f"The highest HTMT is between {hcol} and {hrow}: {_n(hval)}.",
                f"HTMT tertinggi antara {hcol} dan {hrow}: {_n(hval)}.",
            ),
        ]
        if len(refl_like) < len(fit.constructs):
            lines.append(
                (
                    "HTMT and the Fornell-Larcker criterion are meant for reflective constructs, so formative "
                    "constructs are left out of these tables (Hair et al., 2022); every pair is in fit.htmt.",
                    "HTMT dan kriteria Fornell-Larcker ditujukan untuk konstruk reflektif, jadi konstruk formatif tidak "
                    "dimasukkan dalam tabel ini (Hair dkk., 2022); semua pasangan ada di fit.htmt.",
                )
            )
        secs.append(Section(("Discriminant validity (HTMT)", "Validitas diskriminan (HTMT)"), lines, sub))
        if fit.htmt_ci is not None:
            secs.append(
                Section(
                    ("HTMT bootstrap intervals", "Interval bootstrap HTMT"),
                    [
                        (
                            "upper_95 is the one-sided 95% upper bound; it should stay below 0.90 (or 0.85).",
                            "upper_95 adalah batas atas satu sisi 95%; sebaiknya tetap di bawah 0,90 (atau 0,85).",
                        )
                    ],
                    fit.htmt_ci[
                        fit.htmt_ci["construct_1"].isin(refl_like)
                        & fit.htmt_ci["construct_2"].isin(refl_like)
                    ].set_index(["construct_1", "construct_2"]),
                )
            )
        secs.append(
            Section(
                ("Fornell-Larcker criterion", "Kriteria Fornell-Larcker"),
                [
                    (
                        "Diagonal: square root of AVE; below it: correlations between constructs. Each diagonal value "
                        "should be larger than the numbers in its row and column.",
                        "Diagonal: akar kuadrat AVE; di bawahnya: korelasi antar-konstruk. Setiap nilai diagonal harus "
                        "lebih besar dari angka di baris dan kolomnya.",
                    )
                ],
                fit.fornell_larcker.loc[refl_like, refl_like],
            )
        )
    if fit.formative:
        o = fit.outer[fit.outer["mode"] == "B"]
        cols = ["construct", "item", "weight", "loading", "vif"]
        if fit.bootstrapped:
            cols += ["weight_t", "weight_p", "weight_ci_low", "weight_ci_high"]
        secs.append(
            Section(
                (
                    "Formative measurement: what each item adds to its construct",
                    "Pengukuran formatif: kontribusi tiap item pada konstruknya",
                ),
                [
                    (
                        "A formative item's weight is its own contribution to the construct and its loading its total "
                        "contribution. VIF below 3 means the items do not overlap too much (Hair et al., 2022).",
                        "Bobot (weight) item formatif adalah kontribusinya sendiri pada konstruk dan loading-nya "
                        "kontribusi totalnya. VIF di bawah 3 berarti item-itemnya tidak terlalu tumpang tindih (Hair "
                        "dkk., 2022).",
                    )
                ],
                o[cols].set_index("item"),
                {"construct": "konstruk", "weight": "bobot"},
            )
        )
    p = fit.paths
    cols = ["from", "to", "estimate"]
    if fit.bootstrapped:
        cols += ["se", "t", "p", "ci_low", "ci_high"]
    cols += ["f2"]
    lines = []
    strongest = p.loc[p["estimate"].abs().idxmax()]
    lines.append(
        (
            f"The strongest path is {strongest['from']} -> {strongest['to']} ({_n(strongest['estimate'])}).",
            f"Jalur terkuat adalah {strongest['from']} -> {strongest['to']} ({_n(strongest['estimate'])}).",
        )
    )
    if fit.bootstrapped:
        pct = int(round(fit.ci * 100))
        for _, r in p.iterrows():
            stats_txt = f"t = {_n(r['t'], 2)}, {p_phrase(r['p'])}, {pct}% CI {_ci_txt(r)}"
            stats_id = f"t = {_n(r['t'], 2)}, {p_phrase(r['p'])}, IK {pct}% {_ci_txt(r)}"
            if r["significant"]:
                lines.append(
                    (
                        f"{r['from']} -> {r['to']}: {_n(r['estimate'])} ({stats_txt}), significant; f-squared "
                        f"{_n(r['f2'])} ({_f2_label(fit, r)[0]}).",
                        f"{r['from']} -> {r['to']}: {_n(r['estimate'])} ({stats_id}), signifikan; f-squared "
                        f"{_n(r['f2'])} ({_f2_label(fit, r)[1]}).",
                    )
                )
            else:
                lines.append(
                    (
                        f"{r['from']} -> {r['to']}: {_n(r['estimate'])} ({stats_txt}), not significant: the interval "
                        "includes zero.",
                        f"{r['from']} -> {r['to']}: {_n(r['estimate'])} ({stats_id}), tidak signifikan: intervalnya "
                        "memuat nol.",
                    )
                )
            if bool(r["significant"]) != bool(r["p"] < 1 - fit.ci):
                lines.append(
                    (
                        f"For {r['from']} -> {r['to']} the interval and the p-value disagree slightly: a borderline "
                        "result. Hair et al. (2022) advise going by the bootstrap interval.",
                        f"Untuk {r['from']} -> {r['to']}, interval dan nilai p sedikit berbeda kesimpulan: hasilnya di "
                        "ambang batas. Hair dkk. (2022) menyarankan berpegang pada interval bootstrap.",
                    )
                )
    secs.append(
        Section(
            (
                "Structural model: how the constructs affect each other",
                "Model struktural: bagaimana konstruk saling memengaruhi",
            ),
            lines,
            p[cols].set_index(["from", "to"]),
            {"estimate": "koefisien"},
        )
    )
    r2lines: list[Text | Msg] = [
        (
            f"{c}: R-squared {_n(v)} ({_r2_word(v)[0]}), so its predictors explain {v * 100:.0f}% of its variation.",
            f"{c}: R-squared {_n(v)} ({_r2_word(v)[1]}), jadi prediktornya menjelaskan {v * 100:.0f}% variasinya.",
        )
        for c, v in fit.r2["r2"].items()
    ]
    secs.append(
        Section(
            ("Explanatory power (R-squared)", "Daya jelas (R-squared)"),
            r2lines,
            fit.r2[["r2", "adj_r2", "aic", "bic"]].rename_axis(None),
        )
    )
    v = fit.inner_vif.dropna(subset=["vif"])
    if not v.empty:
        secs.append(
            Section(
                ("Collinearity of predictors (inner VIF)", "Kolinearitas prediktor (inner VIF)"),
                [("Below 3 is good, 5 or more is critical.", "Di bawah 3 baik, 5 atau lebih kritis.")],
                v.set_index(["outcome", "predictor"]),
                {"vif": "vif"},
            )
        )
    if not fit.indirect_effects.empty:
        cols = ["effect", "estimate"]
        if fit.bootstrapped:
            cols += ["se", "ci_low", "ci_high", "mediation"]
        secs.append(
            Section(
                ("Indirect effects (mediation)", "Efek tidak langsung (mediasi)"),
                [
                    (
                        "An indirect effect is the product of the paths along a chain; the total effect adds the "
                        "direct path (see fit.total_effects).",
                        "Efek tidak langsung adalah hasil kali jalur-jalur sepanjang rantai; efek total menambahkan "
                        "jalur langsungnya (lihat fit.total_effects).",
                    )
                ],
                fit.indirect_effects[cols].set_index("effect"),
                {"estimate": "koefisien", "mediation": "mediasi"},
            )
        )
    if fit.interactions:
        cols = ["interaction", "outcome", "moderator_sd", "slope"]
        if fit.bootstrapped:
            cols += ["ci_low", "ci_high"]
        secs.append(
            Section(
                ("Moderation: simple slopes", "Moderasi: simple slope"),
                [
                    (
                        "The effect of the predictor on the outcome when the moderator is 1 SD below its mean (-1), at "
                        "its mean (0) and 1 SD above (+1): slope = predictor path + interaction path x level.",
                        "Pengaruh prediktor terhadap hasil bila moderator 1 SD di bawah rata-ratanya (-1), pada "
                        "rata-rata (0) dan 1 SD di atasnya (+1): slope = jalur prediktor + jalur interaksi x tingkat.",
                    )
                ],
                fit.simple_slopes[cols].set_index(["interaction", "outcome"]),
                {"moderator_sd": "sd_moderator"},
            )
        )
    if fit.first_stage is not None:
        fs = fit.first_stage
        locs = [loc for v in fit.hoc.values() for loc in v]
        secs.append(
            Section(
                ("First stage: the lower-order constructs", "Tahap pertama: konstruk tingkat rendah"),
                [
                    (
                        "Loadings (or weights) and reliability of the lower-order constructs, from the first-stage "
                        "model (print fit.first_stage for its full reading).",
                        "Loading (atau bobot) dan reliabilitas konstruk tingkat rendah, dari model tahap pertama "
                        "(cetak fit.first_stage untuk pembacaan lengkapnya).",
                    )
                ],
                fs.reliability.loc[locs].drop(columns=["mode"]).rename_axis(None),
                {"n_items": "jumlah_item"},
            )
        )
    if fit.prediction is not None:
        pr = fit.prediction
        plines: list[Text | Msg] = [
            (
                "Out-of-sample prediction of each outcome item: Q2_predict above 0 beats the training mean; "
                "rmse_pls below rmse_lm beats a linear regression (Shmueli et al., 2019).",
                "Prediksi di luar sampel untuk tiap item hasil: Q2_predict di atas 0 mengungguli rata-rata data "
                "latih; rmse_pls di bawah rmse_lm mengungguli regresi linear (Shmueli dkk., 2019).",
            )
        ]
        for c, r in pr.power.iterrows():
            plines.append((f"{c}: {_POWER_WORD[r['verdict']][0]}.", f"{c}: {_POWER_WORD[r['verdict']][1]}."))
        secs.append(
            Section(
                ("Predictive power (PLSpredict)", "Daya prediksi (PLSpredict)"),
                plines,
                pr.metrics[["construct", "q2_predict", "rmse_pls", "rmse_lm", "mae_pls", "mae_lm"]],
                {"construct": "konstruk"},
            )
        )
    return secs


def _build_report(fit: PLSSEMResult, checks: bool = True) -> MethodReport:
    tables = dict(fit.tables)
    tables.pop("scores", None)
    return MethodReport(
        title="Checks for PLS-SEM",
        title_id="Pemeriksaan PLS-SEM",
        results=_checks(fit) if checks else [],
        notes=[],
        method=(
            "PLS-SEM (partial least squares structural equation modelling)",
            "PLS-SEM (partial least squares structural equation modelling)",
        ),
        about=_ABOUT,
        sections=_sections(fit),
        tables=tables,
        fitted=fit,
    )


def _write_up(fit: PLSSEMResult, language: str) -> str:
    pct = int(round(fit.ci * 100))
    scheme = fit.weighting
    refl = fit.reliability.loc[fit.reflective] if fit.reflective else None
    if language == "id":
        parts = [
            f"Model dianalisis dengan PLS-SEM (skema pembobotan {scheme}) pada {fit.nobs} responden; "
            f"algoritma {'konvergen dalam ' + str(fit.iterations) + ' iterasi' if fit.converged else 'tidak konvergen'}."
        ]
        if fit.bootstrapped:
            parts.append(
                f"Signifikansi diuji dengan bootstrap {fit.n_boot} sampel ulang dan interval persentil {pct}%."
            )
        if refl is not None and len(refl):
            o = fit.outer[fit.outer["mode"] == "A"]
            parts.append(
                f"Loading indikator reflektif berkisar {_n(o['loading'].min())}-{_n(o['loading'].max())}, composite "
                f"reliability (rho_C) {_n(refl['rho_c'].min())}-{_n(refl['rho_c'].max())}, rho_A "
                f"{_n(refl['rho_a'].min())}-{_n(refl['rho_a'].max())}, dan AVE {_n(refl['ave'].min())}-{_n(refl['ave'].max())}."
            )
        if len(_reflective_like(fit)) >= 2:
            parts.append(f"Nilai HTMT tertinggi adalah {_n(_htmt_max(fit)[0])} (Henseler dkk., 2015).")
        ob = fit.outer[fit.outer["mode"] == "B"]
        if len(ob):
            parts.append(
                f"VIF indikator formatif berkisar {_n(ob['vif'].min(), 2)}-{_n(ob['vif'].max(), 2)}."
            )
            if fit.bootstrapped:
                sig = int(((ob["weight_ci_low"] > 0) | (ob["weight_ci_high"] < 0)).sum())
                parts.append(f"{sig} dari {len(ob)} bobot formatif signifikan.")
        r2 = ", ".join(f"{c} = {_n(v)}" for c, v in fit.r2["r2"].items())
        parts.append(f"R-squared: {r2}.")
        if fit.bootstrapped:
            for _, r in fit.paths.iterrows():
                status = "signifikan" if r["significant"] else "tidak signifikan"
                parts.append(
                    f"Jalur {r['from']} -> {r['to']}: beta = {_n(r['estimate'])}, t = {_n(r['t'], 2)}, {p_phrase(r['p'])}, "
                    f"IK {pct}% [{_n(r['ci_low'])}, {_n(r['ci_high'])}], f2 = {_n(r['f2'])} ({status})."
                )
        else:
            for _, r in fit.paths.iterrows():
                parts.append(
                    f"Jalur {r['from']} -> {r['to']}: beta = {_n(r['estimate'])}, f2 = {_n(r['f2'])}."
                )
        return " ".join(parts)
    parts = [
        f"The model was estimated with PLS-SEM ({scheme} weighting scheme) on {fit.nobs} respondents; the algorithm "
        f"{'converged in ' + str(fit.iterations) + ' iterations' if fit.converged else 'did not converge'}."
    ]
    if fit.bootstrapped:
        parts.append(
            f"Significance was assessed with {fit.n_boot} bootstrap resamples and {pct}% percentile intervals."
        )
    if refl is not None and len(refl):
        o = fit.outer[fit.outer["mode"] == "A"]
        parts.append(
            f"Reflective indicator loadings ranged from {_n(o['loading'].min())} to {_n(o['loading'].max())}, composite "
            f"reliability (rho_C) from {_n(refl['rho_c'].min())} to {_n(refl['rho_c'].max())}, rho_A from "
            f"{_n(refl['rho_a'].min())} to {_n(refl['rho_a'].max())}, and AVE from {_n(refl['ave'].min())} to {_n(refl['ave'].max())}."
        )
    if len(_reflective_like(fit)) >= 2:
        parts.append(f"The highest HTMT was {_n(_htmt_max(fit)[0])} (Henseler et al., 2015).")
    ob = fit.outer[fit.outer["mode"] == "B"]
    if len(ob):
        parts.append(
            f"Formative indicator VIFs ranged from {_n(ob['vif'].min(), 2)} to {_n(ob['vif'].max(), 2)}."
        )
        if fit.bootstrapped:
            sig = int(((ob["weight_ci_low"] > 0) | (ob["weight_ci_high"] < 0)).sum())
            parts.append(f"{sig} of {len(ob)} formative weights were significant.")
    r2 = ", ".join(f"{c} = {_n(v)}" for c, v in fit.r2["r2"].items())
    parts.append(f"R-squared: {r2}.")
    if fit.bootstrapped:
        for _, r in fit.paths.iterrows():
            status = "significant" if r["significant"] else "not significant"
            parts.append(
                f"{r['from']} -> {r['to']}: beta = {_n(r['estimate'])}, t = {_n(r['t'], 2)}, {p_phrase(r['p'])}, "
                f"{pct}% CI [{_n(r['ci_low'])}, {_n(r['ci_high'])}], f2 = {_n(r['f2'])} ({status})."
            )
    else:
        for _, r in fit.paths.iterrows():
            parts.append(f"{r['from']} -> {r['to']}: beta = {_n(r['estimate'])}, f2 = {_n(r['f2'])}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------


def _plot(fit: PLSSEMResult, kind: str, ax: Any, figsize: tuple[float, float] | None) -> Any:
    kinds = ("paths", "loadings", "weights", "htmt", "slopes")
    if kind not in kinds:
        raise ValueError(f"kind must be one of {', '.join(kinds)} or diagram, not {kind!r}.")
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('plot() needs matplotlib: pip install "plainmetrics[plots]"') from err
    language = _config.check_language(_config.language)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (8, 0.45 * 10 + 1.5))
    else:
        fig = ax.figure
    if kind == "paths":
        p = fit.paths
        labels = [f"{a} -> {b}" for a, b in zip(p["from"], p["to"], strict=True)]
        y = np.arange(len(p))[::-1]
        ax.barh(y, p["estimate"], color="#4C78A8", alpha=0.85)
        if fit.bootstrapped:
            # A percentile interval need not contain the estimate, so draw the interval itself, not +/- bars.
            ax.hlines(y, p["ci_low"], p["ci_high"], color="black", lw=1.2)
            ax.plot(p["ci_low"], y, "|", p["ci_high"], y, "|", color="black", ms=8)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(
            pick(
                ("Path coefficient (with bootstrap interval)", "Koefisien jalur (dengan interval bootstrap)"),
                language,
            )
        )
        ax.set_title(pick(("Path coefficients", "Koefisien jalur"), language))
    elif kind in ("loadings", "weights"):
        modes = ["A", "single"] if kind == "loadings" else ["B"]
        o = fit.outer[fit.outer["mode"].isin(modes) & ~fit.outer["construct"].isin(list(fit.interactions))]
        if o.empty:
            o = fit.outer
        col = "loading" if kind == "loadings" else "weight"
        y = np.arange(len(o))[::-1]
        ax.barh(
            y,
            o[col],
            color=["#E45756" if abs(v) < LOADING_OK and kind == "loadings" else "#54A24B" for v in o[col]],
        )
        if fit.bootstrapped:
            ax.hlines(y, o[f"{col}_ci_low"], o[f"{col}_ci_high"], color="black", lw=1.0)
            ax.plot(o[f"{col}_ci_low"], y, "|", o[f"{col}_ci_high"], y, "|", color="black", ms=6)
        if kind == "loadings":
            ax.axvline(LOADING_OK, color="black", ls="--", lw=1)
            ax.axvline(LOADING_DROP, color="grey", ls=":", lw=1)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{i} ({c})" for i, c in zip(o["item"], o["construct"], strict=True)])
        ax.set_title(
            pick(
                (
                    ("Outer loadings (0.708 and 0.40 lines)", "Loading luar (garis 0,708 dan 0,40)")
                    if kind == "loadings"
                    else ("Outer weights of formative items", "Bobot luar item formatif")
                ),
                language,
            )
        )
    elif kind == "slopes":
        ss = fit.simple_slopes
        if ss.empty:
            raise ValueError(
                "There is no interaction term in this model, so there are no simple slopes to plot."
            )
        xs = np.array([-2.0, 2.0])
        styles = {-1.0: ":", 0.0: "-", 1.0: "--"}
        for (name, y), g in ss.groupby(["interaction", "outcome"], sort=False):
            for _, r in g.iterrows():
                lab = (
                    f"{r['moderator']} {r['moderator_sd']:+.0f} SD"
                    if r["moderator_sd"]
                    else f"{r['moderator']} mean"
                )
                ax.plot(xs, r["slope"] * xs, styles[float(r["moderator_sd"])], label=f"{lab} ({name} -> {y})")
        first = ss.iloc[0]
        ax.set_xlabel(
            pick((f"{first['predictor']} (standardized)", f"{first['predictor']} (terstandar)"), language)
        )
        ax.set_ylabel(
            pick((f"{first['outcome']} (standardized)", f"{first['outcome']} (terstandar)"), language)
        )
        ax.axhline(0, color="grey", lw=0.5)
        ax.legend(fontsize=8)
        ax.set_title(pick(("Simple slopes (moderation)", "Simple slope (moderasi)"), language))
    else:
        h = fit.htmt.loc[_reflective_like(fit), _reflective_like(fit)]
        vals = h.to_numpy(dtype=float)
        im = ax.imshow(np.where(np.isnan(vals), np.nan, vals), cmap="Reds", vmin=0, vmax=1)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{vals[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if vals[i, j] >= HTMT_STRICT else "black",
                    )
        ax.set_xticks(range(len(h.columns)))
        ax.set_xticklabels(h.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(h.index)))
        ax.set_yticklabels(h.index)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(
            pick(("HTMT (problem from 0.85 / 0.90)", "HTMT (bermasalah mulai 0,85 / 0,90)"), language)
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------
# Advice: the dilemmas of PLS-SEM
# ---------------------------------------------------------------------------------------------------


def _advise(results: list[Any], ctx: Any) -> Decision | None:
    from ._advice_core import Msg as M
    from .advisor import _opt, _status

    by = {r.key: r for r in results}
    status = _status(results)
    if status is None or not any(r.problem is not False for r in results):
        return None

    def bad(key: str) -> bool:
        r = by.get(key)
        return r is not None and r.problem is not False

    links: list[Msg] = []
    for key, msg in (
        (
            "pls_convergence",
            M(
                "The PLS algorithm did not converge; fix that first.",
                "Algoritma PLS tidak konvergen; perbaiki itu lebih dulu.",
            ),
        ),
        (
            "pls_inner_vif",
            M(
                "Predictors in the structural model overlap (inner VIF); see that check.",
                "Prediktor dalam model struktural tumpang tindih (inner VIF); lihat pemeriksaan itu.",
            ),
        ),
        (
            "pls_r2",
            M(
                "Some R-squared values are weak; compare them with studies on the same topic.",
                "Beberapa R-squared lemah; bandingkan dengan penelitian sejenis.",
            ),
        ),
        (
            "pls_sample_size",
            M(
                "Some small paths may be non-significant only because of the sample size.",
                "Beberapa jalur kecil mungkin tidak signifikan hanya karena ukuran sampel.",
            ),
        ),
        (
            "pls_hoc_first_stage",
            M(
                "The lower-order constructs of a higher-order construct need attention (see fit.first_stage).",
                "Konstruk tingkat rendah dari konstruk tingkat tinggi perlu diperhatikan (lihat fit.first_stage).",
            ),
        ),
        (
            "pls_predict",
            M(
                "Predictive power (PLSpredict) is low for some constructs.",
                "Daya prediksi (PLSpredict) rendah untuk beberapa konstruk.",
            ),
        ),
    ):
        if bad(key):
            links.append(msg)

    disc = bad("pls_htmt") or (bad("pls_fornell_larcker") and bad("pls_cross_loadings"))
    meas_serious = any(by[k].problem is True for k in ("pls_loadings", "pls_ave") if k in by)
    if disc and meas_serious:
        links.append(
            M(
                "Discriminant validity (HTMT) is also flagged. Weak items lower the correlations within a construct "
                "and so raise HTMT: fix the weak items first, then look at HTMT again.",
                "Validitas diskriminan (HTMT) juga ditandai. Item yang lemah menurunkan korelasi di dalam konstruk "
                "sehingga menaikkan HTMT: perbaiki item yang lemah lebih dulu, lalu lihat HTMT lagi.",
            )
        )
    if disc and not meas_serious:
        if bad("pls_loadings"):
            links.append(
                M(
                    "Some items load between 0.40 and 0.708; since AVE passes, they can stay (Hair et al., 2022).",
                    "Beberapa item ber-loading antara 0,40 dan 0,708; karena AVE lolos, item itu boleh dipertahankan "
                    "(Hair dkk., 2022).",
                )
            )
        r = by.get("pls_htmt")
        pairs = [] if r is None else list(r.details.get("critical", [])) or list(r.details.get("watch", []))
        pair_txt = ", ".join(f"{a}-{b}" for a, b in pairs) or "-"
        cross = by.get("pls_cross_loadings")
        items = sorted({i for i, _, _ in cross.details.get("cross", [])}) if cross is not None else []
        item_txt = ", ".join(items) if items else ""
        options = [
            _opt(
                "A",
                (
                    "Keep both constructs, using the 0.90 threshold",
                    "Pertahankan kedua konstruk dengan batas 0,90",
                ),
                (
                    "the two constructs are conceptually very close (such as satisfaction and loyalty) and HTMT is below 0.90.",
                    "kedua konstruk secara konsep sangat dekat (misalnya kepuasan dan loyalitas) dan HTMT di bawah 0,90.",
                ),
                ("Your model stays as planned.", "Model Anda tetap sesuai rencana."),
                (
                    "Reviewers may ask why you used the liberal threshold; you must argue it from theory.",
                    "Penguji bisa menanyakan mengapa Anda memakai batas yang longgar; Anda harus beralasan dari teori.",
                ),
                writeup=(
                    "Because the constructs are conceptually similar, the HTMT threshold of 0.90 was applied (Henseler et al., 2015).",
                    "Karena konstruk-konstruknya secara konsep mirip, digunakan batas HTMT 0,90 (Henseler dkk., 2015).",
                ),
            ),
            _opt(
                "B",
                (
                    "Remove or reword the items that load on both constructs",
                    "Buang atau ubah item yang memuat kedua konstruk",
                ),
                (
                    (
                        f"one or two items cross-load (here: {item_txt}) and the constructs keep their meaning without them.",
                        f"satu atau dua item ber-cross-loading (di sini: {item_txt}) dan konstruk tetap bermakna tanpanya.",
                    )
                    if item_txt
                    else (
                        "an item has a high correlation with the other construct too (see fit.cross_loadings) and the "
                        "constructs keep their meaning without it.",
                        "suatu item juga berkorelasi tinggi dengan konstruk lain (lihat fit.cross_loadings) dan konstruk "
                        "tetap bermakna tanpanya.",
                    )
                ),
                (
                    "Sharper constructs and usually a lower HTMT.",
                    "Konstruk lebih tajam dan biasanya HTMT lebih rendah.",
                ),
                (
                    "Fewer items per construct; check AVE and reliability again after removing them.",
                    "Item per konstruk berkurang; periksa lagi AVE dan reliabilitas setelah membuangnya.",
                ),
                code="pm.pls_sem(df, measurement_without_that_item, structural, seed=1)",
                writeup=(
                    "Items that loaded highly on another construct were removed to establish discriminant validity.",
                    "Item yang loading-nya tinggi pada konstruk lain dibuang untuk memenuhi validitas diskriminan.",
                ),
            ),
            _opt(
                "C",
                ("Merge the two constructs into one", "Gabungkan kedua konstruk menjadi satu"),
                (
                    f"respondents clearly do not tell the constructs apart (flagged pairs: {pair_txt}) and theory allows one broader construct.",
                    f"responden jelas tidak membedakan kedua konstruk (pasangan yang ditandai: {pair_txt}) dan teori mengizinkan satu konstruk yang lebih luas.",
                ),
                (
                    "An honest model that fits what the respondents perceived.",
                    "Model yang jujur sesuai persepsi responden.",
                ),
                (
                    "You lose a hypothesis that separated the two constructs.",
                    "Anda kehilangan hipotesis yang memisahkan kedua konstruk.",
                ),
                writeup=(
                    "Because HTMT showed that respondents did not distinguish the two constructs, they were merged.",
                    "Karena HTMT menunjukkan responden tidak membedakan kedua konstruk, keduanya digabungkan.",
                ),
            ),
        ]
        return Decision(
            issue="pls_sem",
            status=status,
            results=results,
            options=options,
            recommended=None,
            situation_msg=M(
                "Two or more constructs are not clearly different from each other (discriminant validity: {pairs}).",
                "Dua konstruk atau lebih tidak jelas berbeda satu sama lain (validitas diskriminan: {pairs}).",
                pairs=pair_txt,
            ),
            why_msg=M(
                "Whether 0.85 or 0.90 applies, and whether merging makes sense, depends on how close the concepts are "
                "in theory, which the data cannot tell (Henseler et al., 2015; Hair et al., 2022).",
                "Apakah berlaku 0,85 atau 0,90, dan apakah penggabungan masuk akal, bergantung pada kedekatan konsep "
                "secara teori, yang tidak bisa dijawab data (Henseler dkk., 2015; Hair dkk., 2022).",
            ),
            next_msg=M(
                "Read the item wordings of the two constructs side by side, then pick A, B or C and rerun pm.pls_sem.",
                "Baca kalimat item kedua konstruk berdampingan, lalu pilih A, B atau C dan jalankan ulang pm.pls_sem.",
            ),
            sources=["henseler_htmt2015", "franke_sarstedt2019", "hair_pls2022"],
            links=links,
            title_msg=M("PLS-SEM: discriminant validity", "PLS-SEM: validitas diskriminan"),
        )

    rel = by.get("pls_reliability")
    if rel is not None and rel.problem is not False and rel.outcome == "high":
        links.append(
            M(
                "Some reliability values are above 0.95: look for items with nearly the same wording.",
                "Beberapa nilai reliabilitas di atas 0,95: cari item dengan kalimat yang hampir sama.",
            )
        )
    rel_low = rel is not None and rel.problem is not False and rel.outcome == "low"
    if bad("pls_loadings") or bad("pls_ave") or rel_low:
        r = by.get("pls_loadings")
        weak = [] if r is None else list(r.details.get("drop", [])) + list(r.details.get("weak", []))
        weak = sorted(weak, key=lambda d: abs(d["loading"]))
        item = weak[0]["item"] if weak else "-"
        cons = weak[0]["construct"] if weak else "-"
        lam = _n(weak[0]["loading"]) if weak else "-"
        ave_bad = bad("pls_ave")
        must_drop = bool(r is not None and r.details.get("drop"))
        options = [
            _opt(
                "A",
                ("Keep the weak item", "Pertahankan item yang lemah"),
                (
                    "the construct's AVE and composite reliability already pass and the item covers part of the meaning that no other item covers.",
                    "AVE dan composite reliability konstruk sudah lolos dan item itu mencakup bagian makna yang tidak dicakup item lain.",
                ),
                (
                    "Full content validity; the construct is measured as designed.",
                    "Validitas isi utuh; konstruk diukur sesuai rancangan.",
                ),
                ("A slightly lower AVE and reliability.", "AVE dan reliabilitas sedikit lebih rendah."),
                writeup=(
                    "Items with loadings between 0.40 and 0.708 were retained because the construct's AVE and composite reliability exceeded the thresholds (Hair et al., 2022).",
                    "Item dengan loading antara 0,40 dan 0,708 dipertahankan karena AVE dan composite reliability konstruknya melampaui batas (Hair dkk., 2022).",
                ),
            ),
            _opt(
                "B",
                (f"Remove {item} and refit", f"Buang {item} lalu estimasi ulang"),
                (
                    f"the loading is below 0.40, or removing the item lifts the AVE of {cons} above 0.50 (or rho_C above 0.70), and the other items still cover the construct.",
                    f"loading di bawah 0,40, atau membuang item itu menaikkan AVE {cons} di atas 0,50 (atau rho_C di atas 0,70), dan item lain masih mencakup konstruknya.",
                ),
                (
                    "Convergent validity and reliability are met.",
                    "Validitas konvergen dan reliabilitas terpenuhi.",
                ),
                (
                    "Part of the construct's meaning may be lost; report the removed item.",
                    "Sebagian makna konstruk bisa hilang; laporkan item yang dibuang.",
                ),
                code="pm.pls_sem(df, measurement_without_that_item, structural, seed=1)",
                writeup=(
                    f"Item {item} (loading {lam}) was removed because it lowered the convergent validity of {cons} (Hair et al., 2022).",
                    f"Item {item} (loading {lam}) dibuang karena menurunkan validitas konvergen {cons} (Hair dkk., 2022).",
                ),
            ),
            _opt(
                "C",
                ("Treat the construct as formative", "Perlakukan konstruk sebagai formatif"),
                (
                    "the items are not interchangeable causes but different parts that together form the construct (for example, items on price, service and location forming 'store image').",
                    "item-itemnya bukan cerminan yang dapat saling menggantikan, melainkan bagian berbeda yang bersama-sama membentuk konstruk (misalnya harga, layanan dan lokasi membentuk 'citra toko').",
                ),
                (
                    "A specification that matches the construct's nature.",
                    "Spesifikasi yang sesuai sifat konstruknya.",
                ),
                (
                    "Only valid when theory says so; formative constructs are judged by weights and VIF, not AVE.",
                    "Hanya sahih bila teori menyatakannya; konstruk formatif dinilai dari bobot dan VIF, bukan AVE.",
                ),
                code="'Construct <~ item1 + item2 + item3'",
            ),
        ]
        rec = "B" if (must_drop or ave_bad) else "A"
        return Decision(
            issue="pls_sem",
            status=status,
            results=results,
            options=options,
            recommended=rec,
            situation_msg=M(
                "A reflective item is weak (lowest: {item} on {cons}, loading {lam}).",
                "Ada item reflektif yang lemah (terendah: {item} pada {cons}, loading {lam}).",
                item=item,
                cons=cons,
                lam=lam,
            ),
            why_msg=(
                M(
                    "The construct does not reach AVE 0.50 (or the loading is below 0.40), so Hair et al. (2022) advise removing the weakest item and checking the gain.",
                    "Konstruk belum mencapai AVE 0,50 (atau loading di bawah 0,40), jadi Hair dkk. (2022) menyarankan membuang item terlemah dan memeriksa peningkatannya.",
                )
                if rec == "B"
                else M(
                    "AVE and composite reliability already pass, so Hair et al. (2022) advise keeping items between 0.40 and 0.708 for content validity.",
                    "AVE dan composite reliability sudah lolos, jadi Hair dkk. (2022) menyarankan mempertahankan item antara 0,40 dan 0,708 demi validitas isi.",
                )
            ),
            next_msg=M(
                "Refit without the item, compare AVE, rho_C and HTMT, and keep the version you can defend from theory.",
                "Estimasi ulang tanpa item itu, bandingkan AVE, rho_C dan HTMT, lalu pilih versi yang dapat Anda pertahankan secara teori.",
            ),
            sources=["hair_pls2022", "hair_risher2019", "fornell_larcker1981"],
            links=links,
            title_msg=M("PLS-SEM: weak indicators", "PLS-SEM: indikator lemah"),
        )

    if bad("pls_outer_vif") or bad("pls_formative_weights"):
        options = [
            _opt(
                "A",
                ("Keep all formative items", "Pertahankan semua item formatif"),
                (
                    "each item covers a different part of the construct; weights may be non-significant but loadings are 0.50 or more.",
                    "tiap item mencakup bagian berbeda dari konstruk; bobot boleh tidak signifikan asalkan loading 0,50 atau lebih.",
                ),
                ("The construct keeps its full meaning.", "Konstruk tetap utuh maknanya."),
                ("Some weights stay hard to interpret.", "Sebagian bobot tetap sulit ditafsirkan."),
            ),
            _opt(
                "B",
                ("Remove or merge overlapping items", "Buang atau gabungkan item yang tumpang tindih"),
                (
                    "two items say nearly the same thing (VIF of 5 or more), or an item has a non-significant weight and a loading below 0.50.",
                    "dua item menyatakan hal yang hampir sama (VIF 5 atau lebih), atau suatu item punya bobot tidak signifikan dan loading di bawah 0,50.",
                ),
                ("Stable, interpretable weights.", "Bobot yang stabil dan dapat ditafsirkan."),
                (
                    "Removing a formative item changes what the construct means (Cenfetelli & Bassellier, 2009).",
                    "Membuang item formatif mengubah makna konstruk (Cenfetelli & Bassellier, 2009).",
                ),
            ),
            _opt(
                "C",
                ("Build a higher-order construct", "Bentuk konstruk tingkat tinggi (higher-order)"),
                (
                    "the overlapping items belong to sub-dimensions of the construct.",
                    "item-item yang tumpang tindih termasuk sub-dimensi dari konstruk.",
                ),
                ("Collinearity is handled by the structure.", "Kolinearitas ditangani lewat strukturnya."),
                (
                    "A more complex model (estimate the sub-dimensions first, then use their scores).",
                    "Model lebih rumit (estimasi sub-dimensi lebih dulu, lalu gunakan skornya).",
                ),
            ),
        ]
        return Decision(
            issue="pls_sem",
            status=status,
            results=results,
            options=options,
            recommended=None,
            situation_msg=M(
                "Formative items overlap (outer VIF) or add little to their construct (weights).",
                "Item formatif tumpang tindih (outer VIF) atau sedikit berkontribusi pada konstruknya (bobot).",
            ),
            why_msg=M(
                "Formative items are not interchangeable, so the choice depends on the construct's content, which the data cannot judge (Hair et al., 2022, ch. 5).",
                "Item formatif tidak dapat saling menggantikan, jadi pilihannya bergantung pada isi konstruk, yang tidak bisa dinilai data (Hair dkk., 2022, bab 5).",
            ),
            next_msg=M(
                "Check each flagged item's wording and its loading (fit.outer), then decide with theory.",
                "Periksa kalimat dan loading tiap item yang ditandai (fit.outer), lalu putuskan berdasarkan teori.",
            ),
            sources=["hair_pls2022", "cenfetelli2009"],
            links=links,
            title_msg=M("PLS-SEM: formative measurement", "PLS-SEM: pengukuran formatif"),
        )

    options = [
        _opt(
            "A",
            ("Report the model as it is", "Laporkan model apa adanya"),
            (
                "the measurement model passes and the remaining flags are about effect sizes, power or prediction.",
                "model pengukuran lolos dan tanda yang tersisa hanya soal ukuran efek, power atau prediksi.",
            ),
            (
                "An honest report of what the data show.",
                "Laporan yang jujur tentang apa yang ditunjukkan data.",
            ),
            ("Weak R-squared or small paths remain.", "R-squared lemah atau jalur kecil tetap ada."),
        ),
        _opt(
            "B",
            ("Add a predictor that theory supports", "Tambahkan prediktor yang didukung teori"),
            (
                "an important driver from the literature is missing from the model.",
                "ada pendorong penting dari literatur yang belum ada di model.",
            ),
            ("Higher explanatory power.", "Daya jelas lebih tinggi."),
            (
                "Needs data you may not have; never add predictors only to raise R-squared.",
                "Memerlukan data yang mungkin tidak Anda punya; jangan menambah prediktor hanya demi menaikkan R-squared.",
            ),
        ),
    ]
    return Decision(
        issue="pls_sem",
        status=status,
        results=results,
        options=options,
        recommended="A",
        situation_msg=M(
            "The measurement model passes; the flags are about the structural model (R-squared, collinearity, power or prediction).",
            "Model pengukuran lolos; tanda yang ada menyangkut model struktural (R-squared, kolinearitas, power atau prediksi).",
        ),
        why_msg=M(
            "Weak explanatory power, small effects and modest predictive power are findings, not errors; the "
            "measurement model is sound, so the results can be reported as they are (Hair et al., 2022, ch. 6).",
            "Daya jelas yang lemah, efek yang kecil dan daya prediksi yang sedang adalah temuan, bukan kesalahan; "
            "model pengukurannya baik, jadi hasilnya dapat dilaporkan apa adanya (Hair dkk., 2022, bab 6).",
        ),
        next_msg=M(
            "Report R-squared, f-squared and the paths with their intervals, and discuss the limits.",
            "Laporkan R-squared, f-squared dan jalur beserta intervalnya, lalu bahas keterbatasannya.",
        ),
        sources=["hair_pls2022", "hair_silver2011", "kock_hadaya2018", "shmueli2019"],
        links=links,
        title_msg=M("PLS-SEM: structural model", "PLS-SEM: model struktural"),
    )


register_advice("pls_sem", KEYS, _advise)
