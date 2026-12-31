"""Multilevel (mixed, hierarchical linear) models, explained in plain language.

Data often come in groups: students in schools, repeated measurements within
people, employees in firms. Rows from the same group tend to be alike, so an
ordinary regression, which treats every row as independent, gives p-values
that look stronger than they are. A multilevel model gives each group its own
starting point (a *random intercept*) and, when asked, its own slope (a
*random slope*), and says how much of the variation lies between groups and
how much within them.

>>> import plainmetrics as pm
>>> df = pm.datasets.load("sleepstudy")
>>> fit = pm.multilevel("Reaction ~ Days", df, groups="Subject", re_formula="~ Days")
>>> print(fit)  # doctest: +SKIP

The model is estimated by statsmodels ``MixedLM``. On top, plainmetrics adds
what R users get from lme4, lmerTest and performance: Satterthwaite degrees of
freedom and p-values, confidence intervals for the variances, the intraclass
correlation (ICC) and design effect, marginal and conditional R squared,
variance explained at each level, group effects (BLUPs) with their
uncertainty, likelihood-ratio tests between models with the boundary
correction for variances, checks with plain verdicts, and plots.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _multilevel_stats as S
from ._advice_core import CITE, ISSUES, SOURCES, Decision, Msg
from ._methods_core import MethodReport, Section, Text, bi_result, pick, register_advice
from ._result import Result, format_number, p_phrase

__all__ = [
    "MultilevelResult",
    "ICCResult",
    "MultilevelComparison",
    "multilevel",
    "from_statsmodels",
    "compare_multilevel",
    "icc",
    "group_center",
]

FAMILY = "multilevel"

# ---------------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------------

_SOURCES: dict[str, tuple[str, str]] = {
    "snijders_bosker": (
        "Snijders, T. A. B., & Bosker, R. J. (2012). Multilevel Analysis: An Introduction to Basic and "
        "Advanced Multilevel Modeling (2nd ed.). Sage.",
        "Snijders & Bosker, 2012",
    ),
    "raudenbush_bryk": (
        "Raudenbush, S. W., & Bryk, A. S. (2002). Hierarchical Linear Models: Applications and Data Analysis "
        "Methods (2nd ed.). Sage.",
        "Raudenbush & Bryk, 2002",
    ),
    "nakagawa_schielzeth": (
        "Nakagawa, S., & Schielzeth, H. (2013). A general and simple method for obtaining R2 from generalized "
        "linear mixed-effects models. Methods in Ecology and Evolution, 4(2), 133-142.",
        "Nakagawa & Schielzeth, 2013",
    ),
    "nakagawa_2017": (
        "Nakagawa, S., Johnson, P. C. D., & Schielzeth, H. (2017). The coefficient of determination R2 and "
        "intra-class correlation coefficient from generalized linear mixed-effects models revisited and "
        "expanded. Journal of the Royal Society Interface, 14(134), 20170213.",
        "Nakagawa et al., 2017",
    ),
    "self_liang": (
        "Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and "
        "likelihood ratio tests under nonstandard conditions. Journal of the American Statistical "
        "Association, 82(398), 605-610.",
        "Self & Liang, 1987",
    ),
    "stram_lee": (
        "Stram, D. O., & Lee, J. W. (1994). Variance components testing in the longitudinal mixed effects "
        "model. Biometrics, 50(4), 1171-1177.",
        "Stram & Lee, 1994",
    ),
    "maas_hox": (
        "Maas, C. J. M., & Hox, J. J. (2005). Sufficient sample sizes for multilevel modeling. Methodology, "
        "1(3), 86-92.",
        "Maas & Hox, 2005",
    ),
    "maas_hox_2004": (
        "Maas, C. J. M., & Hox, J. J. (2004). Robustness issues in multilevel regression analysis. "
        "Statistica Neerlandica, 58(2), 127-137.",
        "Maas & Hox, 2004",
    ),
    "mcneish_stapleton": (
        "McNeish, D. M., & Stapleton, L. M. (2016). The effect of small sample size on two-level model "
        "estimates: A review and illustration. Educational Psychology Review, 28(2), 295-314.",
        "McNeish & Stapleton, 2016",
    ),
    "muthen_satorra": (
        "Muthén, B. O., & Satorra, A. (1995). Complex sample data in structural equation modeling. "
        "Sociological Methodology, 25, 267-316.",
        "Muthén & Satorra, 1995",
    ),
    "kish": ("Kish, L. (1965). Survey Sampling. Wiley.", "Kish, 1965"),
    "enders_tofighi": (
        "Enders, C. K., & Tofighi, D. (2007). Centering predictor variables in cross-sectional multilevel "
        "models: A new look at an old issue. Psychological Methods, 12(2), 121-138.",
        "Enders & Tofighi, 2007",
    ),
    "kuznetsova": (
        "Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B. (2017). lmerTest package: Tests in linear "
        "mixed effects models. Journal of Statistical Software, 82(13), 1-26.",
        "Kuznetsova et al., 2017",
    ),
    "bates_lme4": (
        "Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using "
        "lme4. Journal of Statistical Software, 67(1), 1-48.",
        "Bates et al., 2015",
    ),
    "barr": (
        "Barr, D. J., Levy, R., Scheepers, C., & Tily, H. J. (2013). Random effects structure for "
        "confirmatory hypothesis testing: Keep it maximal. Journal of Memory and Language, 68(3), 255-278.",
        "Barr et al., 2013",
    ),
    "matuschek": (
        "Matuschek, H., Kliegl, R., Vasishth, S., Baayen, H., & Bates, D. (2017). Balancing Type I error and "
        "power in linear mixed models. Journal of Memory and Language, 94, 305-315.",
        "Matuschek et al., 2017",
    ),
    "johnson_2014": (
        "Johnson, P. C. D. (2014). Extension of Nakagawa & Schielzeth's R2GLMM to random slopes models. "
        "Methods in Ecology and Evolution, 5(9), 944-946.",
        "Johnson, 2014",
    ),
    "belenky": (
        "Belenky, G., Wesensten, N. J., Thorne, D. R., Thomas, M. L., Sing, H. C., Redmond, D. P., Russo, "
        "M. B., & Balkin, T. J. (2003). Patterns of performance degradation and restoration during sleep "
        "restriction and subsequent recovery: A sleep dose-response study. Journal of Sleep Research, 12(1), "
        "1-12.",
        "Belenky et al., 2003",
    ),
    "gelman_hill": (
        "Gelman, A., & Hill, J. (2007). Data Analysis Using Regression and Multilevel/Hierarchical Models. "
        "Cambridge University Press.",
        "Gelman & Hill, 2007",
    ),
}
for _k, (_full, _cite) in _SOURCES.items():
    SOURCES.setdefault(_k, _full)
    CITE.setdefault(_k, _cite)
ISSUES.setdefault(FAMILY, ("Multilevel model", "Model multilevel"))

_KEYS = [
    "mlm_convergence",
    "mlm_singular",
    "mlm_groups",
    "mlm_icc",
    "mlm_slope",
    "mlm_resid_normal",
    "mlm_re_normal",
    "mlm_hetero",
    "mlm_centering",
    "mlm_compare",
]


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------


def _n(x: float | None, digits: int = 3) -> str:
    # No thousands separator: a comma would read as a decimal comma in Indonesian text.
    return format_number(x, digits).replace(",", "")


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _pct_id(x: float) -> str:
    # Same decimal point as every other number in plainmetrics' Indonesian output.
    return f"{100 * x:.1f}%"


def _term(name: str) -> str:
    """A readable fixed-effect or random-effect name."""
    if name in ("Intercept", "Group", "(Intercept)"):
        return "(Intercept)"
    return name


def _is_dummy_name(name: str) -> bool:
    return "[T." in name or "[" in name


def _lme4_formula(res: Any, groups_name: str) -> str:
    """The model written the lme4 way, such as ``Reaction ~ Days + (Days | Subject)``."""
    model = res.model
    fixed = getattr(model, "formula", None)
    if not isinstance(fixed, str):
        y = str(getattr(model, "endog_names", "y"))
        xs = [n for n in model.exog_names if n != "Intercept"]
        fixed = f"{y} ~ " + (" + ".join(xs) if xs else "1")
    parts = []
    if model.k_re:
        rn = S.re_names(model)
        terms = ["1" if t == "(Intercept)" else t for t in rn]
        if "1" not in terms:
            terms = ["0", *terms]
        elif terms != ["1"]:
            terms = [t for t in terms if t != "1"]
        parts.append(f"({' + '.join(terms)} | {groups_name})")
    for j, nm in enumerate(S.vc_names(model)):
        mats = model.exog_vc.mats[j]
        dummies = all(
            np.all(np.isin(np.asarray(m), (0.0, 1.0))) and np.all(np.asarray(m).sum(axis=1) == 1)
            for m in mats
        )
        parts.append(f"(1 | {groups_name}:{nm})" if dummies else f"(0 + {nm} | {groups_name})")
    return fixed + (" + " + " + ".join(parts) if parts else "")


def _check_ci(ci: float) -> float:
    try:
        ci = float(ci)
    except (TypeError, ValueError) as err:
        raise ValueError(f"ci must be a number between 0 and 1, such as 0.95; got {ci!r}.") from err
    if not 0 < ci < 1:
        raise ValueError(f"ci must be between 0 and 1, such as 0.95 for 95% intervals; got {ci!r}.")
    return ci


def _check_alpha(alpha: float) -> float:
    try:
        alpha = float(alpha)
    except (TypeError, ValueError) as err:
        raise ValueError(f"alpha must be a number between 0 and 1, such as 0.05; got {alpha!r}.") from err
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, such as 0.05; got {alpha!r}.")
    return alpha


def _is_mixedlm_result(obj: Any) -> bool:
    return type(getattr(obj, "model", None)).__name__ == "MixedLM" and hasattr(obj, "cov_re")


_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_Q_RE = re.compile(r"Q\(\s*['\"]([^'\"]+)['\"]\s*\)")
_FUNCS = {"C", "I", "Q", "np", "log", "exp", "sqrt", "center", "standardize", "scale", "poly", "bs", "cr"}


def _columns_in(formula: str, columns: list[str]) -> tuple[list[str], list[str]]:
    """Data columns a formula uses, and names in it that are not columns (likely typos)."""
    quoted = _Q_RE.findall(formula)
    stripped = _Q_RE.sub(" ", formula)
    stripped = re.sub(r"\[[^\]]*\]", " ", stripped)  # C(x, Treatment('a')) style arguments stay names
    stripped = re.sub(r"(['\"]).*?\1", " ", stripped)
    tokens = _NAME_RE.findall(stripped)
    used = [c for c in columns if c in tokens or c in quoted]
    unknown = []
    for t in tokens:
        root = t.split(".")[0]
        if t in columns or root in _FUNCS or t in _FUNCS or t.lower() in ("treatment", "sum", "poly"):
            continue
        if re.fullmatch(r"\d+", t):  # pragma: no cover - the regex never yields digits first
            continue
        unknown.append(t)
    return used, unknown


def _column_hint(columns: list[str]) -> str:
    shown = ", ".join(map(str, columns[:30]))
    more = f" (and {len(columns) - 30} more)" if len(columns) > 30 else ""
    return f"The data have these columns: {shown}{more}."


# ---------------------------------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------------------------------


class _Explains:
    """Printing and explaining, shared by every result in this module."""

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:  # pragma: no cover
        raise NotImplementedError

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The full plain-language reading as a :class:`~plainmetrics.MethodReport`."""
        return self._pm_report(alpha=alpha, checks=checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """Everything explained: the reading, then each check in full.

        ``level`` is "student", "standard" or "researcher"; ``language`` is "en" or "id".
        """
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading, then one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown, for notebooks and reports."""
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()


@dataclass
class ICCResult(_Explains):
    """Intraclass correlation from an empty (intercept-only) multilevel model.

    Attributes
    ----------
    icc : float
        Share of the variance of the outcome that lies between groups:
        between / (between + within).
    between_variance, within_variance : float
        Variance of the random intercept (tau squared) and residual variance
        (sigma squared) of the empty model.
    design_effect : float
        1 + (average group size - 1) * ICC (Kish, 1965).
    mean_group_size : float
    n_groups, n_obs : int
    lrt_statistic, lrt_p_value : float
        Likelihood-ratio test of the random intercept against an ordinary
        regression with only an intercept (REML, as lmerTest::ranova), with
        the p-value halved for testing a variance on its boundary
        (Self & Liang, 1987).
    outcome, groups : str
        Names of the outcome and of the grouping variable.
    reml : bool
    fit : statsmodels MixedLMResults
        The empty model.
    """

    icc: float
    between_variance: float
    within_variance: float
    design_effect: float
    mean_group_size: float
    n_groups: int
    n_obs: int
    lrt_statistic: float
    lrt_p_value: float
    outcome: str
    groups: str
    reml: bool
    fit: Any = field(repr=False, default=None)

    def check(self, alpha: float = 0.05) -> Result:
        """The ICC check: is a multilevel model needed for these groups?"""
        return _icc_check(self, _check_alpha(alpha))

    def _section(self) -> Section:
        i = self.icc
        lines: list[Text | Msg] = [
            (
                f"In a model with no predictors, {_pct(i)} of the variation in {self.outcome} lies between "
                f"{self.groups} groups and {_pct(1 - i)} within them (ICC, the intraclass correlation, = "
                f"{_n(i)}). Two rows from the same group are correlated about {i:.2f}.",
                f"Dalam model tanpa prediktor, {_pct_id(i)} variasi {self.outcome} ada di antara kelompok "
                f"{self.groups} dan {_pct_id(1 - i)} di dalam kelompok (ICC, korelasi intrakelas, = {i:.3f}). "
                f"Dua baris dari kelompok yang sama berkorelasi sekitar {i:.2f}.",
            ),
            (
                f"Between-group variance (random intercept) = {_n(self.between_variance)}; within-group "
                f"(residual) variance = {_n(self.within_variance)}.",
                f"Varians antar-kelompok (random intercept) = {_n(self.between_variance)}; varians di dalam "
                f"kelompok (residual) = {_n(self.within_variance)}.",
            ),
            (
                f"Design effect = 1 + (average group size {_n(self.mean_group_size, 1)} - 1) x ICC = "
                f"{_n(self.design_effect, 2)} (Kish, 1965). An ordinary regression that ignores the groups "
                f"would act as if it had about {_n(self.design_effect, 2)} times more information than it "
                "has, so its standard errors for group-level effects would be too small.",
                f"Design effect = 1 + (rata-rata ukuran kelompok {_n(self.mean_group_size, 1)} - 1) x ICC = "
                f"{_n(self.design_effect, 2)} (Kish, 1965). Regresi biasa yang mengabaikan kelompok akan "
                f"bertindak seolah punya informasi sekitar {_n(self.design_effect, 2)} kali lebih banyak dari "
                "yang sebenarnya, sehingga standard error untuk efek tingkat kelompok terlalu kecil.",
            ),
            (
                f"Likelihood-ratio test of the random intercept against an ordinary regression: chi-squared = "
                f"{_n(self.lrt_statistic, 2)}, {p_phrase(self.lrt_p_value)} (halved, because a variance "
                "cannot be below 0; Self & Liang, 1987).",
                f"Uji likelihood-ratio random intercept dibanding regresi biasa: chi-kuadrat = "
                f"{_n(self.lrt_statistic, 2)}, {p_phrase(self.lrt_p_value)} (dibagi dua, karena varians tidak "
                "mungkin di bawah 0; Self & Liang, 1987).",
            ),
        ]
        return Section(title=("Intraclass correlation (ICC)", "Korelasi intrakelas (ICC)"), lines=list(lines))

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        alpha = _check_alpha(alpha)
        return MethodReport(
            title="Checks for the intraclass correlation",
            title_id="Pemeriksaan korelasi intrakelas",
            results=[self.check(alpha)] if checks else [],
            method=(
                "Intraclass correlation (empty multilevel model)",
                "Korelasi intrakelas (model multilevel kosong)",
            ),
            about=(
                f"The ICC says how alike rows from the same {self.groups} group are, before any predictor is "
                f"added: {self.n_obs} rows in {self.n_groups} groups.",
                f"ICC menunjukkan seberapa mirip baris-baris dari kelompok {self.groups} yang sama, sebelum ada "
                f"prediktor: {self.n_obs} baris dalam {self.n_groups} kelompok.",
            ),
            sections=[self._section()],
            tables={"icc": self.to_frame()},
            fitted=self,
        )

    def to_frame(self) -> pd.DataFrame:
        """The numbers as a one-row table."""
        return pd.DataFrame(
            [
                {
                    "icc": self.icc,
                    "between_variance": self.between_variance,
                    "within_variance": self.within_variance,
                    "design_effect": self.design_effect,
                    "mean_group_size": self.mean_group_size,
                    "n_groups": self.n_groups,
                    "n_obs": self.n_obs,
                    "lrt_statistic": self.lrt_statistic,
                    "lrt_p_value": self.lrt_p_value,
                }
            ]
        )


@dataclass
class MultilevelResult(_Explains):
    """A fitted multilevel (linear mixed) model with every number behind its explanation.

    Print it (``print(fit)``) for the plain-language reading, or use
    :func:`plainmetrics.explain` / :func:`plainmetrics.advise` on it.

    Attributes
    ----------
    fixed : DataFrame
        Fixed effects: ``estimate``, ``se``, ``df``, ``statistic`` (t with
        Satterthwaite df, else z), ``p_value``, ``ci_low``, ``ci_high`` and
        ``std_estimate`` (estimate x SD of the predictor / SD of the outcome).
    random : DataFrame
        Random-effect variances and SDs with confidence intervals for the SD,
        one row per variance, plus the residual.
    correlations : DataFrame
        Correlations between random effects of the same grouping, with CIs.
    blups : DataFrame
        Each group's predicted random effects (BLUPs), with conditional SDs.
    explained : DataFrame
        Variance explained against the empty model, by level.
    slope_tests : DataFrame
        Likelihood-ratio tests for adding (or dropping) a random slope.
    df_method : str
        "Satterthwaite" or "Wald z".
    icc_null : ICCResult or None
        ICC of the empty model on the same rows.
    icc_adjusted, icc_unadjusted : float
        ICC of this model as ``performance::icc`` (Nakagawa et al., 2017).
    r2_marginal, r2_conditional : float
        Nakagawa & Schielzeth (2013) R squared, as ``performance::r2_nakagawa``.
    var_fixed, var_random, var_residual : float
        The variance parts behind the ICC and R squared.
    loglik, aic, bic, n_params : float, float, float, int
        REML or ML log-likelihood (as fitted) and the information criteria.
    singular, converged : bool
    fit_warnings : list of str
        Warnings statsmodels gave while fitting.
    result : statsmodels MixedLMResults
        The fit itself.
    """

    outcome: str
    groups: str
    formula: str
    reml: bool
    ci: float
    n_obs: int
    n_groups: int
    group_sizes: pd.Series
    fixed: pd.DataFrame
    random: pd.DataFrame
    correlations: pd.DataFrame
    residual_variance: float
    df_method: str
    blups: pd.DataFrame
    explained: pd.DataFrame
    slope_tests: pd.DataFrame
    icc_null: ICCResult | None
    icc_adjusted: float
    icc_unadjusted: float
    r2_marginal: float
    r2_conditional: float
    var_fixed: float
    var_random: float
    var_residual: float
    loglik: float
    aic: float
    bic: float
    n_params: int
    singular: bool
    converged: bool
    fit_warnings: list[str]
    n_dropped: int
    result: Any = field(repr=False)
    _centering: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _profile: dict[float, pd.DataFrame] = field(default_factory=dict, repr=False)

    def anova(self) -> pd.DataFrame:
        """Joint F test for each model term, with Satterthwaite's denominator df (as lmerTest's ``anova()``).

        Useful for a categorical predictor with three or more categories, whose several dummy
        coefficients are tested together. Each term's coefficients are tested jointly against 0; for
        models without interactions this equals lmerTest's type III table.

        Returns
        -------
        DataFrame
            Indexed by term: ``num_df``, ``den_df``, ``F``, ``p_value``.
        """
        vp = S.var_par(self.result)
        beta = np.asarray(self.result.fe_params, dtype=float)
        if self.df_method != "Satterthwaite":
            vp = replace(vp, acov=None)
        terms: dict[str, list[int]] = {}
        for j, nm in enumerate(self.result.model.exog_names):
            if _term(str(nm)) == "(Intercept)":
                continue
            key = re.sub(r"\[[^\]]*\]", "", str(nm))
            terms.setdefault(key, []).append(j)
        rows = []
        for key, cols in terms.items():
            f_stat, q, ddf = S.satterthwaite_f(vp, beta, cols)
            p = (
                float(stats.f.sf(f_stat, q, ddf))
                if math.isfinite(ddf)
                else float(stats.chi2.sf(f_stat * q, q))
            )
            rows.append({"term": key, "num_df": q, "den_df": ddf, "F": f_stat, "p_value": p})
        return pd.DataFrame(rows, columns=["term", "num_df", "den_df", "F", "p_value"]).set_index("term")

    def profile_ci(self, level: float | None = None) -> pd.DataFrame:
        """Profile-likelihood confidence intervals, as lme4's ``confint(fit, method = "profile")``.

        Gives intervals for every random-effect SD, correlation, the residual SD and every fixed
        effect. Like lme4, the profile uses the ML deviance (also for REML fits). An SD whose
        profile never reaches the cut-off on the low side gets 0 as its lower limit. This needs
        many refits, so it is computed only when asked (seconds for small data, longer for big data)
        and then kept.

        Parameters
        ----------
        level : float, optional
            Confidence level; default: the ``ci`` the model was fitted with.

        Returns
        -------
        DataFrame
            One row per parameter: ``parameter``, ``kind`` ("sd", "cor", "sigma" or "fixed"),
            ``estimate`` (from this fit), ``ci_low``, ``ci_high``.
        """
        lvl = _check_ci(self.ci if level is None else level)
        if lvl in self._profile:
            return self._profile[lvl].copy()
        got = S.profile_cis(self.result, lvl)
        rows = []
        for nm, (lo, hi) in got.items():
            kind, a, b = nm
            if kind == "fixed":
                rows.append(
                    {
                        "parameter": _term(a),
                        "kind": "fixed",
                        "estimate": float(self.fixed.loc[_term(a), "estimate"]),
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
            elif kind == "resid":
                rows.append(
                    {
                        "parameter": "sigma (residual SD)",
                        "kind": "sigma",
                        "estimate": math.sqrt(self.residual_variance),
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
            elif kind == "cov":
                r = self.correlations
                est = float(r[(r["term_1"] == b) & (r["term_2"] == a)]["correlation"].iloc[0])
                rows.append(
                    {
                        "parameter": f"cor {b}, {a} | {self.groups}",
                        "kind": "cor",
                        "estimate": est,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
            else:
                rr = self.random
                est = float(rr[(rr["term"] == a) & (rr["kind"] != "residual")]["sd"].iloc[0])
                rows.append(
                    {
                        "parameter": f"sd {a} | {self.groups}",
                        "kind": "sd",
                        "estimate": est,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
        out = pd.DataFrame(rows, columns=["parameter", "kind", "estimate", "ci_low", "ci_high"])
        self._profile[lvl] = out
        return out.copy()

    # -- accessors ----------------------------------------------------------------------------------
    def fixed_effects(self) -> pd.DataFrame:
        """The fixed-effects table (a copy)."""
        return self.fixed.copy()

    def random_effects(self) -> pd.DataFrame:
        """The random-effect variances and SDs (a copy)."""
        return self.random.copy()

    def group_effects(self) -> pd.DataFrame:
        """Each group's BLUPs with conditional SDs (a copy)."""
        return self.blups.copy()

    def variance_explained(self) -> pd.DataFrame:
        """Variance explained by level against the empty model (a copy)."""
        return self.explained.copy()

    def fit_table(self) -> pd.DataFrame:
        """Fit statistics: log-likelihood, AIC, BIC, R squared and ICC in one row."""
        return pd.DataFrame(
            [
                {
                    "method": "REML" if self.reml else "ML",
                    "n_obs": self.n_obs,
                    "n_groups": self.n_groups,
                    "n_params": self.n_params,
                    "loglik": self.loglik,
                    "aic": self.aic,
                    "bic": self.bic,
                    "r2_marginal": self.r2_marginal,
                    "r2_conditional": self.r2_conditional,
                    "icc_adjusted": self.icc_adjusted,
                    "icc_unadjusted": self.icc_unadjusted,
                }
            ]
        )

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """Every table by name."""
        return {
            "fixed": self.fixed,
            "random": self.random,
            "correlations": self.correlations,
            "blups": self.blups,
            "explained": self.explained,
            "slope_tests": self.slope_tests,
            "anova": self.anova(),
            "fit": self.fit_table(),
        }

    # -- checks ---------------------------------------------------------------------------------------
    def checks(self, alpha: float = 0.05) -> list[Result]:
        """Every check of this model (convergence, singular fit, groups, ICC, slopes, residuals, centring)."""
        alpha = _check_alpha(alpha)
        out: list[Result] = [_convergence_check(self), _singular_check(self), _groups_check(self)]
        if self.icc_null is not None:
            out.append(_icc_check(self.icc_null, alpha))
        out += _slope_checks(self, alpha)
        out.append(_resid_normal_check(self, alpha))
        out += _re_normal_checks(self, alpha)
        het = _hetero_check(self, alpha)
        if het is not None:
            out.append(het)
        cen = _centering_check(self)
        if cen is not None:
            out.append(cen)
        return out

    def write_up(self, language: str | None = None) -> str:
        """A methods-and-results paragraph to edit into a thesis (English or Bahasa Indonesia)."""
        return pick(_write_up(self), language)

    def plot(self, kind: str = "caterpillar", x: str | None = None, ax: Any = None) -> Any:
        """Draw a standard multilevel plot and return the matplotlib Figure.

        Parameters
        ----------
        kind : {"caterpillar", "residuals", "spaghetti", "qq"}
            "caterpillar": each group's random effects with intervals, sorted.
            "residuals": residuals against fitted values. "spaghetti": the
            outcome against one predictor with each group's fitted line.
            "qq": normal Q-Q plot of the residuals.
        x : str, optional
            Predictor for the spaghetti plot (default: the first predictor).
        ax : matplotlib Axes, optional
            Draw into this Axes (not used for "caterpillar", which may need
            one panel per random effect).
        """
        return _plot(self, kind, x, ax)

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        alpha = _check_alpha(alpha)
        return MethodReport(
            title=f"Checks for this multilevel model (n = {self.n_obs}, {self.n_groups} groups)",
            title_id=f"Pemeriksaan model multilevel ini (n = {self.n_obs}, {self.n_groups} kelompok)",
            results=self.checks(alpha) if checks else [],
            notes=[],
            method=(
                "Multilevel model (linear mixed model): " + self.formula,
                "Model multilevel (linear mixed model): " + self.formula,
            ),
            about=_ABOUT,
            sections=_sections(self, alpha),
            tables=dict(self.tables),
            fitted=self,
        )


_ABOUT: Text = (
    "A multilevel model is a regression for data in groups, such as students in schools or repeated "
    "measurements of the same people. Rows from one group tend to be alike, so the model gives each group "
    "its own starting point (a random intercept) and, if asked, its own slope (a random slope). This keeps "
    "the p-values honest and shows how much of the variation lies between groups and how much within them.",
    "Model multilevel adalah regresi untuk data berkelompok, misalnya siswa di dalam sekolah atau pengukuran "
    "berulang pada orang yang sama. Baris dari satu kelompok cenderung mirip, sehingga model memberi tiap "
    "kelompok titik awalnya sendiri (random intercept) dan, bila diminta, kemiringannya sendiri (random "
    "slope). Dengan begitu p-value tetap jujur, dan terlihat berapa bagian variasi yang ada antar-kelompok "
    "dan berapa yang ada di dalam kelompok.",
)


@dataclass
class MultilevelComparison(_Explains):
    """Likelihood-ratio tests and AIC/BIC for nested multilevel models.

    Attributes
    ----------
    table : DataFrame
        One row per model (smallest first): ``model``, ``n_params``,
        ``loglik``, ``aic``, ``bic``, ``deviance``, and for each model after
        the first ``lr`` (chi-squared), ``df``, ``p_value`` and
        ``p_boundary`` (the 50:50 chi-bar-squared p-value when the step adds
        one random effect).
    method : str
        "REML" when the models differ only in their random part and were
        fitted by REML, else "ML" (models refitted by maximum likelihood).
    models : list of MultilevelResult
    """

    table: pd.DataFrame
    method: str
    models: list[MultilevelResult]
    steps: list[dict[str, Any]]

    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        alpha = _check_alpha(alpha)
        lines: list[Text | Msg] = []
        if self.method == "ML":
            lines.append(
                (
                    "The models differ in their fixed effects, so they were refitted by ML (maximum "
                    "likelihood) before comparing: REML likelihoods of models with different fixed effects "
                    "cannot be compared.",
                    "Model-model ini berbeda efek tetapnya, sehingga diestimasi ulang dengan ML (maximum "
                    "likelihood) sebelum dibandingkan: likelihood REML dari model dengan efek tetap berbeda "
                    "tidak bisa dibandingkan.",
                )
            )
        else:
            lines.append(
                (
                    "The models differ only in their random part, so their REML likelihoods are compared "
                    "directly (no refit needed).",
                    "Model-model ini hanya berbeda di bagian acaknya, sehingga likelihood REML-nya langsung "
                    "dibandingkan (tanpa estimasi ulang).",
                )
            )
        best_aic = int(np.argmin(self.table["aic"].to_numpy()))
        best_bic = int(np.argmin(self.table["bic"].to_numpy()))
        lines.append(
            (
                f"Lowest AIC: model {best_aic + 1}; lowest BIC: model {best_bic + 1}. Lower is better; a gap of "
                "more than about 2 is worth noting, more than 10 is strong.",
                f"AIC terendah: model {best_aic + 1}; BIC terendah: model {best_bic + 1}. Makin rendah makin "
                "baik; selisih lebih dari sekitar 2 patut dicatat, lebih dari 10 berarti kuat.",
            )
        )
        tab = self.table.copy()
        tab.index = [f"model {i + 1}" for i in range(len(tab))]
        sec = Section(
            title=("Comparing the models", "Membandingkan model"),
            lines=list(lines),
            table=tab,
            table_id_columns={"n_params": "jml_parameter", "deviance": "deviance"},
        )
        results = [_compare_check(s, alpha) for s in self.steps] if checks else []
        return MethodReport(
            title="Likelihood-ratio tests between the models",
            title_id="Uji likelihood-ratio antar-model",
            results=results,
            method=("Comparison of multilevel models", "Perbandingan model multilevel"),
            about=(
                "A likelihood-ratio test asks whether the bigger model fits clearly better than the smaller "
                "one it contains. AIC and BIC weigh fit against the number of parameters.",
                "Uji likelihood-ratio menanyakan apakah model yang lebih besar jelas lebih cocok dibanding model "
                "lebih kecil yang dikandungnya. AIC dan BIC menimbang kecocokan terhadap jumlah parameter.",
            ),
            sections=[sec],
            tables={"comparison": self.table},
            fitted=self,
        )


# ---------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------


def multilevel(
    formula: Any,
    data: pd.DataFrame | None = None,
    groups: str | Any = None,
    *,
    re_formula: str | None = None,
    vc_formula: dict[str, str] | None = None,
    reml: bool = True,
    ci: float = 0.95,
    slope_checks: bool = True,
) -> MultilevelResult:
    """Fit and explain a multilevel (linear mixed) model.

    Parameters
    ----------
    formula : str or statsmodels MixedLMResults
        The fixed part, such as ``"Reaction ~ Days"``. A fitted statsmodels
        MixedLM result can be passed instead, to explain it (as
        :func:`from_statsmodels`).
    data : DataFrame
    groups : str or array-like
        The column that says which group each row belongs to (for example
        ``"school"``), or the group labels themselves.
    re_formula : str, optional
        The random part. ``None`` (default) gives a random intercept only;
        ``"~ Days"`` adds a random slope for Days (correlated with the
        intercept, as ``(Days | Subject)`` in lme4); ``"0 + Days"`` a random
        slope without a random intercept.
    vc_formula : dict, optional
        Extra variance components, such as nested groups:
        ``{"classroom": "0 + C(classroom)"}`` for classrooms within schools,
        or an uncorrelated random slope ``{"Days": "0 + Days"}`` (with
        ``re_formula="1"``), as ``(Days || Subject)`` in lme4.
    reml : bool, default True
        REML (restricted maximum likelihood) gives fairer variance estimates
        and is the usual choice; set False for ML.
    ci : float, default 0.95
        Confidence level of every interval.
    slope_checks : bool, default True
        Test whether a random slope is worth adding for each predictor that
        varies within groups (up to 5; each needs one more fit).

    Returns
    -------
    MultilevelResult

    Raises
    ------
    TypeError
        If ``data`` is not a DataFrame.
    ValueError
        If a column is missing (the message lists the columns), the groups
        are missing or there is only one group, ``ci`` is not between 0
        and 1, or the formula cannot be read.
    """
    if _is_mixedlm_result(formula):
        return from_statsmodels(formula, ci=ci, slope_checks=slope_checks)
    ci = _check_ci(ci)
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(
            "formula must be a text formula with ~, such as 'Reaction ~ Days' (outcome ~ predictors); "
            f"got {formula!r}. To explain a fitted statsmodels model, pass the fitted result instead."
        )
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame, for example pd.read_csv('my_data.csv').")
    if groups is None:
        raise ValueError(
            "groups is missing: name the column that says which group each row belongs to, for example "
            "groups='school'. " + _column_hint(list(data.columns))
        )
    columns = [str(c) for c in data.columns]
    formulas = [formula] + ([re_formula] if re_formula else []) + list((vc_formula or {}).values())
    used: list[str] = []
    for f in formulas:
        u, unknown = _columns_in(str(f), columns)
        if unknown:
            raise ValueError(
                f"The formula {f!r} uses {', '.join(repr(x) for x in unknown)}, which is not a column of the "
                "data. Check the spelling (names are case-sensitive). " + _column_hint(columns)
            )
        used += [c for c in u if c not in used]
    lhs = formula.split("~", 1)[0].strip()
    if not lhs:
        raise ValueError("The formula has no outcome before ~; write it as 'outcome ~ predictors'.")
    frame = data.copy()
    if isinstance(groups, str):
        if groups not in frame.columns:
            raise ValueError(f"The groups column {groups!r} is not in the data. " + _column_hint(columns))
        groups_name = groups
    else:
        labels = np.asarray(groups)
        if labels.shape[0] != len(frame):
            raise ValueError(
                f"groups has {labels.shape[0]} labels but the data have {len(frame)} rows; give one label per "
                "row, or the name of the column that holds them."
            )
        groups_name = str(getattr(groups, "name", None) or "group")
        if groups_name in frame.columns:
            groups_name = "_pm_group"
        frame[groups_name] = labels
    keep = [*used, groups_name]
    n_before = len(frame)
    frame = frame.dropna(subset=keep).reset_index(drop=True)
    n_dropped = n_before - len(frame)
    if len(frame) == 0:
        raise ValueError("No rows are left after removing rows with missing values in the model's columns.")
    n_groups = frame[groups_name].nunique()
    if n_groups < 2:
        raise ValueError(
            f"There is only {n_groups} group in {groups_name!r}; a multilevel model needs at least 2 groups "
            "(and ideally 30 or more)."
        )
    import statsmodels.formula.api as smf

    if vc_formula and re_formula is None:
        re_formula = "1"  # statsmodels drops the random intercept when vc_formula is given; keep it
    try:
        model = smf.mixedlm(
            formula, frame, groups=frame[groups_name], re_formula=re_formula, vc_formula=vc_formula
        )
    except Exception as err:  # noqa: BLE001 - patsy raises many kinds of errors
        raise ValueError(
            f"statsmodels could not read the model: {err}. Check the formula {formula!r}"
            + (f", re_formula {re_formula!r}" if re_formula else "")
            + "."
        ) from err
    if re_formula is not None and model.k_re == 0 and model.k_vc == 0:  # pragma: no cover - patsy
        raise ValueError("re_formula gives no random effects; use None for a random intercept.")
    res, warns = S.fit_quietly(model, reml=bool(reml))
    return _build(
        res, groups_name=groups_name, ci=ci, warns=warns, slope_checks=slope_checks, n_dropped=n_dropped
    )


def from_statsmodels(
    result: Any, *, ci: float = 0.95, groups_name: str | None = None, slope_checks: bool = True
) -> MultilevelResult:
    """Explain an existing statsmodels MixedLM fit.

    Parameters
    ----------
    result : statsmodels MixedLMResults
        For example ``smf.mixedlm("y ~ x", df, groups=df["g"]).fit()``.
    ci : float, default 0.95
    groups_name : str, optional
        Name of the grouping variable to show (default: taken from the
        model if it was given as a column name, else "group").
    slope_checks : bool, default True

    Raises
    ------
    TypeError
        If ``result`` is not a fitted statsmodels MixedLM result.
    """
    if not _is_mixedlm_result(result):
        raise TypeError(
            "Expected a fitted statsmodels MixedLM result, for example "
            "smf.mixedlm('y ~ x', data=df, groups=df['school']).fit()."
        )
    ci = _check_ci(ci)
    if groups_name is None:
        g = getattr(result.model.data, "frame", None)
        groups_name = "group"
        labels = np.asarray(result.model.groups)
        if isinstance(g, pd.DataFrame):
            for c in g.columns:
                col = g[c].to_numpy()
                if len(col) == len(labels) and np.array_equal(col.astype(str), labels.astype(str)):
                    groups_name = str(c)
                    break
    warns = [] if result.converged else ["The optimiser reported that it did not converge."]
    return _build(result, groups_name=groups_name, ci=ci, warns=warns, slope_checks=slope_checks, n_dropped=0)


def _build(
    res: Any, *, groups_name: str, ci: float, warns: list[str], slope_checks: bool, n_dropped: int
) -> MultilevelResult:
    from statsmodels.regression.mixed_linear_model import MixedLM

    model = res.model
    reml = S.is_reml(res)
    y = np.asarray(model.endog, dtype=float)
    x = np.asarray(model.exog, dtype=float)
    labels = np.asarray(model.groups)
    outcome = str(model.endog_names)
    xnames = [_term(n) for n in model.exog_names]
    n_obs = int(y.size)
    sizes = pd.Series([len(e) for e in model.endog_li], index=list(model.group_labels), name="size")

    # -- fixed effects with Satterthwaite df ----------------------------------------------------------
    vp = S.var_par(res)
    beta = np.asarray(res.fe_params, dtype=float)
    se = np.sqrt(np.diag(vp.vcov_fe))
    dfs = S.satterthwaite_df(vp)
    stat = beta / se
    if dfs is not None and np.all(np.isfinite(dfs)) and np.all(dfs > 0):
        df_method = "Satterthwaite"
        pvals = 2 * stats.t.sf(np.abs(stat), dfs)
        crit = stats.t.ppf(0.5 + ci / 2, dfs)
        df_col = dfs
    else:
        df_method = "Wald z"
        pvals = 2 * stats.norm.sf(np.abs(stat))
        crit = np.full(beta.size, stats.norm.ppf(0.5 + ci / 2))
        df_col = np.full(beta.size, np.inf)
    sd_y = float(np.std(y, ddof=1))
    sd_x = np.std(x, axis=0, ddof=1)
    std = np.where(sd_x > 0, beta * sd_x / sd_y if sd_y > 0 else np.nan, np.nan)
    fixed = pd.DataFrame(
        {
            "estimate": beta,
            "se": se,
            "df": df_col,
            "statistic": stat,
            "p_value": pvals,
            "ci_low": beta - crit * se,
            "ci_high": beta + crit * se,
            "std_estimate": std,
        },
        index=pd.Index(xnames, name="term"),
    )

    # -- random part -----------------------------------------------------------------------------------
    cis = S.variance_cis(vp, ci)
    rows = []
    corr_rows = []
    for i, nm in enumerate(vp.names):
        val = float(vp.values[i])
        lo, hi = cis.get(nm, (np.nan, np.nan))
        if nm[0] in ("var", "vc", "resid"):
            rows.append(
                {
                    "group": "Residual" if nm[0] == "resid" else groups_name,
                    "term": "" if nm[0] == "resid" else nm[1],
                    "kind": {"var": "random effect", "vc": "variance component", "resid": "residual"}[nm[0]],
                    "variance": val,
                    "sd": math.sqrt(max(val, 0.0)),
                    "sd_ci_low": lo,
                    "sd_ci_high": hi,
                }
            )
        else:
            va = float(vp.values[vp.names.index(("var", nm[1], nm[1]))])
            vb = float(vp.values[vp.names.index(("var", nm[2], nm[2]))])
            r = val / math.sqrt(va * vb) if va > 0 and vb > 0 else np.nan
            corr_rows.append(
                {
                    "group": groups_name,
                    "term_1": nm[2],
                    "term_2": nm[1],
                    "covariance": val,
                    "correlation": r,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    random = pd.DataFrame(rows)
    correlations = pd.DataFrame(
        corr_rows, columns=["group", "term_1", "term_2", "covariance", "correlation", "ci_low", "ci_high"]
    )

    # -- variance parts, ICC, R2 -------------------------------------------------------------------------
    var_f, var_r, var_e = S.var_parts(res)
    total = var_f + var_r + var_e
    icc_adj = var_r / (var_r + var_e) if var_r + var_e > 0 else np.nan
    icc_unadj = var_r / total if total > 0 else np.nan
    r2m = var_f / total if total > 0 else np.nan
    r2c = (var_f + var_r) / total if total > 0 else np.nan

    # -- BLUPs ------------------------------------------------------------------------------------------
    blup_rows = []
    re_cols = list(S.re_names(model))
    for g in model.group_labels:
        eff = np.asarray(res.random_effects[g], dtype=float)
        cov = np.atleast_2d(np.asarray(res.random_effects_cov[g], dtype=float))
        row: dict[str, Any] = {"group": g, "n": int(sizes[g])}
        names = re_cols
        for j, col in enumerate(names):
            row[col] = eff[j]
            row[f"{col}_sd"] = math.sqrt(max(cov[j, j], 0.0))
        if len(eff) > len(names):
            # Variance components: one effect per column of each component (such as each classroom).
            for j in range(len(names), len(eff)):
                row[f"vc_{j - len(names) + 1}"] = eff[j]
        blup_rows.append(row)
    blups = pd.DataFrame(blup_rows).set_index("group")

    # -- empty model, ICC and variance explained ----------------------------------------------------------
    ones = np.ones((n_obs, 1))
    null_res, _ = S.fit_quietly(MixedLM(y, ones, groups=labels), reml=reml)
    tau0 = float(np.asarray(null_res.cov_re)[0, 0])
    sig0 = float(null_res.scale)
    icc0 = tau0 / (tau0 + sig0) if tau0 + sig0 > 0 else np.nan
    mean_size = float(sizes.mean())
    ll_ols = S.ols_reml_llf(y, ones) if reml else float(stats.norm.logpdf(y, y.mean(), y.std()).sum())
    lr0 = max(2 * (float(null_res.llf) - ll_ols), 0.0)
    icc_null = ICCResult(
        icc=icc0,
        between_variance=tau0,
        within_variance=sig0,
        design_effect=1 + (mean_size - 1) * icc0,
        mean_group_size=mean_size,
        n_groups=int(model.n_groups),
        n_obs=n_obs,
        lrt_statistic=lr0,
        lrt_p_value=S.mixture_p(lr0, 1),
        outcome=outcome,
        groups=groups_name,
        reml=reml,
        fit=null_res,
    )
    explained = _explained(res, null_res, reml, sizes)

    # -- random slopes -------------------------------------------------------------------------------------
    slope_tests = _slope_tests(res, reml) if slope_checks else _empty_slope_table()

    # -- centring -------------------------------------------------------------------------------------------
    centering = _centering_info(x, xnames, labels)

    npar = int(beta.size + len(vp.values))
    llf = float(res.llf)
    fit_warnings = list(warns)
    converged = bool(res.converged)
    lme4f = _lme4_formula(res, groups_name)
    return MultilevelResult(
        outcome=outcome,
        groups=groups_name,
        formula=lme4f,
        reml=reml,
        ci=ci,
        n_obs=n_obs,
        n_groups=int(model.n_groups),
        group_sizes=sizes,
        fixed=fixed,
        random=random,
        correlations=correlations,
        residual_variance=float(res.scale),
        df_method=df_method,
        blups=blups,
        explained=explained,
        slope_tests=slope_tests,
        icc_null=icc_null,
        icc_adjusted=float(icc_adj),
        icc_unadjusted=float(icc_unadj),
        r2_marginal=float(r2m),
        r2_conditional=float(r2c),
        var_fixed=var_f,
        var_random=var_r,
        var_residual=var_e,
        loglik=llf,
        aic=-2 * llf + 2 * npar,
        bic=-2 * llf + math.log(n_obs) * npar,
        n_params=npar,
        singular=S.is_singular(res) or bool((correlations["correlation"].abs() > 0.99).any()),
        converged=converged,
        fit_warnings=fit_warnings,
        n_dropped=int(n_dropped),
        result=res,
        _centering=centering,
    )


def _empty_slope_table() -> pd.DataFrame:
    return pd.DataFrame(columns=["term", "action", "lr", "df", "p_value", "p_naive"])


def _explained(res: Any, null_res: Any, reml: bool, sizes: pd.Series) -> pd.DataFrame:
    """Variance explained by level, against the empty model.

    Raudenbush & Bryk (2002): proportional reduction in the within-group and
    in the intercept variance. Snijders & Bosker (2012): level-1
    R2 = 1 - (sigma2 + tau2) / (sigma2_0 + tau2_0), level-2 R2 =
    1 - (sigma2 / n + tau2) / (sigma2_0 / n + tau2_0), with n a typical group
    size (here the harmonic mean). For models with random slopes, Snijders and
    Bosker advise computing these from the random-intercept version of the
    model, which is refitted here.
    """
    from statsmodels.regression.mixed_linear_model import MixedLM

    model = res.model
    tau0 = float(np.asarray(null_res.cov_re)[0, 0])
    sig0 = float(null_res.scale)
    rn = S.re_names(model)
    ri_only = model.k_re == 1 and rn == ["(Intercept)"] and model.k_vc == 0
    if ri_only:
        ri = res
        note = "this model"
    else:
        ri, _ = S.fit_quietly(MixedLM(model.endog, model.exog, groups=model.groups), reml=reml)
        note = "random-intercept version"
    tau = float(np.asarray(ri.cov_re)[0, 0])
    sig = float(ri.scale)
    nh = float(len(sizes) / np.sum(1.0 / sizes.to_numpy(dtype=float)))
    rows = [
        {"measure": "prv_level1", "value": (sig0 - sig) / sig0 if sig0 > 0 else np.nan, "from": note},
        {"measure": "prv_level2", "value": (tau0 - tau) / tau0 if tau0 > 0 else np.nan, "from": note},
        {"measure": "r2_level1", "value": 1 - (sig + tau) / (sig0 + tau0), "from": note},
        {"measure": "r2_level2", "value": 1 - (sig / nh + tau) / (sig0 / nh + tau0), "from": note},
    ]
    out = pd.DataFrame(rows).set_index("measure")
    out.attrs["harmonic_group_size"] = nh
    return out


def _slope_tests(res: Any, reml: bool, max_terms: int = 5) -> pd.DataFrame:
    """LR tests (REML or ML as fitted) for adding or dropping one random slope.

    Adding a slope to a model with q random effects adds q + 1 parameters;
    the p-value uses the 50:50 mixture of chi2(q) and chi2(q + 1) (Stram & Lee,
    1994). Dropping works the same way in reverse.
    """
    from statsmodels.regression.mixed_linear_model import MixedLM

    model = res.model
    if model.k_vc:
        return _empty_slope_table()
    x = np.asarray(model.exog, dtype=float)
    labels = np.asarray(model.groups)
    rn = S.re_names(model)
    z = np.asarray(model.exog_re, dtype=float) if model.k_re else np.zeros((x.shape[0], 0))
    rows = []
    q = model.k_re
    # drop each existing slope
    for a, nm in enumerate(rn):
        if nm == "(Intercept)" or q < 2:
            continue
        keep = [j for j in range(q) if j != a]
        small, _ = S.fit_quietly(MixedLM(model.endog, x, groups=labels, exog_re=z[:, keep]), reml=reml)
        lr = max(2 * (float(res.llf) - float(small.llf)), 0.0)
        rows.append(
            {
                "term": nm,
                "action": "drop",
                "lr": lr,
                "df": q,
                "p_value": S.mixture_p(lr, q),
                "p_naive": float(stats.chi2.sf(lr, q)),
            }
        )
    # add slopes for predictors that vary within groups
    existing = set(rn)
    cands = []
    for j, nm in enumerate(model.exog_names):
        tn = _term(nm)
        if tn == "(Intercept)" or tn in existing:
            continue
        share, means = S.between_share(x[:, j], labels)
        within = float(np.sum((x[:, j] - means) ** 2))
        if within <= 1e-12 * max(1.0, float(np.sum((x[:, j] - x[:, j].mean()) ** 2))):
            continue  # constant within every group: a level-2 predictor cannot have a random slope
        cands.append((j, tn))
    for j, tn in cands[:max_terms]:
        big_z = np.column_stack([z, x[:, j]]) if q else np.column_stack([np.ones(x.shape[0]), x[:, j]])
        big, _ = S.fit_quietly(MixedLM(model.endog, x, groups=labels, exog_re=big_z), reml=reml)
        k = q + 1 if q else 2
        lr = max(2 * (float(big.llf) - float(res.llf)), 0.0)
        rows.append(
            {
                "term": tn,
                "action": "add",
                "lr": lr,
                "df": k,
                "p_value": S.mixture_p(lr, k),
                "p_naive": float(stats.chi2.sf(lr, k)),
            }
        )
    if not rows:
        return _empty_slope_table()
    return pd.DataFrame(rows)


def _needs_centring(c: dict[str, Any]) -> bool:
    """A row-level predictor whose group means differ beyond chance, with its group mean not in the model."""
    return bool(
        0.05 <= c["between_share"] <= 0.95
        and c.get("anova_p", 0.0) < 0.05
        and not c["has_group_mean"]
        and not c["group_centred"]
    )


def _centering_info(x: np.ndarray, names: list[str], labels: np.ndarray) -> list[dict[str, Any]]:
    """For each numeric level-1 predictor: share of its variation between groups, and whether its group mean is in."""
    out = []
    level2 = []
    for j, nm in enumerate(names):
        if nm == "(Intercept)":
            continue
        share, means = S.between_share(x[:, j], labels)
        if share >= 1 - 1e-10:
            level2.append(j)
    for j, nm in enumerate(names):
        col = x[:, j]
        if nm == "(Intercept)" or np.unique(col).size <= 2 or j in level2:
            continue
        share, means = S.between_share(col, labels)
        has_mean = False
        for k in level2:
            if np.std(x[:, k]) > 0 and np.std(means) > 0 and abs(np.corrcoef(x[:, k], means)[0, 1]) > 0.99:
                has_mean = True
        group_centred = bool(np.allclose(means, 0, atol=1e-8 * max(1.0, float(np.std(col)))))
        parts = [col[labels == g] for g in np.unique(labels)]
        anova_p = float(stats.f_oneway(*parts).pvalue) if len(parts) > 1 and share < 1 - 1e-10 else 0.0
        out.append(
            {
                "term": nm,
                "between_share": share,
                "anova_p": anova_p if np.isfinite(anova_p) else 1.0,
                "has_group_mean": has_mean,
                "group_centred": group_centred,
                "zero_in_range": bool(col.min() <= 0 <= col.max()),
            }
        )
    return out


# ---------------------------------------------------------------------------------------------------
# ICC and comparison
# ---------------------------------------------------------------------------------------------------


def icc(
    data: Any,
    outcome: str | None = None,
    groups: str | Any = None,
    *,
    reml: bool = True,
) -> ICCResult:
    """Intraclass correlation (ICC) from an empty (intercept-only) multilevel model.

    Parameters
    ----------
    data : DataFrame, MultilevelResult or statsmodels MixedLMResults
        Data (then give ``outcome`` and ``groups``), or a fitted model: its
        outcome and groups are used for the empty model.
    outcome : str
        The outcome column (with a DataFrame).
    groups : str or array-like
        The grouping column (with a DataFrame).
    reml : bool, default True

    Returns
    -------
    ICCResult
        ``.icc``, ``.design_effect``, the variances and an LR test of the
        random intercept. Print it for the explanation.
    """
    if isinstance(data, MultilevelResult):
        assert data.icc_null is not None  # noqa: S101 - always set by _build
        return data.icc_null
    if _is_mixedlm_result(data):
        got = from_statsmodels(data, slope_checks=False).icc_null
        assert got is not None  # noqa: S101 - always set by _build
        return got
    if not isinstance(data, pd.DataFrame):
        raise TypeError("icc() needs a DataFrame with outcome= and groups=, or a fitted multilevel model.")
    if not outcome:
        raise ValueError(
            "Give outcome=, the column to compute the ICC for. " + _column_hint(list(data.columns))
        )
    if outcome not in data.columns:
        raise ValueError(
            f"The outcome column {outcome!r} is not in the data. " + _column_hint(list(data.columns))
        )
    fit = multilevel(f"Q('{outcome}') ~ 1", data, groups, reml=reml, slope_checks=False)
    assert fit.icc_null is not None  # noqa: S101 - always set by _build
    fit.icc_null.outcome = outcome
    return fit.icc_null


def _random_signature(res: Any) -> tuple[set[str], set[str]]:
    return set(S.re_names(res.model)), set(S.vc_names(res.model))


def compare_multilevel(*models: Any, refit: bool | None = None) -> MultilevelComparison:
    """Likelihood-ratio tests and AIC/BIC for nested multilevel models.

    Parameters
    ----------
    *models : MultilevelResult or statsmodels MixedLMResults
        Two or more models fitted to the same rows with the same groups,
        each containing the one before it (they are sorted by size).
    refit : bool, optional
        ``None`` (default): refit by ML when the fixed effects differ (as
        R's ``anova()`` must), compare REML fits directly when only the
        random part differs. ``True``: always refit by ML (as
        ``anova(m0, m1)`` in lme4). ``False``: never refit.

    Returns
    -------
    MultilevelComparison

    Raises
    ------
    ValueError
        If fewer than two models are given, or they were fitted to different
        rows or groups.

    Notes
    -----
    When a step adds one random effect (a variance, with its covariances),
    the usual chi-squared p-value is too large, because a variance cannot be
    below 0. ``p_boundary`` uses the 50:50 mixture of chi-squared with
    ``df - 1`` and ``df`` degrees of freedom (Self & Liang, 1987; Stram &
    Lee, 1994; Snijders & Bosker, 2012).
    """
    if len(models) < 2:
        raise ValueError(
            "compare_multilevel() needs at least two models, for example compare_multilevel(m0, m1)."
        )
    fits = []
    for m in models:
        if isinstance(m, MultilevelResult):
            fits.append(m)
        elif _is_mixedlm_result(m):
            fits.append(from_statsmodels(m, slope_checks=False))
        else:
            raise TypeError(
                "compare_multilevel() takes results of pm.multilevel() or statsmodels MixedLM fits."
            )
    n0 = fits[0].n_obs
    lab0 = np.asarray(fits[0].result.model.groups).astype(str)
    for f in fits[1:]:
        if f.n_obs != n0 or not np.array_equal(np.asarray(f.result.model.groups).astype(str), lab0):
            raise ValueError(
                "The models were fitted to different rows or groups, so they cannot be compared. Fit them to "
                "the same data (drop rows with missing values first)."
            )
    fits = sorted(fits, key=lambda f: f.n_params)
    fixed_sets = [set(f.fixed.index) for f in fits]
    same_fixed = all(s == fixed_sets[0] for s in fixed_sets)
    all_reml = all(f.reml for f in fits)
    use_ml = bool(refit) if refit is not None else not (same_fixed and all_reml)
    method = "ML" if use_ml else ("REML" if all_reml else "ML")
    lls = []
    for f in fits:
        if use_ml and f.reml:
            r_ml, _ = S.fit_quietly(f.result.model, reml=False)
            lls.append(float(r_ml.llf))
        else:
            lls.append(float(f.loglik))
    rows = []
    steps: list[dict[str, Any]] = []
    for i, f in enumerate(fits):
        ll = lls[i]
        k = f.n_params
        row: dict[str, Any] = {
            "model": f.formula,
            "n_params": k,
            "loglik": ll,
            "aic": -2 * ll + 2 * k,
            "bic": -2 * ll + math.log(f.n_obs) * k,
            "deviance": -2 * ll,
            "lr": np.nan,
            "df": np.nan,
            "p_value": np.nan,
            "p_boundary": np.nan,
        }
        if i:
            prev = fits[i - 1]
            dfd = k - prev.n_params
            re_a, vc_a = _random_signature(prev.result)
            re_b, vc_b = _random_signature(f.result)
            nested = fixed_sets[i - 1] <= fixed_sets[i] and re_a <= re_b and vc_a <= vc_b and dfd > 0
            lr = max(2 * (ll - lls[i - 1]), 0.0)
            p = float(stats.chi2.sf(lr, dfd)) if nested else np.nan
            same_fx = fixed_sets[i - 1] == fixed_sets[i]
            one_more = (len(re_b - re_a) == 1 and not (vc_b - vc_a) and dfd == len(re_b)) or (
                len(vc_b - vc_a) == 1 and not (re_b - re_a) and dfd == 1
            )
            pb = S.mixture_p(lr, dfd) if nested and same_fx and one_more else np.nan
            row.update({"lr": lr, "df": dfd, "p_value": p, "p_boundary": pb})
            steps.append(
                {
                    "small": prev.formula,
                    "big": f.formula,
                    "lr": lr,
                    "df": dfd,
                    "p": p,
                    "p_boundary": pb,
                    "nested": nested,
                    "random_step": same_fx,
                    "index": i + 1,
                }
            )
        rows.append(row)
    return MultilevelComparison(table=pd.DataFrame(rows), method=method, models=fits, steps=steps)


def group_center(data: pd.DataFrame, columns: str | list[str], groups: str) -> pd.DataFrame:
    """Add group means and group-mean-centred versions of level-1 predictors.

    For each column ``x`` it adds ``x_mean`` (the mean of x in the row's
    group, a level-2 predictor) and ``x_within`` (x minus its group mean).
    Putting both in a multilevel model separates the within-group effect from
    the between-group effect (Enders & Tofighi, 2007).

    Returns a copy of the data; the original is not changed.

    Raises
    ------
    ValueError
        If a column or the groups column is missing.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    cols = [columns] if isinstance(columns, str) else list(columns)
    missing = [c for c in [*cols, groups] if c not in data.columns]
    if missing:
        raise ValueError(f"Column(s) {missing} are not in the data. " + _column_hint(list(data.columns)))
    out = data.copy()
    for c in cols:
        mean = out.groupby(groups)[c].transform("mean")
        out[f"{c}_mean"] = mean
        out[f"{c}_within"] = out[c] - mean
    return out


# ---------------------------------------------------------------------------------------------------
# Reading (sections)
# ---------------------------------------------------------------------------------------------------


def _fixed_line(fit: MultilevelResult, term: str, alpha: float) -> Text:
    row = fit.fixed.loc[term]
    b, lo, hi, p = float(row["estimate"]), float(row["ci_low"]), float(row["ci_high"]), float(row["p_value"])
    lvl = f"{fit.ci * 100:g}%"
    y = fit.outcome
    if term == "(Intercept)":
        return (
            f"(Intercept): the expected {y} is {_n(b)} for a typical group when every predictor is 0 "
            f"({lvl} CI {_n(lo)} to {_n(hi)}).",
            f"(Intercept): nilai {y} yang diharapkan adalah {_n(b)} untuk kelompok yang khas ketika semua "
            f"prediktor bernilai 0 (CI {lvl} {_n(lo)} sampai {_n(hi)}).",
        )
    clear = p < alpha
    up = b >= 0
    sig_en = "clearly different from zero" if clear else "not clearly different from zero"
    sig_id = "jelas berbeda dari nol" if clear else "tidak jelas berbeda dari nol"
    stat = "t" if fit.df_method == "Satterthwaite" else "z"
    df_txt = f", df = {_n(float(row['df']), 1)}" if fit.df_method == "Satterthwaite" else ""
    nums = f"{lvl} CI {_n(lo)} to {_n(hi)}, {stat} = {_n(float(row['statistic']), 2)}{df_txt}, {p_phrase(p)}"
    nums_id = (
        f"CI {lvl} {_n(lo)} sampai {_n(hi)}, {stat} = {_n(float(row['statistic']), 2)}{df_txt}, {p_phrase(p)}"
    )
    if _is_dummy_name(term):
        return (
            f"{term}: rows in this category have a {_n(abs(b))} {'higher' if up else 'lower'} {y} than the "
            f"reference category, on average ({nums}); {sig_en}.",
            f"{term}: baris pada kategori ini memiliki {y} {_n(abs(b))} lebih {'tinggi' if up else 'rendah'} "
            f"daripada kategori pembanding, rata-rata ({nums_id}); {sig_id}.",
        )
    names = [_term(n) for n in fit.result.model.exog_names]
    if term in names:
        col = np.asarray(fit.result.model.exog, dtype=float)[:, names.index(term)]
        if set(np.unique(col)) <= {0.0, 1.0}:
            return (
                f"{term}: rows with {term} = 1 have a {_n(abs(b))} {'higher' if up else 'lower'} {y} than rows "
                f"with {term} = 0, on average, with the other predictors held the same ({nums}); {sig_en}.",
                f"{term}: baris dengan {term} = 1 memiliki {y} {_n(abs(b))} lebih {'tinggi' if up else 'rendah'} "
                f"daripada baris dengan {term} = 0, rata-rata, dengan prediktor lain dianggap tetap ({nums_id}); "
                f"{sig_id}.",
            )
    return (
        f"{term}: one unit more goes with a {_n(abs(b))} {'higher' if up else 'lower'} {y}, on average, with "
        f"the other predictors held the same ({nums}); {sig_en}.",
        f"{term}: setiap tambahan satu unit diikuti {y} yang {_n(abs(b))} lebih {'tinggi' if up else 'rendah'}, "
        f"rata-rata, dengan prediktor lain dianggap tetap ({nums_id}); {sig_id}.",
    )


def _sections(fit: MultilevelResult, alpha: float) -> list[Section]:
    secs: list[Section] = []
    sizes = fit.group_sizes
    data_lines: list[Text | Msg] = [
        (
            (
                f"{fit.n_obs} rows in {fit.n_groups} groups of {fit.groups} ({int(sizes.min())} to "
                f"{int(sizes.max())} rows per group, {_n(float(sizes.mean()), 1)} on average)."
                if sizes.min() != sizes.max()
                else f"{fit.n_obs} rows in {fit.n_groups} groups of {fit.groups}, {int(sizes.min())} rows in each."
            ),
            (
                f"{fit.n_obs} baris dalam {fit.n_groups} kelompok {fit.groups} ({int(sizes.min())} sampai "
                f"{int(sizes.max())} baris per kelompok, rata-rata {_n(float(sizes.mean()), 1)})."
                if sizes.min() != sizes.max()
                else f"{fit.n_obs} baris dalam {fit.n_groups} kelompok {fit.groups}, masing-masing {int(sizes.min())} baris."
            ),
        ),
        (
            (
                "Estimated by REML (restricted maximum likelihood), the usual choice because it gives fairer "
                "variance estimates, especially with few groups."
            )
            if fit.reml
            else "Estimated by ML (maximum likelihood), which lets you compare models with different fixed effects.",
            (
                "Diestimasi dengan REML (restricted maximum likelihood), pilihan yang lazim karena memberi "
                "estimasi varians yang lebih adil, terutama bila kelompoknya sedikit."
            )
            if fit.reml
            else (
                "Diestimasi dengan ML (maximum likelihood), yang memungkinkan perbandingan model dengan efek "
                "tetap yang berbeda."
            ),
        ),
    ]
    if fit.n_dropped:
        data_lines.append(
            (
                (
                    "1 row with a missing value in the model's columns was left out."
                    if fit.n_dropped == 1
                    else f"{fit.n_dropped} rows with missing values in the model's columns were left out."
                ),
                f"{fit.n_dropped} baris yang punya nilai kosong pada kolom model tidak diikutkan.",
            )
        )
    secs.append(Section(title=("The data", "Data"), lines=list(data_lines)))

    # fixed effects
    flines: list[Text | Msg] = [_fixed_line(fit, t, alpha) for t in fit.fixed.index]
    if fit.df_method == "Satterthwaite":
        flines.append(
            (
                "Degrees of freedom (df) come from Satterthwaite's method, as in R's lmerTest (Kuznetsova et "
                "al., 2017). They allow for how many groups there are, so with few groups the intervals are "
                "wider and fairer than a plain z test.",
                "Derajat bebas (df) dihitung dengan metode Satterthwaite, seperti lmerTest di R (Kuznetsova et "
                "al., 2017). Metode ini memperhitungkan jumlah kelompok, sehingga bila kelompoknya sedikit "
                "intervalnya lebih lebar dan lebih adil daripada uji z biasa.",
            )
        )
    else:
        flines.append(
            (
                "p-values and intervals use the normal distribution (Wald z), because Satterthwaite's degrees "
                "of freedom could not be computed for this fit (the variance estimates are at or near a "
                "boundary). With few groups, z-based p-values are a little too optimistic.",
                "p-value dan interval memakai distribusi normal (Wald z), karena derajat bebas Satterthwaite "
                "tidak bisa dihitung untuk model ini (estimasi variansnya berada di atau dekat batas). Bila "
                "kelompoknya sedikit, p-value berbasis z sedikit terlalu optimistis.",
            )
        )
    flines.append(
        (
            "std_estimate is the effect in standard deviations: estimate x SD of the predictor / SD of the "
            "outcome, handy to compare predictors on different scales.",
            "std_estimate adalah efek dalam satuan standar deviasi: estimasi x SD prediktor / SD outcome, "
            "berguna untuk membandingkan prediktor yang skalanya berbeda.",
        )
    )
    secs.append(
        Section(
            title=(
                "Fixed effects: the average relationships",
                "Efek tetap (fixed effects): hubungan rata-rata",
            ),
            lines=list(flines),
            table=fit.fixed,
            table_id_columns={
                "estimate": "estimasi",
                "statistic": "statistik",
                "ci_low": "ci_bawah",
                "ci_high": "ci_atas",
            },
        )
    )
    aov = fit.anova()
    multi = aov[aov["num_df"] > 1]
    if len(multi):
        alines: list[Text | Msg] = []
        for term, row in multi.iterrows():
            clear = float(row["p_value"]) < alpha
            dft = f"{int(row['num_df'])} and {_n(float(row['den_df']), 1)}"
            dft_id = f"{int(row['num_df'])} dan {_n(float(row['den_df']), 1)}"
            alines.append(
                (
                    f"{term}: taken together, its categories "
                    f"{'clearly differ' if clear else 'do not clearly differ'} in {fit.outcome} (F = "
                    f"{_n(float(row['F']), 2)} with {dft} degrees of freedom, {p_phrase(float(row['p_value']))}).",
                    f"{term}: secara bersama-sama, kategori-kategorinya "
                    f"{'jelas berbeda' if clear else 'tidak jelas berbeda'} dalam {fit.outcome} (F = "
                    f"{_n(float(row['F']), 2)} dengan derajat bebas {dft_id}, {p_phrase(float(row['p_value']))}).",
                )
            )
        alines.append(
            (
                "A predictor with several categories has one coefficient per category; this F test asks whether "
                "they are all 0 at once, with Satterthwaite's degrees of freedom (as anova() in R's lmerTest).",
                "Prediktor dengan beberapa kategori punya satu koefisien per kategori; uji F ini menanyakan apakah "
                "semuanya sekaligus 0, dengan derajat bebas Satterthwaite (seperti anova() di lmerTest R).",
            )
        )
        secs.append(
            Section(
                title=("Tests of whole predictors (F tests)", "Uji prediktor secara utuh (uji F)"),
                lines=alines,
                table=fit.anova(),
            )
        )

    # random effects
    rlines: list[Text | Msg] = []
    for _, row in fit.random.iterrows():
        sd = float(row["sd"])
        term = str(row["term"])
        if row["kind"] == "residual":
            rlines.append(
                (
                    f"Within groups, rows vary around their own group's line with an SD (standard deviation) of "
                    f"{_n(sd)} (the residual).",
                    f"Di dalam kelompok, baris-baris bervariasi di sekitar garis kelompoknya dengan SD (standar "
                    f"deviasi) {_n(sd)} (residual).",
                )
            )
        elif term == "(Intercept)":
            b0 = float(fit.fixed.loc["(Intercept)", "estimate"]) if "(Intercept)" in fit.fixed.index else 0.0
            rlines.append(
                (
                    f"Groups differ in their starting point (random intercept) with an SD of {_n(sd)}: if the "
                    f"group effects are bell-shaped, about 95% of {fit.groups} groups have an intercept between "
                    f"{_n(b0 - 1.96 * sd)} and {_n(b0 + 1.96 * sd)}.",
                    f"Kelompok berbeda dalam titik awalnya (random intercept) dengan SD {_n(sd)}: bila efek "
                    f"kelompok berbentuk lonceng, sekitar 95% kelompok {fit.groups} punya intercept antara "
                    f"{_n(b0 - 1.96 * sd)} dan {_n(b0 + 1.96 * sd)}.",
                )
            )
        elif term in fit.fixed.index:
            b = float(fit.fixed.loc[term, "estimate"])
            rlines.append(
                (
                    f"The effect of {term} differs between groups (random slope) with an SD of {_n(sd)}: in "
                    f"about 95% of groups the slope lies between {_n(b - 1.96 * sd)} and {_n(b + 1.96 * sd)}, "
                    f"around the average {_n(b)}.",
                    f"Efek {term} berbeda antar-kelompok (random slope) dengan SD {_n(sd)}: pada sekitar 95% "
                    f"kelompok kemiringannya antara {_n(b - 1.96 * sd)} dan {_n(b + 1.96 * sd)}, di sekitar "
                    f"rata-rata {_n(b)}.",
                )
            )
        else:
            rlines.append(
                (
                    f"{term}: variance {_n(float(row['variance']))}, SD {_n(sd)}.",
                    f"{term}: varians {_n(float(row['variance']))}, SD {_n(sd)}.",
                )
            )
    for _, crow in fit.correlations.iterrows():
        r = float(crow["correlation"])
        t1, t2 = str(crow["term_1"]), str(crow["term_2"])
        if abs(r) < 0.3:
            how = ("are hardly related", "hampir tidak berhubungan")
        elif r > 0:
            how = (
                "go together: groups high on one tend to be high on the other",
                "searah: kelompok yang tinggi pada satu cenderung tinggi pada yang lain",
            )
        else:
            how = (
                "go in opposite directions: groups high on one tend to be low on the other",
                "berlawanan arah: kelompok yang tinggi pada satu cenderung rendah pada yang lain",
            )
        rlines.append(
            (
                f"The group effects for {t1} and {t2} correlate {_n(r, 2)}, so they {how[0]}.",
                f"Efek kelompok untuk {t1} dan {t2} berkorelasi {_n(r, 2)}, jadi keduanya {how[1]}.",
            )
        )
    rlines.append(
        (
            f"The intervals for the SDs ({fit.ci * 100:g}%) are Wald intervals on the log scale (on the Fisher z "
            "scale for correlations), so they never go below 0. For profile-likelihood intervals, as lme4's "
            "confint(), use fit.profile_ci().",
            f"Interval untuk SD ({fit.ci * 100:g}%) adalah interval Wald pada skala log (skala Fisher z untuk "
            "korelasi), sehingga tidak pernah di bawah 0. Untuk interval profile likelihood, seperti confint() di "
            "lme4, pakai fit.profile_ci().",
        )
    )
    secs.append(
        Section(
            title=(
                "Random effects: how much groups differ",
                "Efek acak (random effects): seberapa besar kelompok berbeda",
            ),
            lines=list(rlines),
            table=fit.random.set_index(["group", "term"]),
            table_id_columns={"kind": "jenis", "variance": "varians"},
        )
    )
    if len(fit.correlations):
        secs.append(
            Section(
                title=("Correlations between random effects", "Korelasi antar-efek acak"),
                lines=[],
                table=fit.correlations.set_index(["group", "term_1", "term_2"]),
                table_id_columns={"covariance": "kovarians", "correlation": "korelasi"},
            )
        )

    # ICC
    if fit.icc_null is not None:
        isec = fit.icc_null._section()
        lines = list(isec.lines)
        lines.append(
            (
                f"In this model, the group effects account for {_pct(fit.icc_adjusted)} of the variation left "
                f"after the fixed effects (adjusted ICC = {_n(fit.icc_adjusted)}) and {_pct(fit.icc_unadjusted)} "
                f"of all variation (unadjusted ICC = {_n(fit.icc_unadjusted)}), as in R's performance::icc "
                "(Nakagawa et al., 2017)."
                + (
                    " With random slopes, these count the slopes at the observed values of the predictors."
                    if fit.result.model.k_re > 1
                    else ""
                ),
                f"Dalam model ini, efek kelompok menjelaskan {_pct_id(fit.icc_adjusted)} variasi yang tersisa "
                f"setelah efek tetap (ICC disesuaikan = {_n(fit.icc_adjusted)}) dan {_pct_id(fit.icc_unadjusted)} "
                f"dari seluruh variasi (ICC tidak disesuaikan = {_n(fit.icc_unadjusted)}), seperti "
                "performance::icc di R (Nakagawa et al., 2017)."
                + (
                    " Dengan random slope, nilai ini menghitung slope pada nilai prediktor yang teramati."
                    if fit.result.model.k_re > 1
                    else ""
                ),
            )
        )
        secs.append(
            Section(
                title=(
                    "Intraclass correlation (ICC) and design effect",
                    "Korelasi intrakelas (ICC) dan design effect",
                ),
                lines=lines,
            )
        )

    # R2 and explained variance
    ex = fit.explained
    nh = float(ex.attrs.get("harmonic_group_size", np.nan))
    r2lines: list[Text | Msg] = [
        (
            f"Marginal R-squared = {_n(fit.r2_marginal)}: the fixed effects alone explain {_pct(fit.r2_marginal)} "
            f"of the variation in {fit.outcome}. Conditional R-squared = {_n(fit.r2_conditional)}: fixed and "
            f"random effects together explain {_pct(fit.r2_conditional)} (Nakagawa & Schielzeth, 2013).",
            f"R-kuadrat marginal = {_n(fit.r2_marginal)}: efek tetap saja menjelaskan {_pct_id(fit.r2_marginal)} "
            f"variasi {fit.outcome}. R-kuadrat kondisional = {_n(fit.r2_conditional)}: efek tetap dan efek acak "
            f"bersama-sama menjelaskan {_pct_id(fit.r2_conditional)} (Nakagawa & Schielzeth, 2013).",
        ),
        (
            f"Against the empty model, the within-group (level-1) variance fell by "
            f"{_pct(float(ex.loc['prv_level1', 'value']))} and the between-group intercept (level-2) variance "
            f"by {_pct(float(ex.loc['prv_level2', 'value']))} (proportional reduction in variance; Raudenbush & "
            "Bryk, 2002). A negative value means that variance went up, which can happen when a predictor "
            "differs mostly within groups.",
            f"Dibanding model kosong, varians di dalam kelompok (level 1) turun "
            f"{_pct_id(float(ex.loc['prv_level1', 'value']))} dan varians intercept antar-kelompok (level 2) "
            f"turun {_pct_id(float(ex.loc['prv_level2', 'value']))} (proportional reduction in variance; "
            "Raudenbush & Bryk, 2002). Nilai negatif berarti varians itu justru naik, yang bisa terjadi bila "
            "prediktor lebih banyak berbeda di dalam kelompok.",
        ),
        (
            f"Snijders and Bosker's R-squared: level 1 = {_n(float(ex.loc['r2_level1', 'value']))} (how much better "
            f"single rows are predicted), level 2 = {_n(float(ex.loc['r2_level2', 'value']))} (how much better group "
            f"averages are predicted, using a typical group size of {_n(nh, 1)}, the harmonic mean; Snijders & "
            "Bosker, 2012)."
            + (
                " Computed from the random-intercept version of the model, as they advise."
                if str(ex.iloc[0]["from"]) != "this model"
                else ""
            ),
            f"R-kuadrat Snijders dan Bosker: level 1 = {_n(float(ex.loc['r2_level1', 'value']))} (seberapa lebih "
            f"baik tiap baris diprediksi), level 2 = {_n(float(ex.loc['r2_level2', 'value']))} (seberapa lebih "
            f"baik rata-rata kelompok diprediksi, memakai ukuran kelompok khas {_n(nh, 1)}, yaitu rata-rata "
            "harmonik; Snijders & Bosker, 2012)."
            + (
                " Dihitung dari versi random intercept model ini, sesuai saran mereka."
                if str(ex.iloc[0]["from"]) != "this model"
                else ""
            ),
        ),
        (
            f"Log-likelihood ({'REML' if fit.reml else 'ML'}) = {_n(fit.loglik, 2)}, AIC = {_n(fit.aic, 2)}, "
            f"BIC = {_n(fit.bic, 2)}, {fit.n_params} parameters.",
            f"Log-likelihood ({'REML' if fit.reml else 'ML'}) = {_n(fit.loglik, 2)}, AIC = {_n(fit.aic, 2)}, "
            f"BIC = {_n(fit.bic, 2)}, {fit.n_params} parameter.",
        ),
    ]
    secs.append(
        Section(
            title=(
                "How much the model explains (R-squared)",
                "Seberapa banyak yang dijelaskan model (R-kuadrat)",
            ),
            lines=list(r2lines),
            table=ex[["value"]],
            table_id_columns={"value": "nilai"},
        )
    )

    # BLUPs
    first = S.re_names(fit.result.model)[:1]
    blines: list[Text | Msg] = [
        (
            "BLUPs (best linear unbiased predictions) are each group's estimated distance from the average. "
            "Groups with few rows are pulled toward 0 (shrinkage), because there is less information about them. "
            "The _sd columns give each prediction's uncertainty.",
            "BLUP (best linear unbiased prediction) adalah perkiraan jarak tiap kelompok dari rata-rata. "
            "Kelompok dengan sedikit baris ditarik ke arah 0 (shrinkage), karena informasinya lebih sedikit. "
            "Kolom _sd menunjukkan ketidakpastian tiap prediksi.",
        )
    ]
    table = None
    if first:
        col = first[0]
        bl = fit.blups.sort_values(col)
        lo_g, hi_g = bl.index[0], bl.index[-1]
        blines.append(
            (
                f"Highest {col}: group {hi_g} ({_n(float(bl[col].iloc[-1]), 2)}); lowest: group {lo_g} "
                f"({_n(float(bl[col].iloc[0]), 2)}). The table shows the 5 highest and 5 lowest; "
                "fit.group_effects() has every group.",
                f"{col} tertinggi: kelompok {hi_g} ({_n(float(bl[col].iloc[-1]), 2)}); terendah: kelompok {lo_g} "
                f"({_n(float(bl[col].iloc[0]), 2)}). Tabel menampilkan 5 tertinggi dan 5 terendah; "
                "fit.group_effects() berisi semua kelompok.",
            )
        )
        table = pd.concat([bl.tail(5).iloc[::-1], bl.head(5)]) if len(bl) > 10 else bl.iloc[::-1]
    secs.append(
        Section(
            title=("Each group's own effects (BLUPs)", "Efek masing-masing kelompok (BLUP)"),
            lines=list(blines),
            table=table,
        )
    )
    if len(fit.slope_tests):
        tab = fit.slope_tests.set_index(["term", "action"])
        secs.append(
            Section(
                title=(
                    "Random slopes: worth adding or keeping?",
                    "Random slope: perlu ditambah atau dipertahankan?",
                ),
                lines=[
                    (
                        "Each row is a likelihood-ratio test for adding (or dropping) one random slope. p_value "
                        "uses the 50:50 chi-bar-squared mixture, because a variance cannot be below 0 (Stram & "
                        "Lee, 1994); p_naive is the plain chi-squared p-value, which is too large.",
                        "Tiap baris adalah uji likelihood-ratio untuk menambah (atau membuang) satu random slope. "
                        "p_value memakai campuran chi-bar-kuadrat 50:50, karena varians tidak mungkin di bawah 0 "
                        "(Stram & Lee, 1994); p_naive adalah p-value chi-kuadrat biasa, yang terlalu besar.",
                    )
                ],
                table=tab,
            )
        )
    return secs


# ---------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------


def _convergence_check(fit: MultilevelResult) -> Result:
    warns = [w for w in fit.fit_warnings if "converge" in w.lower() or "hessian" in w.lower()]
    problem = not fit.converged
    if problem:
        shown = "; ".join(w.split("\n")[0][:120] for w in warns) or "the optimiser did not converge"
        verdict = (
            f"The fit gave a warning: {shown}.",
            f"Proses estimasi memberi peringatan: {shown}.",
        )
        meaning = (
            "The optimiser may have stopped before reaching the best estimates, so the numbers may not be "
            "trustworthy. This often comes from predictors on very different scales or a random part that is "
            "too complex for the data.",
            "Optimizer mungkin berhenti sebelum mencapai estimasi terbaik, sehingga angkanya belum tentu bisa "
            "dipercaya. Ini sering terjadi karena prediktor berskala sangat berbeda atau bagian acak yang terlalu "
            "rumit untuk datanya.",
        )
        nxt = (
            "Rescale predictors (for example divide income by 1,000, or standardise), then refit. If the warning "
            "stays, simplify the random part (drop a random slope or fit it uncorrelated) and compare the results.",
            "Ubah skala prediktor (misalnya pendapatan dibagi 1.000, atau distandarkan), lalu estimasi ulang. Jika "
            "peringatan tetap muncul, sederhanakan bagian acak (buang random slope atau buat tidak berkorelasi) "
            "dan bandingkan hasilnya.",
        )
    else:
        verdict = (
            (
                "The fit converged."
                + (" statsmodels warned along the way, but the final fit converged." if warns else "")
            ),
            (
                "Estimasi konvergen."
                + (
                    " statsmodels sempat memberi peringatan, tetapi estimasi akhirnya konvergen."
                    if warns
                    else ""
                )
            ),
        )
        meaning = (
            "The optimiser reached its best estimates, so the numbers can be read as they are.",
            "Optimizer mencapai estimasi terbaiknya, sehingga angka-angkanya bisa dibaca apa adanya.",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
    return bi_result(
        key="mlm_convergence",
        outcome="warning" if problem else "ok",
        test=("Convergence of the fit", "Konvergensi estimasi"),
        checks=(
            "Whether the computer found the best estimates. Mixed models are fitted step by step, and the steps "
            "can stop early.",
            "Apakah komputer menemukan estimasi terbaik. Model campuran diestimasi selangkah demi selangkah, dan "
            "langkahnya bisa berhenti terlalu dini.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={"warnings": list(fit.fit_warnings), "converged": fit.converged},
    )


def _singular_check(fit: MultilevelResult) -> Result:
    small = []
    for _, row in fit.random.iterrows():
        if row["kind"] != "residual" and float(row["sd"]) < 1e-4 * math.sqrt(fit.residual_variance):
            small.append(str(row["term"]) or "?")
    big_r = [
        f"{r.term_1}/{r.term_2}" for r in fit.correlations.itertuples() if abs(float(r.correlation)) > 0.99
    ]
    problem = fit.singular or bool(small) or bool(big_r)
    if problem:
        which = ", ".join(small + big_r) or "the random part"
        verdict = (
            f"The fit is singular: {which} is at the edge of what is possible (a variance of about 0, or a "
            "correlation of about +1 or -1).",
            f"Estimasinya singular: {which} berada di batas yang mungkin (varians sekitar 0, atau korelasi sekitar "
            "+1 atau -1).",
        )
        meaning = (
            "The data do not support the random part as written. The fixed effects are usually still fine, but "
            "the variances, the ICC and the p-values that depend on them are less trustworthy (Bates et al., "
            "2015).",
            "Data tidak mendukung bagian acak seperti yang ditulis. Efek tetap biasanya masih baik, tetapi "
            "varians, ICC, dan p-value yang bergantung padanya kurang bisa dipercaya (Bates et al., 2015).",
        )
        nxt = (
            "Simplify the random part: drop the random slope whose variance is about 0, or fit it without the "
            "correlation (vc_formula), then compare with pm.compare_multilevel(). Run pm.advise(fit) for the "
            "options.",
            "Sederhanakan bagian acak: buang random slope yang variansnya sekitar 0, atau estimasi tanpa korelasi "
            "(vc_formula), lalu bandingkan dengan pm.compare_multilevel(). Jalankan pm.advise(fit) untuk melihat "
            "pilihan.",
        )
    else:
        verdict = (
            "The fit is not singular: every variance is clearly above 0 and no correlation is +1 or -1.",
            "Estimasi tidak singular: semua varians jelas di atas 0 dan tidak ada korelasi yang +1 atau -1.",
        )
        meaning = (
            "The data support the random part as written.",
            "Data mendukung bagian acak seperti yang ditulis.",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
    return bi_result(
        key="mlm_singular",
        outcome="singular" if problem else "ok",
        test=("Singular fit (variance at the boundary)", "Estimasi singular (varians di batas)"),
        checks=(
            "Whether a variance of the random part was estimated as 0 or a correlation as +1 or -1, as lme4's "
            "isSingular() checks.",
            "Apakah ada varians bagian acak yang diestimasi 0 atau korelasi +1 atau -1, seperti pemeriksaan "
            "isSingular() di lme4.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={"zero_variances": small, "extreme_correlations": big_r},
    )


def _groups_check(fit: MultilevelResult) -> Result:
    g = fit.n_groups
    if g < 5:
        problem: bool | None = True
        outcome = "very_few"
        verdict = (
            f"Only {g} groups: too few to estimate how much groups differ.",
            f"Hanya {g} kelompok: terlalu sedikit untuk mengestimasi seberapa besar kelompok berbeda.",
        )
        meaning = (
            "With fewer than about 5 groups, the between-group variance is mostly guesswork, so the random part "
            "adds little (McNeish & Stapleton, 2016).",
            "Dengan kurang dari sekitar 5 kelompok, varians antar-kelompok sebagian besar hanya tebakan, sehingga "
            "bagian acak tidak banyak membantu (McNeish & Stapleton, 2016).",
        )
        nxt = (
            "Treat the groups as fixed effects instead: add them as dummy variables, for example "
            "smf.ols('y ~ x + C(group)', df).fit(). Run pm.advise(fit) for the options.",
            "Perlakukan kelompok sebagai efek tetap: masukkan sebagai variabel dummy, misalnya "
            "smf.ols('y ~ x + C(group)', df).fit(). Jalankan pm.advise(fit) untuk melihat pilihan.",
        )
    elif g < 30:
        problem = None
        outcome = "few"
        verdict = (
            f"{g} groups: enough to fit the model, but few for conclusions about the groups.",
            f"{g} kelompok: cukup untuk mengestimasi model, tetapi sedikit untuk kesimpulan tentang kelompok.",
        )
        meaning = (
            "Fixed effects are fine with this many groups, especially with REML and Satterthwaite degrees of "
            "freedom (used here). The standard errors of the group-level variances are too small with 50 or "
            "fewer groups (Maas & Hox, 2005), and effects of group-level predictors are imprecise (McNeish & "
            "Stapleton, 2016).",
            "Efek tetap masih baik dengan jumlah kelompok ini, terutama dengan REML dan derajat bebas "
            "Satterthwaite (yang dipakai di sini). Standard error varians tingkat kelompok terlalu kecil bila "
            "kelompoknya 50 atau kurang (Maas & Hox, 2005), dan efek prediktor tingkat kelompok kurang presisi "
            "(McNeish & Stapleton, 2016).",
        )
        nxt = (
            "Keep REML, report Satterthwaite p-values, and interpret group-level variances with care. More "
            "groups help more than more rows per group.",
            "Tetap pakai REML, laporkan p-value Satterthwaite, dan tafsirkan varians tingkat kelompok dengan "
            "hati-hati. Menambah jumlah kelompok lebih membantu daripada menambah baris per kelompok.",
        )
    else:
        problem = False
        outcome = "ok"
        verdict = (
            f"{g} groups: enough for the usual multilevel conclusions.",
            f"{g} kelompok: cukup untuk kesimpulan multilevel yang lazim.",
        )
        meaning = (
            "With 30 or more groups the fixed effects and their standard errors are trustworthy; for precise "
            "group-level variances about 50 or more groups are better (Maas & Hox, 2005).",
            "Dengan 30 kelompok atau lebih, efek tetap dan standard error-nya bisa dipercaya; untuk varians "
            "tingkat kelompok yang presisi, sekitar 50 kelompok atau lebih lebih baik (Maas & Hox, 2005).",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
    return bi_result(
        key="mlm_groups",
        outcome=outcome,
        test=("Number of groups", "Jumlah kelompok"),
        checks=(
            "Whether there are enough groups. A multilevel model learns how groups differ from the groups "
            "themselves, so the number of groups matters more than the number of rows.",
            "Apakah jumlah kelompok cukup. Model multilevel mempelajari perbedaan antar-kelompok dari "
            "kelompok-kelompok itu sendiri, jadi jumlah kelompok lebih penting daripada jumlah baris.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic_name="groups",
        how_to_read=(
            "Below 5 groups: too few; 5 to 29: usable with care; 30 or more: fine (Maas & Hox, 2005; McNeish & "
            "Stapleton, 2016).",
            "Di bawah 5 kelompok: terlalu sedikit; 5 sampai 29: bisa dipakai dengan hati-hati; 30 atau lebih: baik "
            "(Maas & Hox, 2005; McNeish & Stapleton, 2016).",
        ),
        details={
            "n_groups": g,
            "min_size": int(fit.group_sizes.min()),
            "max_size": int(fit.group_sizes.max()),
        },
    )


def _icc_check(ic: ICCResult, alpha: float) -> Result:
    small = ic.design_effect < 2
    weak = ic.lrt_p_value >= alpha
    if small:
        problem: bool | None = None
        outcome = "small"
        verdict = (
            f"The ICC is small ({ic.icc:.3f}) and the design effect is {_n(ic.design_effect, 2)}, below 2 "
            f"(random intercept test: {p_phrase(ic.lrt_p_value)}).",
            f"ICC kecil ({ic.icc:.3f}) dan design effect {_n(ic.design_effect, 2)}, di bawah 2 (uji random "
            f"intercept: {p_phrase(ic.lrt_p_value)}).",
        )
        meaning = (
            "Rows from the same group are only a little alike. Muthén & Satorra (1995) suggest that with a "
            "design effect below 2, ignoring the grouping does little harm, so an ordinary regression with "
            "cluster-robust standard errors may be enough.",
            "Baris dari kelompok yang sama hanya sedikit mirip. Muthén & Satorra (1995) menyarankan bahwa bila "
            "design effect di bawah 2, mengabaikan pengelompokan tidak banyak merugikan, sehingga regresi biasa "
            "dengan standard error cluster-robust mungkin sudah cukup.",
        )
        nxt = (
            "If your question is about groups (group-level predictors or how groups differ), keep the "
            "multilevel model; it does no harm. Otherwise an OLS with cluster-robust standard errors is a fair, "
            "simpler choice. Run pm.advise(fit) for the options.",
            "Jika pertanyaan Anda tentang kelompok (prediktor tingkat kelompok atau perbedaan antar-kelompok), "
            "pertahankan model multilevel; tidak ada ruginya. Jika tidak, OLS dengan standard error "
            "cluster-robust adalah pilihan yang wajar dan lebih sederhana. Jalankan pm.advise(fit) untuk melihat "
            "pilihan.",
        )
    else:
        problem = False
        outcome = "ok"
        verdict = (
            f"The ICC is {ic.icc:.3f} and the design effect {_n(ic.design_effect, 2)} (2 or more): the grouping "
            f"matters (random intercept test: {p_phrase(ic.lrt_p_value)}).",
            f"ICC = {ic.icc:.3f} dan design effect {_n(ic.design_effect, 2)} (2 atau lebih): pengelompokan "
            f"berpengaruh (uji random intercept: {p_phrase(ic.lrt_p_value)}).",
        )
        meaning = (
            "Rows from the same group are alike enough that an ordinary regression would give standard errors "
            "that are too small. A multilevel model is the right tool.",
            "Baris dari kelompok yang sama cukup mirip sehingga regresi biasa akan memberi standard error yang "
            "terlalu kecil. Model multilevel adalah alat yang tepat.",
        )
        nxt = ("Keep the multilevel model.", "Pertahankan model multilevel.")
    return bi_result(
        key="mlm_icc",
        outcome=outcome + ("_weak" if weak else ""),
        test=(
            "Intraclass correlation (is a multilevel model needed?)",
            "Korelasi intrakelas (perlukah model multilevel?)",
        ),
        checks=(
            f"How alike rows from the same {ic.groups} group are, in a model with no predictors. The ICC is the "
            "share of variation that lies between groups.",
            f"Seberapa mirip baris-baris dari kelompok {ic.groups} yang sama, dalam model tanpa prediktor. ICC "
            "adalah bagian variasi yang ada antar-kelompok.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=ic.icc,
        statistic_name="ICC",
        p_value=ic.lrt_p_value,
        alpha=alpha,
        how_to_read=(
            "Design effect = 1 + (average group size - 1) x ICC. Below 2: the grouping matters little (Muthén & "
            "Satorra, 1995). The p-value tests whether the groups differ at all.",
            "Design effect = 1 + (rata-rata ukuran kelompok - 1) x ICC. Di bawah 2: pengelompokan tidak banyak "
            "berpengaruh (Muthén & Satorra, 1995). p-value menguji apakah kelompok berbeda sama sekali.",
        ),
        details={
            "icc": ic.icc,
            "design_effect": ic.design_effect,
            "lrt": ic.lrt_statistic,
            "mean_group_size": ic.mean_group_size,
        },
    )


def _slope_checks(fit: MultilevelResult, alpha: float) -> list[Result]:
    out: list[Result] = []
    for row in fit.slope_tests.itertuples():
        term, action, lr, dfv, p = (
            str(row.term),
            str(row.action),
            float(row.lr),
            int(row.df),
            float(row.p_value),
        )
        sig = p < alpha
        if action == "add":
            problem: bool | None = bool(sig)
            if sig:
                verdict = (
                    f"A random slope for {term} fits clearly better (chi-squared = {_n(lr, 2)}, df = {dfv}, "
                    f"{p_phrase(p)}): the effect of {term} differs between groups.",
                    f"Random slope untuk {term} jelas lebih cocok (chi-kuadrat = {_n(lr, 2)}, df = {dfv}, "
                    f"{p_phrase(p)}): efek {term} berbeda antar-kelompok.",
                )
                meaning = (
                    f"Without it, the p-value for {term} can be too small, because the model assumes every "
                    "group has the same slope (Barr et al., 2013).",
                    f"Tanpa random slope, p-value {term} bisa terlalu kecil, karena model menganggap semua "
                    "kelompok punya kemiringan yang sama (Barr et al., 2013).",
                )
                nxt = (
                    f"Add it: pm.multilevel(..., re_formula='~ {term}'), then check that the fit is not singular. "
                    "Run pm.advise(fit) for the options.",
                    f"Tambahkan: pm.multilevel(..., re_formula='~ {term}'), lalu periksa bahwa estimasinya tidak "
                    "singular. Jalankan pm.advise(fit) untuk melihat pilihan.",
                )
            else:
                verdict = (
                    f"A random slope for {term} does not fit clearly better (chi-squared = {_n(lr, 2)}, df = {dfv}, "
                    f"{p_phrase(p)}).",
                    f"Random slope untuk {term} tidak jelas lebih cocok (chi-kuadrat = {_n(lr, 2)}, df = {dfv}, "
                    f"{p_phrase(p)}).",
                )
                meaning = (
                    f"The effect of {term} looks about the same in every group, so a random intercept is enough "
                    "for it.",
                    f"Efek {term} tampak kurang lebih sama di setiap kelompok, jadi random intercept sudah cukup "
                    "untuknya.",
                )
                nxt = ("No change needed for this issue.", "Tidak perlu perubahan untuk hal ini.")
        else:
            problem = False if sig else None
            if sig:
                verdict = (
                    f"The random slope for {term} is needed (dropping it fits clearly worse: chi-squared = "
                    f"{_n(lr, 2)}, df = {dfv}, {p_phrase(p)}).",
                    f"Random slope untuk {term} diperlukan (membuangnya membuat model jelas lebih buruk: "
                    f"chi-kuadrat = {_n(lr, 2)}, df = {dfv}, {p_phrase(p)}).",
                )
                meaning = (
                    f"The effect of {term} truly differs between groups.",
                    f"Efek {term} memang berbeda antar-kelompok.",
                )
                nxt = ("Keep the random slope.", "Pertahankan random slope.")
            else:
                verdict = (
                    f"The random slope for {term} is not clearly needed (dropping it: chi-squared = {_n(lr, 2)}, "
                    f"df = {dfv}, {p_phrase(p)}).",
                    f"Random slope untuk {term} tidak jelas diperlukan (bila dibuang: chi-kuadrat = {_n(lr, 2)}, "
                    f"df = {dfv}, {p_phrase(p)}).",
                )
                meaning = (
                    "The data do not show that the slope differs between groups. Keeping it is safe for the "
                    "p-values if the fit is not singular; dropping it gives a simpler model (Matuschek et al., "
                    "2017).",
                    "Data tidak menunjukkan bahwa kemiringannya berbeda antar-kelompok. Mempertahankannya aman "
                    "untuk p-value bila estimasinya tidak singular; membuangnya memberi model yang lebih sederhana "
                    "(Matuschek et al., 2017).",
                )
                nxt = (
                    "Decide by your design: keep it if theory says the effect should vary; drop it if the fit is "
                    "singular or does not converge. Run pm.advise(fit) for the options.",
                    "Putuskan berdasarkan desain Anda: pertahankan bila teori mengatakan efeknya bervariasi; buang "
                    "bila estimasinya singular atau tidak konvergen. Jalankan pm.advise(fit) untuk melihat pilihan.",
                )
        out.append(
            bi_result(
                key="mlm_slope",
                outcome=f"{action}_{'yes' if sig else 'no'}",
                test=(f"Random slope for {term}", f"Random slope untuk {term}"),
                checks=(
                    f"Whether the effect of {term} differs from group to group, by a likelihood-ratio test of the "
                    "model with and without a random slope (p-value with the 50:50 boundary mixture; Stram & Lee, "
                    "1994).",
                    f"Apakah efek {term} berbeda dari kelompok ke kelompok, dengan uji likelihood-ratio model dengan "
                    "dan tanpa random slope (p-value dengan campuran batas 50:50; Stram & Lee, 1994).",
                ),
                verdict=verdict,
                meaning=meaning,
                next_step=nxt,
                problem=problem,
                statistic=lr,
                statistic_name="chi-squared",
                p_value=p,
                alpha=alpha,
                details={"term": term, "action": action, "df": dfv, "p_naive": float(row.p_naive)},
            )
        )
    return out


def _normal_test(values: np.ndarray) -> tuple[str, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size <= 5000:
        w, p = stats.shapiro(v)
        return "Shapiro-Wilk W", float(w), float(p)
    k2, p = stats.normaltest(v)
    return "D'Agostino K2", float(k2), float(p)


def _resid_normal_check(fit: MultilevelResult, alpha: float) -> Result:
    resid = np.asarray(fit.result.resid, dtype=float)
    name, stat, p = _normal_test(resid)
    problem = p < alpha
    test_en = (
        "Shapiro-Wilk test" if name.startswith("Shapiro") else "D'Agostino-Pearson test, used above 5000 rows"
    )
    test_id = (
        "uji Shapiro-Wilk"
        if name.startswith("Shapiro")
        else "uji D'Agostino-Pearson, dipakai bila lebih dari 5000 baris"
    )
    large = resid.size > 500
    if problem:
        verdict = (
            f"The level-1 residuals are not bell-shaped ({test_en}, {p_phrase(p)}).",
            f"Residual level 1 tidak berbentuk lonceng ({test_id}, {p_phrase(p)}).",
        )
        meaning = (
            "Fixed effects and their standard errors are fairly robust to this (Maas & Hox, 2004)"
            + ("; with many rows, the test also flags small, harmless departures." if large else ".")
            + " Prediction intervals for single rows are less trustworthy.",
            "Efek tetap dan standard error-nya cukup kebal terhadap hal ini (Maas & Hox, 2004)"
            + (
                "; dengan banyak baris, uji ini juga menandai penyimpangan kecil yang tidak berbahaya."
                if large
                else "."
            )
            + " Interval prediksi untuk baris tunggal kurang bisa dipercaya.",
        )
        nxt = (
            "Look at fit.plot('qq') and fit.plot('residuals'). If the outcome is skewed (such as income or reaction "
            "times), try a log of the outcome; check single extreme rows.",
            "Lihat fit.plot('qq') dan fit.plot('residuals'). Jika outcome menceng (seperti pendapatan atau waktu "
            "reaksi), coba log dari outcome; periksa baris-baris yang ekstrem.",
        )
    else:
        verdict = (
            f"No clear sign that the level-1 residuals are not bell-shaped ({test_en}, {p_phrase(p)}).",
            f"Tidak ada tanda jelas bahwa residual level 1 tidak berbentuk lonceng ({test_id}, {p_phrase(p)}).",
        )
        meaning = (
            "The normality assumption for the rows looks reasonable.",
            "Asumsi normalitas untuk baris-baris tampak wajar.",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
    return bi_result(
        key="mlm_resid_normal",
        outcome="non_normal" if problem else "ok",
        test=("Normality of level-1 residuals", "Normalitas residual level 1"),
        checks=(
            "Whether the distances of rows from their own group's line (level-1 residuals) are bell-shaped.",
            "Apakah jarak baris-baris dari garis kelompoknya sendiri (residual level 1) berbentuk lonceng.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=stat,
        statistic_name="W" if name.startswith("Shapiro") else "K2",
        p_value=p,
        alpha=alpha,
        details={"test": name, "n": int(resid.size)},
    )


def _re_normal_checks(fit: MultilevelResult, alpha: float) -> list[Result]:
    out: list[Result] = []
    for col in S.re_names(fit.result.model):
        vals = fit.blups[col].to_numpy(dtype=float)
        if vals.size < 8:
            out.append(
                bi_result(
                    key="mlm_re_normal",
                    outcome="too_few",
                    test=(f"Normality of the random effects ({col})", f"Normalitas efek acak ({col})"),
                    checks=(
                        f"Whether the groups' {col} effects (BLUPs) are bell-shaped.",
                        f"Apakah efek {col} kelompok-kelompok (BLUP) berbentuk lonceng.",
                    ),
                    verdict=(
                        f"Only {vals.size} groups: too few to judge the shape of the group effects.",
                        f"Hanya {vals.size} kelompok: terlalu sedikit untuk menilai bentuk efek kelompok.",
                    ),
                    meaning=(
                        "A test on so few values has almost no power.",
                        "Uji pada nilai sesedikit ini hampir tidak punya daya.",
                    ),
                    next_step=(
                        "Look at fit.plot('caterpillar') for a group far from the rest.",
                        "Lihat fit.plot('caterpillar') untuk kelompok yang jauh dari yang lain.",
                    ),
                    problem=None,
                    details={"n_groups": int(vals.size)},
                )
            )
            continue
        sd_row = fit.random[(fit.random["term"] == col) & (fit.random["kind"] == "random effect")]
        tiny = bool(len(sd_row)) and float(sd_row["sd"].iloc[0]) < 1e-3 * math.sqrt(fit.residual_variance)
        if np.std(vals) <= 1e-12 or tiny:
            continue  # a (near) zero variance is reported by the singular-fit check
        w, p = stats.shapiro(vals)
        problem = bool(p < alpha)
        if problem:
            verdict = (
                f"The groups' {col} effects are not bell-shaped (Shapiro-Wilk, {p_phrase(float(p))}).",
                f"Efek {col} kelompok-kelompok tidak berbentuk lonceng (Shapiro-Wilk, {p_phrase(float(p))}).",
            )
            meaning = (
                "Fixed effects stay fair, but the standard errors of the group-level variance can be off "
                "(Maas & Hox, 2004). A few unusual groups are a common cause.",
                "Efek tetap tetap wajar, tetapi standard error varians tingkat kelompok bisa meleset (Maas & Hox, "
                "2004). Beberapa kelompok yang tidak biasa adalah penyebab yang umum.",
            )
            nxt = (
                "Look at fit.plot('caterpillar') for groups far from the rest, and check whether a group-level "
                "predictor explains them.",
                "Lihat fit.plot('caterpillar') untuk kelompok yang jauh dari yang lain, dan periksa apakah ada "
                "prediktor tingkat kelompok yang menjelaskannya.",
            )
        else:
            verdict = (
                f"No clear sign that the groups' {col} effects are not bell-shaped (Shapiro-Wilk, "
                f"{p_phrase(float(p))}).",
                f"Tidak ada tanda jelas bahwa efek {col} kelompok-kelompok tidak berbentuk lonceng (Shapiro-Wilk, "
                f"{p_phrase(float(p))}).",
            )
            meaning = (
                "The assumption that group effects are bell-shaped looks reasonable.",
                "Asumsi bahwa efek kelompok berbentuk lonceng tampak wajar.",
            )
            nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
        out.append(
            bi_result(
                key="mlm_re_normal",
                outcome="non_normal" if problem else "ok",
                test=(f"Normality of the random effects ({col})", f"Normalitas efek acak ({col})"),
                checks=(
                    f"Whether the groups' {col} effects (BLUPs, each group's predicted distance from the average) "
                    "are bell-shaped, as the model assumes.",
                    f"Apakah efek {col} kelompok-kelompok (BLUP, perkiraan jarak tiap kelompok dari rata-rata) "
                    "berbentuk lonceng, seperti asumsi model.",
                ),
                verdict=verdict,
                meaning=meaning,
                next_step=nxt,
                problem=problem,
                statistic=float(w),
                statistic_name="W",
                p_value=float(p),
                alpha=alpha,
                details={"term": col, "n_groups": int(vals.size)},
            )
        )
    return out


def _hetero_check(fit: MultilevelResult, alpha: float) -> Result | None:
    resid = np.asarray(fit.result.resid, dtype=float)
    labels = np.asarray(fit.result.model.groups)
    parts = [resid[labels == g] for g in np.unique(labels)]
    parts = [p for p in parts if p.size >= 2]
    if len(parts) < 2:
        return None
    stat, p = stats.levene(*parts, center="median")
    problem = bool(p < alpha)
    if problem:
        verdict = (
            f"The spread of the residuals differs between groups (Brown-Forsythe test, {p_phrase(float(p))}).",
            f"Sebaran residual berbeda antar-kelompok (uji Brown-Forsythe, {p_phrase(float(p))}).",
        )
        meaning = (
            "The model assumes rows scatter equally around their group's line in every group. Unequal spread "
            "makes standard errors less exact and can hint at a missing random slope.",
            "Model menganggap baris-baris tersebar sama lebar di sekitar garis kelompoknya di setiap kelompok. "
            "Sebaran yang tidak sama membuat standard error kurang tepat dan bisa menandakan random slope yang "
            "belum dimasukkan.",
        )
        nxt = (
            "Look at fit.plot('residuals'). Consider a random slope for a predictor whose effect may differ by "
            "group, or report cluster-robust standard errors as a check.",
            "Lihat fit.plot('residuals'). Pertimbangkan random slope untuk prediktor yang efeknya mungkin berbeda "
            "per kelompok, atau laporkan standard error cluster-robust sebagai pembanding.",
        )
    else:
        verdict = (
            f"No clear sign that the spread of the residuals differs between groups (Brown-Forsythe test, "
            f"{p_phrase(float(p))}).",
            f"Tidak ada tanda jelas bahwa sebaran residual berbeda antar-kelompok (uji Brown-Forsythe, "
            f"{p_phrase(float(p))}).",
        )
        meaning = (
            "The assumption of equal spread within every group looks reasonable.",
            "Asumsi sebaran yang sama di setiap kelompok tampak wajar.",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
    return bi_result(
        key="mlm_hetero",
        outcome="unequal" if problem else "ok",
        test=("Equal spread of residuals across groups", "Kesamaan sebaran residual antar-kelompok"),
        checks=(
            "Whether rows scatter about equally around their group's line in every group (Brown-Forsythe version "
            "of Levene's test, which uses group medians).",
            "Apakah baris-baris tersebar kurang lebih sama lebar di sekitar garis kelompoknya di setiap kelompok "
            "(uji Levene versi Brown-Forsythe, yang memakai median kelompok).",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        statistic=float(stat),
        statistic_name="F",
        p_value=float(p),
        alpha=alpha,
        details={"n_groups_used": len(parts)},
    )


def _centering_check(fit: MultilevelResult) -> Result | None:
    info = fit._centering
    if not info:
        return None
    mixed = [c for c in info if _needs_centring(c)]
    names = ", ".join(f"{c['term']} ({_pct(c['between_share'])} between groups)" for c in mixed)
    names_id = ", ".join(f"{c['term']} ({_pct_id(c['between_share'])} antar-kelompok)" for c in mixed)
    if mixed:
        first = str(mixed[0]["term"])
        verdict = (
            f"These level-1 predictors also differ between groups, and their group means are not in the model: "
            f"{names}.",
            f"Prediktor level 1 berikut juga berbeda antar-kelompok, dan rata-rata kelompoknya tidak ada dalam "
            f"model: {names_id}.",
        )
        meaning = (
            "Their slopes mix two different effects: the effect within a group (a student with higher SES than "
            "classmates) and the effect between groups (a school with higher average SES). If the two differ, the "
            "single slope answers neither question (Enders & Tofighi, 2007).",
            "Kemiringannya mencampur dua efek yang berbeda: efek di dalam kelompok (siswa dengan SES lebih tinggi "
            "dari teman sekelasnya) dan efek antar-kelompok (sekolah dengan rata-rata SES lebih tinggi). Bila "
            "keduanya berbeda, satu kemiringan itu tidak menjawab pertanyaan mana pun (Enders & Tofighi, 2007).",
        )
        nxt = (
            f"For the within-group effect, centre within groups and add the group mean: "
            f"df2 = pm.group_center(df, '{first}', groups='{fit.groups}'), then use {first}_within + {first}_mean. "
            "For a plain adjusted effect, grand-mean centring (subtracting the overall mean) is fine.",
            f"Untuk efek di dalam kelompok, pusatkan di dalam kelompok dan tambahkan rata-rata kelompok: "
            f"df2 = pm.group_center(df, '{first}', groups='{fit.groups}'), lalu pakai {first}_within + "
            f"{first}_mean. Untuk efek yang sekadar disesuaikan, pemusatan pada rata-rata keseluruhan (grand-mean "
            "centring) sudah cukup.",
        )
        problem: bool | None = None
    else:
        verdict = (
            "The level-1 predictors either vary mostly within groups, are centred within groups, or have their "
            "group means in the model.",
            "Prediktor level 1 bervariasi terutama di dalam kelompok, sudah dipusatkan di dalam kelompok, atau "
            "rata-rata kelompoknya sudah ada dalam model.",
        )
        meaning = (
            "Their slopes can be read as within-group effects.",
            "Kemiringannya bisa dibaca sebagai efek di dalam kelompok.",
        )
        nxt = ("No action needed for this issue.", "Tidak perlu tindakan untuk hal ini.")
        problem = False
    zero_out = [c["term"] for c in info if not c["zero_in_range"]]
    if zero_out:
        z = ", ".join(map(str, zero_out))
        meaning = (
            meaning[0]
            + f" Note: 0 is outside the observed range of {z}, so the intercept describes a value that "
            "does not occur; centring makes it meaningful.",
            meaning[1]
            + f" Catatan: 0 berada di luar rentang data {z}, sehingga intercept menggambarkan nilai yang "
            "tidak pernah terjadi; pemusatan membuatnya bermakna.",
        )
    return bi_result(
        key="mlm_centering",
        outcome="mixed" if mixed else "ok",
        test=("Centring of level-1 predictors", "Pemusatan (centring) prediktor level 1"),
        checks=(
            "Whether a predictor measured on rows also differs between groups, so that its slope mixes the "
            "within-group and between-group effects. plainmetrics flags a predictor when its group means differ "
            "more than chance would give (one-way ANOVA, p < 0.05), 5% to 95% of its variation lies between "
            "groups, and its group mean is not in the model.",
            "Apakah prediktor yang diukur pada baris juga berbeda antar-kelompok, sehingga kemiringannya mencampur "
            "efek di dalam dan antar-kelompok. plainmetrics menandai prediktor bila rata-rata kelompoknya berbeda "
            "lebih dari yang bisa terjadi karena kebetulan (ANOVA satu arah, p < 0.05), 5% sampai 95% variasinya "
            "ada antar-kelompok, dan rata-rata kelompoknya tidak ada dalam model.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=problem,
        details={"predictors": info},
    )


def _compare_check(step: dict[str, Any], alpha: float) -> Result:
    p = step["p_boundary"] if np.isfinite(step["p_boundary"]) else step["p"]
    lr, dfv, big, small = float(step["lr"]), int(step["df"]), str(step["big"]), str(step["small"])
    if not step["nested"]:
        verdict = (
            f"Model {step['index']} does not contain model {step['index'] - 1}, so a likelihood-ratio test is not "
            "valid; compare AIC and BIC instead.",
            f"Model {step['index']} tidak memuat model {step['index'] - 1}, sehingga uji likelihood-ratio tidak "
            "sah; bandingkan AIC dan BIC saja.",
        )
        return bi_result(
            key="mlm_compare",
            outcome="not_nested",
            test=(
                f"Model {step['index'] - 1} vs model {step['index']}",
                f"Model {step['index'] - 1} vs model {step['index']}",
            ),
            checks=(
                "Whether the bigger model fits clearly better.",
                "Apakah model yang lebih besar jelas lebih cocok.",
            ),
            verdict=verdict,
            meaning=(
                "The test needs one model to be a simpler version of the other.",
                "Uji ini memerlukan satu model yang merupakan versi lebih sederhana dari model lainnya.",
            ),
            next_step=(
                "Pick the model with the lower AIC (or BIC for a simpler choice).",
                "Pilih model dengan AIC lebih rendah (atau BIC untuk pilihan yang lebih sederhana).",
            ),
            problem=None,
            details=dict(step),
        )
    p = float(p)
    sig = p < alpha
    bound = np.isfinite(step["p_boundary"])
    btxt = (
        " (p-value with the 50:50 boundary mixture, because the step adds a variance)" if bound else "",
        " (p-value dengan campuran batas 50:50, karena langkah ini menambah varians)" if bound else "",
    )
    if sig:
        verdict = (
            f"Model {step['index']} fits clearly better than model {step['index'] - 1}: chi-squared = {_n(lr, 2)}, "
            f"df = {dfv}, {p_phrase(p)}{btxt[0]}.",
            f"Model {step['index']} jelas lebih cocok daripada model {step['index'] - 1}: chi-kuadrat = "
            f"{_n(lr, 2)}, df = {dfv}, {p_phrase(p)}{btxt[1]}.",
        )
        meaning = (
            f"What model {step['index']} adds ({big}) is supported by the data.",
            f"Tambahan pada model {step['index']} ({big}) didukung oleh data.",
        )
        nxt = (f"Prefer model {step['index']}.", f"Pilih model {step['index']}.")
    else:
        verdict = (
            f"Model {step['index']} does not fit clearly better than model {step['index'] - 1}: chi-squared = "
            f"{_n(lr, 2)}, df = {dfv}, {p_phrase(p)}{btxt[0]}.",
            f"Model {step['index']} tidak jelas lebih cocok daripada model {step['index'] - 1}: chi-kuadrat = "
            f"{_n(lr, 2)}, df = {dfv}, {p_phrase(p)}{btxt[1]}.",
        )
        meaning = (
            f"The simpler model ({small}) describes the data about as well.",
            f"Model yang lebih sederhana ({small}) menggambarkan data kurang lebih sama baiknya.",
        )
        nxt = (
            f"Prefer the simpler model {step['index'] - 1}, unless theory says the extra part belongs in the model.",
            f"Pilih model {step['index'] - 1} yang lebih sederhana, kecuali teori mengatakan bagian tambahan itu "
            "seharusnya ada dalam model.",
        )
    return bi_result(
        key="mlm_compare",
        outcome="bigger" if sig else "smaller",
        test=(
            f"Model {step['index'] - 1} vs model {step['index']}",
            f"Model {step['index'] - 1} vs model {step['index']}",
        ),
        checks=(
            "Whether the bigger model fits clearly better than the smaller one, by a likelihood-ratio test.",
            "Apakah model yang lebih besar jelas lebih cocok daripada model yang lebih kecil, dengan uji "
            "likelihood-ratio.",
        ),
        verdict=verdict,
        meaning=meaning,
        next_step=nxt,
        problem=None,
        statistic=lr,
        statistic_name="chi-squared",
        p_value=p,
        alpha=alpha,
        details=dict(step),
    )


# ---------------------------------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------------------------------


def _write_up(fit: MultilevelResult) -> Text:
    est = "restricted maximum likelihood (REML)" if fit.reml else "maximum likelihood (ML)"
    est_id = "restricted maximum likelihood (REML)" if fit.reml else "maximum likelihood (ML)"
    rn = [t for t in S.re_names(fit.result.model) if t != "(Intercept)"]
    slopes_en = f" and random slopes for {', '.join(rn)}" if rn else ""
    slopes_id = f" serta random slope untuk {', '.join(rn)}" if rn else ""
    ic = fit.icc_null
    icc_en = (
        f" In an empty model, {_pct(ic.icc)} of the variance lay between groups (ICC = {ic.icc:.3f}, design effect "
        f"= {_n(ic.design_effect, 2)})."
        if ic
        else ""
    )
    icc_id = (
        f" Pada model kosong, {_pct_id(ic.icc)} varians berada di antara kelompok (ICC = {ic.icc:.3f}, design "
        f"effect = {_n(ic.design_effect, 2)})."
        if ic
        else ""
    )
    eff_en, eff_id = [], []
    for t in fit.fixed.index:
        if t == "(Intercept)":
            continue
        r = fit.fixed.loc[t]
        stat = "t" if fit.df_method == "Satterthwaite" else "z"
        dft = f"({_n(float(r['df']), 1)})" if fit.df_method == "Satterthwaite" else ""
        eff_en.append(
            f"{t} (b = {_n(float(r['estimate']))}, SE = {_n(float(r['se']))}, {stat}{dft} = "
            f"{_n(float(r['statistic']), 2)}, {p_phrase(float(r['p_value']))})"
        )
        eff_id.append(
            f"{t} (b = {_n(float(r['estimate']))}, SE = {_n(float(r['se']))}, {stat}{dft} = "
            f"{_n(float(r['statistic']), 2)}, {p_phrase(float(r['p_value']))})"
        )
    df_en = (
        "Degrees of freedom for the fixed effects were obtained with Satterthwaite's method."
        if fit.df_method == "Satterthwaite"
        else "Fixed effects were tested with Wald z tests."
    )
    df_id = (
        "Derajat bebas efek tetap dihitung dengan metode Satterthwaite."
        if fit.df_method == "Satterthwaite"
        else "Efek tetap diuji dengan uji Wald z."
    )
    en = (
        f"A linear mixed model ({fit.formula}) was estimated by {est} with a random intercept for {fit.groups}"
        f"{slopes_en}, using {fit.n_obs} observations in {fit.n_groups} groups.{icc_en} {df_en} "
        + (f"Fixed effects: {'; '.join(eff_en)}. " if eff_en else "")
        + f"The marginal R-squared was {_n(fit.r2_marginal)} and the conditional R-squared {_n(fit.r2_conditional)} "
        "(Nakagawa & Schielzeth, 2013)."
    )
    idt = (
        f"Model campuran linear ({fit.formula}) diestimasi dengan {est_id} dengan random intercept untuk "
        f"{fit.groups}{slopes_id}, memakai {fit.n_obs} observasi dalam {fit.n_groups} kelompok.{icc_id} {df_id} "
        + (f"Efek tetap: {'; '.join(eff_id)}. " if eff_id else "")
        + f"R-kuadrat marginal sebesar {_n(fit.r2_marginal)} dan R-kuadrat kondisional {_n(fit.r2_conditional)} "
        "(Nakagawa & Schielzeth, 2013)."
    )
    return en, idt


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------


def _plot(fit: MultilevelResult, kind: str, x: str | None, ax: Any) -> Any:
    kinds = ("caterpillar", "residuals", "spaghetti", "qq")
    if kind not in kinds:
        raise ValueError(f"kind must be one of {kinds}; got {kind!r}.")
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('Plots need matplotlib: pip install "plainmetrics[plots]"') from err
    res = fit.result
    model = res.model
    if kind == "caterpillar":
        cols = S.re_names(model)
        if not cols:
            raise ValueError("This model has no random effects with one value per group to plot.")
        fig, axes = plt.subplots(
            1, len(cols), figsize=(4 * len(cols), max(3.0, 0.18 * fit.n_groups + 1)), squeeze=False
        )
        z = float(stats.norm.ppf(0.5 + fit.ci / 2))
        for a, col in zip(axes[0], cols, strict=True):
            bl = fit.blups.sort_values(col)
            pos = np.arange(len(bl))
            a.errorbar(
                bl[col], pos, xerr=z * bl[f"{col}_sd"], fmt="o", ms=3, color="#1f4e79", ecolor="#9db4cf"
            )
            a.axvline(0, color="#b45309", lw=1)
            a.set_yticks(pos)
            a.set_yticklabels([str(i) for i in bl.index], fontsize=7)
            a.set_title(f"{col}: group effects (BLUPs)", fontsize=9, loc="left")
            a.set_xlabel(f"deviation from average, {fit.ci * 100:g}% interval")
        axes[0][0].set_ylabel(fit.groups)
        fig.tight_layout()
        return fig
    fig = ax.figure if ax is not None else plt.figure(figsize=(6, 4.5))
    ax = ax if ax is not None else fig.add_subplot(111)
    fitted = np.asarray(res.fittedvalues, dtype=float)
    resid = np.asarray(res.resid, dtype=float)
    if kind == "residuals":
        ax.scatter(fitted, resid, s=10, alpha=0.6, color="#1f4e79")
        ax.axhline(0, color="#b45309", lw=1)
        ax.set_xlabel("fitted value (with group effects)")
        ax.set_ylabel("residual")
        ax.set_title("Residuals against fitted values", fontsize=9, loc="left")
    elif kind == "qq":
        (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
        ax.scatter(osm, osr, s=10, color="#1f4e79")
        ax.plot(osm, slope * np.asarray(osm) + intercept, color="#b45309", lw=1)
        ax.set_xlabel("expected (normal)")
        ax.set_ylabel("residual")
        ax.set_title("Normal Q-Q plot of level-1 residuals", fontsize=9, loc="left")
    else:
        names = [_term(n) for n in model.exog_names]
        preds = [n for n in names if n != "(Intercept)"]
        if not preds:
            raise ValueError("The spaghetti plot needs a predictor; this model has only an intercept.")
        x = x or preds[0]
        if x not in names:
            raise ValueError(f"{x!r} is not a predictor of this model. Predictors: {', '.join(preds)}.")
        j = names.index(x)
        xs = np.asarray(model.exog, dtype=float)[:, j]
        y = np.asarray(model.endog, dtype=float)
        labels = np.asarray(model.groups)
        ax.scatter(xs, y, s=8, alpha=0.35, color="#6b7280")
        for g in np.unique(labels):
            m = labels == g
            order = np.argsort(xs[m])
            ax.plot(xs[m][order], fitted[m][order], lw=0.8, alpha=0.7)
        b = np.asarray(res.fe_params, dtype=float)
        xbar = np.asarray(model.exog, dtype=float).mean(axis=0)
        grid = np.linspace(xs.min(), xs.max(), 50)
        base = float(xbar @ b - xbar[j] * b[j])
        ax.plot(grid, base + b[j] * grid, color="black", lw=2.5, label="average (fixed effects)")
        ax.set_xlabel(x)
        ax.set_ylabel(fit.outcome)
        ax.legend(fontsize=8)
        ax.set_title(f"{fit.outcome} against {x}: one line per {fit.groups}", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------
# Advice
# ---------------------------------------------------------------------------------------------------


def _advice(results: list[Result], ctx: Any) -> Decision | None:
    """Weigh the multilevel checks: one decision for the most pressing issue, the others as notes."""
    from .advisor import _opt, _status

    by: dict[str, list[Result]] = {}
    for r in results:
        by.setdefault(r.key, []).append(r)
    flagged = {k for k, rs in by.items() if any(r.problem is True for r in rs)}
    unclear = {k for k, rs in by.items() if any(r.problem is None for r in rs)}
    status = _status(results)
    if status is None:
        return None
    groups = by.get("mlm_groups", [])
    add = [r for r in by.get("mlm_slope", []) if r.details.get("action") == "add" and r.problem is True]
    drop = [r for r in by.get("mlm_slope", []) if r.details.get("action") == "drop" and r.problem is None]
    assumptions = {"mlm_resid_normal", "mlm_re_normal", "mlm_hetero"}
    covered: set[str]
    if "mlm_convergence" in flagged:
        d, covered = _decision_convergence(results, status, _opt), {"mlm_convergence"}
    elif "mlm_singular" in flagged:
        d, covered = _decision_singular(results, status, _opt, by), {"mlm_singular"}
    elif groups and groups[0].problem is True:
        d = _decision_few_groups(
            results, status, _opt, int(groups[0].details.get("n_groups", 0)), very_few=True
        )
        covered = {"mlm_groups"}
    elif add:
        few = bool(groups) and groups[0].problem is None
        d, covered = _decision_slope(results, status, _opt, add, few), {"mlm_slope", "mlm_groups"}
    elif "mlm_icc" in unclear:
        d, covered = _decision_icc(results, status, _opt, by["mlm_icc"][0]), {"mlm_icc"}
    elif assumptions & flagged:
        d, covered = _decision_assumptions(results, status, _opt, flagged), assumptions
    elif drop:
        d, covered = _decision_drop_slope(results, status, _opt, drop), {"mlm_slope"}
    elif groups and groups[0].problem is None:
        d = _decision_few_groups(
            results, status, _opt, int(groups[0].details.get("n_groups", 0)), very_few=False
        )
        covered = {"mlm_groups"}
    elif by.get("mlm_compare"):
        d, covered = _decision_compare(results, status, _opt, by["mlm_compare"]), {"mlm_compare"}
    elif "mlm_centering" in unclear:
        d, covered = _decision_centering(results, status, _opt, by["mlm_centering"][0]), {"mlm_centering"}
    else:
        d, covered = _decision_unclear(results, status, _opt), set()
    d.links = _advice_links(by, flagged, unclear, covered)
    return d


def _advice_links(
    by: dict[str, list[Result]], flagged: set[str], unclear: set[str], covered: set[str]
) -> list[Msg]:
    """Short notes on the other checks that need attention, so nothing is missed."""
    out: list[Msg] = []
    if "mlm_singular" in flagged and "mlm_singular" not in covered:
        out.append(
            Msg(
                "The fit is also singular: simplify the random part (see that check).",
                "Estimasinya juga singular: sederhanakan bagian acak (lihat pemeriksaan itu).",
            )
        )
    if "mlm_groups" not in covered and ("mlm_groups" in flagged or "mlm_groups" in unclear):
        out.append(
            Msg(
                "There are few groups: read group-level variances with care (Maas & Hox, 2005).",
                "Kelompoknya sedikit: baca varians tingkat kelompok dengan hati-hati (Maas & Hox, 2005).",
            )
        )
    if "mlm_icc" in unclear and "mlm_icc" not in covered:
        out.append(
            Msg(
                "The design effect is below 2, so the grouping matters little (Muthén & Satorra, 1995).",
                "Design effect di bawah 2, jadi pengelompokan tidak banyak berpengaruh (Muthén & Satorra, "
                "1995).",
            )
        )
    if "mlm_slope" not in covered:
        adds = [str(r.details.get("term")) for r in by.get("mlm_slope", []) if r.problem is True]
        if adds:
            out.append(
                Msg(
                    "A random slope may be worth adding for {t}.",
                    "Random slope mungkin perlu ditambahkan untuk {t}.",
                    t=", ".join(adds),
                )
            )
    if "mlm_slope" not in covered:
        drops = [
            str(r.details.get("term"))
            for r in by.get("mlm_slope", [])
            if r.problem is None and r.details.get("action") == "drop"
        ]
        if drops:
            out.append(
                Msg(
                    "The random slope for {t} is not clearly needed; keep it if your design says the effect may "
                    "vary between groups (Barr et al., 2013), or drop it for a simpler model.",
                    "Random slope untuk {t} tidak jelas diperlukan; pertahankan bila desain Anda menyatakan efeknya "
                    "bisa berbeda antar-kelompok (Barr et al., 2013), atau buang untuk model yang lebih sederhana.",
                    t=", ".join(drops),
                )
            )
    if not ({"mlm_resid_normal", "mlm_re_normal"} & covered):
        if "mlm_resid_normal" in flagged:
            out.append(
                Msg(
                    "The level-1 residuals are not bell-shaped; fixed effects are robust to this (Maas & "
                    "Hox, 2004).",
                    "Residual level 1 tidak berbentuk lonceng; efek tetap kebal terhadap hal "
                    "ini (Maas & Hox, 2004).",
                )
            )
        if "mlm_re_normal" in flagged:
            out.append(
                Msg(
                    "The group effects are not bell-shaped; look at fit.plot('caterpillar').",
                    "Efek kelompok tidak berbentuk lonceng; lihat fit.plot('caterpillar').",
                )
            )
    if "mlm_hetero" in flagged and "mlm_hetero" not in covered:
        out.append(
            Msg(
                "The residual spread differs between groups; consider a random slope or cluster-robust "
                "standard errors as a check.",
                "Sebaran residual berbeda antar-kelompok; pertimbangkan random "
                "slope atau standard error cluster-robust sebagai pembanding.",
            )
        )
    if "mlm_centering" in unclear and "mlm_centering" not in covered:
        out.append(
            Msg(
                "Some level-1 predictors also differ between groups; think about centring them within "
                "groups (Enders & Tofighi, 2007).",
                "Sebagian prediktor level 1 juga berbeda antar-kelompok; "
                "pertimbangkan memusatkannya di dalam kelompok (Enders & Tofighi, 2007).",
            )
        )
    return out


def _dec(
    results: list[Result],
    status: str,
    options: list[Any],
    rec: str | None,
    title: Msg,
    situation: Msg,
    why: Msg,
    nxt: Msg,
    sources: list[str],
    details: dict[str, Any] | None = None,
) -> Decision:
    return Decision(
        issue=FAMILY,
        status=status,
        results=results,
        options=options,
        recommended=rec,
        situation_msg=situation,
        why_msg=why,
        next_msg=nxt,
        sources=sources,
        details=dict(details or {}),
        title_msg=title,
    )


def _decision_convergence(results: list[Result], status: str, _opt: Any) -> Decision:
    opts = [
        _opt(
            "A",
            ("Rescale the predictors and refit", "Ubah skala prediktor dan estimasi ulang"),
            (
                "predictors are on very different scales (such as income in rupiah next to age in years).",
                "prediktor berskala sangat berbeda (seperti pendapatan dalam rupiah di samping usia dalam tahun).",
            ),
            (
                "Often fixes the warning with the same model and the same meaning.",
                "Sering menghilangkan peringatan dengan model dan makna yang sama.",
            ),
            (
                "Coefficients change units (per 1,000 rupiah, or per SD), so explain the new units.",
                "Satuan koefisien berubah (per 1.000 rupiah, atau per SD), jadi jelaskan satuan barunya.",
            ),
            code="df['income_k'] = df['income'] / 1000",
            writeup=(
                "Predictors were rescaled to help the estimation converge.",
                "Prediktor diubah skalanya agar estimasi konvergen.",
            ),
        ),
        _opt(
            "B",
            ("Simplify the random part", "Sederhanakan bagian acak"),
            (
                "the model has random slopes or correlations the data cannot support.",
                "model punya random slope atau korelasi yang tidak didukung data.",
            ),
            (
                "A model that converges and is easier to explain.",
                "Model yang konvergen dan lebih mudah dijelaskan.",
            ),
            (
                "You assume the dropped part does not vary between groups.",
                "Anda mengasumsikan bagian yang dibuang tidak bervariasi antar-kelompok.",
            ),
            code="pm.multilevel(formula, df, groups=..., re_formula=None)",
            writeup=(
                "The random part was simplified because the fuller model did not converge.",
                "Bagian acak disederhanakan karena model yang lebih lengkap tidak konvergen.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "A",
        Msg("Multilevel model: the fit did not converge", "Model multilevel: estimasi tidak konvergen"),
        Msg(
            "The optimiser stopped with a warning, so the estimates may not be the best ones.",
            "Optimizer berhenti dengan peringatan, sehingga estimasinya mungkin bukan yang terbaik.",
        ),
        Msg(
            "Rescaling is the cheapest fix and keeps the model you planned; simplify only if it does not help "
            "(Bates et al., 2015).",
            "Mengubah skala adalah perbaikan paling murah dan mempertahankan model yang Anda rencanakan; "
            "sederhanakan hanya bila itu tidak membantu (Bates et al., 2015).",
        ),
        Msg(
            "Rescale, refit, and check that the warning is gone.",
            "Ubah skala, estimasi ulang, dan periksa bahwa peringatan sudah hilang.",
        ),
        ["bates_lme4"],
    )


def _decision_singular(
    results: list[Result], status: str, _opt: Any, by: dict[str, list[Result]]
) -> Decision:
    sing = by["mlm_singular"][0]
    zero = sing.details.get("zero_variances", [])
    corr = sing.details.get("extreme_correlations", [])
    what = ", ".join(map(str, zero + corr)) or "the random part"
    slopes = [t for t in zero if t != "(Intercept)"]
    pair = [p for c in corr for p in str(c).split("/") if p != "(Intercept)"]
    if slopes:
        code = "pm.multilevel(formula, df, groups=..., re_formula=None)  # drop the random slope"
    elif pair:
        code = f"pm.multilevel(formula, df, groups=..., re_formula='1', vc_formula={{'{pair[0]}': '0 + {pair[0]}'}})"
    elif "(Intercept)" in zero:
        code = "smf.ols(formula, df).fit(cov_type='cluster', cov_kwds={'groups': df['group']})"
    else:  # pragma: no cover - a singular fit always names a variance or a correlation
        code = "pm.multilevel(formula, df, groups=...)"
    only_intercept = "(Intercept)" in zero and not slopes and not pair
    label_a = (
        (
            "Drop the random intercept: OLS with cluster-robust standard errors",
            "Buang random intercept: OLS dengan standard error cluster-robust",
        )
        if only_intercept
        else ("Simplify the random part", "Sederhanakan bagian acak")
    )
    opts = [
        _opt(
            "A",
            label_a,
            (
                "a variance is about 0 or a correlation is about +1 or -1.",
                "ada varians sekitar 0 atau korelasi sekitar +1 atau -1.",
            ),
            (
                "A model the data support, with trustworthy variances and p-values (Matuschek et al., 2017).",
                "Model yang didukung data, dengan varians dan p-value yang bisa dipercaya (Matuschek et al., 2017).",
            ),
            (
                "You give up modelling the part that the data could not estimate.",
                "Anda melepas pemodelan bagian yang memang tidak bisa diestimasi dari data.",
            ),
            code=code,
            writeup=(
                "Because the full random part gave a singular fit, it was simplified.",
                "Karena bagian acak lengkap memberi estimasi singular, bagian itu disederhanakan.",
            ),
        ),
        _opt(
            "B",
            ("Keep the model as planned", "Pertahankan model sesuai rencana"),
            (
                "the design calls for this random part (Barr et al., 2013) and you mainly need the fixed effects.",
                "desain penelitian menuntut bagian acak ini (Barr et al., 2013) dan Anda terutama butuh efek tetap.",
            ),
            (
                "The fixed effects stay as they are and the model matches your design.",
                "Efek tetap tidak berubah dan model sesuai desain Anda.",
            ),
            (
                "The variances and ICC at the boundary cannot be interpreted.",
                "Varians dan ICC yang berada di batas tidak bisa ditafsirkan.",
            ),
            writeup=(
                "The model was kept as specified although its random part was at the boundary.",
                "Model dipertahankan seperti yang dirancang walaupun bagian acaknya berada di batas.",
            ),
        ),
        _opt(
            "C",
            ("Fit a Bayesian model with weak priors", "Estimasi model Bayesian dengan prior lemah"),
            (
                "you need the full random part and can use Bayesian software (such as Bambi or PyMC).",
                "Anda butuh bagian acak lengkap dan bisa memakai perangkat lunak Bayesian (seperti Bambi atau PyMC).",
            ),
            (
                "Weak priors keep variances away from exactly 0 and give honest uncertainty.",
                "Prior lemah menjaga varians tidak tepat 0 dan memberi ketidakpastian yang jujur.",
            ),
            (
                "More work to set up and explain; results depend a little on the priors.",
                "Lebih banyak kerja untuk menyiapkan dan menjelaskan; hasil sedikit bergantung pada prior.",
            ),
            code="bambi.Model('y ~ x + (x | g)', df).fit()",
            writeup=(
                "A Bayesian mixed model with weakly informative priors was fitted.",
                "Model campuran Bayesian dengan prior yang lemah diestimasi.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "A",
        Msg("Multilevel model: singular fit", "Model multilevel: estimasi singular"),
        Msg(
            "{w} is at the boundary: the data do not support this part of the random structure.",
            "{w} berada di batas: data tidak mendukung bagian struktur acak ini.",
            w=what,
        ),
        Msg(
            "A simpler random part that the data support gives the most trustworthy variances and keeps Type I "
            "error close to the nominal level (Matuschek et al., 2017; Bates et al., 2015).",
            "Bagian acak yang lebih sederhana dan didukung data memberi varians yang paling bisa dipercaya serta "
            "menjaga kesalahan tipe I dekat dengan tingkat nominal (Matuschek et al., 2017; Bates et al., 2015).",
        ),
        Msg(
            "Refit without the zero part and compare with pm.compare_multilevel(simple, full).",
            "Estimasi ulang tanpa bagian yang nol dan bandingkan dengan pm.compare_multilevel(sederhana, lengkap).",
        ),
        ["matuschek", "bates_lme4", "barr"],
    )


def _decision_few_groups(results: list[Result], status: str, _opt: Any, g: int, very_few: bool) -> Decision:
    opts = [
        _opt(
            "A",
            (
                "Keep the multilevel model (REML with Satterthwaite df)",
                "Pertahankan model multilevel (REML dengan df Satterthwaite)",
            ),
            (
                "there are about 10 or more groups and the question is about the fixed effects.",
                "ada sekitar 10 kelompok atau lebih dan pertanyaannya tentang efek tetap.",
            ),
            (
                "Fair p-values for fixed effects even with few groups (McNeish & Stapleton, 2016).",
                "p-value yang adil untuk efek tetap meski kelompoknya sedikit (McNeish & Stapleton, 2016).",
            ),
            ("Group-level variances stay imprecise.", "Varians tingkat kelompok tetap kurang presisi."),
            writeup=(
                "Because the number of groups was small, the model was estimated by REML with Satterthwaite "
                "degrees of freedom.",
                "Karena jumlah kelompok kecil, model diestimasi dengan REML dan derajat bebas Satterthwaite.",
            ),
        ),
        _opt(
            "B",
            ("Treat the groups as fixed effects (dummies)", "Perlakukan kelompok sebagai efek tetap (dummy)"),
            (
                "there are very few groups and you do not need to generalise to other groups.",
                "kelompoknya sangat sedikit dan Anda tidak perlu menggeneralisasi ke kelompok lain.",
            ),
            (
                "No group-level variance to estimate; every group difference is controlled.",
                "Tidak ada varians tingkat kelompok yang harus diestimasi; semua perbedaan kelompok dikendalikan.",
            ),
            (
                "You cannot study group-level predictors, and results apply only to these groups.",
                "Anda tidak bisa meneliti prediktor tingkat kelompok, dan hasilnya hanya berlaku untuk kelompok ini.",
            ),
            code="smf.ols('y ~ x + C(group)', df).fit(cov_type='HC3')",
            writeup=(
                "Group differences were controlled with group dummy variables.",
                "Perbedaan antar-kelompok dikendalikan dengan variabel dummy kelompok.",
            ),
        ),
        _opt(
            "C",
            ("Fit a Bayesian multilevel model", "Estimasi model multilevel Bayesian"),
            (
                "you need group-level conclusions with few groups.",
                "Anda butuh kesimpulan tingkat kelompok dengan sedikit kelompok.",
            ),
            (
                "Priors steady the group-level variance and give honest uncertainty (Gelman & Hill, 2007).",
                "Prior menstabilkan varians tingkat kelompok dan memberi ketidakpastian yang jujur (Gelman & Hill, "
                "2007).",
            ),
            (
                "Needs Bayesian software and a careful choice of priors.",
                "Memerlukan perangkat lunak Bayesian dan pemilihan prior yang cermat.",
            ),
            code="bambi.Model('y ~ x + (1 | group)', df).fit()",
            writeup=(
                "A Bayesian multilevel model was fitted because there were few groups.",
                "Model multilevel Bayesian diestimasi karena kelompoknya sedikit.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "B" if very_few else "A",
        Msg("Multilevel model: few groups", "Model multilevel: kelompok sedikit"),
        Msg(
            "There are {g} groups. The model learns how groups differ from the groups themselves, so few groups "
            "mean imprecise group-level variances.",
            "Ada {g} kelompok. Model mempelajari perbedaan antar-kelompok dari kelompok-kelompok itu sendiri, jadi "
            "kelompok yang sedikit berarti varians tingkat kelompok kurang presisi.",
            g=g,
        ),
        Msg(
            "With fewer than about 5 groups the between-group variance cannot be estimated well, so dummies are "
            "safer; with more, REML with Satterthwaite df keeps fixed-effect tests fair (McNeish & Stapleton, "
            "2016; Maas & Hox, 2005).",
            "Dengan kurang dari sekitar 5 kelompok, varians antar-kelompok tidak bisa diestimasi dengan baik, jadi "
            "dummy lebih aman; bila lebih banyak, REML dengan df Satterthwaite menjaga uji efek tetap tetap adil "
            "(McNeish & Stapleton, 2016; Maas & Hox, 2005).",
        ),
        Msg(
            "Report the number of groups and interpret group-level variances with care.",
            "Laporkan jumlah kelompok dan tafsirkan varians tingkat kelompok dengan hati-hati.",
        ),
        ["mcneish_stapleton", "maas_hox", "gelman_hill"],
        {"n_groups": g},
    )


def _decision_slope(results: list[Result], status: str, _opt: Any, add: list[Result], few: bool) -> Decision:
    terms = [str(r.details["term"]) for r in add]
    t = terms[0]
    opts = [
        _opt(
            "A",
            ("Add the random slope", "Tambahkan random slope"),
            (
                "the test shows the effect differs between groups and the fit is not singular.",
                "uji menunjukkan efeknya berbeda antar-kelompok dan estimasinya tidak singular.",
            ),
            (
                "Honest p-values for the slope and a picture of how much it varies (Barr et al., 2013).",
                "p-value yang jujur untuk kemiringan dan gambaran seberapa besar variasinya (Barr et al., 2013).",
            ),
            (
                "More parameters; with few groups it may not converge.",
                "Parameter bertambah; dengan kelompok sedikit mungkin tidak konvergen.",
            ),
            code=f"pm.multilevel(formula, df, groups=..., re_formula='~ {t}')",
            writeup=(
                f"A random slope for {t} was included because its effect varied between groups.",
                f"Random slope untuk {t} dimasukkan karena efeknya bervariasi antar-kelompok.",
            ),
        ),
        _opt(
            "B",
            ("Keep a random intercept only", "Pertahankan random intercept saja"),
            (
                "there are few groups or the bigger model does not converge.",
                "kelompoknya sedikit atau model yang lebih besar tidak konvergen.",
            ),
            ("A simpler, stable model.", "Model yang lebih sederhana dan stabil."),
            (
                f"The p-value for {t} may be too small (Barr et al., 2013).",
                f"p-value untuk {t} bisa terlalu kecil (Barr et al., 2013).",
            ),
            writeup=("A random-intercept model was used.", "Model random intercept digunakan."),
        ),
        _opt(
            "C",
            ("Add the slope without its correlation", "Tambahkan slope tanpa korelasinya"),
            (
                "the full slope model is singular or does not converge.",
                "model slope lengkap singular atau tidak konvergen.",
            ),
            (
                "Keeps the varying slope with one parameter fewer.",
                "Tetap memodelkan kemiringan yang bervariasi dengan satu parameter lebih sedikit.",
            ),
            (
                "Assumes groups with a high intercept are not more likely to have a steep slope.",
                "Mengasumsikan kelompok dengan intercept tinggi tidak lebih cenderung punya kemiringan curam.",
            ),
            code=f"pm.multilevel(formula, df, groups=..., re_formula='1', vc_formula={{'{t}': '0 + {t}'}})",
            writeup=(
                f"An uncorrelated random slope for {t} was included.",
                f"Random slope untuk {t} yang tidak berkorelasi dimasukkan.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "C" if few else "A",
        Msg("Multilevel model: random slope or not?", "Model multilevel: pakai random slope atau tidak?"),
        Msg(
            "A random slope fits clearly better for: {t}.",
            "Random slope jelas lebih cocok untuk: {t}.",
            t=", ".join(terms),
        ),
        Msg(
            "When an effect varies between groups, leaving out its random slope makes its p-value too small "
            "(Barr et al., 2013). With few groups, the uncorrelated version is a stabler compromise (Matuschek et "
            "al., 2017).",
            "Bila sebuah efek bervariasi antar-kelompok, tidak memasukkan random slope-nya membuat p-value terlalu "
            "kecil (Barr et al., 2013). Bila kelompoknya sedikit, versi tanpa korelasi adalah kompromi yang lebih "
            "stabil (Matuschek et al., 2017).",
        ),
        Msg(
            "Refit with the slope, check convergence and singularity, then compare with pm.compare_multilevel().",
            "Estimasi ulang dengan slope, periksa konvergensi dan singularitas, lalu bandingkan dengan "
            "pm.compare_multilevel().",
        ),
        ["barr", "matuschek", "stram_lee"],
        {"terms": terms},
    )


def _decision_drop_slope(results: list[Result], status: str, _opt: Any, drop: list[Result]) -> Decision:
    terms = [str(r.details["term"]) for r in drop]
    opts = [
        _opt(
            "A",
            ("Keep the random slope", "Pertahankan random slope"),
            (
                "your design says the effect may vary (such as repeated measures) and the fit is fine.",
                "desain Anda menyatakan efeknya bisa bervariasi (seperti pengukuran berulang) dan estimasinya baik.",
            ),
            (
                "Safe p-values for the fixed effect (Barr et al., 2013).",
                "p-value efek tetap yang aman (Barr et al., 2013).",
            ),
            (
                "A slightly more complex model and some power lost.",
                "Model sedikit lebih rumit dan sedikit kehilangan daya uji.",
            ),
            writeup=(
                "The random slope was kept, as the design implies.",
                "Random slope dipertahankan, sesuai desain.",
            ),
        ),
        _opt(
            "B",
            ("Drop the random slope", "Buang random slope"),
            (
                "there is no design reason for it and you prefer the simplest model the data support.",
                "tidak ada alasan desain untuknya dan Anda lebih suka model paling sederhana yang didukung data.",
            ),
            (
                "A simpler model with a bit more power (Matuschek et al., 2017).",
                "Model lebih sederhana dengan daya uji sedikit lebih besar (Matuschek et al., 2017).",
            ),
            (
                "If the slope does vary a little, the p-value of its fixed effect can be slightly too small.",
                "Bila kemiringannya sebenarnya sedikit bervariasi, p-value efek tetapnya bisa sedikit terlalu kecil.",
            ),
            code="pm.multilevel(formula, df, groups=...)",
            writeup=(
                "The random slope was dropped because it did not improve the fit.",
                "Random slope dibuang karena tidak memperbaiki kecocokan model.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        None,
        Msg("Multilevel model: keep the random slope?", "Model multilevel: pertahankan random slope?"),
        Msg(
            "The data do not clearly show that the slope of {t} varies between groups.",
            "Data tidak jelas menunjukkan bahwa kemiringan {t} bervariasi antar-kelompok.",
            t=", ".join(terms),
        ),
        Msg(
            "Both are defensible: keeping it protects the p-values (Barr et al., 2013), dropping it gains power "
            "when the slope truly does not vary (Matuschek et al., 2017). Your design decides.",
            "Keduanya bisa dipertanggungjawabkan: mempertahankannya melindungi p-value (Barr et al., 2013), "
            "membuangnya menambah daya uji bila kemiringannya memang tidak bervariasi (Matuschek et al., 2017). "
            "Desain Anda yang menentukan.",
        ),
        Msg(
            "Write down your reason and report both models if they lead to different conclusions.",
            "Tuliskan alasan Anda dan laporkan kedua model bila kesimpulannya berbeda.",
        ),
        ["barr", "matuschek"],
        {"terms": terms},
    )


def _decision_icc(results: list[Result], status: str, _opt: Any, r: Result) -> Decision:
    deff = float(r.details.get("design_effect", np.nan))
    clear = r.p_value is not None and r.alpha is not None and r.p_value < r.alpha
    opts = [
        _opt(
            "A",
            ("Keep the multilevel model", "Pertahankan model multilevel"),
            (
                "the question involves groups (group-level predictors, how groups differ) or the design is nested.",
                "pertanyaannya melibatkan kelompok (prediktor tingkat kelompok, perbedaan antar-kelompok) atau "
                "desainnya bertingkat.",
            ),
            (
                "Respects the design; does no harm even when the ICC is small.",
                "Menghormati desain; tidak merugikan meski ICC kecil.",
            ),
            ("A slightly more complex model to explain.", "Model sedikit lebih rumit untuk dijelaskan."),
            writeup=(
                "A multilevel model was used to respect the nested design.",
                "Model multilevel digunakan untuk menghormati desain bertingkat.",
            ),
        ),
        _opt(
            "B",
            (
                "Use OLS with cluster-robust standard errors",
                "Gunakan OLS dengan standard error cluster-robust",
            ),
            (
                "the question is only about row-level effects and there are many groups.",
                "pertanyaannya hanya tentang efek tingkat baris dan kelompoknya banyak.",
            ),
            (
                "Simple and familiar; standard errors still allow for the grouping (Cameron & Miller, 2015).",
                "Sederhana dan familiar; standard error tetap memperhitungkan pengelompokan (Cameron & Miller, 2015).",
            ),
            (
                "No estimate of how much groups differ; needs about 30 or more groups.",
                "Tidak ada estimasi seberapa besar kelompok berbeda; perlu sekitar 30 kelompok atau lebih.",
            ),
            code="smf.ols(formula, df).fit(cov_type='cluster', cov_kwds={'groups': df['group']})",
            writeup=(
                "Because the design effect was below 2, OLS with cluster-robust standard errors was used.",
                "Karena design effect di bawah 2, digunakan OLS dengan standard error cluster-robust.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "A" if clear else "B",
        Msg("Multilevel model: is it needed?", "Model multilevel: perlukah?"),
        Msg(
            "The design effect is {d}, below 2, so rows in the same group are only a little alike.",
            "Design effect = {d}, di bawah 2, jadi baris dalam kelompok yang sama hanya sedikit mirip.",
            d=format_number(deff, 2),
        ),
        (
            Msg(
                "The groups still differ clearly (the random intercept test is significant), so keeping the "
                "multilevel model is the safer choice; Muthén & Satorra (1995) show a small design effect does "
                "little harm either way.",
                "Kelompok tetap jelas berbeda (uji random intercept signifikan), jadi mempertahankan model "
                "multilevel adalah pilihan yang lebih aman; Muthén & Satorra (1995) menunjukkan design effect kecil "
                "tidak banyak merugikan di kedua pilihan.",
            )
            if clear
            else Msg(
                "The groups do not differ clearly, and with a design effect below 2 ignoring the grouping does "
                "little harm (Muthén & Satorra, 1995); cluster-robust standard errors keep the p-values honest.",
                "Kelompok tidak jelas berbeda, dan dengan design effect di bawah 2 mengabaikan pengelompokan "
                "tidak banyak merugikan (Muthén & Satorra, 1995); standard error cluster-robust menjaga p-value "
                "tetap jujur.",
            )
        ),
        Msg(
            "Report the ICC and design effect, and the choice you made.",
            "Laporkan ICC dan design effect, serta pilihan yang Anda ambil.",
        ),
        ["muthen_satorra", "cameron_miller", "snijders_bosker"],
        {"design_effect": deff},
    )


def _decision_compare(results: list[Result], status: str, _opt: Any, cmp_: list[Result]) -> Decision:
    last = cmp_[-1]
    i = int(last.details.get("index", 2))
    bigger = last.outcome == "bigger"
    opts = [
        _opt(
            "A",
            (f"Use the bigger model (model {i})", f"Gunakan model yang lebih besar (model {i})"),
            (
                "the likelihood-ratio test or AIC favours it, or theory says the extra part belongs.",
                "uji likelihood-ratio atau AIC mendukungnya, atau teori mengatakan bagian tambahan itu seharusnya ada.",
            ),
            ("Describes the data better.", "Menggambarkan data dengan lebih baik."),
            (
                "More parameters to explain; check that it is not singular.",
                "Lebih banyak parameter untuk dijelaskan; periksa bahwa estimasinya tidak singular.",
            ),
            writeup=(
                f"Model {i} was preferred because it fitted clearly better.",
                f"Model {i} dipilih karena jelas lebih cocok.",
            ),
        ),
        _opt(
            "B",
            (f"Use the smaller model (model {i - 1})", f"Gunakan model yang lebih kecil (model {i - 1})"),
            (
                "the bigger model does not fit clearly better.",
                "model yang lebih besar tidak jelas lebih cocok.",
            ),
            (
                "A simpler model that is easier to explain and more stable.",
                "Model lebih sederhana yang lebih mudah dijelaskan dan lebih stabil.",
            ),
            (
                "If the extra part matters a little, it is left out.",
                "Bila bagian tambahan itu sedikit berpengaruh, ia tidak dimodelkan.",
            ),
            writeup=(
                f"The simpler model {i - 1} was kept because the bigger model did not fit clearly better.",
                f"Model {i - 1} yang lebih sederhana dipertahankan karena model yang lebih besar tidak jelas "
                "lebih cocok.",
            ),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        "A" if bigger else "B",
        Msg("Multilevel model: which model to keep?", "Model multilevel: model mana yang dipertahankan?"),
        Msg(
            "The last comparison: {v}",
            "Perbandingan terakhir: {v}",
            v=Msg(last.verdict, last.text("verdict", "id")),
        ),
        Msg(
            "A likelihood-ratio test of nested models, with the boundary correction when a variance is added, "
            "is the standard way to choose (Snijders & Bosker, 2012; Self & Liang, 1987).",
            "Uji likelihood-ratio untuk model bersarang, dengan koreksi batas bila sebuah varians ditambahkan, "
            "adalah cara baku untuk memilih (Snijders & Bosker, 2012; Self & Liang, 1987).",
        ),
        Msg(
            "Report the test (chi-squared, df, p) and the AIC and BIC of both models.",
            "Laporkan ujinya (chi-kuadrat, df, p) serta AIC dan BIC kedua model.",
        ),
        ["snijders_bosker", "self_liang"],
    )


def _decision_assumptions(results: list[Result], status: str, _opt: Any, flagged: set[str]) -> Decision:
    opts = [
        _opt(
            "A",
            ("Keep the model and report the check", "Pertahankan model dan laporkan pemeriksaannya"),
            (
                "you mainly need fixed effects and the departure is mild.",
                "Anda terutama butuh efek tetap dan penyimpangannya ringan.",
            ),
            (
                "Fixed effects and their standard errors are robust to non-normal residuals (Maas & Hox, 2004).",
                "Efek tetap dan standard error-nya kebal terhadap residual yang tidak normal (Maas & Hox, 2004).",
            ),
            (
                "Group-level variance standard errors can be off.",
                "Standard error varians tingkat kelompok bisa meleset.",
            ),
            writeup=(
                "Residual checks showed some departure from normality; fixed effects are robust to this.",
                "Pemeriksaan residual menunjukkan sedikit penyimpangan dari normalitas; efek tetap kebal "
                "terhadap hal ini.",
            ),
        ),
        _opt(
            "B",
            ("Transform the outcome", "Transformasi outcome"),
            (
                "the outcome is skewed, such as income, prices or reaction times.",
                "outcome-nya menceng, seperti pendapatan, harga, atau waktu reaksi.",
            ),
            (
                "More bell-shaped residuals and often equal spread.",
                "Residual lebih berbentuk lonceng dan sebaran sering lebih seragam.",
            ),
            (
                "Effects are on the log scale (percent changes).",
                "Efek berada pada skala log (perubahan persen).",
            ),
            code="pm.multilevel('np.log(y) ~ x', df, groups=...)",
            writeup=("The outcome was log-transformed.", "Outcome ditransformasi log."),
        ),
        _opt(
            "C",
            ("Check with cluster-robust standard errors", "Periksa dengan standard error cluster-robust"),
            ("the spread differs between groups.", "sebarannya berbeda antar-kelompok."),
            (
                "Standard errors that allow for unequal spread (Cameron & Miller, 2015).",
                "Standard error yang memperhitungkan sebaran tidak sama (Cameron & Miller, 2015).",
            ),
            (
                "No group-level variance estimates in that model.",
                "Tidak ada estimasi varians tingkat kelompok di model itu.",
            ),
            code="smf.ols(formula, df).fit(cov_type='cluster', cov_kwds={'groups': df['group']})",
            writeup=(
                "Results were checked with cluster-robust standard errors.",
                "Hasil diperiksa dengan standard error cluster-robust.",
            ),
        ),
    ]
    rec = "C" if "mlm_hetero" in flagged else "A"
    return _dec(
        results,
        status,
        opts,
        rec,
        Msg("Multilevel model: residual assumptions", "Model multilevel: asumsi residual"),
        Msg(
            "Some residual checks flag a departure from the model's assumptions.",
            "Beberapa pemeriksaan residual menandai penyimpangan dari asumsi model.",
        ),
        Msg(
            "Fixed effects in multilevel models are robust to non-normal residuals (Maas & Hox, 2004); unequal "
            "spread is better checked with cluster-robust standard errors (Cameron & Miller, 2015).",
            "Efek tetap pada model multilevel kebal terhadap residual yang tidak normal (Maas & Hox, 2004); sebaran "
            "yang tidak sama sebaiknya diperiksa dengan standard error cluster-robust (Cameron & Miller, 2015).",
        ),
        Msg(
            "Look at fit.plot('qq') and fit.plot('residuals') before deciding.",
            "Lihat fit.plot('qq') dan fit.plot('residuals') sebelum memutuskan.",
        ),
        ["maas_hox_2004", "cameron_miller"],
    )


def _decision_centering(results: list[Result], status: str, _opt: Any, r: Result) -> Decision:
    preds = [c for c in r.details.get("predictors", []) if _needs_centring(c)]
    t = str(preds[0]["term"]) if preds else "x"
    opts = [
        _opt(
            "A",
            (
                "Centre within groups and add the group mean",
                "Pusatkan di dalam kelompok dan tambahkan rata-rata kelompok",
            ),
            (
                "you want the within-group effect (such as a student compared with classmates).",
                "Anda ingin efek di dalam kelompok (seperti siswa dibanding teman sekelasnya).",
            ),
            (
                "Separate, clean within-group and between-group effects (Enders & Tofighi, 2007).",
                "Efek di dalam dan antar-kelompok yang terpisah dan bersih (Enders & Tofighi, 2007).",
            ),
            ("One more predictor to explain.", "Satu prediktor tambahan untuk dijelaskan."),
            code=f"df2 = pm.group_center(df, '{t}', groups='g'); pm.multilevel('y ~ {t}_within + {t}_mean', df2, groups='g')",
            writeup=(
                f"{t} was centred within groups and its group mean was added as a level-2 predictor.",
                f"{t} dipusatkan di dalam kelompok dan rata-rata kelompoknya ditambahkan sebagai prediktor "
                "level 2.",
            ),
        ),
        _opt(
            "B",
            ("Grand-mean centre", "Pusatkan pada rata-rata keseluruhan"),
            (
                "you want an effect adjusted for the other predictors, or a level-2 predictor's effect controlling "
                "for the level-1 one.",
                "Anda ingin efek yang disesuaikan dengan prediktor lain, atau efek prediktor level 2 yang mengontrol "
                "prediktor level 1.",
            ),
            (
                "A meaningful intercept and the same slope as before.",
                "Intercept yang bermakna dan kemiringan yang sama seperti sebelumnya.",
            ),
            (
                "The slope still mixes within- and between-group effects.",
                "Kemiringannya tetap mencampur efek di dalam dan antar-kelompok.",
            ),
            code=f"df['{t}_c'] = df['{t}'] - df['{t}'].mean()",
            writeup=(f"{t} was centred on its grand mean.", f"{t} dipusatkan pada rata-rata keseluruhannya."),
        ),
    ]
    return _dec(
        results,
        status,
        opts,
        None,
        Msg("Multilevel model: how to centre predictors", "Model multilevel: cara memusatkan prediktor"),
        Msg(
            "{t} differs both within and between groups, and its slope mixes the two effects.",
            "{t} berbeda baik di dalam maupun antar-kelompok, dan kemiringannya mencampur kedua efek itu.",
            t=t,
        ),
        Msg(
            "The right centring depends on the question you ask (Enders & Tofighi, 2007).",
            "Pemusatan yang tepat bergantung pada pertanyaan penelitian Anda (Enders & Tofighi, 2007).",
        ),
        Msg(
            "Decide which effect your hypothesis is about, then centre accordingly.",
            "Tentukan efek mana yang menjadi hipotesis Anda, lalu pusatkan sesuai itu.",
        ),
        ["enders_tofighi"],
    )


def _decision_unclear(results: list[Result], status: str, _opt: Any) -> Decision:
    opts = [
        _opt(
            "A",
            ("Keep the model and report the checks", "Pertahankan model dan laporkan pemeriksaannya"),
            ("no check points to a clear problem.", "tidak ada pemeriksaan yang menunjukkan masalah jelas."),
            ("A transparent report.", "Laporan yang transparan."),
            (
                "Readers must weigh the unclear checks themselves.",
                "Pembaca harus menimbang sendiri pemeriksaan yang belum jelas.",
            ),
        )
    ]
    return _dec(
        results,
        status,
        opts,
        "A",
        Msg("Multilevel model", "Model multilevel"),
        Msg(
            "Some checks are only worth a look; none shows a clear problem.",
            "Beberapa pemeriksaan hanya perlu dilihat; tidak ada yang menunjukkan masalah jelas.",
        ),
        Msg("Nothing calls for changing the model.", "Tidak ada yang menuntut perubahan model."),
        Msg(
            "Read the checks marked [??] and mention them in your report.",
            "Baca pemeriksaan bertanda [??] dan sebutkan dalam laporan Anda.",
        ),
        ["snijders_bosker"],
    )


register_advice(FAMILY, _KEYS, _advice)
