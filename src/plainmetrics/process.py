"""Mediation, moderation and conditional process analysis (the models of Hayes' PROCESS), explained.

- **Mediation**: does X affect Y *through* M? (simple, parallel and serial mediators)
- **Moderation**: does the effect of X on Y *depend on* W? (one moderator, two moderators, three-way)
- **Moderated mediation**: does the indirect effect through M depend on W? (first stage, second stage,
  both stages, and the direct path too)
- **Mediated moderation**: does the X-by-W interaction work *through* M?

Every path is an ordinary least squares regression, as in PROCESS (Hayes, 2022). Indirect effects are
tested with percentile (or bias-corrected) bootstrap confidence intervals (Preacher & Hayes, 2008), with
the Sobel test as a second check. Interactions are probed with simple slopes and the Johnson-Neyman
technique (Bauer & Curran, 2005).

Data can show whether a pattern is consistent with mediation or moderation; it cannot prove that M is a
mechanism or that W changes the effect. That depends on your theory and design (for example whether X
was manipulated and whether M was measured before Y). Every report says so.
"""

from __future__ import annotations

import itertools
import textwrap
from dataclasses import dataclass, field
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import _config
from ._advice_core import Msg, and_list
from ._hints import did_you_mean
from ._msgresult import M
from ._result import WIDTH, Report, Result, _md_escape, format_number, format_p

__all__ = [
    "process",
    "mediation",
    "moderation",
    "moderated_mediation",
    "mediated_moderation",
    "ProcessReport",
    "Effect",
    "MODELS",
]

#: The PROCESS models plainmetrics fits. Each lists which paths a moderator changes:
#: "a" (X to M), "b" (M to Y), "c" (X to Y, the direct path).
MODELS: dict[int, dict[str, Any]] = {
    1: {"mediators": False, "c": "W", "label": ("Simple moderation", "Moderasi sederhana")},
    2: {
        "mediators": False,
        "c": "W",
        "c2": "Z",
        "label": ("Moderation by two moderators", "Moderasi oleh dua moderator"),
    },
    3: {
        "mediators": False,
        "c": "W",
        "c2": "Z",
        "three_way": True,
        "label": (
            "Three-way moderation (moderated moderation)",
            "Moderasi tiga arah (moderasi yang dimoderasi)",
        ),
    },
    4: {"mediators": True, "label": ("Mediation (simple or parallel)", "Mediasi (sederhana atau paralel)")},
    5: {
        "mediators": True,
        "c": "W",
        "label": (
            "Mediation with a moderated direct effect",
            "Mediasi dengan pengaruh langsung yang dimoderasi",
        ),
    },
    6: {"mediators": True, "serial": True, "label": ("Serial mediation", "Mediasi serial")},
    7: {
        "mediators": True,
        "a": "W",
        "label": ("First-stage moderated mediation", "Mediasi termoderasi tahap pertama"),
    },
    8: {
        "mediators": True,
        "a": "W",
        "c": "W",
        "label": (
            "First-stage and direct-effect moderated mediation",
            "Mediasi termoderasi tahap pertama dan pengaruh langsung",
        ),
    },
    14: {
        "mediators": True,
        "b": "W",
        "label": ("Second-stage moderated mediation", "Mediasi termoderasi tahap kedua"),
    },
    15: {
        "mediators": True,
        "b": "W",
        "c": "W",
        "label": (
            "Second-stage and direct-effect moderated mediation",
            "Mediasi termoderasi tahap kedua dan pengaruh langsung",
        ),
    },
    21: {
        "mediators": True,
        "a": "W",
        "b": "Z",
        "label": (
            "Moderated mediation with two moderators (W on the first stage, Z on the second)",
            "Mediasi termoderasi dengan dua moderator (W di tahap pertama, Z di tahap kedua)",
        ),
    },
    58: {
        "mediators": True,
        "a": "W",
        "b": "W",
        "label": ("Dual-stage moderated mediation", "Mediasi termoderasi dua tahap"),
    },
    59: {
        "mediators": True,
        "a": "W",
        "b": "W",
        "c": "W",
        "label": (
            "Dual-stage and direct-effect moderated mediation",
            "Mediasi termoderasi dua tahap dan pengaruh langsung",
        ),
    },
}

SOURCES: dict[str, str] = {
    "hayes": (
        "Hayes, A. F. (2022). Introduction to Mediation, Moderation, and Conditional Process Analysis: A "
        "Regression-Based Approach (3rd ed.). Guilford Press."
    ),
    "preacher_hayes": (
        "Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and "
        "comparing indirect effects in multiple mediator models. Behavior Research Methods, 40(3), 879-891."
    ),
    "sobel": (
        "Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation "
        "models. Sociological Methodology, 13, 290-312."
    ),
    "hayes_2015": "Hayes, A. F. (2015). An index and test of linear moderated mediation. Multivariate Behavioral Research, 50(1), 1-22.",
    "zhao": (
        "Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about "
        "mediation analysis. Journal of Consumer Research, 37(2), 197-206."
    ),
    "bauer_curran": (
        "Bauer, D. J., & Curran, P. J. (2005). Probing interactions in fixed and multilevel regression: "
        "Inferential and graphical techniques. Multivariate Behavioral Research, 40(3), 373-400."
    ),
    "johnson_neyman": (
        "Johnson, P. O., & Neyman, J. (1936). Tests of certain linear hypotheses and their application to some "
        "educational problems. Statistical Research Memoirs, 1, 57-93."
    ),
    "aiken_west": "Aiken, L. S., & West, S. G. (1991). Multiple Regression: Testing and Interpreting Interactions. Sage.",
    "muller": (
        "Muller, D., Judd, C. M., & Yzerbyt, V. Y. (2005). When moderation is mediated and mediation is "
        "moderated. Journal of Personality and Social Psychology, 89(6), 852-863."
    ),
    "edwards_lambert": (
        "Edwards, J. R., & Lambert, L. S. (2007). Methods for integrating moderation and mediation: A general "
        "analytical framework using moderated path analysis. Psychological Methods, 12(1), 1-22."
    ),
    "preacher_rucker_hayes": (
        "Preacher, K. J., Rucker, D. D., & Hayes, A. F. (2007). Addressing moderated mediation hypotheses: "
        "Theory, methods, and prescriptions. Multivariate Behavioral Research, 42(1), 185-227."
    ),
    "preacher_kelley": (
        "Preacher, K. J., & Kelley, K. (2011). Effect size measures for mediation models: Quantitative "
        "strategies for communicating indirect effects. Psychological Methods, 16(2), 93-115."
    ),
    "bullock": (
        "Bullock, J. G., Green, D. P., & Ha, S. E. (2010). Yes, but what's the mechanism? (Don't expect an easy "
        "answer). Journal of Personality and Social Psychology, 98(4), 550-558."
    ),
    "hayes_scharkow": (
        "Hayes, A. F., & Scharkow, M. (2013). The relative trustworthiness of inferential tests of the indirect "
        "effect in statistical mediation analysis. Psychological Science, 24(10), 1918-1927."
    ),
    "aguinis": (
        "Aguinis, H., Beaty, J. C., Boik, R. J., & Pierce, C. A. (2005). Effect size and power in assessing "
        "moderating effects of categorical variables using multiple regression: A 30-year review. Journal of "
        "Applied Psychology, 90(1), 94-107."
    ),
    "kenny": "Kenny, D. A. (2018). Moderator variables. Retrieved from davidakenny.net/cm/moderation.htm",
    "cohen": "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
}


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------


def _prod(a: str, b: str) -> str:
    return f"{a}*{b}"


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


def _ci(point: float, draws: np.ndarray, level: float, kind: str) -> tuple[float, float]:
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return (float("nan"), float("nan"))
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    if kind == "bc":
        # Bias-corrected percentile interval (Efron & Tibshirani, 1993), as PROCESS's "bc" option.
        prop = float(np.mean(draws < point))
        prop = min(max(prop, 1 / (draws.size + 1)), draws.size / (draws.size + 1))
        z0 = stats.norm.ppf(prop)
        lo_q = stats.norm.cdf(2 * z0 + stats.norm.ppf(lo_q))
        hi_q = stats.norm.cdf(2 * z0 + stats.norm.ppf(hi_q))
    return (float(np.quantile(draws, lo_q)), float(np.quantile(draws, hi_q)))


def _excludes_zero(ci: tuple[float, float]) -> bool:
    lo, hi = ci
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def _fmt_ci(ci: tuple[float, float]) -> str:
    return f"[{format_number(ci[0])}, {format_number(ci[1])}]"


# ---------------------------------------------------------------------------------------------------
# What the analysis finds
# ---------------------------------------------------------------------------------------------------


@dataclass
class Effect:
    """One effect the analysis estimates (an indirect effect, a conditional effect, an index...).

    Attributes
    ----------
    kind : str
        "indirect", "total_indirect", "direct", "total", "conditional_indirect", "conditional_direct",
        "conditional_effect", "index", "contrast", "standardized_indirect", "interaction".
    label : str
        For example "X -> M -> Y" or "effect of X when W = 3.2".
    estimate : float
    se : float
        Bootstrap standard error (or the usual standard error for effects tested with a t test).
    ci : (float, float)
        Bootstrap confidence interval, or the t-based interval for effects tested with a t test.
    p_value : float or None
        For effects tested with a t test; None for bootstrap-only effects.
    at : dict
        Moderator values the effect is conditional on, on the original scale.
    """

    kind: str
    label: str
    estimate: float
    se: float
    ci: tuple[float, float]
    p_value: float | None = None
    at: dict[str, float] = field(default_factory=dict)
    path: tuple[str, ...] = ()
    method: str = "bootstrap"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        """True when the confidence interval leaves out zero."""
        return _excludes_zero(self.ci)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "kind": self.kind,
            "label": self.label,
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci[0],
            "ci_high": self.ci[1],
            "p_value": self.p_value,
            "method": self.method,
        }
        for k, v in self.at.items():
            out[k] = v
        return out


@dataclass
class _Equation:
    outcome: str
    terms: list[str]
    fit: Any

    def coef(self, term: str) -> float:
        return float(self.fit.params[term])


@dataclass
class ProcessReport(Report):
    """The result of :func:`process` (and of :func:`mediation`, :func:`moderation`,
    :func:`moderated_mediation` and :func:`mediated_moderation`).

    It is a :class:`Report`: ``.results`` holds the regression checks of every equation, so
    ``pm.advise(report)`` weighs them together with the mediation and moderation findings.

    Attributes
    ----------
    model : int
        The PROCESS model number.
    equations : dict
        Outcome name -> fitted statsmodels OLS results, one per regression in the model.
    effects : list of Effect
        Every effect estimated, see :meth:`effects_frame`.
    findings : list of Result
        The main findings in plain language, one per key effect.
    johnson_neyman : list of dict
        Johnson-Neyman regions of significance, when the model has a continuous moderator.
    """

    model: int = 4
    roles: dict[str, Any] = field(default_factory=dict)
    equations: dict[str, Any] = field(default_factory=dict)
    effects: list[Effect] = field(default_factory=list)
    findings: list[Result] = field(default_factory=list)
    johnson_neyman: list[dict[str, Any]] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    label_msg: Msg | None = None
    limits_msg: Msg | None = None
    sources: list[str] = field(default_factory=list)

    # -- tables -----------------------------------------------------------------------------------
    def effects_frame(self, kind: str | None = None) -> pd.DataFrame:
        """All effects as a table, optionally only one kind (for example ``"conditional_indirect"``)."""
        rows = [e.to_dict() for e in self.effects if kind is None or e.kind == kind]
        return pd.DataFrame(rows)

    def effect(self, kind: str, label: str | None = None) -> Effect:
        """The first effect of this kind (and label, if given)."""
        for e in self.effects:
            if e.kind == kind and (label is None or e.label == label):
                return e
        raise KeyError(f"No effect of kind {kind!r}" + (f" and label {label!r}" if label else "") + ".")

    def paths(self) -> pd.DataFrame:
        """Every regression coefficient, with its equation, standard error, p-value and interval."""
        rows = []
        for outcome, fit in self.equations.items():
            ci = fit.conf_int(alpha=1 - self.settings.get("ci", 0.95))
            for term in fit.params.index:
                rows.append(
                    {
                        "outcome": outcome,
                        "term": term,
                        "coef": float(fit.params[term]),
                        "se": float(fit.bse[term]),
                        "t": float(fit.tvalues[term]),
                        "p_value": float(fit.pvalues[term]),
                        "ci_low": float(ci.loc[term, 0]),
                        "ci_high": float(ci.loc[term, 1]),
                    }
                )
        return pd.DataFrame(rows)

    # -- text -------------------------------------------------------------------------------------
    def _heading(self, language: str) -> str:
        name = self.label_msg.render(language) if self.label_msg is not None else self.title
        word = "model PROCESS" if language == "id" else "PROCESS model"
        return f"{name} ({word} {self.model})"

    def summary(self, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        lines = [self._heading(language), ""]
        lines.append(self._roles_line(language))
        lines.append(self._settings_line(language))
        lines.append("")
        for f in self.findings:
            lines.append(textwrap.fill(f.short(language), width=WIDTH, subsequent_indent="     "))
        if self.limits_msg is not None:
            lines.append("")
            word = "Batas yang perlu diingat" if language == "id" else "What the data cannot show"
            lines.append(
                textwrap.fill(
                    f"{word}: {self.limits_msg.render(language)}", width=WIDTH, subsequent_indent="  "
                )
            )
        if self.results:
            lines.append("")
            word = "Pemeriksaan regresi" if language == "id" else "Regression checks"
            n = len(self.problems)
            if language == "id":
                tail = (
                    "tidak ada masalah."
                    if n == 0
                    else f"{n} menunjukkan masalah (lihat di bawah, atau pm.advise(laporan))."
                )
            else:
                tail = (
                    "no problems found."
                    if n == 0
                    else f"{n} point to a problem (see below, or pm.advise(report))."
                )
            lines.append(f"{word}: {tail}")
        from ._i18n import label, report_text

        note_word = label("Note", language)
        for note in self.notes:
            lines.append(
                textwrap.fill(
                    f"{note_word}: {report_text(note, language)}", width=WIDTH, subsequent_indent="  "
                )
            )
        return "\n".join(lines)

    def _roles_line(self, language: str) -> str:
        r = self.roles
        parts = [f"X = {r['x']}", f"Y = {r['y']}"]
        if r.get("m"):
            parts.append(("M = " if len(r["m"]) == 1 else "M = ") + ", ".join(r["m"]))
        if r.get("w"):
            parts.append(f"W = {r['w']}")
        if r.get("z"):
            parts.append(f"Z = {r['z']}")
        if r.get("covariates"):
            word = "kovariat" if language == "id" else "covariates"
            parts.append(f"{word}: " + ", ".join(r["covariates"]))
        return textwrap.fill("; ".join(parts), width=WIDTH)

    def _settings_line(self, language: str) -> str:
        s = self.settings
        bits = []
        if s.get("boot"):
            kind = "persentil" if s.get("ci_type") == "percentile" else "bias-corrected"
            if language == "id":
                bits.append(
                    f"bootstrap {s['boot']} sampel, interval {kind} {int(s['ci'] * 100)}%, seed {s['seed']}"
                )
            else:
                kind = "percentile" if s.get("ci_type") == "percentile" else "bias-corrected"
                bits.append(
                    f"bootstrap {s['boot']} samples, {int(s['ci'] * 100)}% {kind} intervals, seed {s['seed']}"
                )
        if s.get("centered"):
            bits.append(
                (
                    "variabel dalam perkalian di-center pada rata-ratanya: "
                    if language == "id"
                    else "mean-centered in products: "
                )
                + ", ".join(s["centered"])
            )
        if s.get("hc"):
            bits.append(
                ("galat baku robust " if language == "id" else "robust standard errors ") + str(s["hc"])
            )
        bits.append(f"n = {s.get('n')}")
        return textwrap.fill("; ".join(bits), width=WIDTH)

    def table_text(self, language: str | None = None) -> str:
        """The paths and effects as aligned text tables."""
        language = _config.check_language(language or _config.language)
        out = []
        head = "Jalur (koefisien regresi)" if language == "id" else "Paths (regression coefficients)"
        out.append(head + ":")
        paths = self.paths()
        for outcome in self.equations:
            fit = self.equations[outcome]
            word = "persamaan untuk" if language == "id" else "equation for"
            out.append(f"  {word} {outcome}: R2 = {format_number(fit.rsquared)}, n = {int(fit.nobs)}")
            for _, row in paths[paths["outcome"] == outcome].iterrows():
                out.append(
                    "    "
                    + str(row["term"])[:22].ljust(23)
                    + format_number(row["coef"]).rjust(9)
                    + ("  SE " if language == "en" else "  GB ")
                    + format_number(row["se"]).rjust(7)
                    + "  p "
                    + format_p(row["p_value"]).rjust(7)
                )
        out.append("")
        head = "Pengaruh" if language == "id" else "Effects"
        out.append(head + ":")
        for e in self.effects:
            p = "" if e.p_value is None else f"  p {format_p(e.p_value)}"
            out.append(
                "  " + e.label[:44].ljust(45) + format_number(e.estimate).rjust(9) + "  " + _fmt_ci(e.ci) + p
            )
        for jn in self.johnson_neyman:
            out.append("")
            out.append(jn["msg"].render(language))
        return "\n".join(out)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        blocks = [self.summary(language), self.table_text(language)]
        blocks += [f.explain(level, language) for f in self.findings]
        blocks += [r.explain(level, language) for r in self.results]
        if self.sources and _config.check_level(level or _config.level) != "researcher":
            word = "Sumber" if language == "id" else "Sources"
            blocks.append(word + ":\n" + "\n".join(f"- {SOURCES[s]}" for s in self.sources))
        return ("\n\n" + "-" * WIDTH + "\n").join(blocks)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = _config.check_language(language or _config.language)
        parts = [f"### {_md_escape(self._heading(language))}", "", _md_escape(self._roles_line(language)), ""]
        parts += [f"- {_md_escape(f.short(language))}" for f in self.findings]
        parts += ["", "```", self.table_text(language), "```"]
        parts += ["", *[f.to_markdown(level, language) for f in self.findings]]
        if self.limits_msg is not None:
            parts += ["", f"*{_md_escape(self.limits_msg.render(language))}*"]
        return "\n".join(parts)

    def _repr_html_(self) -> str:
        language = _config.check_language(_config.language)
        items = "".join(f"<li>{escape(f.short(language))}</li>" for f in self.findings)
        return (
            f"<div><h4 style='margin:4px 0'>{escape(self._heading(language))}</h4>"
            f"<ul>{items}</ul><pre>{escape(self.table_text(language))}</pre></div>"
        )

    def write_up(self, language: str | None = None) -> str:
        """A results paragraph for a thesis or paper, in the chosen language. Edit it to fit your study."""
        language = _config.check_language(language or _config.language)
        s = self.settings
        if language == "id":
            lead = (
                f"Analisis menggunakan pendekatan regresi PROCESS model {self.model} (Hayes, 2022) dengan "
                f"n = {s.get('n')}."
            )
            if s.get("boot"):
                lead += f" Pengaruh tidak langsung diuji dengan {s['boot']} sampel bootstrap dan interval kepercayaan {int(s['ci'] * 100)}%."
        else:
            lead = f"The analysis used the regression-based approach of PROCESS model {self.model} (Hayes, 2022), n = {s.get('n')}."
            if s.get("boot"):
                lead += f" Indirect effects were tested with {s['boot']} bootstrap samples and {int(s['ci'] * 100)}% confidence intervals."
        sentences = [f.details.get("writeup", Msg("", "")).render(language) for f in self.findings]
        return " ".join([lead] + [x for x in sentences if x])

    def plot(self, ax=None):
        """Plot the conditional effect of X across the moderator, with its confidence band and the
        Johnson-Neyman points (needs matplotlib)."""
        if not self.johnson_neyman:
            raise ValueError("This model has no continuous moderator of the X effect to plot.")
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImportError("Plots need matplotlib: pip install plainmetrics[plots]") from err
        jn = self.johnson_neyman[0]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        grid = jn["grid"]
        ax.plot(grid["w"], grid["effect"], color="#1d4ed8")
        ax.fill_between(grid["w"], grid["low"], grid["high"], color="#93c5fd", alpha=0.5)
        ax.axhline(0, color="#6b7280", linewidth=0.8)
        for b in jn["bounds"]:
            ax.axvline(b, color="#b45309", linestyle="--", linewidth=0.8)
        ax.set_xlabel(jn["moderator"])
        ax.set_ylabel(f"effect of {self.roles['x']}")
        ax.set_title("Johnson-Neyman plot")
        return ax

    def __str__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------------------


def _check_data(data, cols: list[str], y: str) -> tuple[pd.DataFrame, int]:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one column per variable.")
    missing = [c for c in cols if c not in data.columns]
    if missing:
        hints = "".join(did_you_mean(c, data.columns) for c in missing)
        raise KeyError(f"These columns are not in the data: {missing}.{hints}")
    if len(set(cols)) != len(cols):
        dup = sorted({c for c in cols if cols.count(c) > 1})
        raise ValueError(f"A variable cannot play two roles at once: {dup}.")
    df = data[cols]
    bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise TypeError(
            f"These columns are not numbers: {bad}. Code groups as 0/1 dummies first (for example with "
            "pd.get_dummies(df, columns=[...], drop_first=True, dtype=float))."
        )
    full = df.astype(float).dropna()
    dropped = len(df) - len(full)
    if len(full) < len(cols) + 3:
        raise ValueError(f"Too few complete rows ({len(full)}) for {len(cols)} variables.")
    const = [c for c in cols if full[c].std(ddof=1) == 0]
    if const:
        raise ValueError(f"These variables have the same value in every row: {const}.")
    if full[y].nunique() == 2:
        raise ValueError(
            f"{y} has only two values. plainmetrics fits linear paths, so the outcome must be a measured "
            "variable (a score, an amount). A yes/no outcome needs a logistic outcome model."
        )
    return full, dropped


def _probe_values(series: pd.Series, probe, values) -> list[float]:
    if values is not None:
        vals = [float(v) for v in np.atleast_1d(values)]
        if not vals:
            raise ValueError("values= must list at least one value.")
        return vals
    uniq = np.unique(series.to_numpy())
    if uniq.size <= 2:
        return [float(u) for u in uniq]
    if probe == "percentiles":
        return [float(np.percentile(series, q)) for q in (16, 50, 84)]
    if probe == "meansd":
        m, s = float(series.mean()), float(series.std(ddof=1))
        return [m - s, m, m + s]
    raise ValueError(
        "probe must be 'percentiles' (16th, 50th and 84th, as PROCESS) or 'meansd' (mean and 1 SD either side)."
    )


@dataclass
class _Spec:
    model: int
    x: str
    y: str
    m: list[str]
    w: str | None
    z: str | None
    covariates: list[str]
    serial: bool
    mod: dict[str, str | None]
    three_way: bool


def _spec(model: int, x, y, m, w, z, covariates) -> _Spec:
    if model not in MODELS:
        raise ValueError(f"PROCESS model {model} is not available. Available: {sorted(MODELS)}.")
    info = MODELS[model]
    m_list = _as_list(m)
    if info["mediators"] and not m_list:
        raise ValueError(f"Model {model} needs at least one mediator (m=).")
    if not info["mediators"] and m_list:
        raise ValueError(
            f"Model {model} is a moderation model and takes no mediator. Use model 4, 5, 7, 8, 14, 15, 21, 58 or 59 for mediators."
        )
    needs_w = any(info.get(k) == "W" for k in ("a", "b", "c"))
    needs_z = any(info.get(k) == "Z" for k in ("a", "b", "c", "c2"))
    if needs_w and not w:
        raise ValueError(f"Model {model} needs a moderator W (w=).")
    if needs_z and not z:
        raise ValueError(f"Model {model} needs a second moderator Z (z=).")
    if w and not needs_w:
        raise ValueError(
            f"Model {model} has no moderator, but w= was given. Pick a model with W (for example 1, 7 or 14)."
        )
    if z and not needs_z:
        raise ValueError(f"Model {model} takes no second moderator Z, but z= was given.")
    if model == 6 and len(m_list) < 2:
        raise ValueError("Serial mediation (model 6) needs two or more mediators, in causal order.")
    if model == 6 and len(m_list) > 4:
        raise ValueError("Serial mediation supports up to four mediators.")
    if model in (1, 2, 3) and info.get("c2") and not z:
        raise ValueError(f"Model {model} needs a second moderator Z (z=).")
    names = {"W": w, "Z": z}
    mod = {k: names[info[k]] if info.get(k) else None for k in ("a", "b", "c")}
    if info.get("c2"):
        mod["c2"] = z
    return _Spec(
        model=model,
        x=str(x),
        y=str(y),
        m=m_list,
        w=None if w is None else str(w),
        z=None if z is None else str(z),
        covariates=_as_list(covariates),
        serial=bool(info.get("serial")),
        mod=mod,
        three_way=bool(info.get("three_way")),
    )


def _design_terms(spec: _Spec) -> dict[str, list[str]]:
    """Terms of every equation (after the constant), outcome -> list."""
    eqs: dict[str, list[str]] = {}
    for j, mj in enumerate(spec.m):
        terms = [spec.x]
        if spec.serial:
            terms += spec.m[:j]
        if spec.mod["a"]:
            terms += [spec.mod["a"], _prod(spec.x, spec.mod["a"])]
        terms += spec.covariates
        eqs[mj] = terms
    terms = [spec.x] + list(spec.m)
    mods_y = [v for v in (spec.mod["c"], spec.mod.get("c2"), spec.mod["b"]) if v]
    for v in dict.fromkeys(mods_y):
        terms.append(v)
    if spec.mod["c"]:
        terms.append(_prod(spec.x, spec.mod["c"]))
    c2 = spec.mod.get("c2")
    if c2:
        terms.append(_prod(spec.x, c2))
    if spec.three_way and spec.mod["c"] and c2:
        terms += [_prod(spec.mod["c"], c2), _prod(_prod(spec.x, spec.mod["c"]), c2)]
    if spec.mod["b"]:
        terms += [_prod(mj, spec.mod["b"]) for mj in spec.m]
    terms += spec.covariates
    eqs[spec.y] = terms
    return eqs


def _build_frame(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    out = {}
    for t in terms:
        parts = t.split("*")
        col = df[parts[0]].to_numpy(dtype=float).copy()
        for p in parts[1:]:
            col = col * df[p].to_numpy(dtype=float)
        out[t] = col
    return pd.DataFrame(out, index=df.index)


def _fit(df: pd.DataFrame, y: str, terms: list[str], hc: str | None):
    X = sm.add_constant(_build_frame(df, terms), has_constant="add")
    model = sm.OLS(df[y].to_numpy(dtype=float), X)
    return model.fit(cov_type=hc) if hc else model.fit()


class _Coefs:
    """Coefficients by (equation, term): a scalar for the point estimate, a vector for bootstrap draws."""

    def __init__(self, table: dict[str, dict[str, Any]]):
        self.table = table

    def __call__(self, eq: str, term: str):
        return self.table[eq].get(term, 0.0)


def _boot_coefs(
    df: pd.DataFrame, eqs: dict[str, list[str]], boot: int, seed: int
) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n = len(df)
    designs = {}
    for outcome, terms in eqs.items():
        X = np.column_stack([np.ones(n), _build_frame(df, terms).to_numpy()])
        designs[outcome] = (X, df[outcome].to_numpy(dtype=float), ["const", *terms])
    draws: dict[str, dict[str, np.ndarray]] = {
        o: {t: np.empty(boot) for t in names} for o, (_, _, names) in designs.items()
    }
    for b in range(boot):
        idx = rng.integers(0, n, size=n)
        for outcome, (X, yv, names) in designs.items():
            Xb = X[idx]
            coef, _, rank, _ = np.linalg.lstsq(Xb, yv[idx], rcond=None)
            if rank < Xb.shape[1]:
                coef = np.full(Xb.shape[1], np.nan)
            for t, c in zip(names, coef, strict=True):
                draws[outcome][t][b] = c
    return draws


# ---------------------------------------------------------------------------------------------------
# Probing an interaction: conditional effects and Johnson-Neyman
# ---------------------------------------------------------------------------------------------------


def _linear_combo(fit, weights: dict[str, float]) -> tuple[float, float]:
    names = list(fit.params.index)
    g = np.zeros(len(names))
    for t, wgt in weights.items():
        g[names.index(t)] = wgt
    est = float(g @ fit.params.to_numpy())
    var = float(g @ fit.cov_params().to_numpy() @ g)
    return est, float(np.sqrt(max(var, 0.0)))


def _jn(
    fit, base: dict[str, float], slope: dict[str, float], lo: float, hi: float, level: float, df_resid: float
):
    """Johnson-Neyman: values w where effect = p + q*w has a t statistic exactly at the critical value.

    ``base`` and ``slope`` are coefficient weights for the intercept and slope of the effect in w.
    """
    names = list(fit.params.index)
    b = fit.params.to_numpy()
    V = fit.cov_params().to_numpy()

    def vec(d):
        g = np.zeros(len(names))
        for t, wgt in d.items():
            g[names.index(t)] = wgt
        return g

    g0, g1 = vec(base), vec(slope)
    p, q = g0 @ b, g1 @ b
    A, B, C = g0 @ V @ g0, g0 @ V @ g1, g1 @ V @ g1
    t2 = stats.t.ppf(1 - (1 - level) / 2, df_resid) ** 2
    # (p + q w)^2 = t2 (A + 2 B w + C w^2)  ->  a w^2 + b w + c = 0
    qa = q * q - t2 * C
    qb = 2 * (p * q - t2 * B)
    qc = p * p - t2 * A
    roots: list[float] = []
    if abs(qa) > 1e-14:
        disc = qb * qb - 4 * qa * qc
        if disc >= 0:
            r = np.sqrt(disc)
            roots = sorted([(-qb - r) / (2 * qa), (-qb + r) / (2 * qa)])
    elif abs(qb) > 1e-14:
        roots = [-qc / qb]
    inside = [float(r) for r in roots if lo <= r <= hi]
    grid_w = np.linspace(lo, hi, 101)
    est = p + q * grid_w
    se = np.sqrt(np.maximum(A + 2 * B * grid_w + C * grid_w**2, 0))
    tc = np.sqrt(t2)
    grid = {"w": grid_w, "effect": est, "low": est - tc * se, "high": est + tc * se}
    sig = np.abs(est) > tc * se
    return inside, grid, sig


# ---------------------------------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------------------------------


def process(
    data: pd.DataFrame,
    x: str,
    y: str,
    *,
    model: int | None = None,
    m=None,
    w: str | None = None,
    z: str | None = None,
    covariates=None,
    center: bool = True,
    boot: int = 5000,
    ci: float = 0.95,
    ci_type: str = "percentile",
    seed: int = 2027,
    probe: str = "percentiles",
    values: dict[str, Any] | None = None,
    hc: str | None = None,
    checks: bool = True,
    context=None,
) -> ProcessReport:
    """Fit a PROCESS model (Hayes, 2022) and explain every effect in plain language.

    Parameters
    ----------
    data : DataFrame
    x, y : str
        The cause (X) and the outcome (Y).
    model : int, optional
        PROCESS model number: 1, 2, 3 (moderation), 4 (simple or parallel mediation), 5, 6 (serial
        mediation), 7, 8, 14, 15, 21, 58, 59 (moderated mediation). By default it is chosen from the roles
        you give: mediators only -> 4, one moderator only -> 1, two moderators -> 2.
    m : str or list of str, optional
        Mediators. For serial mediation (model 6) give them in causal order.
    w, z : str, optional
        Moderators.
    covariates : str or list of str, optional
        Control variables, added to every equation (as PROCESS does).
    center : bool, default True
        Mean-center the variables that form products (X, the moderators, and mediators that are
        multiplied by a moderator) before fitting (Aiken & West, 1991). Effects at moderator values are
        always reported on the original scale. Set False to match PROCESS's default output exactly.
    boot : int, default 5000
        Bootstrap samples for indirect effects (0 skips the bootstrap).
    ci : float, default 0.95
        Confidence level.
    ci_type : {"percentile", "bc"}
        Percentile (PROCESS's default) or bias-corrected bootstrap intervals.
    seed : int, default 2027
        Random seed, so the bootstrap gives the same answer every time.
    probe : {"percentiles", "meansd"}
        Values of a continuous moderator to probe at: the 16th, 50th and 84th percentiles (as PROCESS), or
        the mean and one standard deviation either side. A moderator with two values (0/1) is probed at
        both.
    values : dict, optional
        Your own probe values, for example ``{"age": [25, 40, 55]}``.
    hc : str, optional
        Robust standard errors for the regression coefficients, for example ``"HC3"`` (PROCESS's hc=3).
    checks : bool, default True
        Run the usual regression checks (:func:`plainmetrics.diagnose`) on every equation.
    context : Context, optional
        Your field and variable roles (see :func:`plainmetrics.context`), used to judge effect sizes.

    Returns
    -------
    ProcessReport
        ``print(report)`` explains everything. ``report.effects_frame()`` lists every effect,
        ``report.paths()`` every coefficient, ``report.write_up()`` gives a results paragraph.
    """
    if ci_type not in ("percentile", "bc"):
        raise ValueError("ci_type must be 'percentile' or 'bc' (bias-corrected).")
    if not 0 < ci < 1:
        raise ValueError("ci must be between 0 and 1, for example 0.95.")
    if not isinstance(boot, (int, np.integer)) or boot < 0:
        raise ValueError("boot must be a whole number of bootstrap samples, 0 or more.")
    if 0 < boot < 1000:
        raise ValueError("Use at least 1000 bootstrap samples (5000 is the usual choice), or boot=0 to skip.")
    m_list = _as_list(m)
    if model is None:
        if m_list and not w and not z:
            model = 4
        elif not m_list and w and not z:
            model = 1
        elif not m_list and w and z:
            model = 2
        else:
            raise ValueError(
                "Say which PROCESS model to fit (model=...): with mediators and moderators there are several "
                "choices (7: W changes X->M; 14: W changes M->Y; 58: both). See pm.process docs."
            )
    spec = _spec(int(model), x, y, m_list, w, z, covariates)
    cols = [spec.x, *spec.m, *[v for v in (spec.w, spec.z) if v], *spec.covariates, spec.y]
    df, dropped = _check_data(data, cols, spec.y)
    original = df.copy()
    centered: list[str] = []
    means: dict[str, float] = {}
    if center:
        in_products = {spec.x} if any(spec.mod.values()) else set()
        for k in ("a", "b", "c", "c2"):
            if spec.mod.get(k):
                in_products.add(spec.mod[k])  # type: ignore[arg-type]
        if spec.mod["b"]:
            in_products.update(spec.m)
        for c in [c for c in cols if c in in_products]:
            means[c] = float(df[c].mean())
            df[c] = df[c] - means[c]
            centered.append(c)
    eqs = _design_terms(spec)
    fits = {o: _fit(df, o, terms, hc) for o, terms in eqs.items()}
    probes: dict[str, list[float]] = {}
    for mod_name in dict.fromkeys(v for v in (spec.w, spec.z) if v):
        user = None if values is None else values.get(mod_name)
        probes[mod_name] = _probe_values(original[mod_name], probe, user)
    shift = lambda name, v: v - means.get(name, 0.0)  # noqa: E731
    point = _Coefs({o: dict(f.params) for o, f in fits.items()})
    draws = _boot_coefs(df, eqs, boot, seed) if boot and spec.m else None
    bc = _Coefs(draws) if draws is not None else None
    sd_x = float(original[spec.x].std(ddof=1))
    sd_y = float(original[spec.y].std(ddof=1))
    effects: list[Effect] = []

    def boot_effect(kind, label, fn, at=None, path=(), extra=None) -> Effect:
        est = float(fn(point))
        if bc is None:
            return Effect(
                kind,
                label,
                est,
                float("nan"),
                (float("nan"), float("nan")),
                None,
                dict(at or {}),
                tuple(path),
                "none",
                dict(extra or {}),
            )
        d = np.asarray(fn(bc), dtype=float)
        return Effect(
            kind,
            label,
            est,
            float(np.nanstd(d, ddof=1)),
            _ci(est, d, ci, ci_type),
            None,
            dict(at or {}),
            tuple(path),
            "bootstrap",
            dict(extra or {}),
        )

    jn_list: list[dict[str, Any]] = []
    total_fit = None
    if spec.m:
        _mediation_effects(spec, fits, point, bc, probes, shift, effects, boot_effect, sd_x, sd_y, ci)
        if not any(spec.mod.values()):
            total_fit = _fit(df, spec.y, [spec.x, *spec.covariates], hc)
            est, se = float(total_fit.params[spec.x]), float(total_fit.bse[spec.x])
            lo, hi = total_fit.conf_int(alpha=1 - ci).loc[spec.x]
            effects.append(
                Effect(
                    "total",
                    f"{spec.x} -> {spec.y} (total effect)",
                    est,
                    se,
                    (float(lo), float(hi)),
                    float(total_fit.pvalues[spec.x]),
                    method="t",
                )
            )
    else:
        jn_list = _moderation_effects(spec, fits[spec.y], probes, shift, means, original, effects, ci)
    # Direct-effect J-N for models whose direct path is moderated by a continuous W.
    if spec.m and spec.mod["c"] and len(np.unique(original[spec.mod["c"]])) > 2:
        wname = spec.mod["c"]
        lo, hi = float(original[wname].min()), float(original[wname].max())
        fit_y = fits[spec.y]
        xw = _prod(spec.x, wname)
        roots, grid, sig = _jn(
            fit_y, {spec.x: 1.0, xw: -means.get(wname, 0.0)}, {xw: 1.0}, lo, hi, ci, fit_y.df_resid
        )
        jn_list.append(_jn_record("direct", spec.x, wname, roots, grid, sig, original[wname], ci))

    results: list[Result] = []
    notes: list[str] = []
    if dropped:
        notes.append(f"{dropped} row(s) with missing values were left out.")
    if checks:
        from .diagnose import diagnose

        for outcome, fit in fits.items():
            try:
                rep = diagnose(fit)
            except ValueError as err:
                notes.append(f"Checks for the {outcome} equation were skipped: {err}")
                continue
            for r in rep.results:
                r.details.setdefault("equation", outcome)
            results += rep.results
    roles = {"x": spec.x, "y": spec.y, "m": spec.m, "w": spec.w, "z": spec.z, "covariates": spec.covariates}
    settings = {
        "boot": boot if spec.m else 0,
        "ci": ci,
        "ci_type": ci_type,
        "seed": seed,
        "probe": probe,
        "centered": centered,
        "hc": hc,
        "n": len(df),
        "probes": probes,
    }
    equations = dict(fits)
    if total_fit is not None:
        equations[f"{spec.y} (total effect model)"] = total_fit
    label = MODELS[spec.model]["label"]
    rep = ProcessReport(
        title=label[0],
        results=results,
        notes=notes,
        model=spec.model,
        roles=roles,
        equations=equations,
        effects=effects,
        johnson_neyman=jn_list,
        settings=settings,
        label_msg=M(label[0], label[1]),
    )
    from ._process_text import findings_for

    findings_for(rep, spec, context)
    return rep


def _mediation_effects(spec, fits, point, bc, probes, shift, effects, boot_effect, sd_x, sd_y, ci):
    """Indirect, conditional indirect, direct effects, indices and contrasts for models with mediators."""
    x, y = spec.x, spec.y
    a_mod, b_mod, c_mod = spec.mod["a"], spec.mod["b"], spec.mod["c"]
    chains: list[list[str]] = []
    if spec.serial:
        for r in range(1, len(spec.m) + 1):
            for combo in itertools.combinations(spec.m, r):
                chains.append(list(combo))
    else:
        chains = [[mj] for mj in spec.m]

    def a_path(c, mj, wv):
        out = c(mj, x)
        if a_mod:
            out = out + c(mj, _prod(x, a_mod)) * wv
        return out

    def b_path(c, mj, zv):
        out = c(y, mj)
        if b_mod:
            out = out + c(y, _prod(mj, b_mod)) * zv
        return out

    def chain_effect(chain, wa, wb):
        def fn(c):
            out = a_path(c, chain[0], wa)
            for prev, nxt in zip(chain[:-1], chain[1:], strict=True):
                out = out * c(nxt, prev)
            return out * b_path(c, chain[-1], wb)

        return fn

    def name(chain):
        return " -> ".join([x, *chain, y])

    a_vals = [(v, shift(a_mod, v)) for v in probes[a_mod]] if a_mod else [(None, 0.0)]
    b_vals = [(v, shift(b_mod, v)) for v in probes[b_mod]] if b_mod else [(None, 0.0)]
    moderated = bool(a_mod or b_mod)
    if not moderated:
        for chain in chains:
            fn = chain_effect(chain, 0.0, 0.0)
            e = boot_effect("indirect", name(chain), fn, path=chain)
            e.extra.update(_sobel(spec, fits, chain))
            effects.append(e)
        if len(chains) > 1:
            effects.append(
                boot_effect(
                    "total_indirect",
                    f"{x} -> {y} (total indirect)",
                    lambda c: sum(chain_effect(ch, 0.0, 0.0)(c) for ch in chains),
                )
            )
            for c1, c2 in itertools.combinations(chains, 2):
                f1, f2 = chain_effect(c1, 0.0, 0.0), chain_effect(c2, 0.0, 0.0)
                effects.append(
                    boot_effect(
                        "contrast",
                        f"({name(c1)}) minus ({name(c2)})",
                        lambda c, f1=f1, f2=f2: f1(c) - f2(c),
                        path=tuple(c1 + ["vs"] + c2),
                    )
                )
        for chain in chains:
            fn = chain_effect(chain, 0.0, 0.0)
            effects.append(
                boot_effect(
                    "standardized_indirect",
                    f"{name(chain)} (completely standardized)",
                    lambda c, fn=fn: fn(c) * sd_x / sd_y,
                    path=chain,
                )
            )
            effects.append(
                boot_effect(
                    "partially_standardized_indirect",
                    f"{name(chain)} (partially standardized)",
                    lambda c, fn=fn: fn(c) / sd_y,
                    path=chain,
                )
            )
    else:
        for chain in chains:
            for (wa_o, wa), (wb_o, wb) in itertools.product(a_vals, b_vals):
                at = {}
                if a_mod:
                    at[a_mod] = wa_o
                if b_mod:
                    at[b_mod] = wb_o
                if a_mod and b_mod and a_mod == b_mod and wa_o != wb_o:
                    continue  # the same moderator takes one value at a time
                lab = name(chain) + " at " + ", ".join(f"{k} = {format_number(v)}" for k, v in at.items())
                effects.append(
                    boot_effect("conditional_indirect", lab, chain_effect(chain, wa, wb), at=at, path=chain)
                )
            # Index of moderated mediation (Hayes, 2015): the indirect effect is linear in one moderator.
            if (a_mod and not b_mod) or (b_mod and not a_mod) or (a_mod and b_mod and a_mod != b_mod):
                for which, mod_name in (("a", a_mod), ("b", b_mod)):
                    if not mod_name:
                        continue
                    other = b_mod if which == "a" else a_mod
                    other_vals = (b_vals if which == "a" else a_vals) if other else [(None, 0.0)]
                    for ov_o, ov in other_vals:

                        def fn(c, chain=chain, which=which, mod_name=mod_name, ov=ov):
                            out = c(chain[0], _prod(x, mod_name)) if which == "a" else a_path(c, chain[0], ov)
                            for prev, nxt in zip(chain[:-1], chain[1:], strict=True):
                                out = out * c(nxt, prev)
                            if which == "a":
                                return out * b_path(c, chain[-1], ov)
                            return out * c(y, _prod(chain[-1], mod_name))

                        lab = f"index of moderated mediation by {mod_name} ({name(chain)})"
                        at = {} if other is None else {other: ov_o}
                        if other is not None:
                            lab += f" at {other} = {format_number(ov_o)}"
                        effects.append(
                            boot_effect("index", lab, fn, at=at, path=chain, extra={"moderator": mod_name})
                        )
            # Contrast between the highest and lowest probe value of each moderator.
            for mod_name in dict.fromkeys(v for v in (a_mod, b_mod) if v):
                vals = probes[mod_name]
                if len(vals) < 2:
                    continue
                hi_o, lo_o = vals[-1], vals[0]

                def at_val(v_o, mod_name=mod_name):
                    wa = (
                        shift(a_mod, v_o)
                        if a_mod == mod_name
                        else (shift(a_mod, probes[a_mod][len(probes[a_mod]) // 2]) if a_mod else 0.0)
                    )
                    wb = (
                        shift(b_mod, v_o)
                        if b_mod == mod_name
                        else (shift(b_mod, probes[b_mod][len(probes[b_mod]) // 2]) if b_mod else 0.0)
                    )
                    return wa, wb

                (wa1, wb1), (wa0, wb0) = at_val(hi_o), at_val(lo_o)
                f1, f0 = chain_effect(chain, wa1, wb1), chain_effect(chain, wa0, wb0)
                lab = f"{name(chain)}: {mod_name} = {format_number(hi_o)} minus {mod_name} = {format_number(lo_o)}"
                effects.append(
                    boot_effect(
                        "contrast",
                        lab,
                        lambda c, f1=f1, f0=f0: f1(c) - f0(c),
                        at={mod_name: hi_o},
                        path=chain,
                        extra={"moderator": mod_name, "low": lo_o, "high": hi_o},
                    )
                )
    # Direct effect of X (conditional when the direct path is moderated): t-based, as PROCESS.
    fit_y = fits[y]
    if c_mod:
        for v in probes[c_mod]:
            est, se = _linear_combo(fit_y, {x: 1.0, _prod(x, c_mod): shift(c_mod, v)})
            effects.append(
                _t_effect(
                    "conditional_direct",
                    f"{x} -> {y} (direct) at {c_mod} = {format_number(v)}",
                    est,
                    se,
                    fit_y.df_resid,
                    ci,
                    at={c_mod: v},
                )
            )
    else:
        est, se = float(fit_y.params[x]), float(fit_y.bse[x])
        effects.append(_t_effect("direct", f"{x} -> {y} (direct effect)", est, se, fit_y.df_resid, ci))


def _t_effect(kind, label, est, se, df_resid, ci, at=None) -> Effect:
    t = est / se if se > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(t), df_resid)) if se > 0 else float("nan")
    crit = stats.t.ppf(1 - (1 - ci) / 2, df_resid)
    return Effect(
        kind,
        label,
        float(est),
        float(se),
        (float(est - crit * se), float(est + crit * se)),
        p,
        dict(at or {}),
        method="t",
        extra={"t": t},
    )


def _sobel(spec, fits, chain) -> dict[str, float]:
    """Sobel (first-order delta method) test of an unmoderated indirect effect.

    For one mediator this is z = ab / sqrt(b^2 se_a^2 + a^2 se_b^2) (Sobel, 1982). For a serial chain the
    same delta method is used, with the covariances within each equation.
    """
    pieces = (
        [(chain[0], spec.x)]
        + [(nxt, prev) for prev, nxt in zip(chain[:-1], chain[1:], strict=True)]
        + [(spec.y, chain[-1])]
    )
    vals = np.array([fits[eq].params[t] for eq, t in pieces])
    est = float(np.prod(vals))
    grad = np.array([np.prod(np.delete(vals, i)) for i in range(len(vals))])
    var = 0.0
    for i, (eq_i, t_i) in enumerate(pieces):
        for j, (eq_j, t_j) in enumerate(pieces):
            if eq_i == eq_j:
                var += grad[i] * grad[j] * float(fits[eq_i].cov_params().loc[t_i, t_j])
    se = float(np.sqrt(max(var, 0.0)))
    zv = est / se if se > 0 else float("nan")
    return {
        "sobel_se": se,
        "sobel_z": zv,
        "sobel_p": float(2 * stats.norm.sf(abs(zv))) if se > 0 else float("nan"),
    }


def _moderation_effects(spec, fit, probes, shift, means, original, effects, ci) -> list[dict[str, Any]]:
    x = spec.x
    w, z = spec.mod["c"], spec.mod.get("c2")
    xw = _prod(x, w)
    xz = _prod(x, z) if z else None
    xwz = _prod(xw, z) if spec.three_way else None
    # Each tested product term: its coefficient (with the chosen standard errors) and its unique share of R2
    # (the drop in R2 when only that term is left out, from ordinary fits).
    tested = [t for t in (xwz,) if t] if spec.three_way else [t for t in (xw, xz) if t]
    exog = pd.DataFrame(fit.model.exog, columns=fit.params.index)
    full_r2 = float(sm.OLS(fit.model.endog, exog).fit().rsquared)
    for t in tested:
        reduced = sm.OLS(fit.model.endog, exog.drop(columns=[t])).fit()
        r2_change = full_r2 - float(reduced.rsquared)
        f2 = r2_change / (1 - full_r2) if full_r2 < 1 else float("nan")
        est, se = float(fit.params[t]), float(fit.bse[t])
        e = _t_effect("interaction", t.replace("*", " x "), est, se, fit.df_resid, ci)
        e.p_value = float(fit.pvalues[t])
        e.extra.update({"r2_change": r2_change, "f": float(fit.tvalues[t]) ** 2, "f2": f2, "term": t})
        effects.append(e)
    jn: list[dict[str, Any]] = []
    z_vals = probes[z] if z else [None]
    for zv in z_vals:
        if spec.three_way and zv is not None:
            est, se = _linear_combo(fit, {xw: 1.0, xwz: shift(z, zv)})  # type: ignore[dict-item]
            effects.append(
                _t_effect(
                    "conditional_interaction",
                    f"{x} x {w} when {z} = {format_number(zv)}",
                    est,
                    se,
                    fit.df_resid,
                    ci,
                    at={z: zv},
                )
            )
        for wv in probes[w]:
            weights = {x: 1.0, xw: shift(w, wv)}
            at = {w: wv}
            if z and zv is not None:
                weights[xz] = shift(z, zv)
                at[z] = zv
                if spec.three_way:
                    weights[_prod(w, z)] = 0.0
                    weights[xwz] = shift(w, wv) * shift(z, zv)
            est, se = _linear_combo(fit, weights)
            lab = f"effect of {x} at " + ", ".join(f"{k} = {format_number(v)}" for k, v in at.items())
            effects.append(_t_effect("conditional_effect", lab, est, se, fit.df_resid, ci, at=at))
        if len(np.unique(original[w])) > 2:
            lo, hi = float(original[w].min()), float(original[w].max())
            mw = means.get(w, 0.0)
            base = {x: 1.0, xw: -mw}
            slope = {xw: 1.0}
            if z and zv is not None:
                base[xz] = shift(z, zv)
                if spec.three_way:
                    base[xwz] = -mw * shift(z, zv)
                    slope[xwz] = shift(z, zv)  # type: ignore[index]
            roots, grid, sig = _jn(fit, base, slope, lo, hi, ci, fit.df_resid)
            rec = _jn_record("effect", x, w, roots, grid, sig, original[w], ci)
            if z and zv is not None:
                rec["at"] = {z: zv}
            jn.append(rec)
    return jn


def _jn_record(kind, x, w, roots, grid, sig, wseries, ci) -> dict[str, Any]:
    wvals = wseries.to_numpy()
    if roots:
        bounds = roots
        shares = [float(np.mean(wvals < b)) for b in bounds]
        msg = M(
            "Johnson-Neyman: the {k} of {x} changes from significant to not (or back) where {w} = {b}. "
            "{share} of the sample has {w} below the first of these values.",
            "Johnson-Neyman: {k_id} {x} berubah dari signifikan menjadi tidak (atau sebaliknya) pada {w} = {b}. "
            "{share} sampel memiliki {w} di bawah nilai pertama.",
            k="direct effect" if kind == "direct" else "effect",
            k_id="pengaruh langsung" if kind == "direct" else "pengaruh",
            x=x,
            w=w,
            b=and_list([format_number(b) for b in bounds]),
            share=f"{shares[0] * 100:.1f}%",
        )
    else:
        all_sig = bool(sig.all())
        msg = (
            M(
                "Johnson-Neyman: the {k} of {x} is significant across the whole observed range of {w}.",
                "Johnson-Neyman: {k_id} {x} signifikan di seluruh rentang {w} yang teramati.",
                k="direct effect" if kind == "direct" else "effect",
                k_id="pengaruh langsung" if kind == "direct" else "pengaruh",
                x=x,
                w=w,
            )
            if all_sig
            else M(
                "Johnson-Neyman: there is no value of {w} in the observed range where the {k} of {x} is significant."
                if not sig.any()
                else "Johnson-Neyman: the {k} of {x} is significant in part of the range of {w}.",
                "Johnson-Neyman: tidak ada nilai {w} dalam rentang teramati yang membuat {k_id} {x} signifikan."
                if not sig.any()
                else "Johnson-Neyman: {k_id} {x} signifikan di sebagian rentang {w}.",
                k="direct effect" if kind == "direct" else "effect",
                k_id="pengaruh langsung" if kind == "direct" else "pengaruh",
                x=x,
                w=w,
            )
        )
        bounds = []
    return {
        "kind": kind,
        "moderator": w,
        "bounds": bounds,
        "significant_share": float(np.mean(sig)),
        "grid": grid,
        "msg": msg,
        "level": ci,
    }


# ---------------------------------------------------------------------------------------------------
# Friendly entry points
# ---------------------------------------------------------------------------------------------------


def mediation(data, x: str, m, y: str, *, serial: bool = False, covariates=None, **kwargs) -> ProcessReport:
    """Does X affect Y through one or more mediators?

    One mediator, or several working side by side (parallel, PROCESS model 4), or in a chain
    (``serial=True``, model 6: X -> M1 -> M2 -> Y). Other options as in :func:`process`.

    Examples
    --------
    >>> rep = pm.mediation(df, x="training", m="skill", y="performance")  # doctest: +SKIP
    >>> print(rep)  # doctest: +SKIP
    """
    return process(data, x, y, model=6 if serial else 4, m=m, covariates=covariates, **kwargs)


def moderation(
    data, x: str, w: str, y: str, *, z: str | None = None, three_way: bool = False, covariates=None, **kwargs
) -> ProcessReport:
    """Does the effect of X on Y depend on a moderator W (and Z)?

    One moderator (PROCESS model 1), two moderators each changing the X effect (``z=``, model 2), or a
    three-way interaction where Z changes how W changes the X effect (``z=``, ``three_way=True``, model 3).
    Other options as in :func:`process`.
    """
    if three_way and not z:
        raise ValueError("A three-way interaction needs a second moderator: z=...")
    model = 3 if three_way else (2 if z else 1)
    return process(data, x, y, model=model, w=w, z=z, covariates=covariates, **kwargs)


_STAGES = {"a": 7, "ac": 8, "b": 14, "bc": 15, "ab": 58, "abc": 59, "c": 5}


def moderated_mediation(
    data, x: str, m, y: str, w: str, *, stage: str = "a", z: str | None = None, covariates=None, **kwargs
) -> ProcessReport:
    """Does the indirect effect of X on Y through M depend on a moderator W?

    Parameters
    ----------
    stage : str, default "a"
        Which paths W changes: "a" (X -> M, first stage, model 7), "b" (M -> Y, second stage, model 14),
        "ab" (both stages, model 58), and with the direct path too: "ac" (model 8), "bc" (model 15),
        "abc" (model 59). "c" alone (model 5) moderates only the direct effect.
    z : str, optional
        A second moderator for the second stage: W changes X -> M and Z changes M -> Y (model 21).

    The report gives the indirect effect at low, middle and high values of W, the index of moderated
    mediation (Hayes, 2015) when the indirect effect changes in a straight line with W, and the
    difference between the indirect effects at high and low W.
    """
    if z is not None:
        if stage not in ("a", "ab"):
            raise ValueError(
                "With z=, W changes the first stage and Z the second (model 21); leave stage='a'."
            )
        return process(data, x, y, model=21, m=m, w=w, z=z, covariates=covariates, **kwargs)
    key = "".join(sorted(stage.lower()))
    if key not in _STAGES:
        raise ValueError(f"stage must be one of {sorted(_STAGES)}; got {stage!r}.")
    return process(data, x, y, model=_STAGES[key], m=m, w=w, covariates=covariates, **kwargs)


def mediated_moderation(data, x: str, w: str, m, y: str, *, covariates=None, **kwargs) -> ProcessReport:
    """Does the X-by-W interaction on Y work through a mediator M? (Muller, Judd & Yzerbyt, 2005)

    Fits PROCESS model 8: M depends on X, W and X*W; Y depends on X, W, X*W and M. The interaction
    on Y then splits into a part through M (the index of moderated mediation, a3 * b, Hayes, 2015)
    and a direct part. The total interaction from a model without M is reported too, and
    total = indirect + direct holds exactly.
    """
    rep = process(data, x, y, model=8, m=m, w=w, covariates=covariates, **kwargs)
    spec = _spec(8, x, y, _as_list(m), w, None, covariates)
    cols = [spec.x, *spec.m, w, *spec.covariates, spec.y]
    df, _ = _check_data(data, cols, spec.y)
    centered = rep.settings.get("centered", [])
    for c in centered:
        df[c] = df[c] - df[c].mean()
    xw = _prod(spec.x, w)
    total_fit = _fit(df, spec.y, [spec.x, w, xw, *spec.covariates], rep.settings.get("hc"))
    est, se = float(total_fit.params[xw]), float(total_fit.bse[xw])
    total = _t_effect(
        "total_interaction",
        f"{spec.x} x {w} on {spec.y} (total, without the mediators)",
        est,
        se,
        total_fit.df_resid,
        rep.settings["ci"],
    )
    total.p_value = float(total_fit.pvalues[xw])
    fit_y = rep.equations[spec.y]
    direct = _t_effect(
        "direct_interaction",
        f"{spec.x} x {w} on {spec.y} (direct, with the mediators)",
        float(fit_y.params[xw]),
        float(fit_y.bse[xw]),
        fit_y.df_resid,
        rep.settings["ci"],
    )
    direct.p_value = float(fit_y.pvalues[xw])
    rep.effects += [total, direct]
    rep.equations[f"{spec.y} (total interaction model)"] = total_fit
    rep.model = 8
    rep.title = "Mediated moderation"
    rep.label_msg = M("Mediated moderation", "Moderasi yang dimediasi")
    from ._process_text import mediated_moderation_findings

    mediated_moderation_findings(rep, spec)
    return rep
