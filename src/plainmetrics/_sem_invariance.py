"""Measurement invariance across groups (configural, metric, scalar, strict), as lavaan.

Each level adds equality constraints across groups to the one before (lavaan's ``group.equal``):

- configural: the same model in every group, all parameters free;
- metric (weak): equal loadings;
- scalar (strong): equal loadings and intercepts (latent means free in all groups but the first);
- strict: equal loadings, intercepts and residual variances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import _config
from . import _sem_engine as E
from . import _sem_groups as MG
from ._advice_core import CITE, SOURCES
from ._methods_core import BiResult, MethodReport, Section, bi_result
from ._result import format_number, format_p, p_phrase
from ._sem_syntax import parse

Text = tuple[str, str]

LEVELS: dict[str, tuple[str, ...]] = {
    "configural": (),
    "metric": ("loadings",),
    "scalar": ("loadings", "intercepts"),
    "strict": ("loadings", "intercepts", "residuals"),
}
LEVEL_NAMES: dict[str, Text] = {
    "configural": ("configural (same model)", "konfigural (model sama)"),
    "metric": ("metric (equal loadings)", "metrik (loading sama)"),
    "scalar": ("scalar (equal loadings and intercepts)", "skalar (loading dan intersep sama)"),
    "strict": ("strict (also equal residual variances)", "ketat (varians residual juga sama)"),
}
DCFI, DRMSEA = -0.010, 0.015  # Cheung & Rensvold (2002); Chen (2007)

_SOURCES = {
    "cheung_rensvold2002": (
        "Cheung, G. W., & Rensvold, R. B. (2002). Evaluating goodness-of-fit indexes for testing measurement "
        "invariance. Structural Equation Modeling, 9(2), 233-255."
    ),
    "chen2007": (
        "Chen, F. F. (2007). Sensitivity of goodness of fit indexes to lack of measurement invariance. Structural "
        "Equation Modeling, 14(3), 464-504."
    ),
    "putnick2016": (
        "Putnick, D. L., & Bornstein, M. H. (2016). Measurement invariance conventions and reporting: The state of "
        "the art and future directions for psychological research. Developmental Review, 41, 71-90."
    ),
    "byrne1989": (
        "Byrne, B. M., Shavelson, R. J., & Muthen, B. (1989). Testing for the equivalence of factor covariance and "
        "mean structures: The issue of partial measurement invariance. Psychological Bulletin, 105(3), 456-466."
    ),
}
_CITES = {
    "cheung_rensvold2002": "Cheung & Rensvold, 2002",
    "chen2007": "Chen, 2007",
    "putnick2016": "Putnick & Bornstein, 2016",
    "byrne1989": "Byrne et al., 1989",
}
for _k, _v in _SOURCES.items():
    SOURCES.setdefault(_k, _v)
    CITE.setdefault(_k, _CITES[_k])

KEYS = ["sem_inv_configural", "sem_inv_metric", "sem_inv_scalar", "sem_inv_strict"]


def f3(x: float | None) -> str:
    return format_number(x, 3)


@dataclass
class InvarianceResult:
    """Measurement invariance of a model across groups.

    Attributes
    ----------
    model, group : str
        The model text and the grouping column.
    groups : list of str
        Group labels in the order they first appear in the data (the first is the reference group).
    nobs : dict
        Rows used per group.
    fits : DataFrame
        One row per level: ``npar``, ``chisq``, ``df``, ``pvalue``, ``cfi``, ``tli``, ``rmsea``,
        ``rmsea.ci.lower``, ``rmsea.ci.upper``, ``rmsea.pvalue``, ``srmr``, ``aic``, ``bic``,
        ``baseline.chisq``, ``baseline.df``, ``logl``, ``unrestricted.logl``, as lavaan's
        ``fitMeasures()`` for a multi-group model.
    comparisons : DataFrame
        Each level against the one before: ``chisq diff``, ``df diff``, ``pvalue`` (as
        ``anova()``), ``delta cfi``, ``delta rmsea``, ``delta srmr`` and ``holds`` (True, False, or
        None when the chi-square and the change in fit disagree).
    parameters : dict of DataFrame
        Per level, every parameter by group (``group``, ``lhs``, ``op``, ``rhs``, ``est``, ``se``,
        ``z``, ``pvalue``, ``ci.lower``, ``ci.upper``), as ``parameterEstimates()``.
    latent_means : DataFrame or None
        From the scalar level: the latent means of each group against the reference group (fixed
        0), with SE, z, p and confidence interval. Meaningful only when scalar invariance holds.
    """

    model: str
    group: str
    groups: list[str]
    nobs: dict[str, int]
    levels: list[str]
    fits: pd.DataFrame
    comparisons: pd.DataFrame
    parameters: dict[str, pd.DataFrame]
    latent_means: pd.DataFrame | None
    partial: tuple[str, ...] = ()
    level: float = 0.95
    converged: dict[str, bool] = field(default_factory=dict)
    #: For each level that does not hold: the one parameter whose release lowers the chi-square most
    #: (as a likelihood-ratio search over the equal parameters), and that drop in chi-square.
    partial_suggestions: dict[str, tuple[str, float]] = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        """``fits``, ``comparisons``, ``latent_means`` or a level name (its parameters)."""
        tabs: dict[str, pd.DataFrame] = {"fits": self.fits, "comparisons": self.comparisons}
        if self.latent_means is not None:
            tabs["latent_means"] = self.latent_means
        tabs.update(self.parameters)
        if name not in tabs:
            raise KeyError(f"No table called {name!r}. Tables: {', '.join(tabs)}.")
        return tabs[name]

    # -- reading -----------------------------------------------------------------------------------
    def _pm_report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        results = build_checks(self, alpha) if checks else []
        return MethodReport(
            title="Checks for measurement invariance",
            title_id="Pemeriksaan invariansi pengukuran",
            results=results,
            notes=[],
            method=("Measurement invariance (multi-group CFA)", "Invariansi pengukuran (CFA multi-kelompok)"),
            about=(
                "Before you compare groups (for example men and women) on a construct, check that the "
                "questionnaire measures the construct the same way in every group. Each level adds equal "
                "parameters across groups; if the fit does not get clearly worse, that level of invariance holds.",
                "Sebelum membandingkan kelompok (misalnya laki-laki dan perempuan) pada suatu konstruk, pastikan "
                "kuesioner mengukur konstruk itu dengan cara yang sama di setiap kelompok. Setiap tingkat "
                "menambahkan parameter yang disamakan antarkelompok; bila kecocokan tidak jelas memburuk, tingkat "
                "invariansi itu terpenuhi.",
            ),
            sections=build_sections(self),
            tables={"fits": self.fits, "comparisons": self.comparisons}
            | ({"latent_means": self.latent_means} if self.latent_means is not None else {}),
            fitted=self,
        )

    def report(self, alpha: float = 0.05, checks: bool = True) -> MethodReport:
        """The reading as a :class:`~plainmetrics.MethodReport`."""
        return self._pm_report(alpha, checks)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The reading and every check, in English or Bahasa Indonesia."""
        return self._pm_report().explain(level, language)

    def summary(self, language: str | None = None) -> str:
        """The reading with one line per check."""
        return self._pm_report().summary(language)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        """The explanation as Markdown."""
        return self._pm_report().to_markdown(level, language)

    def _repr_html_(self) -> str:
        return self._pm_report()._repr_html_()

    def __str__(self) -> str:
        return self.explain()

    def write_up(self, language: str | None = None) -> str:
        """A results paragraph you can adapt (English or Indonesian)."""
        language = _config.check_language(language or _config.language)
        f = self.fits
        groups = ", ".join(f"{g} (n = {n})" for g, n in self.nobs.items())
        held = [lv for lv in self.comparisons.index if self.comparisons.loc[lv, "holds"] is True]
        top = self.levels[0]
        for lv in self.levels[1:]:
            if lv in held:
                top = lv
            else:
                break
        if language == "id":
            parts = [
                f"Invariansi pengukuran antar kelompok {self.group} ({groups}) diuji dengan CFA multi-kelompok "
                "(maximum likelihood, setara dengan lavaan)."
            ]
            for lv in self.levels:
                parts.append(
                    f"Model {LEVEL_NAMES[lv][1]}: chi-square = {format_number(f.loc[lv, 'chisq'], 2)} (df = "
                    f"{int(f.loc[lv, 'df'])}), CFI = {f3(f.loc[lv, 'cfi'])}, RMSEA = {f3(f.loc[lv, 'rmsea'])}, "
                    f"SRMR = {f3(f.loc[lv, 'srmr'])}."
                )
            parts.append(
                f"Dengan kriteria perubahan CFI tidak lebih dari 0,01 (Cheung & Rensvold, 2002) dan perubahan RMSEA "
                f"tidak lebih dari 0,015 (Chen, 2007), invariansi tertinggi yang terpenuhi adalah tingkat "
                f"{LEVEL_NAMES[top][1]}."
            )
            return " ".join(parts)
        parts = [
            f"Measurement invariance across {self.group} groups ({groups}) was tested with multi-group CFA "
            "(maximum likelihood, reproducing lavaan)."
        ]
        for lv in self.levels:
            parts.append(
                f"The {LEVEL_NAMES[lv][0]} level gave chi-square = {format_number(f.loc[lv, 'chisq'], 2)} (df = "
                f"{int(f.loc[lv, 'df'])}), CFI = {f3(f.loc[lv, 'cfi'])}, RMSEA = {f3(f.loc[lv, 'rmsea'])} and "
                f"SRMR = {f3(f.loc[lv, 'srmr'])}."
            )
        parts.append(
            "Using a drop in CFI of no more than 0.01 (Cheung & Rensvold, 2002) and a rise in RMSEA of no more than "
            f"0.015 (Chen, 2007), the highest level of invariance supported was {LEVEL_NAMES[top][0]}."
        )
        return " ".join(parts)


def measurement_invariance(
    model: str,
    data: pd.DataFrame,
    group: str,
    *,
    levels: tuple[str, ...] | list[str] = ("configural", "metric", "scalar", "strict"),
    partial: tuple[str, ...] | list[str] = (),
    level: float = 0.95,
) -> InvarianceResult:
    """Test measurement invariance across groups, as lavaan's ``cfa(..., group =, group.equal =)``."""
    from .sem import _check_level, _model_data

    level = _check_level(level)
    if not isinstance(model, str):
        raise TypeError("model must be a string in lavaan syntax, for example 'visual =~ x1 + x2 + x3'.")
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}.")
    if group not in data.columns:
        raise KeyError(
            f"The data has no column {group!r} for the groups. Columns: {', '.join(map(str, data.columns))}."
        )
    levels = list(levels)
    bad = [lv for lv in levels if lv not in LEVELS]
    if bad or not levels:
        raise ValueError(f"levels must be taken from {list(LEVELS)}; got {levels}.")
    order = [lv for lv in LEVELS if lv in levels]
    parsed = parse(model)
    spec = E.build_spec(
        parsed, [str(c) for c in data.columns], std_lv=False, orthogonal=False, auto_cov_y=True
    )
    if isinstance(partial, str):
        partial = [partial]
    partial = tuple("".join(str(x).split()) for x in partial)
    known = {f"{par.lhs}{par.op}{par.rhs}" for par in spec.params} | {f"{v}~1" for v in spec.observed}
    unknown = [x for x in partial if x not in known]
    if unknown:
        raise ValueError(
            f"partial names parameters that are not in the model: {', '.join(unknown)}. Write them as lavaan's "
            "group.partial, for example 'visual =~ x2' (a loading), 'x3 ~ 1' (an intercept) or 'x3 ~~ x3' (a "
            "residual variance)."
        )
    if spec.ov_x:
        raise ValueError(
            f"Observed predictors that only appear on the right of ~ ({', '.join(spec.ov_x)}) are not supported in "
            "the multi-group model. Test invariance of the measurement model (the =~ lines) first."
        )
    if spec.definitions:
        raise ValueError(
            "Defined parameters (:=) are not used in invariance testing; remove them from the model."
        )
    sub = data.loc[data[group].notna()].reset_index(drop=True)
    used, _ = _model_data(sub, spec.observed, "listwise")
    labels = list(dict.fromkeys(sub.loc[used.index, group].tolist()))
    if len(labels) < 2:
        raise ValueError(f"The column {group!r} has fewer than two groups after dropping missing values.")
    covs, means, ns = [], [], []
    p = len(spec.observed)
    for g in labels:
        x = used.loc[sub.loc[used.index, group] == g].to_numpy(dtype=float)
        if len(x) <= p:
            raise ValueError(
                f"Group {g!r} has only {len(x)} complete rows for {p} variables; each group needs more rows than "
                "variables (and ideally 100 or more)."
            )
        cov = np.cov(x.T, ddof=0)
        if np.linalg.matrix_rank(cov) < p:
            raise ValueError(
                f"The covariance matrix of group {g!r} is singular (a constant or duplicate item)."
            )
        covs.append(cov)
        means.append(x.mean(axis=0))
        ns.append(len(x))
    zc = stats.norm.ppf(0.5 + level / 2)
    fit_rows: dict[str, dict[str, float]] = {}
    params: dict[str, pd.DataFrame] = {}
    converged: dict[str, bool] = {}
    latent_means = None
    for lv in order:
        mg = MG.MultiGroupModel(spec, covs, means, ns, LEVELS[lv], tuple(partial))
        fit = MG.fit_groups(mg, MG.start_values(mg))
        converged[lv] = fit.converged
        fit_rows[lv] = MG.multigroup_fit_measures(mg, fit)
        se_all = np.sqrt(np.clip(np.diag(fit.vcov), 0, None))
        rows = []
        for g in range(mg.G):
            for (_mat, _r, _c, free, value), (lhs, op, rhs, _kind) in zip(
                mg.entries[g], mg.rows[g], strict=True
            ):
                est = fit.theta[free] if free >= 0 else value
                se = se_all[free] if free >= 0 else 0.0
                z = est / se if free >= 0 and se > 0 else np.nan
                rows.append(
                    {
                        "group": labels[g],
                        "lhs": lhs,
                        "op": op,
                        "rhs": rhs,
                        "free": free >= 0,
                        "est": float(est),
                        "se": float(se),
                        "z": float(z),
                        "pvalue": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
                        "ci.lower": float(est - zc * se),
                        "ci.upper": float(est + zc * se),
                    }
                )
        params[lv] = pd.DataFrame(rows)
        if lv == "scalar" and spec.latent:
            tab = params[lv]
            latent_means = (
                tab[(tab["op"] == "~1") & tab["lhs"].isin(spec.latent) & tab["free"]]
                .drop(columns=["op", "rhs", "free"])
                .rename(columns={"lhs": "factor"})
                .reset_index(drop=True)
            )
    fits = pd.DataFrame(fit_rows).T[
        [
            "npar",
            "chisq",
            "df",
            "pvalue",
            "cfi",
            "tli",
            "rmsea",
            "rmsea.ci.lower",
            "rmsea.ci.upper",
            "rmsea.pvalue",
            "srmr",
            "aic",
            "bic",
            "baseline.chisq",
            "baseline.df",
            "logl",
            "unrestricted.logl",
        ]
    ]
    comp_rows = {}
    for prev, cur in zip(order, order[1:], strict=False):
        a, b = fits.loc[prev], fits.loc[cur]
        diff = float(b["chisq"] - a["chisq"])
        ddf = int(b["df"] - a["df"])
        pval = float(stats.chi2.sf(diff, ddf)) if ddf > 0 else np.nan
        dcfi = float(b["cfi"] - a["cfi"])
        drmsea = float(b["rmsea"] - a["rmsea"])
        worse_fit = dcfi < DCFI or drmsea > DRMSEA
        sig = bool(np.isfinite(pval) and pval < 0.05)
        holds: bool | None = False if worse_fit else (None if sig else True)
        comp_rows[cur] = {
            "against": prev,
            "chisq diff": diff,
            "df diff": ddf,
            "pvalue": pval,
            "delta cfi": dcfi,
            "delta rmsea": drmsea,
            "delta srmr": float(b["srmr"] - a["srmr"]),
            "holds": holds,
        }
    comparisons = (
        pd.DataFrame.from_dict(comp_rows, orient="index")
        if comp_rows
        else pd.DataFrame(
            columns=[
                "against",
                "chisq diff",
                "df diff",
                "pvalue",
                "delta cfi",
                "delta rmsea",
                "delta srmr",
                "holds",
            ]
        )
    )
    suggestions: dict[str, tuple[str, float]] = {}
    for lv in comparisons.index:
        if comparisons.loc[lv, "holds"] is False:
            best = _best_release(spec, covs, means, ns, lv, tuple(partial), float(fits.loc[lv, "chisq"]))
            if best is not None:
                suggestions[str(lv)] = best
    return InvarianceResult(
        model=model,
        group=str(group),
        groups=[str(g) for g in labels],
        nobs={str(g): int(n) for g, n in zip(labels, ns, strict=True)},
        levels=order,
        fits=fits.astype(float),
        comparisons=comparisons,
        parameters=params,
        latent_means=latent_means,
        partial=tuple(partial),
        level=level,
        converged=converged,
        partial_suggestions=suggestions,
    )


def _best_release(
    spec: Any,
    covs: list[np.ndarray],
    means: list[np.ndarray],
    ns: list[int],
    level: str,
    partial: tuple[str, ...],
    chisq: float,
) -> tuple[str, float] | None:
    """Refit the level with each newly constrained parameter freed in turn; return the largest chi-square drop."""
    kind = LEVELS[level][-1]
    if kind == "loadings":
        cands = [f"{p.lhs}=~{p.rhs}" for p in spec.params if p.op == "=~" and p.free >= 0 and not p.label]
    elif kind == "intercepts":
        cands = [f"{v}~1" for v in spec.observed]
    else:
        cands = [
            f"{v}~~{v}"
            for v in spec.observed
            if any(p.op == "~~" and p.lhs == p.rhs == v for p in spec.params)
        ]
    best: tuple[str, float] | None = None
    for cand in cands:
        if cand in partial:
            continue
        mg = MG.MultiGroupModel(spec, covs, means, ns, LEVELS[level], (*partial, cand))
        fit = MG.fit_groups(mg, MG.start_values(mg))
        if not fit.converged:
            continue
        drop = chisq - float(MG.multigroup_fit_measures(mg, fit)["chisq"])
        if best is None or drop > best[1]:
            best = (cand, drop)
    if best is None:
        return None
    name = best[0]
    pretty = (
        name.replace("=~", " =~ ").replace("~~", " ~~ ") if "~1" not in name else name.replace("~1", " ~ 1")
    )
    return pretty, best[1]


# ---------------------------------------------------------------------------------------------------
# Checks and sections
# ---------------------------------------------------------------------------------------------------


def build_checks(res: InvarianceResult, alpha: float = 0.05) -> list[Any]:
    out: list[BiResult] = []
    f = res.fits
    if "configural" in f.index:
        c = f.loc["configural"]
        good = c["cfi"] >= 0.95 and c["rmsea"] <= 0.06 and c["srmr"] <= 0.08
        poor = c["cfi"] < 0.90 or c["rmsea"] >= 0.10
        problem: bool | None = True if poor else (False if good else None)
        out.append(
            bi_result(
                key="sem_inv_configural",
                outcome="poor" if poor else ("good" if good else "acceptable"),
                test=(
                    "Configural invariance (same model in every group)",
                    "Invariansi konfigural (model sama di tiap kelompok)",
                ),
                checks=(
                    "Does the same factor structure fit in every group? This is the baseline for the other levels.",
                    "Apakah struktur faktor yang sama cocok di setiap kelompok? Ini menjadi dasar bagi tingkat lainnya.",
                ),
                verdict=(
                    f"CFI = {f3(c['cfi'])}, TLI = {f3(c['tli'])}, RMSEA = {f3(c['rmsea'])}, SRMR = {f3(c['srmr'])} "
                    f"(chi-square = {format_number(c['chisq'], 2)}, df = {int(c['df'])}).",
                    f"CFI = {f3(c['cfi'])}, TLI = {f3(c['tli'])}, RMSEA = {f3(c['rmsea'])}, SRMR = {f3(c['srmr'])} "
                    f"(chi-square = {format_number(c['chisq'], 2)}, df = {int(c['df'])}).",
                ),
                meaning=(
                    "The model fits poorly even with every parameter free, so the groups may not share one structure "
                    "and the stricter levels cannot be interpreted (Putnick & Bornstein, 2016)."
                    if poor
                    else "The structure is similar enough across groups to test the stricter levels (Putnick & "
                    "Bornstein, 2016).",
                    "Model kurang cocok meskipun semua parameter bebas, jadi kelompok-kelompok mungkin tidak berbagi "
                    "satu struktur dan tingkat yang lebih ketat tidak dapat ditafsirkan (Putnick & Bornstein, 2016)."
                    if poor
                    else "Strukturnya cukup mirip antarkelompok untuk menguji tingkat yang lebih ketat (Putnick & "
                    "Bornstein, 2016).",
                ),
                next_step=(
                    "Improve the single-group model first (pm.cfa on each group), then test invariance again."
                    if poor
                    else "Read the metric and scalar comparisons.",
                    "Perbaiki dulu model satu kelompok (pm.cfa pada tiap kelompok), lalu uji invariansi lagi."
                    if poor
                    else "Baca perbandingan tingkat metrik dan skalar.",
                ),
                problem=problem,
                statistic=float(c["cfi"]),
                statistic_name="CFI",
                details={"series": "sem_inv_configural", "nobs": int(sum(res.nobs.values()))},
            )
        )
    what = {
        "metric": (
            ("the loadings", "loading"),
            (
                "Each item relates to its construct equally strongly in every group, so relationships (correlations, "
                "regressions) can be compared across groups.",
                "Setiap butir berhubungan sama kuat dengan konstruknya di setiap kelompok, sehingga hubungan "
                "(korelasi, regresi) dapat dibandingkan antarkelompok.",
            ),
            (
                "Some items relate to the construct differently across groups, so comparing relationships across "
                "groups can mislead.",
                "Sebagian butir berhubungan berbeda dengan konstruknya antarkelompok, sehingga membandingkan hubungan "
                "antarkelompok bisa menyesatkan.",
            ),
        ),
        "scalar": (
            ("the intercepts", "intersep"),
            (
                "People with the same construct level give the same average answers in every group, so the latent "
                "means can be compared.",
                "Orang dengan tingkat konstruk yang sama memberi rata-rata jawaban yang sama di setiap kelompok, "
                "sehingga rata-rata laten dapat dibandingkan.",
            ),
            (
                "Some items are answered higher or lower in one group at the same construct level, so mean "
                "differences between groups are not trustworthy.",
                "Sebagian butir dijawab lebih tinggi atau lebih rendah di satu kelompok pada tingkat konstruk yang "
                "sama, sehingga perbedaan rata-rata antarkelompok tidak dapat dipercaya.",
            ),
        ),
        "strict": (
            ("the residual variances", "varians residual"),
            (
                "Measurement error is the same in every group, so observed (summed) scores can also be compared.",
                "Kesalahan pengukuran sama di setiap kelompok, sehingga skor teramati (jumlah skor) juga dapat "
                "dibandingkan.",
            ),
            (
                "Measurement error differs across groups; this is common and does not prevent comparing latent "
                "means.",
                "Kesalahan pengukuran berbeda antarkelompok; ini umum dan tidak menghalangi perbandingan rata-rata "
                "laten.",
            ),
        ),
    }
    for lv, row in res.comparisons.iterrows():
        (thing_en, thing_id), good_m, bad_m = what[str(lv)]
        holds = row["holds"]
        verdict = (
            f"Making {thing_en} equal changes CFI by {f3(row['delta cfi'])} and RMSEA by {f3(row['delta rmsea'])}; "
            f"chi-square difference = {format_number(row['chisq diff'], 2)} with {int(row['df diff'])} df, "
            f"{p_phrase(row['pvalue'])}. "
            + {True: "Invariance holds.", False: "Invariance does not hold.", None: "The tests disagree."}[
                holds
            ],
            f"Menyamakan {thing_id} mengubah CFI sebesar {f3(row['delta cfi'])} dan RMSEA sebesar "
            f"{f3(row['delta rmsea'])}; selisih chi-square = {format_number(row['chisq diff'], 2)} dengan df "
            f"{int(row['df diff'])}, {p_phrase(row['pvalue'])}. "
            + {
                True: "Invariansi terpenuhi.",
                False: "Invariansi tidak terpenuhi.",
                None: "Hasil uji tidak sepakat.",
            }[holds],
        )
        if holds is None:
            meaning = (
                "The chi-square difference is significant, but CFI and RMSEA barely change. With large samples the "
                "chi-square notices tiny differences, so many authors follow the change in CFI (Cheung & Rensvold, "
                "2002; Chen, 2007). " + good_m[0],
                "Selisih chi-square signifikan, tetapi CFI dan RMSEA hampir tidak berubah. Pada sampel besar "
                "chi-square peka terhadap perbedaan sangat kecil, sehingga banyak penulis berpegang pada perubahan "
                "CFI (Cheung & Rensvold, 2002; Chen, 2007). " + good_m[1],
            )
        else:
            meaning = good_m if holds else bad_m
        last = lv == res.levels[-1]
        sug = res.partial_suggestions.get(str(lv))
        if holds is False and sug is not None:
            nxt = (
                f"Freeing {sug[0]} lowers the chi-square most (by {format_number(sug[1], 2)}); run pm.advise(res) "
                "to weigh partial invariance.",
                f"Membebaskan {sug[0]} paling menurunkan chi-square (sebesar {format_number(sug[1], 2)}); jalankan "
                "pm.advise(res) untuk menimbang invariansi parsial.",
            )
        elif holds is False:
            nxt = (
                "Run pm.advise(res) to weigh partial invariance.",
                "Jalankan pm.advise(res) untuk menimbang invariansi parsial.",
            )
        elif last:
            nxt = (
                "This is the last level tested; report every level in a table with the changes in CFI and RMSEA.",
                "Ini tingkat terakhir yang diuji; laporkan setiap tingkat dalam tabel beserta perubahan CFI dan RMSEA.",
            )
        else:
            nxt = ("Go on to the next level.", "Lanjutkan ke tingkat berikutnya.")
        out.append(
            bi_result(
                key=f"sem_inv_{lv}",
                outcome={True: "holds", False: "fails", None: "mixed"}[holds],
                test=(
                    f"{str(lv).capitalize()} invariance (equal {thing_en.replace('the ', '')})",
                    f"Invariansi {LEVEL_NAMES[str(lv)][1].split(' (')[0]} ({thing_id} sama)",
                ),
                checks=(
                    f"Does the fit get clearly worse when {thing_en} are made equal across groups? The guide is a drop "
                    "in CFI of more than 0.01 (Cheung & Rensvold, 2002) or a rise in RMSEA of more than 0.015 "
                    "(Chen, 2007).",
                    f"Apakah kecocokan jelas memburuk bila {thing_id} disamakan antarkelompok? Pedomannya adalah "
                    "penurunan CFI lebih dari 0,01 (Cheung & Rensvold, 2002) atau kenaikan RMSEA lebih dari 0,015 "
                    "(Chen, 2007).",
                ),
                verdict=verdict,
                meaning=meaning,
                next_step=nxt,
                problem=None if holds is None else (not holds),
                statistic=float(row["delta cfi"]),
                statistic_name="\u0394 CFI",
                details={
                    "series": f"sem_inv_{lv}",
                    "nobs": int(sum(res.nobs.values())),
                    "group": res.group,
                    "example_partial": res.partial_suggestions.get(str(lv), (None, 0.0))[0],
                    "level": str(lv),
                    "chisq_diff": float(row["chisq diff"]),
                    "df_diff": int(row["df diff"]),
                    "pvalue": float(row["pvalue"]),
                },
            )
        )
    return out


def build_sections(res: InvarianceResult) -> list[Section]:
    groups = ", ".join(f"{g} (n = {n})" for g, n in res.nobs.items())
    intro: list[Any] = [
        (
            f"Groups by {res.group}: {groups}. The first group is the reference for the latent means. Levels "
            "tested: " + ", ".join(LEVEL_NAMES[lv][0] for lv in res.levels) + ".",
            f"Kelompok menurut {res.group}: {groups}. Kelompok pertama menjadi acuan rata-rata laten. Tingkat "
            "yang diuji: " + ", ".join(LEVEL_NAMES[lv][1] for lv in res.levels) + ".",
        )
    ]
    failed = [lv for lv in res.levels if res.converged.get(lv) is False]
    if failed:
        intro.append(
            (
                "Warning: the estimation did not converge for "
                + ", ".join(LEVEL_NAMES[lv][0] for lv in failed)
                + "; its numbers are not trustworthy. Check the model in each group with pm.cfa() first.",
                "Peringatan: estimasi tidak konvergen untuk "
                + ", ".join(LEVEL_NAMES[lv][1] for lv in failed)
                + "; angkanya tidak dapat dipercaya. Periksa dulu model pada setiap kelompok dengan pm.cfa().",
            )
        )
    secs = [
        Section(
            title=("Groups and levels", "Kelompok dan tingkat"),
            lines=intro
            + (
                [
                    (
                        "Parameters left free across groups (partial invariance): "
                        + ", ".join(res.partial)
                        + ".",
                        "Parameter yang dibiarkan bebas antarkelompok (invariansi parsial): "
                        + ", ".join(res.partial)
                        + ".",
                    )
                ]
                if res.partial
                else []
            ),
        ),
        Section(
            title=("Fit of each level", "Kecocokan setiap tingkat"),
            lines=[
                (
                    "Each row adds equality constraints to the one above. RMSEA is multiplied by the square root of the "
                    "number of groups and SRMR is averaged over the groups, as lavaan.",
                    "Setiap baris menambahkan batasan kesamaan pada baris di atasnya. RMSEA dikalikan akar jumlah "
                    "kelompok dan SRMR dirata-ratakan atas kelompok, seperti lavaan.",
                )
            ],
            table=res.fits[["npar", "chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr", "aic", "bic"]],
        ),
    ]
    if len(res.comparisons):
        comp = res.comparisons.copy()
        comp["holds"] = comp["holds"].map({True: "yes", False: "no", None: "?"})
        secs.append(
            Section(
                title=("Comparisons between levels", "Perbandingan antartingkat"),
                lines=[
                    (
                        "Invariance holds when CFI drops by no more than 0.01 (Cheung & Rensvold, 2002) and RMSEA rises "
                        "by no more than 0.015 (Chen, 2007); the chi-square difference test is also shown but is very "
                        "sensitive in large samples. 'holds': yes, no, or ? when the two disagree.",
                        "Invariansi terpenuhi bila CFI turun tidak lebih dari 0,01 (Cheung & Rensvold, 2002) dan RMSEA "
                        "naik tidak lebih dari 0,015 (Chen, 2007); uji selisih chi-square juga ditampilkan tetapi "
                        "sangat peka pada sampel besar. 'holds': yes (ya), no (tidak), atau ? bila keduanya tidak sepakat.",
                    )
                ],
                table=comp.drop(columns=["against"]),
            )
        )
    if res.latent_means is not None and len(res.latent_means):
        lm = res.latent_means
        lines: list[Any] = []
        for r in lm.to_dict("records"):
            lines.append(
                (
                    f"{r['factor']} in {r['group']}: {f3(r['est'])} against {res.groups[0]} (SE {f3(r['se'])}, "
                    f"{p_phrase(r['pvalue'])}).",
                    f"{r['factor']} pada {r['group']}: {f3(r['est'])} dibanding {res.groups[0]} (SE {f3(r['se'])}, "
                    f"{p_phrase(r['pvalue'])}).",
                )
            )
        held = res.comparisons["holds"].get("scalar") if "scalar" in res.comparisons.index else None
        lines.append(
            (
                "These latent mean differences are in the units of each factor's marker item. Compare them only if "
                "scalar invariance holds"
                + (" (it does here)." if held is True else " (it does not clearly hold here)."),
                "Perbedaan rata-rata laten ini dalam satuan butir penanda setiap faktor. Bandingkan hanya bila "
                "invariansi skalar terpenuhi"
                + (" (di sini terpenuhi)." if held is True else " (di sini tidak jelas terpenuhi)."),
            )
        )
        show = lm.copy()
        show["pvalue"] = [format_p(v) for v in show["pvalue"]]
        secs.append(
            Section(
                title=("Latent mean differences (scalar model)", "Perbedaan rata-rata laten (model skalar)"),
                lines=lines,
                table=show.set_index(["group", "factor"]),
            )
        )
    return secs
