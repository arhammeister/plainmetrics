"""Your study's context: field, research theme and the role of each variable.

The same number means different things in different fields. A correlation of 0.20 is ordinary in
psychology and management, and a 0.10 standard-deviation gain is a solid result for a school programme.
Tell plainmetrics your field and what each variable is for, and :func:`plainmetrics.explain`,
:func:`plainmetrics.advise` and the mediation and moderation reports judge effect sizes against your
field's benchmarks, warn about role mix-ups (for example a mediator sitting in the regression as an
ordinary predictor) and suggest the analysis your design calls for.

>>> import plainmetrics as pm
>>> ctx = pm.context("management", theme="training and job performance",
...                  outcome="performance", predictors=["training"], mediators=["skill"],
...                  moderators=["experience"], controls=["age", "tenure"])
>>> print(pm.explain(model, context=ctx))   # doctest: +SKIP
>>> print(pm.advise(model, context=ctx))    # doctest: +SKIP
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import field as _field
from typing import Any

import numpy as np

from ._advice_core import Msg, and_list
from ._msgresult import M, MsgResult, make_result
from ._result import format_number

__all__ = ["Context", "context", "FIELDS"]

SOURCES = {
    "cohen": "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
    "gignac": (
        "Gignac, G. E., & Szodorai, E. T. (2016). Effect size guidelines for individual differences researchers. "
        "Personality and Individual Differences, 102, 74-78."
    ),
    "bosco": (
        "Bosco, F. A., Aguinis, H., Singh, K., Field, J. G., & Pierce, C. A. (2015). Correlational effect size "
        "benchmarks. Journal of Applied Psychology, 100(2), 431-449."
    ),
    "kraft": "Kraft, M. A. (2020). Interpreting effect sizes of education interventions. Educational Researcher, 49(4), 241-253.",
    "kenny": "Kenny, D. A. (2018). Moderator variables. Retrieved from davidakenny.net/cm/moderation.htm",
    "ziliak": (
        "McCloskey, D. N., & Ziliak, S. T. (1996). The standard error of regressions. Journal of Economic "
        "Literature, 34(1), 97-114."
    ),
    "podsakoff": (
        "Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). Common method biases in "
        "behavioral research: A critical review of the literature and recommended remedies. Journal of Applied "
        "Psychology, 88(5), 879-903."
    ),
    "westreich": (
        "Westreich, D., & Greenland, S. (2013). The table 2 fallacy: Presenting and interpreting confounder and "
        "modifier coefficients. American Journal of Epidemiology, 177(4), 292-298."
    ),
    "allison": "Allison, P. (2012). When can you safely ignore multicollinearity? Statistical Horizons.",
    "cameron_miller": (
        "Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. Journal of "
        "Human Resources, 50(2), 317-372."
    ),
    "raudenbush": (
        "Raudenbush, S. W., & Bryk, A. S. (2002). Hierarchical Linear Models: Applications and Data Analysis "
        "Methods (2nd ed.). Sage."
    ),
    "wooldridge": "Wooldridge, J. M. (2020). Introductory Econometrics: A Modern Approach (7th ed.). Cengage.",
}

_COHEN_R = {"small": 0.10, "medium": 0.30, "large": 0.50, "source": "cohen"}
_GIGNAC_R = {"small": 0.10, "medium": 0.20, "large": 0.30, "source": "gignac"}
_COHEN_F2 = {"small": 0.02, "medium": 0.15, "large": 0.35, "source": "cohen"}
_KENNY_F2 = {"small": 0.005, "medium": 0.01, "large": 0.025, "source": "kenny"}
_COHEN_D = {"small": 0.20, "medium": 0.50, "large": 0.80, "source": "cohen"}
_KRAFT_D = {"small": 0.05, "medium": 0.05, "large": 0.20, "source": "kraft"}

#: Fields plainmetrics knows, with the names (English and Indonesian) that point to them.
FIELDS: dict[str, dict[str, Any]] = {
    "general": {
        "names": ("general", "umum"),
        "aliases": ("", "other", "lainnya", "statistics", "statistika"),
        "r": _COHEN_R,
        "d": _COHEN_D,
    },
    "management": {
        "names": ("management", "manajemen"),
        "aliases": (
            "business",
            "bisnis",
            "hrm",
            "human resources",
            "msdm",
            "sdm",
            "organizational behavior",
            "perilaku organisasi",
            "strategy",
            "strategi",
            "operations",
            "operasi",
            "entrepreneurship",
            "kewirausahaan",
            "supply chain",
            "rantai pasok",
            "information systems",
            "sistem informasi",
        ),
        "r": _GIGNAC_R,
        "d": _COHEN_D,
        "survey": True,
    },
    "marketing": {
        "names": ("marketing", "pemasaran"),
        "aliases": (
            "consumer behavior",
            "perilaku konsumen",
            "branding",
            "advertising",
            "periklanan",
            "tourism",
            "pariwisata",
        ),
        "r": _GIGNAC_R,
        "d": _COHEN_D,
        "survey": True,
    },
    "psychology": {
        "names": ("psychology", "psikologi"),
        "aliases": ("social psychology", "psikologi sosial", "industrial psychology", "psikologi industri"),
        "r": _GIGNAC_R,
        "d": _COHEN_D,
        "survey": True,
    },
    "education": {
        "names": ("education", "pendidikan"),
        "aliases": ("teaching", "pengajaran", "learning", "pembelajaran", "school", "sekolah"),
        "r": _COHEN_R,
        "d": _KRAFT_D,
        "nested": True,
        "survey": True,
    },
    "economics": {
        "names": ("economics", "ekonomi"),
        "aliases": (
            "econometrics",
            "ekonometrika",
            "development",
            "pembangunan",
            "agricultural economics",
            "ekonomi pertanian",
        ),
        "r": _COHEN_R,
        "d": _COHEN_D,
        "economic_significance": True,
    },
    "finance": {
        "names": ("finance", "keuangan"),
        "aliases": (
            "accounting",
            "akuntansi",
            "banking",
            "perbankan",
            "investment",
            "investasi",
            "tax",
            "perpajakan",
        ),
        "r": _COHEN_R,
        "d": _COHEN_D,
        "economic_significance": True,
    },
    "health": {
        "names": ("health", "kesehatan"),
        "aliases": (
            "public health",
            "kesehatan masyarakat",
            "medicine",
            "kedokteran",
            "nursing",
            "keperawatan",
            "epidemiology",
            "epidemiologi",
            "pharmacy",
            "farmasi",
            "nutrition",
            "gizi",
        ),
        "r": _COHEN_R,
        "d": _COHEN_D,
        "clinical": True,
    },
}

ROLES = ("outcome", "predictors", "controls", "mediators", "moderators")


def _canonical(name: str) -> str:
    key = name.strip().lower()
    for canon, info in FIELDS.items():
        if key == canon or key in info["names"] or key in info["aliases"]:
            return canon
    known = sorted({n for info in FIELDS.values() for n in info["names"]})
    raise ValueError(
        f"Unknown field {name!r}. Known fields: {known} (in English or Indonesian), or 'general'."
    )


def _names(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


@dataclass
class Context:
    """What your study is about and what each variable is for. Make one with :func:`context`.

    Attributes
    ----------
    field : str
        Canonical field name, for example ``"management"``.
    theme : str
        Your research theme, in your own words.
    outcome, predictors, controls, mediators, moderators
        Variable names in each role.
    """

    field: str = "general"
    theme: str = ""
    outcome: str | None = None
    predictors: list[str] = _field(default_factory=list)
    controls: list[str] = _field(default_factory=list)
    mediators: list[str] = _field(default_factory=list)
    moderators: list[str] = _field(default_factory=list)
    data_type: str | None = None

    # -- benchmarks -------------------------------------------------------------------------------
    def benchmark(self, kind: str) -> dict[str, Any]:
        """Small/medium/large cut-offs for an effect size in this field.

        ``kind`` is "r" (correlation or partial correlation), "f2" (Cohen's f2), "interaction_f2" or "d"
        (standardized mean difference).
        """
        info = FIELDS[self.field]
        if kind == "r":
            return dict(info["r"])
        if kind == "d":
            return dict(info["d"])
        if kind == "f2":
            return dict(_COHEN_F2)
        if kind == "interaction_f2":
            return dict(_KENNY_F2)
        raise ValueError("kind must be 'r', 'f2', 'interaction_f2' or 'd'.")

    def size_of(self, value: float, kind: str = "r") -> tuple[str, str]:
        """("small", "kecil") and so on, for an effect size of this kind in this field."""
        b = self.benchmark(kind)
        v = abs(value)
        if b["source"] == "kraft":
            # Kraft (2020): below 0.05 small, 0.05 to below 0.20 medium, 0.20 or more large.
            size = "large" if v >= 0.20 else ("medium" if v >= 0.05 else "small")
        else:
            size = (
                "large"
                if v >= b["large"]
                else "medium"
                if v >= b["medium"]
                else "small"
                if v >= b["small"]
                else "very small"
            )
        return size, {"large": "besar", "medium": "sedang", "small": "kecil", "very small": "sangat kecil"}[
            size
        ]

    def role_of(self, name: str) -> str | None:
        """The role you gave a variable, or None."""
        if name == self.outcome:
            return "outcome"
        for role in ("predictors", "controls", "mediators", "moderators"):
            if name in getattr(self, role):
                return role[:-1]
        return None

    @property
    def field_name(self) -> tuple[str, str]:
        return FIELDS[self.field]["names"]

    def describe(self, language: str | None = None) -> str:
        """One paragraph on what plainmetrics will adapt to this context."""
        from . import _config

        language = _config.check_language(language or _config.language)
        return self._describe_msg().render(language)

    def _describe_msg(self) -> Msg:
        b = self.benchmark("r")
        en, id_ = self.field_name
        parts = [
            M(
                "Field: {fen}{theme}. Correlations and partial correlations are judged against {s}, {m} and {l} as "
                "small, medium and large ({src}).",
                "Bidang: {id_}{theme}. Korelasi dan korelasi parsial dinilai terhadap {s}, {m} dan {l} sebagai "
                "kecil, sedang dan besar ({src}).",
                fen=en,
                id_=id_,
                theme=f" ({self.theme})" if self.theme else "",
                s=format_number(b["small"], 2),
                m=format_number(b["medium"], 2),
                l=format_number(b["large"], 2),
                src=_CITE[b["source"]],
            )
        ]
        roles = []
        for role, en_name, id_name in (
            ("outcome", "outcome", "variabel terikat"),
            ("predictors", "predictors", "prediktor"),
            ("mediators", "mediators", "mediator"),
            ("moderators", "moderators", "moderator"),
            ("controls", "controls", "kontrol"),
        ):
            v = getattr(self, role)
            v = [v] if isinstance(v, str) else v
            if v:
                roles.append((en_name, id_name, ", ".join(v)))
        if roles:
            parts.append(
                M(
                    "Roles: {r}.",
                    "Peran: {r_id}.",
                    r="; ".join(f"{a}: {c}" for a, _, c in roles),
                    r_id="; ".join(f"{b_}: {c}" for _, b_, c in roles),
                )
            )
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    def __str__(self) -> str:
        return self.describe()

    # -- reading a fitted model -------------------------------------------------------------------
    def findings_for_model(self, model) -> list[MsgResult]:
        """Context findings for a fitted regression: effect sizes in field terms, and role checks."""
        out: list[MsgResult] = []
        names = _model_terms(model)
        if not names:
            return out
        out += self._role_checks(model, names)
        size = self._effect_sizes(model, names)
        if size is not None:
            out.insert(0, size)
        return out

    def _effect_sizes(self, model, names: list[str]) -> MsgResult | None:
        tvals = getattr(model, "tvalues", None)
        df_resid = getattr(model, "df_resid", None)
        if tvals is None or df_resid is None or not np.isfinite(df_resid) or df_resid <= 0:
            return None
        focus = [n for n in names if n in self.predictors] or [
            n for n in names if self.role_of(n) not in ("control", "outcome")
        ]
        tv = dict(zip(_all_terms(model), np.asarray(tvals, dtype=float), strict=False))
        rows = []
        for n in focus:
            t = tv.get(n)
            if t is None or not np.isfinite(t):
                continue
            pr = math.copysign(math.sqrt(t * t / (t * t + df_resid)), t)  # partial correlation from t
            f2 = t * t / df_resid  # Cohen's f2 for one coefficient
            rows.append((n, pr, f2, self.size_of(pr, "r")))
        if not rows:
            return None
        b = self.benchmark("r")
        listing_en = "; ".join(
            f"{n}: partial r = {format_number(pr)} ({s[0]}), f2 = {format_number(f2)}"
            for n, pr, f2, s in rows
        )
        listing_id = "; ".join(
            f"{n}: r parsial = {format_number(pr)} ({s[1]}), f2 = {format_number(f2)}"
            for n, pr, f2, s in rows
        )
        en, id_ = self.field_name
        meaning = M(
            "Partial r is the correlation between a predictor and the outcome after the other variables are held "
            "fixed. In {fen}, {s}, {m} and {l} count as small, medium and large ({src}).",
            "r parsial adalah korelasi antara prediktor dan variabel terikat setelah variabel lain dianggap tetap. "
            "Dalam bidang {id_}, {s}, {m} dan {l} tergolong kecil, sedang dan besar ({src}).",
            fen=en,
            id_=id_,
            s=format_number(b["small"], 2),
            m=format_number(b["medium"], 2),
            l=format_number(b["large"], 2),
            src=_CITE[b["source"]],
        )
        info = FIELDS[self.field]
        if self.field in ("management", "marketing", "psychology"):
            meaning = meaning + M(
                "For comparison, the median correlation in published applied psychology and management research is "
                "about 0.16 (Bosco et al., 2015).",
                "Sebagai pembanding, median korelasi dalam penelitian psikologi terapan dan manajemen yang terbit "
                "sekitar 0,16 (Bosco dkk., 2015).",
            )
        if info.get("economic_significance"):
            meaning = meaning + M(
                "In {fen}, size is usually judged in the variables' own units (for example an elasticity: a 1% change "
                "in x goes with a b% change in y in a log-log model), not only in standard units; ask whether the "
                "effect is large enough to matter economically (McCloskey & Ziliak, 1996).",
                "Dalam bidang {id_}, besarnya pengaruh biasanya dinilai dalam satuan variabel itu sendiri (misalnya "
                "elastisitas: perubahan 1% pada x sejalan dengan perubahan b% pada y dalam model log-log), bukan "
                "hanya dalam satuan baku; tanyakan apakah pengaruhnya cukup besar untuk berarti secara ekonomi "
                "(McCloskey & Ziliak, 1996).",
                fen=en,
                id_=id_,
            )
        if info.get("clinical"):
            meaning = meaning + M(
                "In health research, also ask whether the change is clinically meaningful (for example larger than "
                "the minimal important difference for the measure), not only whether it is significant.",
                "Dalam penelitian kesehatan, tanyakan juga apakah perubahannya bermakna secara klinis (misalnya "
                "lebih besar dari selisih penting minimal untuk ukuran itu), bukan hanya signifikan.",
            )
        return make_result(
            key="context_effect_size",
            name=M("Effect sizes in {fen}", "Ukuran pengaruh dalam bidang {id_}", fen=en, id_=id_),
            checks=M(
                "How large each effect is, judged against what is usual in your field rather than a single "
                "universal rule.",
                "Seberapa besar setiap pengaruh, dinilai terhadap yang lazim di bidang Anda, bukan satu aturan "
                "universal.",
            ),
            verdict=M("{a}.", "{b}.", a=listing_en, b=listing_id),
            meaning=meaning,
            next_step=M(
                "Report the effect size next to each p-value, and compare it with earlier studies on {theme}.",
                "Laporkan ukuran pengaruh di samping setiap p-value, dan bandingkan dengan penelitian sebelumnya "
                "tentang {theme_id}.",
                theme=self.theme or "the same topic",
                theme_id=self.theme or "topik yang sama",
            ),
            statistic=None,
            problem=None,
            details={
                "effects": {n: {"partial_r": pr, "f2": f2, "size": s[0]} for n, pr, f2, s in rows},
                "field": self.field,
            },
            mark_text="[->]",
        )

    def _role_checks(self, model, names: list[str]) -> list[MsgResult]:
        out: list[MsgResult] = []
        y = _outcome_name(model)
        if self.outcome and y and self.outcome != y:
            out.append(
                _role_result(
                    "context_outcome",
                    M("Outcome differs from your plan", "Variabel terikat berbeda dari rencana"),
                    M(
                        "This model's outcome is {y}, but you named {o} as the outcome.",
                        "Variabel terikat model ini {y}, tetapi Anda menyebut {o} sebagai variabel terikat.",
                        y=y,
                        o=self.outcome,
                    ),
                    M(
                        "Check that you fitted the model you meant to.",
                        "Periksa bahwa model yang diestimasi sesuai rencana.",
                    ),
                    True,
                )
            )
        meds = [m for m in self.mediators if m in names]
        if meds:
            out.append(
                _role_result(
                    "context_mediator_in_model",
                    M("Mediator inside the regression", "Mediator di dalam regresi"),
                    M(
                        "{m} is a mediator in your study but sits in this regression as an ordinary predictor. The "
                        "coefficients of {x} are then only their direct effects, and the model does not test the path "
                        "through {m}.",
                        "{m} adalah mediator dalam penelitian Anda tetapi masuk ke regresi ini sebagai prediktor biasa. "
                        "Koefisien {x} jadi hanya pengaruh langsungnya, dan model ini tidak menguji jalur melalui {m}.",
                        m=and_list(meds),
                        x=and_list(self.predictors) if self.predictors else "the predictors",
                    ),
                    M(
                        "Test the indirect effect with {code}.",
                        "Uji pengaruh tidak langsung dengan {code}.",
                        code=_mediation_code(self, meds),
                    ),
                    None,
                )
            )
        mods = [w for w in self.moderators if w in names]
        missing_inter = [w for w in mods if not any(w in t and ("*" in t or ":" in t) for t in names)]
        if missing_inter:
            out.append(
                _role_result(
                    "context_moderator_without_interaction",
                    M("Moderator without an interaction term", "Moderator tanpa suku interaksi"),
                    M(
                        "{w} is a moderator in your study, but the model has no product term with it, so it only tests "
                        "whether {w} affects {y} on its own, not whether it changes the effect of the predictors.",
                        "{w} adalah moderator dalam penelitian Anda, tetapi model tidak punya suku perkalian dengannya, "
                        "jadi model hanya menguji apakah {w} memengaruhi {y} secara langsung, bukan apakah {w} mengubah "
                        "pengaruh prediktor.",
                        w=and_list(missing_inter),
                        y=y or "the outcome",
                    ),
                    M(
                        "Test the moderation with {code}.",
                        "Uji moderasi dengan {code}.",
                        code=_moderation_code(self, missing_inter[0]),
                    ),
                    None,
                )
            )
        controls = [c for c in self.controls if c in names]
        if controls:
            out.append(
                _role_result(
                    "context_controls",
                    M("Control variables", "Variabel kontrol"),
                    M(
                        "{c} are controls: they are in the model to make the effects of your predictors fairer, and "
                        "their own coefficients are not the effects you study.",
                        "{c} adalah variabel kontrol: dimasukkan agar pengaruh prediktor Anda lebih adil, dan "
                        "koefisiennya sendiri bukan pengaruh yang Anda teliti.",
                        c=and_list(controls),
                    ),
                    M(
                        "Do not interpret their coefficients as causal effects (the 'table 2 fallacy', Westreich & "
                        "Greenland, 2013), and do not drop a control only because it is not significant.",
                        "Jangan menafsirkan koefisien kontrol sebagai pengaruh sebab-akibat ('table 2 fallacy', "
                        "Westreich & Greenland, 2013), dan jangan membuang kontrol hanya karena tidak signifikan.",
                    ),
                    False,
                )
            )
        info = FIELDS[self.field]
        if info.get("survey") and self.data_type in (None, "survey"):
            out.append(
                _role_result(
                    "context_survey",
                    M(
                        "Survey data in {fen}",
                        "Data survei dalam bidang {id_}",
                        fen=self.field_name[0],
                        id_=self.field_name[1],
                    ),
                    M(
                        "When the predictor and the outcome come from the same questionnaire answered by the same person, "
                        "part of their link can come from the way people answer (common method bias, Podsakoff et al., "
                        "2003). Multi-item scales also need a reliability check.",
                        "Bila prediktor dan variabel terikat berasal dari kuesioner yang sama dan dijawab orang yang sama, "
                        "sebagian hubungannya bisa berasal dari cara orang menjawab (common method bias, Podsakoff dkk., "
                        "2003). Skala dengan banyak item juga perlu diperiksa reliabilitasnya.",
                    ),
                    M(
                        "Check each scale with pm.reliability(df, scales) and describe how you reduced common method bias "
                        "(for example separate measurement times or sources).",
                        "Periksa setiap skala dengan pm.reliability(df, skala) dan jelaskan cara Anda mengurangi common "
                        "method bias (misalnya waktu atau sumber pengukuran yang berbeda).",
                    ),
                    None,
                )
            )
        if info.get("nested"):
            out.append(
                _role_result(
                    "context_nested",
                    M(
                        "Students grouped in classes or schools",
                        "Siswa yang berkelompok dalam kelas atau sekolah",
                    ),
                    M(
                        "In education data, students in the same class or school are often alike, so the usual standard "
                        "errors can be too small.",
                        "Dalam data pendidikan, siswa dalam kelas atau sekolah yang sama sering mirip, jadi galat baku "
                        "biasa bisa terlalu kecil.",
                    ),
                    M(
                        "If rows are grouped, use cluster-robust standard errors, for example {code} (Cameron & Miller, "
                        "2015), or a multilevel model (Raudenbush & Bryk, 2002).",
                        "Jika baris berkelompok, gunakan galat baku cluster-robust, misalnya {code} (Cameron & Miller, "
                        "2015), atau model multilevel (Raudenbush & Bryk, 2002).",
                        code=".fit(cov_type='cluster', cov_kwds={'groups': df['school']})",
                    ),
                    None,
                )
            )
        return out


_CITE = {
    "cohen": "Cohen, 1988",
    "gignac": "Gignac & Szodorai, 2016",
    "kraft": "Kraft, 2020",
    "kenny": "Kenny, 2018",
}


def _role_result(key, name, verdict, next_step, problem) -> MsgResult:
    return make_result(
        key=key,
        name=name,
        checks=M(
            "Whether the model matches the roles you gave your variables.",
            "Apakah model sesuai dengan peran yang Anda berikan pada variabel.",
        ),
        verdict=verdict,
        meaning=M(
            "Roles decide which coefficients answer your research question.",
            "Peran menentukan koefisien mana yang menjawab pertanyaan penelitian Anda.",
        ),
        next_step=next_step,
        statistic=None,
        problem=problem,
        details={},
        mark_text="" if problem is not None else "[->]",
    )


def _mediation_code(ctx: Context, meds: list[str]) -> str:
    x = ctx.predictors[0] if ctx.predictors else "x"
    y = ctx.outcome or "y"
    m = meds[0] if len(meds) == 1 else meds
    covs = f", covariates={ctx.controls!r}" if ctx.controls else ""
    return f"pm.mediation(df, x={x!r}, m={m!r}, y={y!r}{covs})"


def _moderation_code(ctx: Context, w: str) -> str:
    x = ctx.predictors[0] if ctx.predictors else "x"
    y = ctx.outcome or "y"
    covs = f", covariates={ctx.controls!r}" if ctx.controls else ""
    return f"pm.moderation(df, x={x!r}, w={w!r}, y={y!r}{covs})"


def _all_terms(model) -> list[str]:
    names = getattr(getattr(model, "model", None), "exog_names", None)
    if names is None:
        params = getattr(model, "params", None)
        names = list(getattr(params, "index", []))
    return [str(n) for n in names]


def _model_terms(model) -> list[str]:
    return [n for n in _all_terms(model) if n.lower() not in ("const", "intercept")]


def _outcome_name(model) -> str | None:
    name = getattr(getattr(model, "model", None), "endog_names", None)
    return str(name) if name else None


def context(
    field: str = "general",
    theme: str = "",
    *,
    outcome: str | None = None,
    predictors=None,
    controls=None,
    mediators=None,
    moderators=None,
    data_type: str | None = None,
) -> Context:
    """Describe your study so explanations and advice fit your field and design.

    Parameters
    ----------
    field : str
        Your field, in English or Indonesian: "management"/"manajemen", "marketing"/"pemasaran",
        "economics"/"ekonomi", "finance"/"keuangan" (also accounting, banking), "psychology"/"psikologi",
        "education"/"pendidikan", "health"/"kesehatan", or "general".
    theme : str
        Your research theme in a few words, used in the advice text.
    outcome : str
        The variable you want to explain (Y).
    predictors : list of str
        The variables whose effects you study (X).
    controls : list of str
        Variables included only to make the comparison fairer.
    mediators, moderators : list of str
        Variables you expect to carry (mediators) or change (moderators) the effect of X.
    data_type : {"survey", "experiment", "panel", "time_series", "cross_section"}, optional

    Returns
    -------
    Context
        Pass it as ``context=`` to :func:`plainmetrics.explain`, :func:`plainmetrics.advise` and the
        mediation and moderation functions.
    """
    if not isinstance(field, str):
        raise TypeError("field must be text, for example 'management'.")
    if data_type is not None and data_type not in (
        "survey",
        "experiment",
        "panel",
        "time_series",
        "cross_section",
    ):
        raise ValueError(
            "data_type must be 'survey', 'experiment', 'panel', 'time_series' or 'cross_section'."
        )
    ctx = Context(
        field=_canonical(field),
        theme=str(theme),
        outcome=None if outcome is None else str(outcome),
        predictors=_names(predictors),
        controls=_names(controls),
        mediators=_names(mediators),
        moderators=_names(moderators),
        data_type=data_type,
    )
    seen: dict[str, str] = {}
    for role in ("predictors", "controls", "mediators", "moderators"):
        for v in getattr(ctx, role):
            if v in seen:
                raise ValueError(
                    f"{v!r} is listed as both {seen[v]} and {role}. Give each variable one role."
                )
            if v == ctx.outcome:
                raise ValueError(f"{v!r} is the outcome and cannot also be one of the {role}.")
            seen[v] = role
    return ctx
