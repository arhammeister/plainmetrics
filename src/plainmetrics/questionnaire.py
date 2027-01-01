"""From a method to a ready questionnaire: :func:`questionnaire` (added in 0.5.0).

A student names the method and the constructs, for example PLS-SEM with
service quality, price, satisfaction and loyalty, and gets back:

- the kind of answer scale to use and how many statements per construct,
- freshly written sample statements in English and Bahasa Indonesia (never
  copied from a published scale), with the published source to read, adapt
  and cite,
- the smallest sample size, with each rule and its textbook source,
- how to code the answers, a questionnaire file for Word and a sheet (or a
  Google Apps Script) for Google Forms,
- the plainmetrics code to run once the answers are in, and practice answers
  in the same shape to rehearse it.

>>> import plainmetrics as pm
>>> plan = pm.questionnaire("pls_sem", ["service quality", "price", "loyalty"])
>>> plan.sample_size
155

The other direction, from a questionnaire or its answers to the methods that
fit, is :func:`plainmetrics.read_questionnaire`.

Safety: nothing a student types is run as code. Names become plain
identifiers before they reach generated code, text placed in a Google Apps
Script is escaped as JSON, and files are written to a temporary file first and
then moved into place.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import _config
from . import _questionnaire_items as lib
from ._hints import closest
from .easy import DataProblem, _t

Pair = tuple[str, str]

__all__ = ["QuestionnairePlan", "SampleRule", "TECHNIQUES", "questionnaire"]

# ---------------------------------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------------------------------

#: Every method :func:`questionnaire` plans for, with its name in English and Bahasa Indonesia.
TECHNIQUES: dict[str, Pair] = {
    "pls_sem": (
        "PLS-SEM (partial least squares structural equation modelling)",
        "PLS-SEM (pemodelan persamaan struktural kuadrat terkecil parsial)",
    ),
    "sem": (
        "CB-SEM (covariance-based structural equation modelling)",
        "CB-SEM (pemodelan persamaan struktural berbasis kovarians)",
    ),
    "cfa": ("Confirmatory factor analysis (CFA)", "Analisis faktor konfirmatori (CFA)"),
    "efa": ("Exploratory factor analysis (EFA)", "Analisis faktor eksploratori (EFA)"),
    "regression": ("Multiple regression on construct scores", "Regresi berganda dengan skor konstruk"),
    "mediation": ("Mediation analysis", "Analisis mediasi"),
    "moderation": ("Moderation analysis", "Analisis moderasi"),
    "ttest": ("Comparing two groups (t-test)", "Membandingkan dua kelompok (uji t)"),
    "anova": ("Comparing three or more groups (ANOVA)", "Membandingkan tiga kelompok atau lebih (ANOVA)"),
    "correlation": ("Correlation between constructs", "Korelasi antar konstruk"),
    "logistic": ("Logistic regression (yes/no outcome)", "Regresi logistik (hasil ya/tidak)"),
    "reliability": ("Validity and reliability check", "Uji validitas dan reliabilitas"),
}

_TECHNIQUE_WORDS: dict[str, str] = {
    "pls": "pls_sem",
    "plssem": "pls_sem",
    "pls sem": "pls_sem",
    "sem pls": "pls_sem",
    "smartpls": "pls_sem",
    "pls path modelling": "pls_sem",
    "pls path modeling": "pls_sem",
    "cb sem": "sem",
    "cbsem": "sem",
    "amos": "sem",
    "lisrel": "sem",
    "lavaan": "sem",
    "structural equation modelling": "sem",
    "structural equation modeling": "sem",
    "confirmatory factor analysis": "cfa",
    "analisis faktor konfirmatori": "cfa",
    "exploratory factor analysis": "efa",
    "factor analysis": "efa",
    "analisis faktor": "efa",
    "analisis faktor eksploratori": "efa",
    "multiple regression": "regression",
    "linear regression": "regression",
    "ols": "regression",
    "regresi": "regression",
    "regresi berganda": "regression",
    "regresi linier berganda": "regression",
    "regresi linear berganda": "regression",
    "mediasi": "mediation",
    "process": "mediation",
    "moderasi": "moderation",
    "mra": "moderation",
    "moderated regression": "moderation",
    "t test": "ttest",
    "uji t": "ttest",
    "independent t test": "ttest",
    "independent samples t test": "ttest",
    "one way anova": "anova",
    "anova satu arah": "anova",
    "korelasi": "correlation",
    "pearson": "correlation",
    "logit": "logistic",
    "logistic regression": "logistic",
    "regresi logistik": "logistic",
    "reliabilitas": "reliability",
    "validity": "reliability",
    "validitas": "reliability",
    "validity and reliability": "reliability",
    "uji validitas dan reliabilitas": "reliability",
    "validitas dan reliabilitas": "reliability",
}

#: Statements per construct by default (from 3 to 5 are allowed).
_DEFAULT_ITEMS = {"efa": 5}

SCALE_LABELS: dict[int, tuple[list[str], list[str]]] = {
    4: (
        ["Strongly disagree", "Disagree", "Agree", "Strongly agree"],
        ["Sangat tidak setuju", "Tidak setuju", "Setuju", "Sangat setuju"],
    ),
    5: (
        ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"],
        ["Sangat tidak setuju", "Tidak setuju", "Netral", "Setuju", "Sangat setuju"],
    ),
    6: (
        ["Strongly disagree", "Disagree", "Somewhat disagree", "Somewhat agree", "Agree", "Strongly agree"],
        [
            "Sangat tidak setuju",
            "Tidak setuju",
            "Agak tidak setuju",
            "Agak setuju",
            "Setuju",
            "Sangat setuju",
        ],
    ),
    7: (
        [
            "Strongly disagree",
            "Disagree",
            "Somewhat disagree",
            "Neutral",
            "Somewhat agree",
            "Agree",
            "Strongly agree",
        ],
        [
            "Sangat tidak setuju",
            "Tidak setuju",
            "Agak tidak setuju",
            "Netral",
            "Agak setuju",
            "Setuju",
            "Sangat setuju",
        ],
    ),
}

REFERENCES: dict[str, str] = {
    "kock": "Kock, N., & Hadaya, P. (2018). Minimum sample size estimation in PLS-SEM: The inverse square "
    "root and gamma-exponential methods. Information Systems Journal, 28(1), 227-261.",
    "hair_pls": "Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). A Primer on Partial Least "
    "Squares Structural Equation Modeling (PLS-SEM) (3rd ed.). Sage.",
    "barclay": "Barclay, D., Higgins, C., & Thompson, R. (1995). The partial least squares (PLS) approach to "
    "causal modeling: Personal computer adoption and use as an illustration. Technology Studies, 2(2), "
    "285-309.",
    "kline": "Kline, R. B. (2016). Principles and Practice of Structural Equation Modeling (4th ed.). Guilford.",
    "jackson": "Jackson, D. L. (2003). Revisiting sample size and number of parameter estimates: Some support "
    "for the N:q hypothesis. Structural Equation Modeling, 10(1), 128-141.",
    "cohen": "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
    "faul": "Faul, F., Erdfelder, E., Buchner, A., & Lang, A.-G. (2009). Statistical power analyses using "
    "G*Power 3.1: Tests for correlation and regression analyses. Behavior Research Methods, 41(4), "
    "1149-1160.",
    "green": "Green, S. B. (1991). How many subjects does it take to do a regression analysis? Multivariate "
    "Behavioral Research, 26(3), 499-510.",
    "hair_mda": "Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). Multivariate Data Analysis "
    "(8th ed.). Cengage.",
    "peduzzi": "Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., & Feinstein, A. R. (1996). A simulation "
    "study of the number of events per variable in logistic regression analysis. Journal of Clinical "
    "Epidemiology, 49(12), 1373-1379.",
    "johanson": "Johanson, G. A., & Brooks, G. P. (2010). Initial scale development: Sample size for pilot "
    "studies. Educational and Psychological Measurement, 70(3), 394-400.",
    "fritz": "Fritz, M. S., & MacKinnon, D. P. (2007). Required sample size to detect the mediated effect. "
    "Psychological Science, 18(3), 233-239.",
}

CITE: dict[str, str] = {
    "kock": "Kock & Hadaya, 2018",
    "hair_pls": "Hair et al., 2022",
    "barclay": "Barclay et al., 1995",
    "kline": "Kline, 2016",
    "jackson": "Jackson, 2003",
    "cohen": "Cohen, 1988",
    "faul": "Faul et al., 2009",
    "green": "Green, 1991",
    "hair_mda": "Hair et al., 2019",
    "peduzzi": "Peduzzi et al., 1996",
    "johanson": "Johanson & Brooks, 2010",
    "fritz": "Fritz & MacKinnon, 2007",
}

MAX_CONSTRUCTS = 15


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def _pick(text: Pair, language: str) -> str:
    return text[1] if language == "id" and text[1] else text[0]


def _lang(language: str | None) -> str:
    """The language to write in: the one asked for, else the language in use ("en" or "id")."""
    return str(_config.check_language(language or _config.language))  # type: ignore[no-untyped-call]


def _identifier(name: str) -> str:
    """A plain Python name made from what the student typed: lower case, ``_`` for anything else."""
    ident = re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")
    if not ident:
        return "construct"
    return ident if ident[0].isalpha() else "c_" + ident


def technique_key(technique: object) -> str:
    """The method key for what a student typed (``"PLS-SEM"``, ``"regresi berganda"``, ``"t-test"``)."""
    if not isinstance(technique, str) or not technique.strip():
        raise DataProblem(
            _t(
                f'Name the method in quotes, for example pm.questionnaire("pls_sem", [...]). Methods: {list(TECHNIQUES)}.',
                f'Sebutkan metodenya dalam tanda kutip, misalnya pm.questionnaire("pls_sem", [...]). Metode: {list(TECHNIQUES)}.',
            )
        )
    key = _norm(technique)
    if key.replace(" ", "_") in TECHNIQUES:
        return key.replace(" ", "_")
    if key in _TECHNIQUE_WORDS:
        return _TECHNIQUE_WORDS[key]
    if key.replace(" ", "") in TECHNIQUES:
        return key.replace(" ", "")
    hint = closest(key, [*TECHNIQUES, *_TECHNIQUE_WORDS])
    hint_key = _TECHNIQUE_WORDS.get(hint or "", hint)
    extra = _t(f" Did you mean {hint_key!r}?", f" Maksud Anda {hint_key!r}?") if hint_key else ""
    raise DataProblem(
        _t(
            f"plainmetrics does not plan a questionnaire for {technique!r} yet. Choose one of: {list(TECHNIQUES)}. "
            "Not sure which method fits? pm.which_method(ask=True).",
            f"plainmetrics belum bisa merancang kuesioner untuk {technique!r}. Pilih salah satu: {list(TECHNIQUES)}. "
            "Belum yakin metodenya? pm.which_method(ask=True).",
        )
        + extra
    )


# ---------------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------------


@dataclass
class PlannedItem:
    """One statement of the questionnaire."""

    code: str
    en: str
    idn: str
    reverse: bool = False

    def text(self, language: str) -> str:
        return self.idn if language == "id" else self.en


@dataclass
class PlannedConstruct:
    """One construct: the name the student gave, the matching entry in the item library, and its items."""

    name: str
    ident: str
    code: str
    known: lib.Construct | None
    items: list[PlannedItem]
    role: Pair = ("", "")

    def title(self, language: str) -> str:
        """The construct's name for the student: the library name, with the student's word when it differs."""
        if self.known is None:
            return self.name
        lib_name = _pick(self.known.name, language)
        if _norm(self.name) in (_norm(self.known.name[0]), _norm(self.known.name[1])):
            return lib_name
        return f"{lib_name} ({self.name})"

    def public_title(self, language: str) -> str:
        """The construct's name as respondents see it in the questionnaire."""
        return self.name if self.known is None else _pick(self.known.name, language)


@dataclass(frozen=True)
class SampleRule:
    """One sample-size rule: what it says, the number it gives and its source."""

    name: Pair
    n: int
    basis: Pair
    source: str
    minimum: bool = True


@dataclass
class Question:
    """A question that is not a scale statement (age group, gender, group, a yes/no outcome)."""

    code: str
    en: str
    idn: str
    options: list[Pair]
    kind: str = "choice"

    def text(self, language: str) -> str:
        return self.idn if language == "id" else self.en


@dataclass
class QuestionnairePlan:
    """What :func:`questionnaire` returns: the scale, items, sample size, coding, files and code.

    Print it to read the plan. The parts are also here for your own use.

    Attributes
    ----------
    technique : str
        The method key, such as ``"pls_sem"``.
    constructs : list of PlannedConstruct
        Each construct with its statements (``.items``) and the source to cite (``.known.source``).
    scale_points : int
        Points on the answer scale (5 means 1 = strongly disagree to 5 = strongly agree).
    paths : dict
        Which constructs explain which (outcome: [predictors]), where the method has them.
    rules : list of SampleRule
        Every sample-size rule that was applied.
    sample_size : int
        The smallest sample that meets every minimum rule.
    questions : list of Question
        The other questions: about the respondent, the group and a yes/no outcome.
    notes : list of (str, str)
        Advice in English and Bahasa Indonesia.
    """

    technique: str
    constructs: list[PlannedConstruct]
    scale_points: int
    paths: dict[str, list[str]]
    rules: list[SampleRule]
    sample_size: int
    questions: list[Question]
    notes: list[Pair]
    topic: Pair
    effect: float | None = None
    groups: int | None = None
    _sections: Any = field(default=None, repr=False)

    # ---- reading -------------------------------------------------------------------------------

    @property
    def method(self) -> Pair:
        """The method's name in English and Bahasa Indonesia."""
        return TECHNIQUES[self.technique]

    @property
    def items(self) -> list[PlannedItem]:
        """Every scale statement, in order."""
        return [item for con in self.constructs for item in con.items]

    def scale_labels(self, language: str | None = None) -> list[str]:
        """The words for each point of the answer scale."""
        en, idn = SCALE_LABELS[self.scale_points]
        return idn if _lang(language) == "id" else en

    def items_table(self, language: str | None = None) -> pd.DataFrame:
        """One row per statement: construct, code, statement, reverse-worded or not."""
        lang = _lang(language)
        rows = [
            {
                "construct": con.ident,
                "code": item.code,
                "statement": item.text(lang),
                "reverse": item.reverse,
            }
            for con in self.constructs
            for item in con.items
        ]
        return pd.DataFrame(rows)

    def codebook(self, language: str | None = None) -> pd.DataFrame:
        """How to code every answer: variable name, question, coding and what to do with it."""
        lang = _lang(language)
        labels = self.scale_labels(lang)
        coding = ", ".join(f"{i} = {w}" for i, w in enumerate(labels, start=1))
        flip = _pick(
            (
                f"Reverse-worded: before analysis use {self.scale_points + 1} - answer.",
                f"Pernyataan terbalik: sebelum analisis pakai {self.scale_points + 1} - jawaban.",
            ),
            lang,
        )
        rows: list[dict[str, str]] = []
        for q in self.questions:
            codes = ", ".join(f"{i} = {_pick(o, lang)}" for i, o in enumerate(q.options, start=1))
            rows.append({"variable": q.code, "question": q.text(lang), "coding": codes, "note": ""})
        for con in self.constructs:
            for item in con.items:
                rows.append(
                    {
                        "variable": item.code,
                        "question": item.text(lang),
                        "coding": coding,
                        "note": flip if item.reverse else con.title(lang),
                    }
                )
        rows.append(
            {
                "variable": "(empty)",
                "question": _pick(("Unanswered question", "Pertanyaan tidak dijawab"), lang),
                "coding": _pick(("Leave the cell empty", "Biarkan sel kosong"), lang),
                "note": _pick(
                    (
                        "Do not type 0 or 99: they would be read as answers.",
                        "Jangan ketik 0 atau 99: akan dibaca sebagai jawaban.",
                    ),
                    lang,
                ),
            }
        )
        return pd.DataFrame(rows)

    def sample_size_table(self, language: str | None = None) -> pd.DataFrame:
        """Every sample-size rule with its number and source."""
        lang = _lang(language)
        return pd.DataFrame(
            [
                {
                    "rule": _pick(r.name, lang),
                    "n": r.n,
                    "kind": _pick(("minimum", "minimum") if r.minimum else ("better", "lebih baik"), lang),
                    "source": CITE.get(r.source, r.source),
                }
                for r in self.rules
            ]
        )

    @property
    def unknown(self) -> list[str]:
        """Constructs with no sample statements in the library: write those statements yourself."""
        return [c.name for c in self.constructs if c.known is None]

    # ---- code to run later ---------------------------------------------------------------------

    def _reverse_lines(self) -> list[str]:
        top = self.scale_points + 1
        return [
            f'data["{item.code}"] = {top} - data["{item.code}"]  # reverse-worded statement'
            for item in self.items
            if item.reverse
        ]

    def _scores_lines(self) -> list[str]:
        out = []
        for con in self.constructs:
            cols = ", ".join(f'"{i.code}"' for i in con.items)
            out.append(f'data["{con.ident}"] = data[[{cols}]].mean(axis=1)')
        return out

    def _groups(self) -> dict[str, list[str]]:
        return {con.ident: [i.code for i in con.items] for con in self.constructs}

    def _lavaan(self) -> str:
        lines = [f"{con.ident} =~ " + " + ".join(i.code for i in con.items) for con in self.constructs]
        if self.technique == "sem":
            lines += [f"{y} ~ " + " + ".join(xs) for y, xs in self.paths.items()]
        return "\\n".join(lines)

    def _body(self) -> str:
        """The analysis code once the answers are in a table called ``data``."""
        t = self.technique
        lines = [*self._reverse_lines()]
        groups = self._groups()
        names = [c.ident for c in self.constructs]
        lines.append(f"print(pm.reliability(data, {groups!r}))")
        if t == "pls_sem":
            lines += [
                "model = pm.pls_sem(",
                "    data,",
                f"    measurement={groups!r},",
                f"    structural={self.paths!r},",
                "    bootstrap=500,",
                "    seed=1,",
                ")",
                "print(model)",
            ]
        elif t in ("sem", "cfa"):
            fn = "pm.sem" if t == "sem" else "pm.cfa"
            lines += [f'model = {fn}("{self._lavaan()}", data)', "print(model)"]
        elif t == "efa":
            cols = [i.code for i in self.items]
            lines += [f"print(pm.efa(data[{cols!r}], n_factors={len(self.constructs)}))"]
        elif t == "reliability":
            pass
        else:
            lines += self._scores_lines()
            if t == "regression" or t == "logistic":
                y, xs = next(iter(self.paths.items()))
                if t == "logistic":
                    y = self.questions[-1].code
                lines.append(f'result = pm.analyze(data, y="{y}", x={xs!r})')
            elif t == "mediation":
                y = names[-1]
                lines.append(f'result = pm.analyze(data, y="{y}", x="{names[0]}", mediator={names[1:-1]!r})')
            elif t == "moderation":
                lines.append(
                    f'result = pm.analyze(data, y="{names[2]}", x="{names[0]}", moderator="{names[1]}")'
                )
            elif t in ("ttest", "anova"):
                lines.append(f'result = pm.analyze(data, y="{names[0]}", group="group")')
            else:  # correlation
                lines.append(f"print(data[{names!r}].corr().round(2))")
            if t != "correlation":
                lines += ["print(result)", 'result.save_word("chapter4_results.docx")']
        return "\n".join(lines)

    @property
    def code(self) -> str:
        """The plainmetrics code to run once the answers are collected (change the file name)."""
        head = [
            "import plainmetrics as pm",
            "",
            'reading = pm.read_questionnaire("answers.xlsx")   # your Google Forms or Excel file',
            "print(reading)",
            "data = reading.data",
        ]
        return "\n".join(head) + "\n" + self._body() + "\n"

    # ---- practice answers ----------------------------------------------------------------------

    def practice_data(self, n: int | None = None, *, seed: int = 2027) -> pd.DataFrame:
        """Made-up answers in the shape of this questionnaire, to rehearse the analysis before the real data.

        The answers are simulated (not real people): each construct follows the planned paths with
        moderate effects, and each statement follows its construct. Use them only to practise.

        Parameters
        ----------
        n : int, optional
            How many respondents. Default: the planned sample size.
        seed : int
            Fixes the random numbers, so the same call gives the same answers.
        """
        size = int(n if n is not None else self.sample_size)
        if size < 10 or size > 100_000:
            raise DataProblem(_t("n must be between 10 and 100000.", "n harus di antara 10 dan 100000."))
        return _simulate(self, size, np.random.default_rng(seed))

    # ---- text -----------------------------------------------------------------------------------

    def sections(self, language: str | None = None) -> list[tuple[str, list[str]]]:
        """The plan as (heading, lines) pairs in one language."""
        return _plan_sections(self, _lang(language))

    def explain(self, language: str | None = None) -> str:
        """The whole plan as plain text."""
        return render_text(
            self.sections(language), _pick(("Questionnaire plan", "Rencana kuesioner"), _lang(language))
        )

    def summary(self, language: str | None = None) -> str:
        """The short version: method, scale, statements and sample size."""
        lang = _lang(language)
        return render_text(self.sections(lang)[:3], _pick(("Questionnaire plan", "Rencana kuesioner"), lang))

    def to_markdown(self, language: str | None = None) -> str:
        """The plan as Markdown, for a notebook or a document."""
        lang = _lang(language)
        return render_markdown(self.sections(lang), _pick(("Questionnaire plan", "Rencana kuesioner"), lang))

    def _repr_html_(self) -> str:
        lang = _lang(None)
        return render_html(self.sections(lang), _pick(("Questionnaire plan", "Rencana kuesioner"), lang))

    def __str__(self) -> str:
        return self.explain()

    __repr__ = __str__

    # ---- files ------------------------------------------------------------------------------------

    def save_word(
        self, path: str | PathLike[str] = "questionnaire.docx", *, language: str | None = None
    ) -> Path:
        """Save the questionnaire as a Word file (``.docx``) ready to print or adapt, and return its path.

        ``language`` is ``"en"``, ``"id"`` or ``"both"`` (each statement in English with the Bahasa
        Indonesia version under it). Default: the language in use (:func:`plainmetrics.language`).
        The last page, for you only, holds the coding of every answer.
        """
        return _save_word(self, path, language)

    def save_sheet(
        self, path: str | PathLike[str] = "questionnaire.xlsx", *, language: str | None = None
    ) -> Path:
        """Save the questions as a sheet that is easy to copy into Google Forms, and return its path.

        ``.xlsx`` holds three sheets (the form, the codebook and the sample size); ``.csv`` holds the form
        only. Each row is one question, with its Google Forms question type and options.
        """
        return _save_sheet(self, path, language)

    def apps_script(self, *, language: str | None = None) -> str:
        """A Google Apps Script that builds this questionnaire as a Google Form in your own Google account.

        Open https://script.google.com, create a new project, paste the script, and press Run. The form
        is made in your Drive and its link is shown in the log. plainmetrics sends nothing anywhere.
        """
        return _apps_script(self, language)


# ---------------------------------------------------------------------------------------------------
# Building the plan
# ---------------------------------------------------------------------------------------------------


def _as_constructs(constructs: object) -> list[str]:
    if isinstance(constructs, str):
        names = [p.strip() for p in re.split(r"[,;\n]", constructs) if p.strip()]
    elif isinstance(constructs, Mapping):
        names = [str(k) for k in constructs]
    elif isinstance(constructs, Sequence):
        names = [str(c).strip() for c in constructs]
    else:
        names = []
    if not names or any(not n for n in names):
        raise DataProblem(
            _t(
                'List the constructs (the things you measure), for example ["service quality", "price", "loyalty"].',
                'Sebutkan konstruknya (hal yang Anda ukur), misalnya ["kualitas layanan", "harga", "loyalitas"].',
            )
        )
    if len(names) > MAX_CONSTRUCTS:
        raise DataProblem(
            _t(
                f"That is {len(names)} constructs; a student questionnaire works best with at most {MAX_CONSTRUCTS}.",
                f"Itu {len(names)} konstruk; kuesioner mahasiswa paling baik dengan paling banyak {MAX_CONSTRUCTS}.",
            )
        )
    idents = [_identifier(n) for n in names]
    if len(set(idents)) != len(idents):
        dup = next(i for i in idents if idents.count(i) > 1)
        raise DataProblem(
            _t(
                f"The construct {dup!r} is listed twice. Give each construct once.",
                f"Konstruk {dup!r} disebut dua kali. Sebutkan setiap konstruk sekali saja.",
            )
        )
    return names


def _as_pair(value: object, default: Pair) -> Pair:
    if value is None:
        return default
    if isinstance(value, str):
        return (value.strip(), value.strip())
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return (value[0].strip(), value[1].strip())
    raise DataProblem(
        _t(
            'Give the target as text, like "this coffee shop", or as ("this coffee shop", "kedai kopi ini").',
            'Beri target sebagai teks, seperti "kedai kopi ini", atau ("this coffee shop", "kedai kopi ini").',
        )
    )


def _unique_code(base: str, used: set[str]) -> str:
    code = base
    n = 2
    while code in used:
        code = f"{base}{n}"
        n += 1
    used.add(code)
    return code


def _code_from_name(name: str) -> str:
    words = re.findall(r"[A-Za-z]+", name)
    if not words:
        return "C"
    if len(words) == 1:
        return str(words[0])[:3].upper()
    return "".join(str(w)[0] for w in words[:4]).upper()


def _placeholder(i: int, name: str, reverse: bool = False) -> Pair:
    if reverse:
        return (
            f"[Write one reverse-worded statement for {name}: agreeing with it means less {name}.]",
            f"[Tulis satu pernyataan terbalik untuk {name}: setuju berarti {name} lebih rendah.]",
        )
    return (
        f"[Write statement {i} for {name}. Adapt it from a published scale and cite that scale.]",
        f"[Tulis pernyataan {i} untuk {name}. Adaptasi dari skala yang sudah terbit dan kutip skala itu.]",
    )


def _build_constructs(
    names: list[str], items: int, reverse: bool, target: Pair | None, behavior: Pair | None
) -> list[PlannedConstruct]:
    used: set[str] = set()
    out = []
    for name in names:
        known = lib.find(name)
        code = _unique_code(known.code if known else _code_from_name(name), used)
        planned: list[PlannedItem] = []
        if known is not None:
            default = lib.TARGETS[known.kind]
            tgt = default
            if known.kind == "behavior" and behavior is not None:
                tgt = behavior
            elif known.kind in ("offer", "tech", "org") and target is not None:
                tgt = target
            texts = list(known.items[:items])
            for i, (en, idn) in enumerate(texts, start=1):
                planned.append(PlannedItem(f"{code}{i}", lib.fill(en, tgt[0]), lib.fill(idn, tgt[1])))
            if reverse:
                en, idn = known.reverse
                planned.append(
                    PlannedItem(
                        f"{code}{items + 1}_R", lib.fill(en, tgt[0]), lib.fill(idn, tgt[1]), reverse=True
                    )
                )
        else:
            for i in range(1, items + 1):
                en, idn = _placeholder(i, name)
                planned.append(PlannedItem(f"{code}{i}", en, idn))
            if reverse:
                en, idn = _placeholder(items + 1, name, reverse=True)
                planned.append(PlannedItem(f"{code}{items + 1}_R", en, idn, reverse=True))
        out.append(PlannedConstruct(name, _identifier(name), code, known, planned))
    return out


def _resolve(name: str, constructs: list[PlannedConstruct]) -> str:
    want = _identifier(name)
    for con in constructs:
        if want in (con.ident, _identifier(con.known.key) if con.known else ""):
            return con.ident
    hint = closest(want, [c.ident for c in constructs])
    raise DataProblem(
        _t(
            f"{name!r} is not one of your constructs: {[c.ident for c in constructs]}.",
            f"{name!r} bukan salah satu konstruk Anda: {[c.ident for c in constructs]}.",
        )
        + (_t(f" Did you mean {hint!r}?", f" Maksud Anda {hint!r}?") if hint else "")
    )


_ROLES: dict[str, Pair] = {
    "predictor": ("predictor (X)", "prediktor (X)"),
    "outcome": ("outcome (Y)", "hasil (Y)"),
    "mediator": ("mediator (M)", "mediator (M)"),
    "moderator": ("moderator (W)", "moderator (W)"),
    "measured": ("measured construct", "konstruk yang diukur"),
    "compared": ("compared between groups", "dibandingkan antar kelompok"),
}


def _paths(
    technique: str,
    constructs: list[PlannedConstruct],
    outcome: str | None,
    paths: Mapping[str, Sequence[str]] | None,
) -> dict[str, list[str]]:
    names = [c.ident for c in constructs]
    roles = dict.fromkeys(names, "measured")
    result: dict[str, list[str]] = {}
    if technique in ("pls_sem", "sem", "regression", "logistic"):
        if paths:
            if technique not in ("pls_sem", "sem"):
                raise DataProblem(
                    _t(
                        "paths= is for PLS-SEM and CB-SEM. For regression, name the outcome with outcome=.",
                        "paths= untuk PLS-SEM dan CB-SEM. Untuk regresi, sebutkan hasilnya dengan outcome=.",
                    )
                )
            for y, xs in paths.items():
                xs_list = [xs] if isinstance(xs, str) else list(xs)
                ry = _resolve(str(y), constructs)
                result[ry] = [_resolve(str(x), constructs) for x in xs_list]
                if ry in result[ry]:
                    raise DataProblem(
                        _t(
                            f"{ry!r} cannot explain itself.",
                            f"{ry!r} tidak bisa menjelaskan dirinya sendiri.",
                        )
                    )
        else:
            if len(names) < 2:
                raise DataProblem(
                    _t(
                        f"{TECHNIQUES[technique][0]} needs at least two constructs: one or more that explain, and the outcome.",
                        f"{TECHNIQUES[technique][1]} memerlukan minimal dua konstruk: satu atau lebih penjelas, dan hasilnya.",
                    )
                )
            y = _resolve(outcome, constructs) if outcome else names[-1]
            result[y] = [n for n in names if n != y]
        for y, xs in result.items():
            roles[y] = "outcome"
            for x in xs:
                if roles[x] == "measured":
                    roles[x] = "predictor"
        for y in result:
            if any(y in xs for xs in result.values()):
                roles[y] = "mediator"
    elif technique == "mediation":
        if len(names) < 3:
            raise DataProblem(
                _t(
                    "Mediation needs at least three constructs in order: X, the mediator(s), then Y.",
                    "Mediasi memerlukan minimal tiga konstruk berurutan: X, mediator, lalu Y.",
                )
            )
        meds = names[1:-1]
        for m in meds:
            result[m] = [names[0]]
            roles[m] = "mediator"
        result[names[-1]] = [names[0], *meds]
        roles[names[0]], roles[names[-1]] = "predictor", "outcome"
    elif technique == "moderation":
        if len(names) != 3:
            raise DataProblem(
                _t(
                    "Moderation needs exactly three constructs in order: X, the moderator W, then Y.",
                    "Moderasi memerlukan tepat tiga konstruk berurutan: X, moderator W, lalu Y.",
                )
            )
        result[names[2]] = [names[0], names[1]]
        roles.update({names[0]: "predictor", names[1]: "moderator", names[2]: "outcome"})
    elif technique in ("ttest", "anova"):
        roles = dict.fromkeys(names, "compared")
    elif technique == "correlation" and len(names) < 2:
        raise DataProblem(
            _t("A correlation needs at least two constructs.", "Korelasi memerlukan minimal dua konstruk.")
        )
    for con in constructs:
        con.role = _ROLES[roles[con.ident]]
    return result


def _free_parameters(constructs: list[PlannedConstruct]) -> int:
    """Free parameters of the measurement model (CFA with one loading fixed per factor).

    Loadings ``k - m``, residual variances ``k``, factor variances ``m`` and factor covariances
    ``m(m-1)/2`` add up to ``2k + m(m-1)/2``. For the nine Holzinger-Swineford tests on three factors this
    gives 21, as lavaan reports.
    """
    k = sum(len(c.items) for c in constructs)
    m = len(constructs)
    return 2 * k + m * (m - 1) // 2


def inverse_square_root(p_min: float, *, alpha: float = 0.05) -> int:
    """Minimum PLS-SEM sample size by the inverse square root method (Kock & Hadaya, 2018).

    ``n_min > (z / |p_min|)^2`` where ``z`` is 2.486 for 5% significance (2.123 for 10%, 3.168 for 1%)
    at 80% power. With p_min = 0.2 this gives 155, as in Hair et al. (2022).
    """
    z = {0.01: 3.168, 0.05: 2.486, 0.1: 2.123}.get(alpha)
    if z is None:
        raise DataProblem(_t("alpha must be 0.01, 0.05 or 0.1.", "alpha harus 0,01, 0,05 atau 0,1."))
    if not 0 < abs(p_min) < 1:
        raise DataProblem(
            _t(
                "The smallest path coefficient must be between 0 and 1 (0.2 is typical).",
                "Koefisien jalur terkecil harus di antara 0 dan 1 (biasanya 0,2).",
            )
        )
    return int(math.floor((z / abs(p_min)) ** 2)) + 1


def _ceil(x: float) -> int:
    # Round up, but tolerate tiny floating-point noise (52.0000001 -> 53 would be wrong).
    return int(math.ceil(x - 1e-9))


def _power_regression_n(f2: float, predictors: int, tested: int | None = None) -> int:
    from .power import power_regression

    res = power_regression(f2, power=0.8, predictors=predictors, tested=tested)
    return _ceil(float(res.details["n"]))


def _rules(
    technique: str,
    constructs: list[PlannedConstruct],
    paths: dict[str, list[str]],
    effect: float | None,
    groups: int | None,
) -> tuple[list[SampleRule], float | None]:
    k = sum(len(c.items) for c in constructs)
    most_arrows = max((len(v) for v in paths.values()), default=0)
    rules: list[SampleRule] = []
    if technique == "pls_sem":
        p = 0.2 if effect is None else float(effect)
        rules.append(
            SampleRule(
                ("Inverse square root method", "Metode akar kuadrat terbalik"),
                inverse_square_root(p),
                (
                    f"smallest path you want to detect = {p:g}, 5% significance, 80% power",
                    f"jalur terkecil yang ingin dideteksi = {p:g}, signifikansi 5%, daya uji 80%",
                ),
                "kock",
            )
        )
        rules.append(
            SampleRule(
                (
                    "Power for the largest regression in the model",
                    "Daya uji untuk regresi terbesar dalam model",
                ),
                _power_regression_n(0.15, most_arrows),
                (
                    f"{most_arrows} arrow(s) point at one construct, medium effect f2 = 0.15, 80% power",
                    f"{most_arrows} panah menuju satu konstruk, efek sedang f2 = 0,15, daya uji 80%",
                ),
                "hair_pls",
            )
        )
        rules.append(
            SampleRule(
                ("Ten-times rule (old, often too low)", "Aturan sepuluh kali (lama, sering terlalu rendah)"),
                10 * most_arrows,
                (
                    f"10 x the most arrows pointing at one construct ({most_arrows})",
                    f"10 x jumlah panah terbanyak yang menuju satu konstruk ({most_arrows})",
                ),
                "barclay",
                minimum=False,
            )
        )
        return rules, p
    if technique in ("sem", "cfa"):
        q = _free_parameters(constructs)
        rules += [
            SampleRule(
                ("Common rule for SEM", "Aturan umum untuk SEM"),
                200,
                ("at least 200 respondents", "minimal 200 responden"),
                "kline",
            ),
            SampleRule(
                ("10 respondents per free parameter", "10 responden per parameter bebas"),
                10 * q,
                (
                    f"{q} free parameters in the measurement model",
                    f"{q} parameter bebas dalam model pengukuran",
                ),
                "jackson",
            ),
            SampleRule(
                ("20 respondents per free parameter (ideal)", "20 responden per parameter bebas (ideal)"),
                20 * q,
                (f"{q} free parameters", f"{q} parameter bebas"),
                "kline",
                minimum=False,
            ),
        ]
        return rules, None
    if technique == "efa":
        rules += [
            SampleRule(
                ("At least 100 respondents", "Minimal 100 responden"),
                100,
                ("factor analysis is unstable with fewer", "analisis faktor tidak stabil jika kurang"),
                "hair_mda",
            ),
            SampleRule(
                ("5 respondents per statement", "5 responden per pernyataan"),
                5 * k,
                (f"{k} statements", f"{k} pernyataan"),
                "hair_mda",
            ),
            SampleRule(
                ("10 respondents per statement (better)", "10 responden per pernyataan (lebih baik)"),
                10 * k,
                (f"{k} statements", f"{k} pernyataan"),
                "hair_mda",
                minimum=False,
            ),
        ]
        return rules, None
    if technique in ("regression", "mediation"):
        f2 = 0.15 if effect is None else float(effect)
        m = most_arrows
        rules += [
            SampleRule(
                ("Power analysis (as G*Power)", "Analisis daya uji (seperti G*Power)"),
                _power_regression_n(f2, m),
                (
                    f"{m} predictor(s) of the outcome, effect f2 = {f2:g}, 5% significance, 80% power",
                    f"{m} prediktor dari hasil, efek f2 = {f2:g}, signifikansi 5%, daya uji 80%",
                ),
                "faul",
            ),
            SampleRule(
                ("Green's rule: 50 + 8 x predictors", "Aturan Green: 50 + 8 x prediktor"),
                50 + 8 * m,
                (f"{m} predictor(s)", f"{m} prediktor"),
                "green",
            ),
        ]
        return rules, f2
    if technique == "moderation":
        f2 = 0.15 if effect is None else float(effect)
        rules += [
            SampleRule(
                ("Power for the interaction (as G*Power)", "Daya uji untuk interaksi (seperti G*Power)"),
                _power_regression_n(f2, 3, tested=1),
                (
                    f"testing X x W in a model with X, W and X x W, effect f2 = {f2:g}, 80% power",
                    f"menguji X x W dalam model berisi X, W dan X x W, efek f2 = {f2:g}, daya uji 80%",
                ),
                "faul",
            ),
            SampleRule(
                ("Power for a small interaction (safer)", "Daya uji untuk interaksi kecil (lebih aman)"),
                _power_regression_n(0.02, 3, tested=1),
                (
                    "interactions are often small: f2 = 0.02, 80% power",
                    "interaksi sering kecil: f2 = 0,02, daya uji 80%",
                ),
                "cohen",
                minimum=False,
            ),
        ]
        return rules, f2
    if technique == "ttest":
        from .power import power_ttest

        d = 0.5 if effect is None else float(effect)
        per = _ceil(float(power_ttest(d, power=0.8).details["n"]))
        rules.append(
            SampleRule(
                ("Power analysis for a t-test", "Analisis daya uji untuk uji t"),
                2 * per,
                (
                    f"{per} per group, effect d = {d:g}, 5% significance, 80% power",
                    f"{per} per kelompok, efek d = {d:g}, signifikansi 5%, daya uji 80%",
                ),
                "cohen",
            )
        )
        return rules, d
    if technique == "anova":
        from .power import power_anova

        f = 0.25 if effect is None else float(effect)
        g = int(groups or 3)
        per = _ceil(float(power_anova(f, power=0.8, groups=g).details["n"]))
        rules.append(
            SampleRule(
                ("Power analysis for one-way ANOVA", "Analisis daya uji untuk ANOVA satu arah"),
                g * per,
                (
                    f"{g} groups of {per}, effect f = {f:g}, 5% significance, 80% power",
                    f"{g} kelompok berisi {per}, efek f = {f:g}, signifikansi 5%, daya uji 80%",
                ),
                "cohen",
            )
        )
        return rules, f
    if technique == "correlation":
        from .power import power_correlation

        r = 0.3 if effect is None else float(effect)
        rules.append(
            SampleRule(
                ("Power analysis for a correlation", "Analisis daya uji untuk korelasi"),
                _ceil(float(power_correlation(r, power=0.8).details["n"])),
                (
                    f"correlation r = {r:g}, 5% significance, 80% power",
                    f"korelasi r = {r:g}, signifikansi 5%, daya uji 80%",
                ),
                "cohen",
            )
        )
        return rules, r
    if technique == "logistic":
        share = 0.5 if effect is None else float(effect)
        if not 0 < share <= 0.5:
            raise DataProblem(
                _t(
                    "For logistic regression, effect= is the share of the rarer answer (between 0 and 0.5).",
                    "Untuk regresi logistik, effect= adalah proporsi jawaban yang lebih jarang (antara 0 dan 0,5).",
                )
            )
        m = most_arrows
        rules.append(
            SampleRule(
                ("10 events per predictor", "10 kejadian per prediktor"),
                _ceil(10 * m / share),
                (
                    f"{m} predictor(s); the rarer answer is expected from {share:.0%} of people",
                    f"{m} prediktor; jawaban yang lebih jarang diperkirakan dari {share:.0%} orang",
                ),
                "peduzzi",
            )
        )
        return rules, share
    # reliability
    rules.append(
        SampleRule(
            ("Pilot test of the scales", "Uji coba (pilot) skala"),
            30,
            (
                "at least 30 respondents for a first reliability check",
                "minimal 30 responden untuk cek reliabilitas awal",
            ),
            "johanson",
        )
    )
    return rules, None


def _questions(
    technique: str,
    constructs: list[PlannedConstruct],
    target: Pair | None,
    groups: int | None,
    demographics: bool,
    outcome_name: str,
) -> list[Question]:
    out: list[Question] = []
    if demographics:
        out.append(
            Question(
                "age_group",
                "How old are you?",
                "Berapa usia Anda?",
                [
                    ("Under 20", "Di bawah 20"),
                    ("20-29", "20-29"),
                    ("30-39", "30-39"),
                    ("40-49", "40-49"),
                    ("50 or older", "50 atau lebih"),
                ],
            )
        )
        out.append(
            Question(
                "gender",
                "What is your gender?",
                "Apa jenis kelamin Anda?",
                [
                    ("Female", "Perempuan"),
                    ("Male", "Laki-laki"),
                    ("Prefer not to say", "Tidak ingin menyebutkan"),
                ],
            )
        )
        kinds = [c.known.kind for c in constructs if c.known is not None]
        work = sum(k in ("org", "self") for k in kinds) > len(kinds) / 2 if kinds else False
        if work:
            out.append(
                Question(
                    "tenure",
                    "How long have you worked here?",
                    "Sudah berapa lama Anda bekerja di sini?",
                    [
                        ("Less than 1 year", "Kurang dari 1 tahun"),
                        ("1-3 years", "1-3 tahun"),
                        ("4-10 years", "4-10 tahun"),
                        ("More than 10 years", "Lebih dari 10 tahun"),
                    ],
                )
            )
        else:
            tgt = target or (lib.TARGETS["tech"] if "tech" in kinds else lib.TARGETS["offer"])
            out.append(
                Question(
                    "frequency",
                    f"How often do you use or buy from {tgt[0]}?",
                    f"Seberapa sering Anda memakai atau membeli di {tgt[1]}?",
                    [
                        ("Less than once a month", "Kurang dari sebulan sekali"),
                        ("1-3 times a month", "1-3 kali sebulan"),
                        ("Once a week or more", "Seminggu sekali atau lebih"),
                    ],
                )
            )
    if technique in ("ttest", "anova"):
        g = 2 if technique == "ttest" else int(groups or 3)
        letters = "ABCDEFGHIJ"
        out.append(
            Question(
                "group",
                "Which group are you in? [Edit: write your real groups, for example your branches or classes.]",
                "Anda termasuk kelompok mana? [Ubah: tulis kelompok Anda yang sebenarnya, misalnya cabang atau kelas.]",
                [(f"Group {letters[i]}", f"Kelompok {letters[i]}") for i in range(g)],
            )
        )
    if technique == "logistic":
        out.append(
            Question(
                _identifier(outcome_name) + "_yes",
                f"[Edit: write one yes/no question for {outcome_name}, for example 'Have you bought from us in the "
                "last three months?']",
                f"[Ubah: tulis satu pertanyaan ya/tidak untuk {outcome_name}, misalnya 'Apakah Anda membeli dari "
                "kami dalam tiga bulan terakhir?']",
                [("Yes", "Ya"), ("No", "Tidak")],
                kind="yes_no",
            )
        )
    return out


def _notes(
    technique: str, constructs: list[PlannedConstruct], scale_points: int, reverse: bool
) -> list[Pair]:
    notes: list[Pair] = [
        (
            "These statements are freshly written examples. Read the published scale named for each construct, "
            "adapt the statements to your setting and cite that source in your method chapter.",
            "Pernyataan ini adalah contoh yang baru ditulis. Baca skala terbitan yang disebut untuk setiap "
            "konstruk, sesuaikan pernyataannya dengan konteks Anda dan kutip sumber itu di bab metode.",
        ),
        (
            f"Use the same {scale_points}-point scale for every statement, and always put 'strongly disagree' on "
            "the left.",
            f"Pakai skala {scale_points} poin yang sama untuk semua pernyataan, dan selalu letakkan 'sangat tidak "
            "setuju' di kiri.",
        ),
        (
            f"Test the questionnaire on about 30 people first ({CITE['johanson']}): fix any statement they find "
            "unclear, then check reliability with pm.reliability().",
            f"Uji coba kuesioner pada sekitar 30 orang dulu ({CITE['johanson']}): perbaiki pernyataan yang "
            "membingungkan, lalu cek reliabilitas dengan pm.reliability().",
        ),
        (
            "Ask a few experts to rate how well each statement fits its construct before you collect data "
            "(content validity).",
            "Minta beberapa ahli menilai seberapa cocok setiap pernyataan dengan konstruknya sebelum mengambil "
            "data (validitas isi).",
        ),
    ]
    if reverse:
        notes.append(
            (
                "Reverse-worded statements (codes ending in _R) catch careless answers, but they sometimes form a "
                "group of their own. Flip them before analysis, then check their loadings.",
                "Pernyataan terbalik (kode berakhiran _R) membantu menangkap jawaban asal-asalan, tetapi kadang "
                "membentuk kelompok sendiri. Balik skornya sebelum analisis, lalu cek loading-nya.",
            )
        )
    if technique in ("pls_sem", "sem", "cfa") and any(len(c.items) < 3 for c in constructs):
        notes.append(("Use at least 3 statements per construct.", "Pakai minimal 3 pernyataan per konstruk."))
    if technique == "mediation":
        notes.append(
            (
                "The indirect effect is tested with a bootstrap. If you expect small paths, plan for several hundred "
                f"respondents ({CITE['fritz']}).",
                "Efek tidak langsung diuji dengan bootstrap. Jika jalurnya diperkirakan kecil, rencanakan beberapa "
                f"ratus responden ({CITE['fritz']}).",
            )
        )
    if technique in ("ttest", "anova"):
        notes.append(
            (
                "Each construct score is compared between the groups. Try to get about the same number of people in "
                "each group.",
                "Skor setiap konstruk dibandingkan antar kelompok. Usahakan jumlah orang di tiap kelompok hampir "
                "sama.",
            )
        )
    unknown = [c.name for c in constructs if c.known is None]
    if unknown:
        notes.append(
            (
                f"No sample statements are stored for {unknown}. Write them yourself from a published scale; the "
                "file holds placeholders in [brackets].",
                f"Belum ada contoh pernyataan untuk {unknown}. Tulis sendiri dari skala yang sudah terbit; file "
                "berisi tempat kosong dalam [kurung].",
            )
        )
    return notes


def questionnaire(
    technique: str,
    constructs: str | Sequence[str],
    *,
    outcome: str | None = None,
    paths: Mapping[str, Sequence[str]] | None = None,
    items: int | None = None,
    scale_points: int = 5,
    reverse: bool = False,
    effect: float | None = None,
    groups: int | None = None,
    target: str | Pair | None = None,
    behavior: str | Pair | None = None,
    topic: str | Pair | None = None,
    demographics: bool = True,
) -> QuestionnairePlan:
    """Plan a questionnaire for a method: scale, fresh sample statements, sample size, coding and files.

    Parameters
    ----------
    technique : str
        The method you will use: ``"pls_sem"``, ``"sem"``, ``"cfa"``, ``"efa"``, ``"regression"``,
        ``"mediation"``, ``"moderation"``, ``"ttest"``, ``"anova"``, ``"correlation"``, ``"logistic"`` or
        ``"reliability"``. Common names work too: ``"PLS-SEM"``, ``"SmartPLS"``, ``"regresi berganda"``,
        ``"uji t"``.
    constructs : list of str, or text separated by commas
        What you measure, in English or Bahasa Indonesia: ``["service quality", "price", "loyalty"]`` or
        ``"kualitas layanan, harga, loyalitas"``. Put the outcome last (or name it with ``outcome=``). For
        mediation: X, the mediator(s), then Y. For moderation: X, the moderator, then Y.
    outcome : str, optional
        The construct you want to explain (default: the last one).
    paths : dict, optional
        For PLS-SEM and CB-SEM: which constructs explain which, as ``{"loyalty": ["satisfaction"],
        "satisfaction": ["service quality", "price"]}``. Default: every other construct explains the outcome.
    items : int, optional
        Statements per construct, from 3 to 5. Default 4 (5 for EFA, so weak ones can be dropped).
    scale_points : int, default 5
        Points on the agree-disagree scale: 4, 5, 6 or 7.
    reverse : bool, default False
        Add one reverse-worded statement per construct (code ending in ``_R``).
    effect : float, optional
        The effect you want to be able to detect: the smallest path coefficient for PLS-SEM (default 0.2),
        f2 for regression, mediation and moderation (0.15), d for a t-test (0.5), f for ANOVA (0.25), r for
        a correlation (0.3), or the share of the rarer answer for logistic regression (0.5).
    groups : int, optional
        For ANOVA: how many groups you compare (default 3).
    target : str or (str, str), optional
        What respondents rate, put into the statements: ``"this coffee shop"`` or
        ``("this coffee shop", "kedai kopi ini")``. Default: "this company", "this app" or "my organization".
    behavior : str or (str, str), optional
        For attitude, subjective norm and perceived control: the behaviour, such as
        ``("buying organic food", "membeli makanan organik")``.
    topic : str or (str, str), optional
        One line on what the study is about, used in the opening letter.
    demographics : bool, default True
        Add questions on age group, gender and use (or years at work).

    Returns
    -------
    QuestionnairePlan
        Print it to read the plan. ``.save_word()``, ``.save_sheet()`` and ``.apps_script()`` make the
        files, ``.code`` is the analysis code for later and ``.practice_data()`` gives answers to rehearse.

    Raises
    ------
    DataProblem
        With the fix: an unknown method, too few constructs for the method, a path to a construct that is
        not listed, or an option out of range.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> plan = pm.questionnaire("regression", "price, trust, loyalty", target="this coffee shop")
    >>> plan.items[0].code, plan.items[0].en
    ('PRI1', 'The prices at this coffee shop are fair.')
    >>> plan.sample_size
    68
    """
    key = technique_key(technique)
    names = _as_constructs(constructs)
    n_items = _DEFAULT_ITEMS.get(key, 4) if items is None else items
    if not isinstance(n_items, int) or isinstance(n_items, bool) or not 3 <= n_items <= 5:
        raise DataProblem(
            _t(
                "items is the number of statements per construct: 3, 4 or 5. Fewer than 3 cannot show reliability.",
                "items adalah jumlah pernyataan per konstruk: 3, 4 atau 5. Kurang dari 3 tidak bisa menunjukkan reliabilitas.",
            )
        )
    if scale_points not in SCALE_LABELS:
        raise DataProblem(
            _t(
                f"scale_points must be 4, 5, 6 or 7, not {scale_points!r}. 5 is the most common.",
                f"scale_points harus 4, 5, 6 atau 7, bukan {scale_points!r}. Yang paling umum 5.",
            )
        )
    if groups is not None and (not isinstance(groups, int) or not 2 <= groups <= 10):
        raise DataProblem(_t("groups must be between 2 and 10.", "groups harus di antara 2 dan 10."))
    if effect is not None and not (isinstance(effect, (int, float)) and math.isfinite(effect) and effect > 0):
        raise DataProblem(_t("effect must be a number above 0.", "effect harus angka di atas 0."))
    tgt = None if target is None else _as_pair(target, lib.TARGETS["offer"])
    beh = None if behavior is None else _as_pair(behavior, lib.TARGETS["behavior"])
    planned = _build_constructs(names, n_items, bool(reverse), tgt, beh)
    path_map = _paths(key, planned, outcome, paths)
    rules, used_effect = _rules(key, planned, path_map, effect, groups)
    minimum = max(r.n for r in rules if r.minimum)
    outcome_name = next(iter(path_map), planned[-1].ident) if path_map else planned[-1].ident
    questions = _questions(key, planned, tgt, groups, demographics, outcome_name)
    if key == "logistic":
        # The yes/no question replaces the outcome's statements.
        y = next(iter(path_map))
        keep = [c for c in planned if c.ident != y]
        for con in planned:
            if con.ident == y:
                con.role = (
                    "outcome (Y), asked as one yes/no question",
                    "hasil (Y), ditanyakan sebagai satu pertanyaan ya/tidak",
                )
        planned = keep
    default_topic = ("the experience of customers and staff", "pengalaman pelanggan dan karyawan")
    return QuestionnairePlan(
        technique=key,
        constructs=planned,
        scale_points=scale_points,
        paths=path_map,
        rules=rules,
        sample_size=minimum,
        questions=questions,
        notes=_notes(key, planned, scale_points, bool(reverse)),
        topic=_as_pair(topic, default_topic) if topic is not None else default_topic,
        effect=used_effect,
        groups=groups if key == "anova" else (2 if key == "ttest" else None),
    )


# ---------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------


def _plan_sections(plan: QuestionnairePlan, lang: str) -> list[tuple[str, list[str]]]:
    def p(pair: Pair) -> str:
        return _pick(pair, lang)

    labels = plan.scale_labels(lang)
    scale_line = ", ".join(f"{i} = {w}" for i, w in enumerate(labels, start=1))
    out: list[tuple[str, list[str]]] = []
    method_lines = [
        p(plan.method),
        p(
            (
                f"Answer scale: {plan.scale_points}-point agree-disagree (Likert) scale. {scale_line}.",
                f"Skala jawaban: skala setuju-tidak setuju (Likert) {plan.scale_points} poin. {scale_line}.",
            )
        ),
    ]
    if plan.paths:
        arrows = "; ".join(f"{' + '.join(xs)} -> {y}" for y, xs in plan.paths.items())
        method_lines.append(p(("Model: ", "Model: ")) + arrows)
    out.append((p(("Method and scale", "Metode dan skala")), method_lines))
    lines = []
    for con in plan.constructs:
        lines.append(f"{con.title(lang)} [{con.code}] - {p(con.role)}")
        if con.known is not None:
            lines.append("  " + p(con.known.meaning))
        for item in con.items:
            mark = " (R)" if item.reverse else ""
            lines.append(f"  {item.code}{mark}: {item.text(lang)}")
        source = (
            con.known.source
            if con.known
            else p(("(none stored: find a published scale)", "(tidak ada: cari skala yang sudah terbit)"))
        )
        lines.append("  " + p(("Read, adapt and cite: ", "Baca, sesuaikan dan kutip: ")) + source)
    out.append((p(("Statements (freshly written examples)", "Pernyataan (contoh yang baru ditulis)")), lines))
    size_lines = [
        p(
            (
                f"Collect at least {plan.sample_size} complete answers.",
                f"Kumpulkan minimal {plan.sample_size} jawaban lengkap.",
            )
        )
    ]
    for r in plan.rules:
        kind = "" if r.minimum else p((" (better, not required)", " (lebih baik, tidak wajib)"))
        size_lines.append(f"- {p(r.name)}: n = {r.n}{kind}. {p(r.basis)} ({CITE.get(r.source, r.source)}).")
    size_lines.append(
        p(
            (
                "Invite about 20% more people than this: some will not finish.",
                "Undang sekitar 20% lebih banyak dari angka ini: sebagian tidak akan selesai.",
            )
        )
    )
    out.append((p(("Sample size", "Ukuran sampel")), size_lines))
    other = [
        f"{q.code}: {q.text(lang)} ({', '.join(_pick(o, lang) for o in q.options)})" for q in plan.questions
    ]
    if other:
        out.append((p(("Other questions", "Pertanyaan lain")), other))
    coding = [
        p(
            (
                f"Each statement is a column named by its code (for example {plan.items[0].code if plan.items else 'X1'}), "
                f"holding 1 to {plan.scale_points}.",
                f"Setiap pernyataan menjadi kolom bernama kodenya (misalnya {plan.items[0].code if plan.items else 'X1'}), "
                f"berisi 1 sampai {plan.scale_points}.",
            )
        ),
        p(
            (
                "Leave unanswered cells empty. The full codebook is in plan.codebook() and in the saved files.",
                "Biarkan sel yang tidak dijawab kosong. Buku kode lengkap ada di plan.codebook() dan di file yang disimpan.",
            )
        ),
    ]
    if any(i.reverse for i in plan.items):
        coding.append(
            p(
                (
                    f"Flip reverse-worded statements before analysis: new score = {plan.scale_points + 1} - answer.",
                    f"Balik pernyataan terbalik sebelum analisis: skor baru = {plan.scale_points + 1} - jawaban.",
                )
            )
        )
    out.append((p(("Coding", "Pengodean")), coding))
    out.append((p(("Good practice", "Praktik yang baik")), [p(n) for n in plan.notes]))
    out.append(
        (
            p(("What to do next", "Langkah berikutnya")),
            [
                p(
                    (
                        '1. plan.save_word("questionnaire.docx") for a printable questionnaire, or '
                        'plan.save_sheet("questionnaire.xlsx") and plan.apps_script() for Google Forms.',
                        '1. plan.save_word("kuesioner.docx") untuk kuesioner cetak, atau '
                        'plan.save_sheet("kuesioner.xlsx") dan plan.apps_script() untuk Google Forms.',
                    )
                ),
                p(
                    (
                        "2. Rehearse the analysis now with plan.practice_data() (made-up answers) and the code in plan.code.",
                        "2. Latih analisisnya sekarang dengan plan.practice_data() (jawaban buatan) dan kode di plan.code.",
                    )
                ),
                p(
                    (
                        '3. When the real answers are in: pm.read_questionnaire("answers.xlsx") checks them and suggests the next step.',
                        '3. Saat jawaban asli terkumpul: pm.read_questionnaire("jawaban.xlsx") memeriksanya dan menyarankan langkah berikutnya.',
                    )
                ),
            ],
        )
    )
    return out


def render_text(sections: list[tuple[str, list[str]]], title: str) -> str:
    """Plain text: a title, then each heading with its lines."""
    parts = [title, "=" * len(title)]
    for head, lines in sections:
        parts += ["", head, "-" * len(head), *lines]
    return "\n".join(parts)


def render_markdown(sections: list[tuple[str, list[str]]], title: str) -> str:
    """Markdown with a heading per section."""
    parts = [f"### {title}"]
    for head, lines in sections:
        parts += ["", f"**{head}**", ""]
        parts += [line if line.startswith(("- ", "  ")) else line for line in lines]
    return "\n".join(p.replace("  ", "&nbsp;&nbsp;", 1) if p.startswith("  ") else p for p in parts)


def render_html(sections: list[tuple[str, list[str]]], title: str) -> str:
    """HTML for notebooks; every piece of text is escaped."""
    parts = [f"<div><h4>{escape(title)}</h4>"]
    for head, lines in sections:
        parts.append(f"<p><strong>{escape(head)}</strong></p><ul>")
        parts += [f"<li>{escape(line.strip())}</li>" for line in lines]
        parts.append("</ul>")
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------------------------------
# Practice answers
# ---------------------------------------------------------------------------------------------------


def _likert(values: np.ndarray, points: int) -> np.ndarray:
    """Turn standard normal values into 1..points with cut points that give a realistic, slightly agreeing spread."""
    from scipy import stats

    # Answer shares lean to the agree side, as in most customer and staff surveys.
    weights = np.arange(1, points + 1, dtype=float) ** 1.3
    shares = weights / weights.sum()
    cuts = stats.norm.ppf(np.cumsum(shares)[:-1])
    return np.searchsorted(cuts, values) + 1


def _simulate(plan: QuestionnairePlan, n: int, rng: np.random.Generator) -> pd.DataFrame:
    names = [c.ident for c in plan.constructs]
    latent: dict[str, np.ndarray] = {}
    order = list(names)
    paths = {y: [x for x in xs if x in names] for y, xs in plan.paths.items()}
    done: set[str] = set()
    while order:
        for name in list(order):
            parents = paths.get(name, [])
            if all(p in done for p in parents):
                if parents:
                    beta = 0.45 / math.sqrt(len(parents))
                    signal = sum(beta * latent[p] for p in parents)
                    noise_sd = math.sqrt(max(0.2, 1 - float(np.var(signal))))
                    latent[name] = signal + rng.normal(0, noise_sd, n)
                else:
                    latent[name] = rng.normal(0, 1, n)
                done.add(name)
                order.remove(name)
                break
        else:  # a loop in the paths: treat the rest as starting points
            for name in order:
                latent[name] = rng.normal(0, 1, n)
            order = []
    frame: dict[str, Any] = {}
    for q in plan.questions:
        if q.kind == "yes_no":
            xs = next(iter(plan.paths.values()), [])
            z = sum(0.8 * latent[x] for x in xs if x in latent) if xs else np.zeros(n)
            prob = 1 / (1 + np.exp(-np.asarray(z)))
            frame[q.code] = np.where(rng.uniform(size=n) < prob, "Yes", "No")
        elif q.code == "group":
            labels = [o[0] for o in q.options]
            frame[q.code] = rng.choice(labels, size=n)
        else:
            labels = [o[0] for o in q.options]
            frame[q.code] = rng.choice(labels, size=n)
    if "group" in frame and names:
        shift = {label: 0.25 * i for i, label in enumerate(sorted(set(frame["group"])))}
        latent[names[0]] = latent[names[0]] + np.array([shift[g] for g in frame["group"]])
    for con in plan.constructs:
        for item in con.items:
            raw = 0.8 * latent[con.ident] + rng.normal(0, 0.6, n)
            raw = (raw - raw.mean()) / raw.std()
            score = _likert(-raw if item.reverse else raw, plan.scale_points)
            frame[item.code] = score.astype(int)
    return pd.DataFrame(frame)


# ---------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------

_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")


def _clean(text: object) -> str:
    return _BAD_XML.sub("", str(text))


def _cleaned(frame: pd.DataFrame) -> pd.DataFrame:
    """Every cell as text that Word and Excel can hold."""
    return pd.DataFrame({col: [_clean(v) for v in frame[col]] for col in frame.columns})


def save_target(path: str | PathLike[str], suffixes: tuple[str, ...]) -> Path:
    """Check a file name before saving: the right ending, not a folder, and a folder that exists."""
    if not isinstance(path, (str, PathLike)):
        raise DataProblem(
            _t(
                f'Give a file name in quotes, like "questionnaire{suffixes[0]}".',
                f'Beri nama file dalam tanda kutip, seperti "kuesioner{suffixes[0]}".',
            )
        )
    target = Path(path).expanduser()
    if target.suffix.lower() not in suffixes:
        ends = " or ".join(suffixes)
        raise DataProblem(
            _t(
                f"Give a file name that ends in {ends}.",
                f"Beri nama file yang berakhiran {ends.replace(' or ', ' atau ')}.",
            )
        )
    if target.is_dir():
        raise DataProblem(
            _t(f"{target} is a folder, not a file name.", f"{target} adalah folder, bukan nama file.")
        )
    if not target.parent.exists():
        raise DataProblem(
            _t(
                f"The folder {target.parent} does not exist. Create it first or save in the current folder.",
                f"Folder {target.parent} tidak ada. Buat dulu, atau simpan di folder saat ini.",
            )
        )
    return target


def write_atomic(target: Path, write: Callable[[str], None]) -> Path:
    """Write to a temporary file next to ``target``, then move it into place."""
    handle, temp = tempfile.mkstemp(suffix=target.suffix, dir=target.parent)
    os.close(handle)
    try:
        write(temp)
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return target


def _mode(language: str | None) -> str:
    mode = language or _config.mode
    if mode not in _config.MODES:
        raise DataProblem(
            _t(
                f"language must be 'en', 'id' or 'both', not {language!r}.",
                f"language harus 'en', 'id' atau 'both', bukan {language!r}.",
            )
        )
    return mode


def _both(pair: Pair, mode: str) -> str:
    if mode == "both":
        return pair[0] if pair[0] == pair[1] else f"{pair[0]} / {pair[1]}"
    return _pick(pair, mode)


_FORM_WORDS: dict[str, Pair] = {
    "title": ("Questionnaire", "Kuesioner"),
    "dear": ("Dear respondent,", "Responden yang terhormat,"),
    "letter": (
        "Thank you for taking part in this study about {topic}. It takes about {minutes} minutes. There are no "
        "right or wrong answers: we want your honest opinion. Your answers are anonymous and are used only for "
        "research. Taking part is voluntary, and you may stop at any time.",
        "Terima kasih telah ikut serta dalam penelitian tentang {topic}. Pengisian sekitar {minutes} menit. Tidak "
        "ada jawaban benar atau salah: kami ingin pendapat jujur Anda. Jawaban Anda anonim dan hanya dipakai "
        "untuk penelitian. Keikutsertaan bersifat sukarela, dan Anda boleh berhenti kapan saja.",
    ),
    "about": ("About you", "Tentang Anda"),
    "tick": ("Tick one box.", "Centang satu kotak."),
    "how": (
        "For each statement, tick the one number that fits your opinion best:",
        "Untuk setiap pernyataan, centang satu angka yang paling sesuai dengan pendapat Anda:",
    ),
    "part": ("Part", "Bagian"),
    "no": ("Code", "Kode"),
    "statement": ("Statement", "Pernyataan"),
    "thanks": ("Thank you for your time.", "Terima kasih atas waktu Anda."),
    "researcher": (
        "For the researcher only (delete this page before sending)",
        "Khusus peneliti (hapus halaman ini sebelum disebar)",
    ),
    "made": (
        "Sample statements written by plainmetrics; adapt them and cite the published scales.",
        "Contoh pernyataan ditulis oleh plainmetrics; sesuaikan dan kutip skala yang sudah terbit.",
    ),
    "sources": ("Sources to cite", "Sumber yang dikutip"),
}


def _minutes(plan: QuestionnairePlan) -> int:
    return max(5, round((len(plan.items) * 10 + len(plan.questions) * 8) / 60))


def _save_word(plan: QuestionnairePlan, path: str | PathLike[str], language: str | None) -> Path:
    target = save_target(path, (".docx",))
    mode = _mode(language)
    try:
        import docx
        from docx.enum.text import WD_BREAK
        from docx.shared import Pt
    except ImportError as err:
        raise DataProblem(
            _t(
                'A Word file needs python-docx: run  %pip install "plainmetrics[report]"',
                'File Word memerlukan python-docx: jalankan  %pip install "plainmetrics[report]"',
            )
        ) from err

    def w(key: str) -> str:
        return _both(_FORM_WORDS[key], mode)

    doc = docx.Document()
    doc.add_heading(_clean(w("title")), level=0)
    doc.add_paragraph(_clean(w("dear")))
    langs = ["en", "id"] if mode == "both" else [mode]
    for lang in langs:
        letter = _pick(_FORM_WORDS["letter"], lang).format(
            topic=_pick(plan.topic, lang), minutes=_minutes(plan)
        )
        para = doc.add_paragraph(_clean(letter))
        if lang == "id" and mode == "both":
            for run in para.runs:
                run.italic = True
    part = 0
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if plan.questions:
        doc.add_heading(_clean(f"{w('part')} {letters[part]}: {w('about')}"), level=1)
        part += 1
        for q in plan.questions:
            text = q.en if mode == "en" else q.idn if mode == "id" else f"{q.en}\n{q.idn}"
            doc.add_paragraph(_clean(f"{q.code}. {text} ({w('tick')})"))
            for opt in q.options:
                doc.add_paragraph(_clean("\u2610 " + _both(opt, mode)), style="List Bullet")
    labels_en, labels_id = SCALE_LABELS[plan.scale_points]
    for con in plan.constructs:
        doc.add_heading(
            _clean(
                f"{w('part')} {letters[part % 26]}: {_both((con.public_title('en'), con.public_title('id')), mode)}"
            ),
            level=1,
        )
        part += 1
        doc.add_paragraph(_clean(w("how")))
        legend = "; ".join(
            f"{i} = {_both((a, b), mode)}"
            for i, (a, b) in enumerate(zip(labels_en, labels_id, strict=True), start=1)
        )
        doc.add_paragraph(_clean(legend))
        table = doc.add_table(rows=1, cols=2 + plan.scale_points)
        table.style = "Table Grid"
        head = table.rows[0].cells
        head[0].text = _clean(w("no"))
        head[1].text = _clean(w("statement"))
        for i in range(plan.scale_points):
            head[2 + i].text = str(i + 1)
        for item in con.items:
            cells = table.add_row().cells
            cells[0].text = item.code
            if mode == "both":
                cells[1].text = _clean(item.en)
                run = cells[1].add_paragraph().add_run(_clean(item.idn))
                run.italic = True
            else:
                cells[1].text = _clean(item.text(mode))
            for i in range(plan.scale_points):
                cells[2 + i].text = "\u2610"
        doc.add_paragraph()
    doc.add_paragraph(_clean(w("thanks")))
    # Researcher page: coding and sources.
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading(_clean(w("researcher")), level=1)
    book_lang = "id" if mode == "id" else "en"
    book = plan.codebook(book_lang)
    table = doc.add_table(rows=1, cols=len(book.columns))
    table.style = "Table Grid"
    for cell, col in zip(table.rows[0].cells, book.columns, strict=True):
        cell.text = str(col)
    for row in book.itertuples(index=False):
        for cell, value in zip(table.add_row().cells, row, strict=True):
            cell.text = _clean(value)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    doc.add_heading(_clean(w("sources")), level=2)
    seen: list[str] = []
    for con in plan.constructs:
        if con.known is not None and con.known.source not in seen:
            seen.append(con.known.source)
    for src in seen:
        doc.add_paragraph(_clean(src))
    foot = doc.add_paragraph()
    foot.add_run(_clean(w("made"))).italic = True
    return write_atomic(target, doc.save)


def form_rows(plan: QuestionnairePlan, mode: str) -> list[dict[str, str]]:
    """One row per question, in the shape a Google Forms user copies from."""
    rows: list[dict[str, str]] = []
    for q in plan.questions:
        rows.append(
            {
                "section": _both(_FORM_WORDS["about"], mode),
                "code": q.code,
                "question": _both((q.en, q.idn), mode),
                "google_forms_type": "Multiple choice",
                "options": " | ".join(_both(o, mode) for o in q.options),
                "required": "yes",
            }
        )
    labels_en, labels_id = SCALE_LABELS[plan.scale_points]
    scale = " | ".join(
        f"{i} {_both((a, b), mode)}"
        for i, (a, b) in enumerate(zip(labels_en, labels_id, strict=True), start=1)
    )
    for con in plan.constructs:
        for item in con.items:
            rows.append(
                {
                    "section": _both((con.public_title("en"), con.public_title("id")), mode),
                    "code": item.code,
                    "question": _both((item.en, item.idn), mode),
                    "google_forms_type": "Multiple choice grid (one row per statement)",
                    "options": scale,
                    "required": "yes",
                }
            )
    return rows


def _save_sheet(plan: QuestionnairePlan, path: str | PathLike[str], language: str | None) -> Path:
    target = save_target(path, (".xlsx", ".csv"))
    mode = _mode(language)
    form = _cleaned(pd.DataFrame(form_rows(plan, mode)))
    if target.suffix.lower() == ".csv":

        def write_csv(tmp: str) -> None:
            form.to_csv(tmp, index=False, encoding="utf-8-sig")

        return write_atomic(target, write_csv)
    try:
        import openpyxl  # noqa: F401
    except ImportError as err:
        raise DataProblem(
            _t(
                "An .xlsx file needs openpyxl: run  %pip install openpyxl  (or save as .csv).",
                "File .xlsx memerlukan openpyxl: jalankan  %pip install openpyxl  (atau simpan sebagai .csv).",
            )
        ) from err
    book_lang = "id" if mode == "id" else "en"

    def write(tmp: str) -> None:
        with pd.ExcelWriter(tmp, engine="openpyxl") as xl:
            form.to_excel(xl, sheet_name="Google Forms", index=False)
            _cleaned(plan.codebook(book_lang)).to_excel(xl, sheet_name="Codebook", index=False)
            plan.sample_size_table(book_lang).to_excel(xl, sheet_name="Sample size", index=False)

    return write_atomic(target, write)


def _js(text: str) -> str:
    """A JavaScript string literal: JSON escaping, plus the two line separators JSON leaves alone."""
    return (
        json.dumps(_clean(text), ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    )


def _apps_script(plan: QuestionnairePlan, language: str | None) -> str:
    mode = _mode(language)

    def w(key: str) -> str:
        return _both(_FORM_WORDS[key], mode)

    lang0 = "en" if mode in ("en", "both") else "id"
    letter = _pick(_FORM_WORDS["letter"], lang0).format(
        topic=_pick(plan.topic, lang0), minutes=_minutes(plan)
    )
    if mode == "both":
        letter += "\n\n" + _FORM_WORDS["letter"][1].format(topic=plan.topic[1], minutes=_minutes(plan))
    labels_en, labels_id = SCALE_LABELS[plan.scale_points]
    columns = [
        f"{i} {_both((a, b), mode)}"
        for i, (a, b) in enumerate(zip(labels_en, labels_id, strict=True), start=1)
    ]
    lines = [
        "// Made by plainmetrics. Paste into a new project at https://script.google.com and press Run.",
        "// It creates a Google Form in your own Drive and writes its links in the log.",
        "function createQuestionnaire() {",
        f"  var form = FormApp.create({_js(w('title'))});",
        f"  form.setDescription({_js(w('dear') + chr(10) + letter)});",
        "  form.setCollectEmail(false);",
    ]
    if plan.questions:
        lines.append(f"  form.addSectionHeaderItem().setTitle({_js(w('about'))});")
        for q in plan.questions:
            choices = ", ".join(_js(_both(o, mode)) for o in q.options)
            lines.append(
                f"  form.addMultipleChoiceItem().setTitle({_js(_both((q.en, q.idn), mode))})"
                f".setChoiceValues([{choices}]).setRequired(true);"
            )
    cols = ", ".join(_js(c) for c in columns)
    for con in plan.constructs:
        rows = ", ".join(_js(_both((i.en, i.idn), mode)) for i in con.items)
        lines.append(
            f"  form.addGridItem().setTitle({_js(_both((con.public_title('en'), con.public_title('id')), mode))})"
            f".setHelpText({_js(w('how'))}).setRows([{rows}]).setColumns([{cols}]).setRequired(true);"
        )
    lines += [
        "  Logger.log('Share this link with respondents: ' + form.getPublishedUrl());",
        "  Logger.log('Edit the form here: ' + form.getEditUrl());",
        "}",
        "",
    ]
    return "\n".join(lines)
