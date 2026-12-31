"""Building blocks of the decision advisor: messages, options, decisions, reports.

The advice itself is written in :mod:`plainmetrics.advisor`. This module
holds the objects it returns and how they are printed, in English or
Bahasa Indonesia.
"""

from __future__ import annotations

import string
import textwrap
from dataclasses import dataclass, field
from html import escape
from typing import Any

from . import _config
from ._result import WIDTH, Report, Result, _md_escape


class Msg:
    """A sentence in English and Bahasa Indonesia, with values filled in on demand.

    Values can be plain text, numbers or other :class:`Msg` objects, which are
    shown in the same language.
    """

    __slots__ = ("en", "id", "params")

    def __init__(self, en: str, id: str, **params: Any) -> None:  # noqa: A002 - "id" is the language code
        # The two languages may use different values (grammar differs), but every
        # value either text uses must be given.
        fields = {f for text in (en, id) for _, f, _, _ in string.Formatter().parse(text) if f}
        missing = fields - set(params)
        if missing:
            raise ValueError(f"Missing values for {sorted(missing)} in: {en}")
        self.en = en
        self.id = id
        self.params = params

    def render(self, language: str = "en") -> str:
        template = self.id if language == "id" else self.en
        values = {k: (v.render(language) if isinstance(v, Msg) else v) for k, v in self.params.items()}
        return template.format(**values)

    def __add__(self, other: Msg) -> Msg:
        return Msg("{a} {b}", "{a} {b}", a=self, b=other)

    def __str__(self) -> str:
        return self.render(_config.language)

    def __repr__(self) -> str:
        return f"Msg({self.render('en')!r})"


def join(parts: list[Msg]) -> Msg:
    """Join messages with spaces into one message."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return Msg("", "")
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def and_list(items: list[str]) -> Msg:
    """'a', 'a and b', 'a, b and c' in either language."""
    items = [str(i) for i in items]
    if not items:
        return Msg("", "")
    if len(items) == 1:
        return Msg("{a}", "{a}", a=items[0])
    head = ", ".join(items[:-1])
    return Msg("{h} and {t}", "{h} dan {t}", h=head, t=items[-1])


LABELS: dict[str, tuple[str, str]] = {
    "evidence": ("What the checks say", "Apa kata pemeriksaan"),
    "situation": ("Weighing it up", "Menimbang semuanya"),
    "options": ("Your options", "Pilihan Anda"),
    "when": ("Fits when", "Cocok bila"),
    "gains": ("You gain", "Yang Anda dapat"),
    "costs": ("It costs", "Yang Anda korbankan"),
    "code": ("Code", "Kode"),
    "suggested": ("Suggested for your data", "Saran untuk data Anda"),
    "why": ("Why", "Alasannya"),
    "links": ("Also note", "Perhatikan juga"),
    "next_step": ("Next step", "Langkah berikutnya"),
    "sources": ("Sources", "Sumber"),
    "no_pick": (
        "No single pick: the choice depends on what you know about your study.",
        "Tidak ada satu pilihan: keputusan bergantung pada apa yang Anda ketahui tentang penelitian Anda.",
    ),
}

STATUS: dict[str, tuple[str, str, str]] = {
    # status -> (mark, English, Indonesian)
    "mixed": ("[~~]", "mixed results", "hasil campuran"),
    "problem": ("[!!]", "problem found", "ada masalah"),
    "watch": ("[..]", "worth a look", "perlu dilihat"),
    "unclear": ("[??]", "unclear result", "hasil belum jelas"),
    "choice": ("[>>]", "a choice to make", "ada pilihan yang perlu diambil"),
}

#: Full references for the sources the advice cites.
SOURCES: dict[str, str] = {
    "wooldridge": "Wooldridge, J. M. (2020). Introductory Econometrics: A Modern Approach (7th ed.). Cengage.",
    "wooldridge2010": (
        "Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data (2nd ed.). MIT Press."
    ),
    "gujarati": "Gujarati, D. N., & Porter, D. C. (2009). Basic Econometrics (5th ed.). McGraw-Hill.",
    "hair": (
        "Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). Multivariate Data Analysis "
        "(8th ed.). Cengage."
    ),
    "obrien": (
        "O'Brien, R. M. (2007). A caution regarding rules of thumb for variance inflation factors. "
        "Quality & Quantity, 41(5), 673-690."
    ),
    "iacobucci": (
        "Iacobucci, D., Schneider, M. J., Popovich, D. L., & Bakamitsos, G. A. (2016). Mean centering helps "
        "alleviate 'micro' but not 'macro' multicollinearity. Behavior Research Methods, 48(4), 1308-1317."
    ),
    "long_ervin": (
        "Long, J. S., & Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear "
        "regression model. The American Statistician, 54(3), 217-224."
    ),
    "newey_west": (
        "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and "
        "autocorrelation consistent covariance matrix. Econometrica, 55(3), 703-708."
    ),
    "newey_west_1994": (
        "Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. "
        "Review of Economic Studies, 61(4), 631-653."
    ),
    "lumley": (
        "Lumley, T., Diehr, P., Emerson, S., & Chen, L. (2002). The importance of the normality assumption in "
        "large public health data sets. Annual Review of Public Health, 23, 151-169."
    ),
    "razali_wah": (
        "Razali, N. M., & Wah, Y. B. (2011). Power comparisons of Shapiro-Wilk, Kolmogorov-Smirnov, Lilliefors "
        "and Anderson-Darling tests. Journal of Statistical Modeling and Analytics, 2(1), 21-33."
    ),
    "yap_sim": (
        "Yap, B. W., & Sim, C. H. (2011). Comparisons of various types of normality tests. Journal of "
        "Statistical Computation and Simulation, 81(12), 2141-2155."
    ),
    "bulmer": "Bulmer, M. G. (1979). Principles of Statistics. Dover.",
    "efron": "Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.",
    "cook": "Cook, R. D. (1977). Detection of influential observation in linear regression. Technometrics, 19(1), 15-18.",
    "cook_weisberg": "Cook, R. D., & Weisberg, S. (1982). Residuals and Influence in Regression. Chapman & Hall.",
    "fox": "Fox, J. (2016). Applied Regression Analysis and Generalized Linear Models (3rd ed.). Sage.",
    "aguinis": (
        "Aguinis, H., Gottfredson, R. K., & Joo, H. (2013). Best-practice recommendations for defining, "
        "identifying, and handling outliers. Organizational Research Methods, 16(2), 270-301."
    ),
    "hosmer": (
        "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). Wiley."
    ),
    "paul": (
        "Paul, P., Pennell, M. L., & Lemeshow, S. (2013). Standardizing the power of the Hosmer-Lemeshow "
        "goodness of fit test in large data sets. Statistics in Medicine, 32(1), 67-80."
    ),
    "firth": "Firth, D. (1993). Bias reduction of maximum likelihood estimates. Biometrika, 80(1), 27-38.",
    "heinze": (
        "Heinze, G., & Schemper, M. (2002). A solution to the problem of separation in logistic regression. "
        "Statistics in Medicine, 21(16), 2409-2419."
    ),
    "cameron_trivedi": (
        "Cameron, A. C., & Trivedi, P. K. (2013). Regression Analysis of Count Data (2nd ed.). "
        "Cambridge University Press."
    ),
    "cameron_miller": (
        "Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. "
        "Journal of Human Resources, 50(2), 317-372."
    ),
    "staiger_stock": (
        "Staiger, D., & Stock, J. H. (1997). Instrumental variables regression with weak instruments. "
        "Econometrica, 65(3), 557-586."
    ),
    "stock_yogo": (
        "Stock, J. H., & Yogo, M. (2005). Testing for weak instruments in linear IV regression. In D. W. K. "
        "Andrews & J. H. Stock (Eds.), Identification and Inference for Econometric Models (pp. 80-108). "
        "Cambridge University Press."
    ),
    "kpss": (
        "Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of "
        "stationarity against the alternative of a unit root. Journal of Econometrics, 54(1-3), 159-178."
    ),
    "granger_newbold": (
        "Granger, C. W. J., & Newbold, P. (1974). Spurious regressions in econometrics. Journal of "
        "Econometrics, 2(2), 111-120."
    ),
    "perron": (
        "Perron, P. (1989). The great crash, the oil price shock, and the unit root hypothesis. "
        "Econometrica, 57(6), 1361-1401."
    ),
    "enders": "Enders, W. (2015). Applied Econometric Time Series (4th ed.). Wiley.",
    "engle_granger": (
        "Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, "
        "estimation, and testing. Econometrica, 55(2), 251-276."
    ),
    "vehtari_rhat": (
        "Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Burkner, P.-C. (2021). Rank-normalization, "
        "folding, and localization: An improved R-hat for assessing convergence of MCMC. Bayesian Analysis, "
        "16(2), 667-718."
    ),
    "betancourt": "Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. arXiv:1701.02434.",
    "gelman_workflow": "Gelman, A., Vehtari, A., Simpson, D., et al. (2020). Bayesian workflow. arXiv:2011.01808.",
    "vehtari_loo": (
        "Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out "
        "cross-validation and WAIC. Statistics and Computing, 27(5), 1413-1432."
    ),
}

#: Short in-text citations for the sources above.
CITE: dict[str, str] = {
    "wooldridge": "Wooldridge, 2020",
    "wooldridge2010": "Wooldridge, 2010",
    "gujarati": "Gujarati & Porter, 2009",
    "hair": "Hair et al., 2019",
    "obrien": "O'Brien, 2007",
    "iacobucci": "Iacobucci et al., 2016",
    "long_ervin": "Long & Ervin, 2000",
    "newey_west": "Newey & West, 1987",
    "newey_west_1994": "Newey & West, 1994",
    "lumley": "Lumley et al., 2002",
    "razali_wah": "Razali & Wah, 2011",
    "yap_sim": "Yap & Sim, 2011",
    "bulmer": "Bulmer, 1979",
    "efron": "Efron & Tibshirani, 1993",
    "cook": "Cook, 1977",
    "cook_weisberg": "Cook & Weisberg, 1982",
    "fox": "Fox, 2016",
    "aguinis": "Aguinis et al., 2013",
    "hosmer": "Hosmer et al., 2013",
    "paul": "Paul et al., 2013",
    "firth": "Firth, 1993",
    "heinze": "Heinze & Schemper, 2002",
    "cameron_trivedi": "Cameron & Trivedi, 2013",
    "cameron_miller": "Cameron & Miller, 2015",
    "staiger_stock": "Staiger & Stock, 1997",
    "stock_yogo": "Stock & Yogo, 2005",
    "kpss": "Kwiatkowski et al., 1992",
    "granger_newbold": "Granger & Newbold, 1974",
    "perron": "Perron, 1989",
    "enders": "Enders, 2015",
    "engle_granger": "Engle & Granger, 1987",
    "vehtari_rhat": "Vehtari et al., 2021",
    "betancourt": "Betancourt, 2017",
    "gelman_workflow": "Gelman et al., 2020",
    "vehtari_loo": "Vehtari et al., 2017",
}

ISSUES: dict[str, tuple[str, str]] = {
    "multicollinearity": (
        "Overlapping predictors (multicollinearity)",
        "Prediktor yang tumpang tindih (multikolinearitas)",
    ),
    "heteroskedasticity": (
        "Uneven spread of the errors (heteroskedasticity)",
        "Sebaran galat yang tidak rata (heteroskedastisitas)",
    ),
    "normality": ("Bell shape (normality)", "Bentuk lonceng (normalitas)"),
    "autocorrelation": (
        "Errors linked over time (autocorrelation)",
        "Galat yang saling terkait antarwaktu (autokorelasi)",
    ),
    "functional_form": ("Shape of the model (functional form)", "Bentuk model (bentuk fungsi)"),
    "influence": (
        "Rows with an outsized pull (influential observations)",
        "Baris dengan pengaruh besar (observasi berpengaruh)",
    ),
    "binary": ("Fit of the yes/no model", "Kecocokan model ya/tidak"),
    "count": ("Fit of the count model", "Kecocokan model data cacah"),
    "panel": (
        "Panel model choice (pooled, fixed or random effects)",
        "Pilihan model panel (pooled, fixed atau random effects)",
    ),
    "iv": ("Instrumental variables", "Variabel instrumen"),
    "stationarity": ("Does the series wander? (stationarity)", "Apakah deret mengembara? (stasioneritas)"),
    "cointegration": (
        "Long-run link between series (cointegration)",
        "Hubungan jangka panjang antarderet (kointegrasi)",
    ),
    "bayes_sampling": (
        "Did the sampler work? (Bayesian convergence)",
        "Apakah sampler bekerja? (konvergensi Bayesian)",
    ),
    "bayes_fit": ("Does the Bayesian model fit the data?", "Apakah model Bayesian cocok dengan data?"),
}


def _lab(key: str, language: str) -> str:
    en, id_ = LABELS[key]
    return id_ if language == "id" else en


def _lang(language: str | None) -> str:
    return _config.check_language(language or _config.language)


def _fill(label: str, text: str, indent: str = "") -> str:
    prefix = f"{indent}{label}: " if label else indent
    return textwrap.fill(
        text,
        width=WIDTH,
        initial_indent=prefix,
        subsequent_indent=" " * (len(indent) + 2),
        break_on_hyphens=False,
    )


@dataclass
class Option:
    """One way to respond to what the checks found.

    Attributes
    ----------
    letter : str
        "A", "B", "C" or "D".
    code : str
        Python code to try the option, when there is a simple one.
    """

    letter: str
    label_msg: Msg
    when_msg: Msg
    gains_msg: Msg
    costs_msg: Msg
    code: str = ""
    writeup_msg: Msg | None = None
    #: A short tag for the remedy (for example "log"), so that the write-up
    #: mentions a remedy suggested by two families only once.
    remedy: str = ""

    def text(self, part: str, language: str | None = None) -> str:
        """One part ("label", "when", "gains", "costs" or "writeup") in the chosen language."""
        msg = getattr(self, f"{part}_msg")
        return "" if msg is None else msg.render(_lang(language))

    @property
    def label(self) -> str:
        return self.text("label")

    @property
    def when(self) -> str:
        return self.text("when")

    @property
    def gains(self) -> str:
        return self.text("gains")

    @property
    def costs(self) -> str:
        return self.text("costs")

    def to_dict(self, language: str | None = None) -> dict[str, Any]:
        return {
            "letter": self.letter,
            "label": self.text("label", language),
            "when": self.text("when", language),
            "gains": self.text("gains", language),
            "costs": self.text("costs", language),
            "code": self.code,
        }


def option(
    letter: str,
    label: Msg | tuple,
    when: Msg | tuple,
    gains: Msg | tuple,
    costs: Msg | tuple,
    code: str = "",
    writeup: Msg | tuple | None = None,
    remedy: str = "",
) -> Option:
    """Build an :class:`Option`; each text is a :class:`Msg` or an ``(en, id)`` tuple.

    Shared by every advice module so the options are built one way.
    """

    def m(x: Msg | tuple) -> Msg:
        return x if isinstance(x, Msg) else Msg(*x)

    return Option(
        letter=letter,
        label_msg=m(label),
        when_msg=m(when),
        gains_msg=m(gains),
        costs_msg=m(costs),
        code=code,
        writeup_msg=m(writeup) if writeup else None,
        remedy=remedy,
    )


@dataclass
class Decision:
    """A weighed reading of one family of checks, with options and a pick.

    Attributes
    ----------
    issue : str
        Which family of checks, for example ``"multicollinearity"``.
    status : str
        ``"mixed"`` (some checks flag a problem, others do not), ``"problem"``
        (the checks agree), ``"watch"`` (nothing serious, but worth a look),
        ``"unclear"`` or ``"choice"`` (a choice between models, such as fixed
        or random effects).
    results : list of Result
        The checks this decision weighs.
    options : list of Option
        The ways to respond, labelled A, B, C, D.
    recommended : str or None
        The letter of the option that suits these data, or None when the
        choice depends on things the data cannot show.
    sources : list of str
        Keys of the textbook and article sources behind the advice. See
        :attr:`references`.
    details : dict
        Numbers the advice used, such as the joint F test of overlapping
        predictors.
    """

    issue: str
    status: str
    results: list[Result]
    options: list[Option]
    recommended: str | None
    situation_msg: Msg
    why_msg: Msg
    next_msg: Msg
    sources: list[str] = field(default_factory=list)
    links: list[Msg] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    title_msg: Msg | None = None

    # -- text ------------------------------------------------------------------------------------
    def text(self, part: str, language: str | None = None) -> str:
        """One part ("title", "situation", "why" or "next_step") in the chosen language."""
        language = _lang(language)
        if part == "title":
            if self.title_msg is not None:
                return self.title_msg.render(language)
            en, id_ = ISSUES.get(self.issue, (self.issue, self.issue))
            return id_ if language == "id" else en
        if part == "next_step":
            return self.next_msg.render(language)
        if part == "links":
            return " ".join(m.render(language) for m in self.links)
        return getattr(self, f"{part}_msg").render(language)

    @property
    def title(self) -> str:
        return self.text("title")

    @property
    def situation(self) -> str:
        return self.text("situation")

    @property
    def why(self) -> str:
        return self.text("why")

    @property
    def next_step(self) -> str:
        return self.text("next_step")

    @property
    def mixed(self) -> bool:
        """True when some checks flag a problem and others do not."""
        return self.status == "mixed"

    def option(self, letter: str | None = None) -> Option:
        """The option with this letter; by default the recommended one."""
        letter = letter or self.recommended
        for o in self.options:
            if o.letter == letter:
                return o
        raise KeyError(f"No option {letter!r}. Options: {[o.letter for o in self.options]}.")

    @property
    def references(self) -> list[str]:
        """Full references for the sources behind this advice."""
        return [SOURCES.get(s, s) for s in self.sources]

    def status_text(self, language: str | None = None) -> str:
        _, en, id_ = STATUS[self.status]
        return id_ if _lang(language) == "id" else en

    @property
    def mark(self) -> str:
        return STATUS[self.status][0]

    def short(self, language: str | None = None) -> str:
        """One line: mark, issue, and the suggested option."""
        language = _lang(language)
        line = f"{self.mark} {self.text('title', language)} ({self.status_text(language)})"
        if self.recommended:
            word = "Saran" if language == "id" else "Suggested"
            line += f". {word}: {self.recommended}. {self.option().text('label', language)}"
        return line

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The whole decision as text.

        ``level="researcher"`` lists the options by name only; the other
        levels say when each option fits, what it gains and what it costs.
        """
        level = _config.check_level(level or _config.level)
        language = _lang(language)
        lab = lambda k: _lab(k, language)  # noqa: E731
        out = [f"{self.mark} {self.text('title', language)}: {self.status_text(language)}", ""]
        if self.results:
            out.append(f"{lab('evidence')}:")
            for r in self.results:
                out.append(
                    textwrap.fill(
                        r.short(language), width=WIDTH, initial_indent="  ", subsequent_indent="       "
                    )
                )
        out.append(_fill(lab("situation"), self.text("situation", language)))
        out.append(f"{lab('options')}:")
        for o in self.options:
            star = " *" if o.letter == self.recommended else ""
            out.append(_fill("", f"{o.letter}. {o.text('label', language)}{star}", indent="  "))
            if level != "researcher":
                out.append(_fill(lab("when"), o.text("when", language), indent="     "))
                out.append(_fill(lab("gains"), o.text("gains", language), indent="     "))
                out.append(_fill(lab("costs"), o.text("costs", language), indent="     "))
            if o.code:
                out.append(f"     {lab('code')}: {o.code}")
        if self.recommended:
            out.append(
                _fill(lab("suggested"), f"{self.recommended}. {self.option().text('label', language)}")
            )
        else:
            out.append(_fill(lab("suggested"), lab("no_pick")))
        out.append(_fill(lab("why"), self.text("why", language)))
        if self.links:
            out.append(_fill(lab("links"), self.text("links", language)))
        out.append(_fill(lab("next_step"), self.text("next_step", language)))
        if self.sources and level != "researcher":
            out.append(_fill(lab("sources"), "; ".join(CITE.get(s, s) for s in self.sources)))
        return "\n".join(out)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = _lang(language)
        level = _config.check_level(level or _config.level)
        lab = lambda k: _lab(k, language)  # noqa: E731
        e = _md_escape
        lines = [f"#### {e(self.text('title', language))} ({e(self.status_text(language))})", ""]
        if self.results:
            lines.append(f"**{lab('evidence')}:**")
            lines += [f"- {e(r.short(language))}" for r in self.results]
            lines.append("")
        lines += [
            f"**{lab('situation')}:** {e(self.text('situation', language))}",
            "",
            f"**{lab('options')}:**",
        ]
        for o in self.options:
            star = " (suggested)" if o.letter == self.recommended and language == "en" else ""
            if o.letter == self.recommended and language == "id":
                star = " (disarankan)"
            lines.append(f"- **{o.letter}. {e(o.text('label', language))}**{star}")
            if level != "researcher":
                lines.append(f"  - {lab('when')}: {e(o.text('when', language))}")
                lines.append(f"  - {lab('gains')}: {e(o.text('gains', language))}")
                lines.append(f"  - {lab('costs')}: {e(o.text('costs', language))}")
            if o.code:
                lines.append(f"  - {lab('code')}: `{o.code}`")
        lines.append("")
        pick = (
            f"{self.recommended}. {self.option().text('label', language)}"
            if self.recommended
            else lab("no_pick")
        )
        lines.append(f"**{lab('suggested')}:** {e(pick)}")
        lines.append(f"**{lab('why')}:** {e(self.text('why', language))}")
        if self.links:
            lines.append(f"**{lab('links')}:** {e(self.text('links', language))}")
        lines.append(f"**{lab('next_step')}:** {e(self.text('next_step', language))}")
        if self.sources:
            lines.append(f"**{lab('sources')}:** {e('; '.join(CITE.get(s, s) for s in self.sources))}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        language = _lang(None)
        lab = lambda k: escape(_lab(k, language))  # noqa: E731
        bold = " style='font-weight:bold'"
        opts = "".join(
            f"<li{bold if o.letter == self.recommended else ''}>"
            f"{escape(o.letter)}. {escape(o.text('label', language))}"
            f"<div style='font-weight:normal'>{lab('when')}: {escape(o.text('when', language))}<br>"
            f"{lab('gains')}: {escape(o.text('gains', language))}<br>"
            f"{lab('costs')}: {escape(o.text('costs', language))}"
            + (f"<br><code>{escape(o.code)}</code>" if o.code else "")
            + "</div></li>"
            for o in self.options
        )
        pick = (
            f"{self.recommended}. {self.option().text('label', language)}"
            if self.recommended
            else _lab("no_pick", language)
        )
        evidence = "".join(f"<li>{escape(r.short(language))}</li>" for r in self.results)
        return (
            "<div style='border-left:4px solid #6d28d9;padding:4px 10px;margin:6px 0'>"
            f"<div><strong>{escape(self.text('title', language))}</strong> "
            f"<span style='color:#6d28d9'>{escape(self.status_text(language))}</span></div>"
            + (f"<div>{lab('evidence')}:<ul>{evidence}</ul></div>" if evidence else "")
            + f"<p>{escape(self.text('situation', language))}</p>"
            f"<div>{lab('options')}:<ul>{opts}</ul></div>"
            f"<p><strong>{lab('suggested')}:</strong> {escape(pick)}<br>"
            f"<strong>{lab('why')}:</strong> {escape(self.text('why', language))}</p>"
            + (
                f"<p><em>{lab('links')}: {escape(self.text('links', language))}</em></p>"
                if self.links
                else ""
            )
            + f"<p><strong>{lab('next_step')}:</strong> {escape(self.text('next_step', language))}</p>"
            + (
                f"<p style='font-size:smaller'>{lab('sources')}: {escape('; '.join(CITE.get(s, s) for s in self.sources))}</p>"
                if self.sources
                else ""
            )
            + "</div>"
        )

    def to_dict(self, language: str | None = None) -> dict[str, Any]:
        """The decision as a plain dictionary (handy for JSON or tables)."""
        language = _lang(language)
        return {
            "issue": self.issue,
            "title": self.text("title", language),
            "status": self.status,
            "tests": [r.test for r in self.results],
            "flagged": [r.test for r in self.results if r.problem is True],
            "situation": self.text("situation", language),
            "options": [o.to_dict(language) for o in self.options],
            "recommended": self.recommended,
            "why": self.text("why", language),
            "links": [m.render(language) for m in self.links],
            "next_step": self.text("next_step", language),
            "sources": [SOURCES.get(s, s) for s in self.sources],
            "details": dict(self.details),
        }

    def __str__(self) -> str:
        return self.explain()


@dataclass
class DecisionReport(Report):
    """The result of :func:`plainmetrics.advise`.

    It is a :class:`Report` (so ``.results``, ``.problems`` and
    ``.write_up()`` work as before) with a :class:`Decision` for each family
    of checks that needs one.

    Attributes
    ----------
    decisions : list of Decision
        One per family of checks that found a problem, gave mixed results
        or needs a choice between models.
    clear : list of str
        Families of checks where every check was fine, so no decision is needed.
    """

    decisions: list[Decision] = field(default_factory=list)
    clear: list[str] = field(default_factory=list)

    def decision(self, issue: str) -> Decision:
        """The decision for one family of checks, for example ``"normality"``."""
        for d in self.decisions:
            if d.issue == issue:
                return d
        have = [d.issue for d in self.decisions]
        raise KeyError(f"No decision for {issue!r}. Decisions: {have}.")

    @property
    def mixed(self) -> list[Decision]:
        """Decisions where some checks flag a problem and others do not."""
        return [d for d in self.decisions if d.status == "mixed"]

    def _head(self, language: str) -> str:
        n = len(self.decisions)
        m = len(self.mixed)
        if language == "id":
            if n == 0:
                return "Penasihat keputusan: tidak ada keputusan yang perlu diambil."
            head = f"Penasihat keputusan: {n} keputusan perlu diambil"
            return head + (f" ({m} dengan hasil campuran)." if m else ".")
        if n == 0:
            return "Decision advisor: no decisions to make."
        head = f"Decision advisor: {n} decision{'s' if n != 1 else ''} to make"
        return head + (f" ({m} with mixed results)." if m else ".")

    def _clear_line(self, language: str) -> str:
        names = [ISSUES.get(c, (c, c))[1 if language == "id" else 0] for c in self.clear]
        word = "Tidak perlu keputusan" if language == "id" else "No decision needed"
        return f"{word}: {'; '.join(names)}."

    def summary(self, language: str | None = None) -> str:
        """One line per decision, with the suggested option."""
        from ._i18n import label, report_text

        language = _lang(language)
        lines = [self._head(language), ""]
        for d in self.decisions:
            lines.append(textwrap.fill(d.short(language), width=WIDTH, subsequent_indent="     "))
        if self.clear:
            if self.decisions:
                lines.append("")
            lines.append(textwrap.fill(self._clear_line(language), width=WIDTH, subsequent_indent="  "))
        note_word = label("Note", language)
        for note in self.notes:
            lines.append(
                textwrap.fill(
                    f"{note_word}: {report_text(note, language)}",
                    width=WIDTH,
                    subsequent_indent=" " * (len(note_word) + 2),
                )
            )
        return "\n".join(lines)

    def explain(self, level: str | None = None, language: str | None = None) -> str:
        """The summary followed by every decision in full."""
        blocks = [self.summary(language)] + [d.explain(level, language) for d in self.decisions]
        return ("\n\n" + "=" * WIDTH + "\n").join(blocks)

    def to_markdown(self, level: str | None = None, language: str | None = None) -> str:
        language = _lang(language)
        parts = [f"### {_md_escape(self._head(language))}", ""]
        parts += [f"- {_md_escape(d.short(language))}" for d in self.decisions]
        if self.clear:
            parts.append(f"- {_md_escape(self._clear_line(language))}")
        for d in self.decisions:
            parts += ["", d.to_markdown(level, language)]
        return "\n".join(parts)

    def _repr_html_(self) -> str:
        language = _lang(None)
        clear = f"<p>{escape(self._clear_line(language))}</p>" if self.clear else ""
        return (
            f"<div><h4 style='margin:4px 0'>{escape(self._head(language))}</h4>"
            + "".join(d._repr_html_() for d in self.decisions)
            + clear
            + "</div>"
        )

    def to_dict(self, language: str | None = None) -> dict[str, Any]:
        """Every decision as plain dictionaries."""
        return {
            "decisions": [d.to_dict(language) for d in self.decisions],
            "clear": list(self.clear),
            "notes": list(self.notes),
        }

    def write_up(self, language: str | None = None) -> str:
        """A methods paragraph for the checks, then wording for the suggested choices.

        The first paragraph describes what the checks found, as
        :meth:`Report.write_up` does. The second gives one sentence per
        suggested choice, worded as if you had applied it. It is a template:
        plainmetrics cannot know what you did, so edit it to match.
        """
        from .writeup import write_up

        language = _lang(language)
        base = write_up(self) if self.results else ""
        sentences = []
        used: set[str] = set()
        for d in self.decisions:
            if d.recommended:
                o = d.option()
                if o.writeup_msg is None or (o.remedy and o.remedy in used):
                    continue
                if o.remedy:
                    used.add(o.remedy)
                sentences.append(o.writeup_msg.render(language))
        if not sentences:
            return base
        lead = (
            "Jika Anda mengikuti pilihan yang disarankan, Anda bisa menuliskannya seperti ini (sesuaikan dengan "
            "yang benar-benar Anda lakukan):"
            if language == "id"
            else "If you follow the suggested choices, you can describe them like this (edit to match what you did):"
        )
        choices = lead + " " + " ".join(sentences)
        return f"{base}\n\n{choices}" if base else choices

    def __str__(self) -> str:
        return self.explain()
