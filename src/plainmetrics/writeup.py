"""Turn a Report into a methods paragraph for a thesis or paper.

The text uses common reporting style (statistic, then p-value without a
leading zero). It describes what the tests found; it never claims that a
remedy was applied, because only the author knows that.
"""

from __future__ import annotations

from ._result import Report, Result, format_number


def _p(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "p < .001"
    return "p = " + f"{p:.3f}".lstrip("0")


def _stat(r: Result, symbol: str) -> str:
    parts = []
    if r.statistic is not None:
        parts.append(f"{symbol} = {format_number(r.statistic, 2)}")
    if r.p_value is not None:
        parts.append(_p(r.p_value))
    return ", ".join(parts)


# test prefix -> (symbol, sentence if problem, sentence if no problem)
_TEMPLATES = {
    "Breusch-Pagan": (
        "LM",
        "The Breusch-Pagan test showed that the error variance was not constant ({s}).",
        "The Breusch-Pagan test gave no clear sign of heteroskedasticity ({s}).",
    ),
    "White": (
        "LM",
        "The White test pointed to heteroskedasticity ({s}).",
        "The White test gave no clear sign of heteroskedasticity ({s}).",
    ),
    "Goldfeld-Quandt": (
        "F",
        "The Goldfeld-Quandt test showed larger error variance at higher values of the sorting variable ({s}).",
        "The Goldfeld-Quandt test gave no clear sign that the error variance grew ({s}).",
    ),
    "Jarque-Bera": (
        "JB",
        "The Jarque-Bera test indicated that the residuals were not normally distributed ({s}).",
        "The Jarque-Bera test gave no clear sign of non-normal residuals ({s}).",
    ),
    "Shapiro-Wilk": (
        "W",
        "The Shapiro-Wilk test indicated that the residuals were not normally distributed ({s}).",
        "The Shapiro-Wilk test gave no clear sign of non-normal residuals ({s}).",
    ),
    "Ramsey RESET": (
        "F",
        "The Ramsey RESET test suggested that the linear functional form was misspecified ({s}).",
        "The Ramsey RESET test gave no clear sign of functional form misspecification ({s}).",
    ),
    "Breusch-Godfrey": (
        "LM",
        "The Breusch-Godfrey test indicated serial correlation in the residuals ({s}).",
        "The Breusch-Godfrey test gave no clear sign of serial correlation ({s}).",
    ),
    "Ljung-Box": (
        "Q",
        "The Ljung-Box test indicated autocorrelation ({s}).",
        "The Ljung-Box test gave no clear sign of autocorrelation ({s}).",
    ),
    "Augmented Dickey-Fuller": (
        "ADF",
        "The augmented Dickey-Fuller test did not reject a unit root ({s}).",
        "The augmented Dickey-Fuller test rejected a unit root ({s}).",
    ),
    "KPSS": (
        "KPSS",
        "The KPSS test rejected stationarity ({s}).",
        "The KPSS test did not reject stationarity ({s}).",
    ),
    "Engle-Granger": (
        "t",
        "The Engle-Granger test found no evidence of cointegration ({s}).",
        "The Engle-Granger test indicated cointegration ({s}).",
    ),
    "Hausman": (
        "chi2",
        "The Hausman test rejected the random effects specification in favour of fixed effects ({s}).",
        "The Hausman test did not reject the random effects specification ({s}).",
    ),
    "Sargan": (
        "chi2",
        "The Sargan test rejected the joint validity of the instruments ({s}).",
        "The Sargan test did not reject the validity of the overidentifying instruments ({s}).",
    ),
    # Added in 0.2.0
    "Hosmer-Lemeshow": (
        "chi-squared",
        "The Hosmer-Lemeshow test indicated that predicted probabilities did not match observed outcomes ({s}).",
        "The Hosmer-Lemeshow test gave no clear sign of poor calibration ({s}).",
    ),
    "Link test": (
        "z",
        "Pregibon's link test suggested that the model was misspecified ({s}).",
        "Pregibon's link test gave no clear sign of misspecification ({s}).",
    ),
    "Cameron-Trivedi": (
        "z",
        "The Cameron-Trivedi test indicated that the variance of the counts differed from the mean ({s}).",
        "The Cameron-Trivedi test gave no clear sign of overdispersion ({s}).",
    ),
    "Excess zeros": (
        "z",
        "A score test indicated more zero counts than the Poisson model predicts ({s}).",
        "A score test gave no clear sign of excess zeros ({s}).",
    ),
    "F test for fixed effects": (
        "F",
        "An F test showed that the fixed effects were jointly significant, so pooled OLS was rejected ({s}).",
        "An F test did not show that the fixed effects were jointly significant ({s}).",
    ),
    "Anderson-Darling": (
        "A2",
        "The Anderson-Darling test indicated that the residuals were not normally distributed ({s}).",
        "The Anderson-Darling test gave no clear sign of non-normal residuals ({s}).",
    ),
    "Lilliefors": (
        "D",
        "The Lilliefors test indicated that the residuals were not normally distributed ({s}).",
        "The Lilliefors test gave no clear sign of non-normal residuals ({s}).",
    ),
    "D'Agostino-Pearson": (
        "K2",
        "The D'Agostino-Pearson test indicated that the residuals were not normally distributed ({s}).",
        "The D'Agostino-Pearson test gave no clear sign of non-normal residuals ({s}).",
    ),
    "Shapiro-Francia": (
        "W'",
        "The Shapiro-Francia test indicated that the residuals were not normally distributed ({s}).",
        "The Shapiro-Francia test gave no clear sign of non-normal residuals ({s}).",
    ),
}

_REMEDIES = {
    "heteroskedasticity": "Heteroskedasticity-robust (HC3) standard errors are appropriate in this case.",
    "autocorrelation": "Newey-West (HAC) standard errors are appropriate in this case.",
    "overdispersion": "A negative binomial model, or robust standard errors, is appropriate in this case.",
}


def _sentence(r: Result) -> str | None:
    t = r.test
    if t.startswith("Durbin-Watson"):
        return f"The Durbin-Watson statistic was {format_number(r.statistic, 2)}."
    if t.startswith("Variance inflation"):
        vifs = r.details.get("vif", {})
        worst = max(vifs, key=vifs.get) if vifs else None
        high = sorted(
            (k for k, v in vifs.items() if v > r.details.get("serious_at", 10)), key=lambda k: -vifs[k]
        )
        if high:
            listed = ", ".join(f"{k} ({format_number(vifs[k], 1)})" for k in high)
            return f"Variance inflation factors above 10 indicated strong multicollinearity for {listed}."
        if worst:
            return (
                f"Variance inflation factors did not indicate serious multicollinearity "
                f"(highest VIF = {format_number(vifs[worst], 2)}, for {worst})."
            )
        return None
    if t.startswith("Johansen"):
        rank = r.details.get("rank")
        level = int(round((1 - r.alpha) * 100)) if r.alpha else 95
        return (
            f"The Johansen trace test indicated {rank} cointegrating relationship(s) at the {level}% level."
        )
    if t.startswith("Granger"):
        lag = r.details.get("maxlag")
        verb = "indicated" if r.details.get("helps_predict") else "did not indicate"
        return f"A Granger causality test with {lag} lag(s) {verb} that x helps predict y (F = {format_number(r.statistic, 2)}, {_p(r.p_value)})."
    if t.startswith("First-stage F"):
        return f"The lowest first-stage F statistic was {format_number(r.statistic, 2)}."
    if t.startswith("Classification and AUC"):
        return f"The model's area under the ROC curve was {format_number(r.statistic, 2)}."
    if t.startswith("Cook's distance"):
        return f"The largest Cook's distance was {format_number(r.statistic, 2)}."
    if t.startswith("Separation check"):
        return (
            "There were signs of separation in the binary outcome."
            if r.problem
            else "There was no sign of separation in the binary outcome."
        )
    if t.startswith("Wu-Hausman"):
        verb = (
            "rejected"
            if r.p_value is not None and r.alpha is not None and r.p_value < r.alpha
            else "did not reject"
        )
        return f"The Wu-Hausman test {verb} the exogeneity of the instrumented variable ({_stat(r, 'F')})."
    for prefix, (symbol, bad, good) in _TEMPLATES.items():
        if t.startswith(prefix):
            return (bad if r.problem else good).format(s=_stat(r, symbol))
    return None


def write_up(report: Report) -> str:
    """Return a methods paragraph for the tests in ``report``.

    Parameters
    ----------
    report : Report
        For example the result of :func:`plainmetrics.diagnose`.

    Returns
    -------
    str
        A paragraph to edit into your methods or results section. Check the
        wording against what you actually did before you use it.
    """
    from . import __version__

    alpha = next((r.alpha for r in report.results if r.alpha is not None), 0.05)
    sentences = [
        f"Diagnostic tests were run with plainmetrics {__version__}, which uses statsmodels, "
        f"at a significance level of {alpha:g}."
    ]
    for r in report.results:
        s = _sentence(r)
        if s:
            sentences.append(s)
    # Only formal tests (with a p-value) trigger a remedy line, not rules of thumb.
    found = {r.test.split("(")[-1].rstrip(")") for r in report.problems if r.p_value is not None}
    for issue, remedy in _REMEDIES.items():
        if issue in found:
            sentences.append(remedy)
    return " ".join(sentences)
