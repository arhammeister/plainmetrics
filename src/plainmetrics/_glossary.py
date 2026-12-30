"""Plain-English starting assumptions (null hypotheses) for each test.

Used by the "student" reading level to explain how each verdict was reached.
"""

from __future__ import annotations

# Keyed by the start of Result.test. Each entry says what the test assumes
# until the data show otherwise, and which result counts as evidence against it.
STARTING_ASSUMPTION = {
    "Breusch-Pagan": "the spread of the errors is the same everywhere",
    "White": "the spread of the errors is the same everywhere",
    "Goldfeld-Quandt": "the spread of the errors is the same in the low and high groups",
    "Durbin-Watson": None,
    "Breusch-Godfrey": "each error is unrelated to the errors before it",
    "Ljung-Box": "each value is unrelated to the values before it",
    "Jarque-Bera": "the values follow a bell shape",
    "Shapiro-Wilk": "the values follow a bell shape",
    "Variance inflation": None,
    "Ramsey RESET": "the straight-line form of the model is right",
    "Augmented Dickey-Fuller": "the series wanders (has a unit root)",
    "KPSS": "the series is steady (stationary)",
    "Engle-Granger": "the series have no long-run link",
    "Johansen": "the series have no long-run link, then at most one, and so on",
    "Hausman": "random effects is fine (it gives the same answers as fixed effects)",
    "Granger": "the past of x adds nothing to predicting y",
    "First-stage F": None,
    "Sargan": "all instruments are valid",
    "Wu-Hausman": "the variable is not endogenous, so OLS would be fine",
    # Added in 0.2.0
    "Hosmer-Lemeshow": "the predicted probabilities match what happened",
    "Link test": "the model's form is right, so the squared prediction adds nothing",
    "Cameron-Trivedi": "the variance of the counts equals their mean, as Poisson assumes",
    "Excess zeros": "there are no more zeros than the Poisson model expects",
    "F test for fixed effects": "all the fixed effects are zero, so pooled OLS would be fine",
    "Anderson-Darling": "the values follow a bell shape",
    "Lilliefors": "the values follow a bell shape",
    "D'Agostino-Pearson": "the values follow a bell shape",
    "Shapiro-Francia": "the values follow a bell shape",
}

RULE_OF_THUMB = {
    "Durbin-Watson": "values between 1.5 and 2.5 are usually taken as fine; 2 is ideal",
    "Variance inflation": "a VIF above 5 is worth a look and above 10 is serious",
    "First-stage F": "a first-stage F below 10 is taken as a sign of weak instruments",
    # Added in 0.2.0
    "Classification and AUC": "an AUC of 0.5 is a coin toss, 0.7 to 0.8 is acceptable, 0.8 to 0.9 excellent",
    "Cook's distance": "a Cook's distance above 1 marks a row with a large pull; above 4/n is worth a look",
    "R-hat": "every R-hat should be at or below 1.01",
    "Effective sample size": "aim for at least 100 effective draws per chain, so 400 with 4 chains",
    "Divergent transitions": "there should be no divergences at all",
    "E-BFMI": "values below 0.3 in any chain are a warning",
    "Tree depth": "more than about 1% of draws at the maximum depth is worth a look",
    "Posterior predictive check": "a predictive p-value near 0 or 1 means the model misses that feature",
    "PSIS-LOO": "a Pareto k above 0.7 means the estimate for that observation is unreliable",
}


def _lookup(table, test: str):
    for prefix, text in table.items():
        if test.startswith(prefix):
            return text
    return None


def how_to_read(result) -> str | None:
    """One or two sentences on how the verdict follows from the numbers."""
    rule = _lookup(RULE_OF_THUMB, result.test)
    if rule:
        return f"This is a rule of thumb, not a formal test: {rule}."
    start = _lookup(STARTING_ASSUMPTION, result.test)
    if start and result.p_value is not None and result.alpha is not None:
        return (
            f"The test starts by assuming {start}. A p-value below {result.alpha:g} means data "
            "like yours would be rare if that were true, so the assumption is rejected. A larger "
            "p-value means the data do not give enough evidence against it, which is not the same "
            "as proving it."
        )
    if start and result.alpha is not None:
        return (
            f"The test starts by assuming {start}, and compares each statistic with a critical "
            f"value at the {int(round((1 - result.alpha) * 100))}% level."
        )
    return None
