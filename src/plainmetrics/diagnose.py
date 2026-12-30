"""One call that runs the standard checks on a fitted OLS regression."""

from __future__ import annotations

from typing import Optional

from ._compat import check_alpha, get_fitted
from ._result import Report
from .autocorrelation import breusch_godfrey, durbin_watson
from .heteroskedasticity import breusch_pagan, white
from .multicollinearity import vif
from .normality import jarque_bera
from .specification import reset


def diagnose(model, time_series: bool = False, alpha: float = 0.05, nlags: Optional[int] = None) -> Report:
    """Run the standard regression checks and explain each one.

    Runs Breusch-Pagan and White (uneven spread), Jarque-Bera (bell shape),
    VIF (overlapping predictors) and RESET (wrong shape). With
    ``time_series=True`` it also runs Durbin-Watson and Breusch-Godfrey.

    Parameters
    ----------
    model : fitted statsmodels OLS regression
        For example ``smf.ols("y ~ x1 + x2", data=df).fit()``.
    time_series : bool, default False
        Set to True if the rows are in time order. Autocorrelation tests are
        only meaningful then, so they are skipped otherwise.
    alpha : float, default 0.05
    nlags : int, optional
        Lags for Breusch-Godfrey. See :func:`breusch_godfrey`.

    Returns
    -------
    Report
        ``print(report)`` shows a summary and every explanation.
        ``report.summary()`` shows one line per test.
        ``report.problems`` lists only the results that point to a problem.

    Examples
    --------
    >>> import plainmetrics as pm
    >>> import statsmodels.formula.api as smf
    >>> model = smf.ols("wage ~ educ + exper", data=df).fit()  # doctest: +SKIP
    >>> print(pm.diagnose(model).summary())  # doctest: +SKIP
    """
    alpha = check_alpha(alpha)
    model = get_fitted(model)
    results = []
    notes = []

    def _try(name, fn, *args, **kwargs):
        try:
            results.append(fn(*args, **kwargs))
        except (ValueError, ZeroDivisionError, ArithmeticError) as err:
            notes.append(f"{name} was skipped: {err}")
        except Exception as err:  # numerical failures inside statsmodels
            notes.append(f"{name} could not run ({type(err).__name__}: {err}).")

    _try("Breusch-Pagan", breusch_pagan, model, alpha=alpha)
    _try("White", white, model, alpha=alpha)
    _try("Jarque-Bera", jarque_bera, model, alpha=alpha)
    k = model.model.exog.shape[1] - (1 if getattr(model, "k_constant", 0) else 0)
    if k >= 2:
        _try("VIF", vif, model)
    else:
        notes.append("VIF was skipped because the model has only one predictor.")
    _try("RESET", reset, model, alpha=alpha)
    if time_series:
        _try("Durbin-Watson", durbin_watson, model)
        _try("Breusch-Godfrey", breusch_godfrey, model, nlags=nlags, alpha=alpha)
    else:
        notes.append(
            "Autocorrelation checks were skipped because the rows are not marked "
            "as time ordered. Use diagnose(model, time_series=True) if they are."
        )
    n = int(model.nobs)
    title = f"Regression check (n = {n}, {k} predictor{'s' if k != 1 else ''})"
    return Report(title=title, results=results, notes=notes)
