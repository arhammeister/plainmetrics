"""Diagnostic plots with the plainmetrics verdict on each panel.

Needs matplotlib:  pip install "plainmetrics[plots]"
"""

from __future__ import annotations

import re
import textwrap

import numpy as np

from ._compat import get_fitted
from .heteroskedasticity import breusch_pagan
from .multicollinearity import vif
from .normality import jarque_bera
from .specification import reset

_COLOURS = {True: "#b45309", False: "#047857", None: "#4b5563"}


def _title(ax, heading, result):
    word = {True: "problem", False: "ok", None: "unclear"}[result.problem]
    # The verdict without its bracketed numbers, which the axes already show.
    verdict = re.sub(r"\s*\([^()]*\bp\b[^()]*\)", "", result.verdict)
    verdict = verdict.split(". ")[0].split(": ")[0].rstrip(".")
    verdict = textwrap.shorten(verdict, width=80, placeholder="...")
    ax.set_title(
        f"{heading}: {word}\n{textwrap.fill(verdict, 46)}",
        fontsize=9,
        color=_COLOURS[result.problem],
        loc="left",
    )


def plot(model, alpha: float = 0.05, figsize=(10, 8)):
    """Draw four diagnostic panels, each titled with its test verdict.

    Panels: residuals against fitted values (RESET), spread against fitted
    values (Breusch-Pagan), a Q-Q plot (Jarque-Bera) and VIF bars, or a
    residual histogram when the model has one predictor.

    Parameters
    ----------
    model : fitted statsmodels OLS regression
    alpha : float, default 0.05
    figsize : tuple, default (10, 8)

    Returns
    -------
    matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError('plot() needs matplotlib: pip install "plainmetrics[plots]"') from err
    from scipy import stats

    model = get_fitted(model)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    resid = np.asarray(model.resid, dtype=float)
    std_resid = resid / resid.std(ddof=1)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=12, alpha=0.6, color="#374151")
    ax.axhline(0, color="#9ca3af", lw=1)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    _title(ax, "Shape (RESET)", reset(model, alpha=alpha))

    ax = axes[0, 1]
    ax.scatter(fitted, np.sqrt(np.abs(std_resid)), s=12, alpha=0.6, color="#374151")
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("sqrt(|standardised residual|)")
    _title(ax, "Spread (Breusch-Pagan)", breusch_pagan(model, alpha=alpha))

    ax = axes[1, 0]
    (osm, osr), (slope, intercept, _) = stats.probplot(std_resid, dist="norm")
    ax.scatter(osm, osr, s=12, alpha=0.6, color="#374151")
    ax.plot(osm, slope * np.asarray(osm) + intercept, color="#9ca3af", lw=1)
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Standardised residuals")
    _title(ax, "Bell shape (Jarque-Bera)", jarque_bera(model, alpha=alpha))

    ax = axes[1, 1]
    try:
        v = vif(model)
        names = list(v.details["vif"])
        values = [min(v.details["vif"][n], 1e6) for n in names]
        ax.barh(names, values, color="#374151")
        if max(values) > 50:
            ax.set_xscale("log")
        ax.axvline(5, color="#d97706", lw=1, ls="--")
        ax.axvline(10, color="#b45309", lw=1)
        ax.set_xlabel("VIF (dashed 5, solid 10)")
        _title(ax, "Overlap (VIF)", v)
    except ValueError:
        ax.hist(resid, bins=30, color="#374151")
        ax.set_xlabel("Residuals")
        ax.set_title("Residuals (one predictor, no VIF)", fontsize=9, loc="left")
    fig.tight_layout()
    return fig
