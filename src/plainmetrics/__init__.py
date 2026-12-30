"""plainmetrics: econometrics tests that explain their results in plain English.

Every test returns a :class:`Result`. Print it to read what the test checked,
the verdict, what it means and what to do next.

>>> import plainmetrics as pm
>>> print(pm.diagnose(model))           # doctest: +SKIP
>>> print(pm.adf(df["price"]))           # doctest: +SKIP
"""

from ._config import set_options
from ._result import Report, Result
from .autocorrelation import breusch_godfrey, durbin_watson, ljung_box
from .causality import granger
from .cointegration import engle_granger, johansen
from .diagnose import diagnose
from .heteroskedasticity import breusch_pagan, goldfeld_quandt, white
from .iv import diagnose_iv, endogeneity, overidentification, weak_instruments
from .multicollinearity import vif
from .normality import jarque_bera, shapiro_wilk
from .panel import hausman
from .plots import plot
from .specification import reset
from .stationarity import adf, kpss, stationarity
from .suggest import Advice, suggest

__version__ = "0.1.0"

__all__ = [
    "Advice",
    "suggest",
    "plot",
    "weak_instruments",
    "shapiro_wilk",
    "overidentification",
    "ljung_box",
    "granger",
    "goldfeld_quandt",
    "endogeneity",
    "diagnose_iv",
    "Report",
    "Result",
    "adf",
    "breusch_godfrey",
    "breusch_pagan",
    "diagnose",
    "durbin_watson",
    "engle_granger",
    "hausman",
    "jarque_bera",
    "johansen",
    "kpss",
    "reset",
    "set_options",
    "stationarity",
    "vif",
    "white",
]
