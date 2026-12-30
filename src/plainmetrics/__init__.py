"""plainmetrics: econometrics tests that explain their results in plain English.

Every test returns a :class:`Result`. Print it to read what the test checked,
the verdict, what it means and what to do next.

>>> import plainmetrics as pm
>>> print(pm.diagnose(model))           # doctest: +SKIP
>>> print(pm.adf(df["price"]))           # doctest: +SKIP
"""

from ._config import set_options
from ._result import Report, Result
from .autocorrelation import breusch_godfrey, durbin_watson
from .cointegration import engle_granger, johansen
from .diagnose import diagnose
from .heteroskedasticity import breusch_pagan, white
from .multicollinearity import vif
from .normality import jarque_bera
from .panel import hausman
from .specification import reset
from .stationarity import adf, kpss, stationarity

__version__ = "0.1.0"

__all__ = [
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
