"""plainmetrics: econometrics tests that explain their results in plain English.

Every test returns a :class:`Result`. Print it to read what the test checked,
the verdict, what it means and what to do next.

>>> import plainmetrics as pm
>>> print(pm.diagnose(model))           # doctest: +SKIP
>>> print(pm.adf(df["price"]))           # doctest: +SKIP
"""

from . import bayes, datasets, dynpanel, efficiency, filters, systems, tsmodels
from ._advice_core import Decision, DecisionReport, Option
from ._config import set_options
from ._model_report import Coefficient, ModelReport
from ._result import Report, Result
from .advisor import advise
from .autocorrelation import breusch_godfrey, durbin_watson, ljung_box
from .binary import classification, hosmer_lemeshow, link_test, separation
from .causality import granger
from .cointegration import engle_granger, johansen
from .context import Context, context
from .count import excess_zeros, overdispersion
from .diagnose import diagnose
from .did import did, event_study
from .dummies import chow_test, dummy_trap, make_dummies, seasonal_dummies
from .dynpanel import DynamicPanelResults, ab_ar_test, arellano_bond, instrument_count, overid_test
from .efficiency import DEAResult, SFAResults, dea, inefficiency_test, sfa, skewness_check
from .filters import (
    FilterResult,
    beveridge_nelson,
    bk_filter,
    butterworth,
    cf_filter,
    classical_decompose,
    ets,
    exp_smoothing,
    hamilton_filter,
    hp_filter,
    kalman,
    moving_average,
    stl,
)
from .gravity import ppml
from .heteroskedasticity import breusch_pagan, goldfeld_quandt, white
from .influence import influence
from .iv import diagnose_iv, endogeneity, overidentification, weak_instruments
from .matching import match
from .models import explain, model_kind
from .multicollinearity import vif
from .nls import NLSResults, nls
from .normality import (
    anderson_darling,
    dagostino,
    jarque_bera,
    lilliefors,
    normality_tests,
    shapiro_francia,
    shapiro_wilk,
)
from .panel import hausman, poolability
from .plots import plot
from .power import power_anova, power_chisq, power_correlation, power_regression, power_ttest
from .process import (
    Effect,
    ProcessReport,
    mediated_moderation,
    mediation,
    moderated_mediation,
    moderation,
    process,
)
from .scales import (
    ReliabilityReport,
    ave,
    composite_reliability,
    cronbach_alpha,
    htmt,
    omega,
    reliability,
    rho_a,
)
from .spatial import morans_i, spatial_diagnostics, spatial_regression
from .specification import reset
from .stationarity import adf, kpss, stationarity
from .suggest import Advice, suggest
from .survival import cox, kaplan_meier, logrank, proportional_hazards, survival_regression
from .systems import equation_independence, fd_serial_correlation
from .tsmodels import (
    arch_lm,
    bounds_test,
    coint_rank,
    garch_persistence,
    mcleod_li,
    portmanteau,
    regime_clarity,
    sign_bias,
    stability,
    var_granger,
    var_normality,
)

__version__ = "0.3.0"

__all__ = [
    "make_dummies",
    "seasonal_dummies",
    "dummy_trap",
    "chow_test",
    "power_ttest",
    "power_anova",
    "power_regression",
    "power_correlation",
    "power_chisq",
    "context",
    "Context",
    "process",
    "mediation",
    "moderation",
    "moderated_mediation",
    "mediated_moderation",
    "ProcessReport",
    "Effect",
    "datasets",
    "reliability",
    "ReliabilityReport",
    "cronbach_alpha",
    "omega",
    "composite_reliability",
    "rho_a",
    "ave",
    "htmt",
    # Added in 0.4.0: dynamic panel GMM
    "dynpanel",
    "DynamicPanelResults",
    "arellano_bond",
    "ab_ar_test",
    "overid_test",
    "instrument_count",
    # Added in 0.4.0: efficiency analysis and nonlinear least squares
    "efficiency",
    "DEAResult",
    "SFAResults",
    "dea",
    "sfa",
    "inefficiency_test",
    "skewness_check",
    "NLSResults",
    "nls",
    # Added in 0.4.0: time series filters
    "filters",
    "FilterResult",
    "beveridge_nelson",
    "bk_filter",
    "butterworth",
    "cf_filter",
    "classical_decompose",
    "ets",
    "exp_smoothing",
    "hamilton_filter",
    "hp_filter",
    "kalman",
    "moving_average",
    "stl",
    # Added in 0.4.0: systems of equations and first-difference panels
    "systems",
    "equation_independence",
    "fd_serial_correlation",
    # Added in 0.4.0: time series models
    "tsmodels",
    "arch_lm",
    "bounds_test",
    "coint_rank",
    "garch_persistence",
    "mcleod_li",
    "portmanteau",
    "regime_clarity",
    "sign_bias",
    "stability",
    "var_granger",
    "var_normality",
    # Added in 0.4.0: survival, research designs, spatial and gravity models
    "kaplan_meier",
    "logrank",
    "cox",
    "proportional_hazards",
    "survival_regression",
    "did",
    "event_study",
    "match",
    "morans_i",
    "spatial_diagnostics",
    "spatial_regression",
    "ppml",
    "advise",
    "Decision",
    "DecisionReport",
    "Option",
    "bayes",
    "explain",
    "model_kind",
    "ModelReport",
    "Coefficient",
    "hosmer_lemeshow",
    "link_test",
    "classification",
    "separation",
    "overdispersion",
    "excess_zeros",
    "influence",
    "poolability",
    "anderson_darling",
    "lilliefors",
    "dagostino",
    "shapiro_francia",
    "normality_tests",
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
