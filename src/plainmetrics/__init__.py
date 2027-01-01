"""plainmetrics: econometrics tests that explain their results in plain English.

Every test returns a :class:`Result`. Print it to read what the test checked,
the verdict, what it means and what to do next.

>>> import plainmetrics as pm
>>> print(pm.diagnose(model))           # doctest: +SKIP
>>> print(pm.adf(df["price"]))           # doctest: +SKIP
"""

from . import bayes, cluster, datasets, dynpanel, efficiency, filters, nonparametric, systems, tsmodels
from ._advice_core import Decision, DecisionReport, Option
from ._config import set_options
from ._methods_core import BiResult, MethodReport, Section
from ._model_report import Coefficient, ModelReport
from ._pathdiagram import path_diagram
from ._result import Report, Result
from .advisor import advise
from .anova import ancova, anova, anova_oneway, bartlett, box_m, group_assumptions, levene, manova, rm_anova
from .ask import ask
from .autocorrelation import breusch_godfrey, durbin_watson, ljung_box
from .binary import classification, hosmer_lemeshow, link_test, separation
from .categorical import brant, conditional_logit, iia, multinomial, ordered
from .causality import granger
from .censored import (
    heckman,
    heckman_identification,
    selection_test,
    tobit,
    tobit_heteroskedasticity,
    tobit_normality,
    tobit_reset,
    truncated,
)
from .choose import compare, which_posthoc, which_test
from .cluster import ChooseKResult, ClusterResult, choose_k, hierarchical, kmeans, pam
from .cointegration import engle_granger, johansen
from .collinearity import (
    collinearity,
    collinearity_indicators,
    condition_index,
    farrar_glauber,
    gvif,
    klein,
    tolerance,
)
from .components import PCAResult, PCRResult, PLSRegressionResult, pca, pcr, pls_regression
from .conjoint import (
    ChoiceConjointResult,
    ConjointDesign,
    ConjointResult,
    SimulationResult,
    choice_conjoint,
    conjoint,
    conjoint_design,
)
from .context import Context, context
from .count import excess_zeros, overdispersion
from .crosstab import (
    binomial_test,
    bowker,
    chi_square,
    chi_square_gof,
    cochran_armitage,
    cochran_mantel_haenszel,
    cochran_q,
    fisher_exact,
    linear_by_linear,
    mcnemar,
    stuart_maxwell,
)

# Added in 0.5.0 (part g/k): the no-code Colab app, describe/correlation, log and export converters
from .descriptives import Correlation, Descriptives, correlation, describe
from .diagnose import diagnose
from .did import did, event_study
from .dummies import chow_test, dummy_trap, make_dummies, seasonal_dummies
from .dynpanel import DynamicPanelResults, ab_ar_test, arellano_bond, instrument_count, overid_test
from .easy import Analysis, DataCheck, DataProblem, analyze, check_data, language, load, start
from .efa import (
    EFAResult,
    MAPResult,
    ParallelResult,
    bartlett_sphericity,
    efa,
    kmo,
    map_test,
    parallel_analysis,
)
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
from .groupplots import plot_groups, plot_interaction, plot_posthoc
from .gui import App, GuiProblem, gui, gui_modules
from .heteroskedasticity import breusch_pagan, goldfeld_quandt, white
from .influence import influence
from .iv import diagnose_iv, endogeneity, overidentification, weak_instruments
from .logs import (
    LogData,
    LogProblem,
    Recipe,
    read_google_form,
    read_log,
    read_whatsapp,
    whatsapp_readings,
)
from .longitudinal import (
    fe_logit,
    gee,
    gee_clusters,
    qic,
    random_effect_test,
    re_logit,
    re_probit,
    working_correlation,
)
from .matching import match
from .method_picker import which_method
from .models import explain, model_kind
from .multicollinearity import vif
from .multilevel import (
    ICCResult,
    MultilevelComparison,
    MultilevelResult,
    compare_multilevel,
    group_center,
    icc,
    multilevel,
)
from .mvnormality import henze_zirkler, mardia, multivariate_normality, royston
from .nls import NLSResults, nls
from .nonparametric import (
    anderson_ksamp,
    ansari_bradley,
    bootstrap_ci,
    bootstrap_test,
    brunner_munzel,
    cliffs_delta,
    conover_squared_ranks,
    cox_stuart,
    fligner_killeen,
    friedman,
    goodman_kruskal_gamma,
    hodges_lehmann,
    jonckheere_terpstra,
    kendall,
    kendalls_w,
    klotz_test,
    kruskal_wallis,
    ks_test,
    mann_kendall,
    mann_whitney,
    mood_scale,
    moods_median,
    page_trend,
    permutation_test,
    quade,
    runs_test,
    savage_test,
    siegel_tukey,
    sign_test,
    somers_d,
    spearman,
    theil_sen,
    van_der_waerden,
    vargha_delaney_a,
    wald_wolfowitz,
    wilcoxon_signed_rank,
)
from .nonparametric import cramer_von_mises_any as cramer_von_mises
from .normality import (
    anderson_darling,
    dagostino,
    jarque_bera,
    lilliefors,
    normality_tests,
    shapiro_francia,
    shapiro_wilk,
)
from .normality_more import (
    bonett_seier,
    kolmogorov_smirnov,
    kurtosis_test,
    pearson_chi_square,
    ryan_joiner,
    skewness_test,
)
from .panel import hausman, poolability
from .plots import plot
from .pls_sem import PLSPredictResult, PLSSEMResult, pls_sem
from .posthoc import p_adjust, posthoc, posthoc_blocks, posthoc_cochran, posthoc_proportions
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
from .proportions import beta_regression, fractional, fractional_reset, precision_test
from .questionnaire import QuestionnairePlan, questionnaire
from .questionnaire_read import QuestionnaireReading, read_questionnaire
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
from .sem import InvarianceResult, ModelSyntaxError, SEMResult, cfa, measurement_invariance, sem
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
from .ttests import independent_ttest, one_sample_ttest, paired_ttest, ttest
from .validity import aikens_v, content_validity, criterion_validity, lawshe_cvr, nomological_validity
from .word import word_report
from .zeros import hurdle, vuong, zero_inflated, zero_overdispersion

__version__ = "0.4.0"

__all__ = [
    # Added in 0.5.0: the no-code Colab app, describe/correlation, log and export converters
    "gui",
    "gui_modules",
    "App",
    "GuiProblem",
    "describe",
    "correlation",
    "Descriptives",
    "Correlation",
    "read_log",
    "read_google_form",
    "read_whatsapp",
    "whatsapp_readings",
    "Recipe",
    "LogData",
    "LogProblem",
    # Added in 0.5.0: questionnaire helpers, both directions
    "questionnaire",
    "QuestionnairePlan",
    "read_questionnaire",
    "QuestionnaireReading",
    # Added in 0.4.0: the easiest way in (load a file, analyse it in one call)
    "start",
    "load",
    "check_data",
    "analyze",
    "ask",
    "word_report",
    "language",
    "Analysis",
    "DataCheck",
    "DataProblem",
    # Added in 0.4.0: research-question method picker
    "which_method",
    # Added in 0.4.0: PLS-SEM, CFA/SEM, multilevel models, factor, component, cluster and conjoint analysis
    "pls_sem",
    "path_diagram",
    "PLSSEMResult",
    "PLSPredictResult",
    "cfa",
    "sem",
    "measurement_invariance",
    "SEMResult",
    "InvarianceResult",
    "ModelSyntaxError",
    "multilevel",
    "compare_multilevel",
    "icc",
    "group_center",
    "MultilevelResult",
    "MultilevelComparison",
    "ICCResult",
    "pca",
    "pcr",
    "pls_regression",
    "PCAResult",
    "PCRResult",
    "PLSRegressionResult",
    "efa",
    "kmo",
    "bartlett_sphericity",
    "parallel_analysis",
    "map_test",
    "EFAResult",
    "ParallelResult",
    "MAPResult",
    "cluster",
    "kmeans",
    "hierarchical",
    "pam",
    "choose_k",
    "ClusterResult",
    "ChooseKResult",
    "conjoint",
    "choice_conjoint",
    "conjoint_design",
    "ConjointResult",
    "ChoiceConjointResult",
    "ConjointDesign",
    "SimulationResult",
    "MethodReport",
    "Section",
    "BiResult",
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
    # Added in 0.5.0: content, criterion and nomological validity
    "content_validity",
    "lawshe_cvr",
    "aikens_v",
    "criterion_validity",
    "nomological_validity",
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
    # Added in 0.4.0: categorical and limited outcome models
    "ordered",
    "multinomial",
    "conditional_logit",
    "brant",
    "iia",
    "tobit",
    "truncated",
    "heckman",
    "tobit_normality",
    "tobit_heteroskedasticity",
    "tobit_reset",
    "selection_test",
    "heckman_identification",
    "beta_regression",
    "fractional",
    "precision_test",
    "fractional_reset",
    "zero_inflated",
    "hurdle",
    "vuong",
    "zero_overdispersion",
    "gee",
    "qic",
    "working_correlation",
    "gee_clusters",
    "re_logit",
    "re_probit",
    "fe_logit",
    "random_effect_test",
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
    # Added in 0.4.0: more normality and collinearity tests
    "kolmogorov_smirnov",
    "cramer_von_mises",
    "pearson_chi_square",
    "skewness_test",
    "kurtosis_test",
    "bonett_seier",
    "ryan_joiner",
    "mardia",
    "henze_zirkler",
    "royston",
    "multivariate_normality",
    "tolerance",
    "condition_index",
    "farrar_glauber",
    "klein",
    "gvif",
    "collinearity",
    "collinearity_indicators",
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
    # Added in 0.4.0
    "nonparametric",
    "ancova",
    "anova",
    "anova_oneway",
    "bartlett",
    "box_m",
    "group_assumptions",
    "levene",
    "manova",
    "rm_anova",
    "compare",
    "which_posthoc",
    "which_test",
    "binomial_test",
    "bowker",
    "chi_square",
    "chi_square_gof",
    "cochran_armitage",
    "cochran_mantel_haenszel",
    "cochran_q",
    "fisher_exact",
    "linear_by_linear",
    "mcnemar",
    "stuart_maxwell",
    "plot_groups",
    "plot_interaction",
    "plot_posthoc",
    "anderson_ksamp",
    "ansari_bradley",
    "bootstrap_ci",
    "bootstrap_test",
    "brunner_munzel",
    "cliffs_delta",
    "conover_squared_ranks",
    "cox_stuart",
    "fligner_killeen",
    "friedman",
    "goodman_kruskal_gamma",
    "hodges_lehmann",
    "jonckheere_terpstra",
    "kendall",
    "kendalls_w",
    "klotz_test",
    "ks_test",
    "kruskal_wallis",
    "mann_kendall",
    "mann_whitney",
    "mood_scale",
    "moods_median",
    "page_trend",
    "permutation_test",
    "quade",
    "runs_test",
    "savage_test",
    "siegel_tukey",
    "sign_test",
    "somers_d",
    "spearman",
    "theil_sen",
    "van_der_waerden",
    "vargha_delaney_a",
    "wald_wolfowitz",
    "wilcoxon_signed_rank",
    "p_adjust",
    "posthoc",
    "posthoc_blocks",
    "posthoc_cochran",
    "posthoc_proportions",
    "independent_ttest",
    "one_sample_ttest",
    "paired_ttest",
    "ttest",
]

# 0.5.0 engineering fields, geology and geophysics (parts j and l). One marked block; the
# integrator may move these names into the list above.
from ._exports_fields_geo import *  # noqa: E402, F403
from ._exports_fields_geo import __all__ as _fields_geo_all  # noqa: E402

__all__ += _fields_geo_all

# Added in 0.4.0: English and Bahasa Indonesia together (pm.language("both")). This wraps the
# text methods of every class above, so it stays the last line.
from . import _dual, _limited  # noqa: E402, F401  (_limited holds a class to wrap)

_dual.install()
