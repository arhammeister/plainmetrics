"""Forms for the no-code app: Econometrics. Most used first."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from ._gui_parts import (
    ALPHA,
    GROUPS,
    NUMBER,
    PREDICTORS,
    YES_NO,
    choice,
    column,
    columns,
    formula,
    formula_code,
    integer,
    number,
    ols,
)
from ._gui_registry import Field, Form, call_form, register, text

M = "econometrics"
_Y = column("y", "Outcome (Y)", "Hasil (Y)", NUMBER)
_XS = columns("x", "Predictors (X)", "Prediktor (X)", PREDICTORS)


def _diagnose(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
    from .diagnose import diagnose

    assert data is not None  # noqa: S101 - run_form checks this first
    model = ols(data, values["y"], values["x"])
    return diagnose(model, time_series=bool(values.get("time_series")), alpha=values.get("alpha", 0.05))


def _diagnose_code(values: dict[str, Any]) -> str:
    spec = formula_code(values["y"], values["x"])
    ts = ", time_series=True" if values.get("time_series") else ""
    return f"import statsmodels.formula.api as smf; model = smf.ols({spec!r}, data).fit(); print(pm.diagnose(model{ts}))"


register(
    Form(
        key="econometrics.diagnose",
        module=M,
        title=text("Regression with every classical check", "Regresi dengan semua uji asumsi klasik"),
        summary=text(
            "OLS, then normality, heteroskedasticity, autocorrelation, multicollinearity and specification tests.",
            "OLS, lalu uji normalitas, heteroskedastisitas, autokorelasi, multikolinearitas dan spesifikasi.",
        ),
        fields=(
            _Y,
            _XS,
            Field(
                "time_series",
                "flag",
                text("The rows are in time order", "Baris berurutan menurut waktu"),
                default=False,
                required=False,
            ),
            ALPHA,
        ),
        run=_diagnose,
        code=_diagnose_code,
        order=10,
        keywords=("ols", "asumsi klasik", "classical", "heteroskedasticity", "autocorrelation", "diagnose"),
    )
)

register(
    call_form(
        key="econometrics.vif",
        module=M,
        function="collinearity",
        title=text("Multicollinearity (VIF, condition index)", "Multikolinearitas (VIF, indeks kondisi)"),
        summary=text("Do the predictors overlap too much?", "Apakah prediktor terlalu tumpang tindih?"),
        fields=[columns("model_or_data", "Predictors", "Prediktor", NUMBER, send_as="frame"), ALPHA],
        data_arg=None,
        order=11,
        keywords=("vif", "multikolinearitas", "collinearity"),
    )
)

_SERIES = column(
    "series", "Series (rows in time order)", "Runtun (baris urut waktu)", NUMBER, send_as="series"
)
_TREND = choice(
    "trend",
    "Deterministic part",
    "Bagian deterministik",
    [("c", "A constant (usual)", "Konstanta (umum)"), ("ct", "A constant and a trend", "Konstanta dan tren")],
)

register(
    call_form(
        key="econometrics.stationarity",
        module=M,
        function="stationarity",
        title=text(
            "Is the series stationary? (ADF and KPSS together)", "Apakah runtun stasioner? (ADF dan KPSS)"
        ),
        summary=text("The first check for time series data.", "Pemeriksaan pertama untuk data runtun waktu."),
        fields=[_SERIES, _TREND, ALPHA],
        data_arg=None,
        order=20,
        keywords=("adf", "kpss", "unit root", "stasioner", "stationary"),
    )
)

register(
    call_form(
        key="econometrics.granger",
        module=M,
        function="granger",
        title=text("Granger causality", "Kausalitas Granger"),
        summary=text("Does the past of X help predict Y?", "Apakah masa lalu X membantu memprediksi Y?"),
        fields=[
            column("y", "Y", "Y", NUMBER, send_as="series"),
            column("x", "X", "X", NUMBER, send_as="series"),
            integer("maxlag", "Largest lag", "Lag terbesar", 4, minimum=1, maximum=24),
            ALPHA,
        ],
        data_arg=None,
        order=21,
        keywords=("granger", "causality", "kausalitas"),
    )
)

register(
    call_form(
        key="econometrics.engle_granger",
        module=M,
        function="engle_granger",
        title=text("Cointegration of two series (Engle-Granger)", "Kointegrasi dua runtun (Engle-Granger)"),
        summary=text(
            "Do two trending series share a long-run link?",
            "Apakah dua runtun bertren punya hubungan jangka panjang?",
        ),
        fields=[
            column("y", "Y", "Y", NUMBER, send_as="series"),
            column("x", "X", "X", NUMBER, send_as="series"),
            ALPHA,
        ],
        data_arg=None,
        order=22,
        keywords=("cointegration", "kointegrasi", "engle"),
    )
)

register(
    call_form(
        key="econometrics.johansen",
        module=M,
        function="johansen",
        title=text("Cointegration of several series (Johansen)", "Kointegrasi beberapa runtun (Johansen)"),
        summary=text(
            "How many long-run links tie the series together?",
            "Berapa hubungan jangka panjang yang mengikat runtun?",
        ),
        fields=[columns("data", "Series", "Runtun", NUMBER, send_as="frame"), ALPHA],
        data_arg=None,
        order=23,
        keywords=("johansen", "vecm", "cointegration"),
    )
)

register(
    call_form(
        key="econometrics.arch_lm",
        module=M,
        function="arch_lm",
        title=text("ARCH effects: does volatility cluster?", "Efek ARCH: apakah volatilitas mengelompok?"),
        summary=text(
            "For returns: are calm and wild periods grouped?",
            "Untuk return: apakah periode tenang dan bergejolak berkelompok?",
        ),
        fields=[column("model_or_series", "Series", "Runtun", NUMBER, send_as="series"), ALPHA],
        data_arg=None,
        order=24,
        keywords=("arch", "garch", "volatility", "volatilitas"),
    )
)

register(
    call_form(
        key="econometrics.hp_filter",
        module=M,
        function="hp_filter",
        title=text("Trend and cycle (Hodrick-Prescott filter)", "Tren dan siklus (filter Hodrick-Prescott)"),
        summary=text(
            "Split a series into a smooth trend and a cycle.",
            "Pisahkan runtun menjadi tren halus dan siklus.",
        ),
        fields=[
            column("x", "Series", "Runtun", NUMBER, send_as="series"),
            number(
                "lamb",
                "Smoothing (1600 quarterly, 100 yearly, 129600 monthly)",
                "Penghalus (1600 kuartalan, 100 tahunan, 129600 bulanan)",
                1600,
                minimum=1,
            ),
        ],
        data_arg=None,
        order=25,
        keywords=("hp", "trend", "cycle", "siklus"),
    )
)

register(
    call_form(
        key="econometrics.stl",
        module=M,
        function="stl",
        title=text("Seasonal decomposition (STL)", "Dekomposisi musiman (STL)"),
        summary=text("Trend, seasonal pattern and the rest.", "Tren, pola musiman dan sisanya."),
        fields=[
            column("x", "Series", "Runtun", NUMBER, send_as="series"),
            integer(
                "period",
                "Season length (12 monthly, 4 quarterly, 7 daily)",
                "Panjang musim (12 bulanan, 4 kuartalan, 7 harian)",
                12,
                required=True,
                minimum=2,
            ),
        ],
        data_arg=None,
        order=26,
        keywords=("stl", "seasonal", "musiman", "decomposition"),
    )
)

register(
    call_form(
        key="econometrics.mann_kendall",
        module=M,
        function="mann_kendall",
        title=text("Trend test (Mann-Kendall)", "Uji tren (Mann-Kendall)"),
        summary=text(
            "Does a series rise or fall over time?", "Apakah runtun naik atau turun dari waktu ke waktu?"
        ),
        fields=[column("x", "Series", "Runtun", NUMBER, send_as="series"), ALPHA],
        data_arg=None,
        order=27,
        keywords=("trend", "tren", "mann kendall"),
    )
)

register(
    call_form(
        key="econometrics.did",
        module=M,
        function="did",
        title=text("Difference-in-differences", "Selisih dalam selisih (DiD)"),
        summary=text(
            "The effect of a programme: treated vs untreated, before vs after.",
            "Dampak program: diberi vs tidak, sebelum vs sesudah.",
        ),
        fields=[
            column("outcome", "Outcome", "Hasil", NUMBER),
            column("treated", "Treated (1) or not (0)", "Diberi (1) atau tidak (0)", YES_NO),
            column("post", "After (1) or before (0)", "Sesudah (1) atau sebelum (0)", YES_NO),
            column("unit", "Unit (optional)", "Unit (opsional)", required=False),
            column("time", "Period (optional)", "Periode (opsional)", required=False),
            ALPHA,
        ],
        order=30,
        keywords=("did", "difference in differences", "policy", "kebijakan", "program"),
    )
)

register(
    call_form(
        key="econometrics.match",
        module=M,
        function="match",
        title=text("Matching (propensity score)", "Pencocokan (propensity score)"),
        summary=text(
            "Compare treated cases with similar untreated ones.",
            "Bandingkan kasus yang diberi dengan yang mirip tapi tidak diberi.",
        ),
        fields=[
            column("treatment", "Treated (1) or not (0)", "Diberi (1) atau tidak (0)", YES_NO),
            columns("covariates", "Characteristics to match on", "Karakteristik pencocok", PREDICTORS),
            column("outcome", "Outcome (optional)", "Hasil (opsional)", NUMBER, required=False),
            ALPHA,
        ],
        order=31,
        keywords=("matching", "propensity", "psm", "pencocokan"),
    )
)

register(
    call_form(
        key="econometrics.kaplan_meier",
        module=M,
        function="kaplan_meier",
        title=text("Survival curves (Kaplan-Meier)", "Kurva survival (Kaplan-Meier)"),
        summary=text(
            "How long until an event (churn, failure, death)?",
            "Berapa lama sampai kejadian (berhenti, rusak, meninggal)?",
        ),
        fields=[
            column("time", "Time", "Waktu", NUMBER),
            column(
                "event", "Event happened (1) or not yet (0)", "Kejadian terjadi (1) atau belum (0)", YES_NO
            ),
            column("group", "Groups (optional)", "Kelompok (opsional)", GROUPS, required=False),
            ALPHA,
        ],
        order=40,
        keywords=("survival", "kaplan", "churn", "time to event"),
    )
)

register(
    call_form(
        key="econometrics.logrank",
        module=M,
        function="logrank",
        title=text(
            "Log-rank test: do survival curves differ?", "Uji log-rank: apakah kurva survival berbeda?"
        ),
        summary=text(
            "Compare time-to-event between groups.", "Bandingkan waktu-sampai-kejadian antarkelompok."
        ),
        fields=[
            column("time", "Time", "Waktu", NUMBER),
            column(
                "event", "Event happened (1) or not yet (0)", "Kejadian terjadi (1) atau belum (0)", YES_NO
            ),
            column("group", "Groups", "Kelompok", GROUPS),
            ALPHA,
        ],
        order=41,
        keywords=("logrank", "survival"),
    )
)


def _formula_form(
    key: str,
    title: Any,
    summary: Any,
    fit: Callable[[str, pd.DataFrame], Any],
    code_call: str,
    outcome: Field,
    order: int,
    keywords: tuple[str, ...],
) -> Form:
    def run(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
        from .models import explain

        assert data is not None  # noqa: S101 - run_form checks this first
        spec, frame = formula(data, values["y"], values["x"])
        return explain(fit(spec, frame.dropna()))

    def code(values: dict[str, Any]) -> str:
        return f"print(pm.explain(pm.{code_call}({formula_code(values['y'], values['x'])!r}, data)))"

    return Form(
        key=key,
        module=M,
        title=title,
        summary=summary,
        fields=(outcome, _XS),
        run=run,
        code=code,
        order=order,
        keywords=keywords,
    )


def _ordered(spec: str, frame: pd.DataFrame) -> Any:
    from .categorical import ordered

    return ordered(spec, frame)


def _multinomial(spec: str, frame: pd.DataFrame) -> Any:
    from .categorical import multinomial

    return multinomial(spec, frame)


def _tobit(spec: str, frame: pd.DataFrame) -> Any:
    from .censored import tobit

    return tobit(spec, frame)


register(
    _formula_form(
        "econometrics.ordered",
        text("Ordered logit (a 1-5 rating as outcome)", "Logit berurutan (rating 1-5 sebagai hasil)"),
        text("What moves people up the rating scale?", "Apa yang menaikkan posisi pada skala rating?"),
        _ordered,
        "ordered",
        column("y", "Rating outcome", "Hasil rating", NUMBER),
        50,
        ("ordered", "ordinal", "logit", "likert"),
    )
)
register(
    _formula_form(
        "econometrics.multinomial",
        text("Multinomial logit (choice among options)", "Logit multinomial (pilihan di antara opsi)"),
        text(
            "Which option (brand, mode of transport) do people choose?",
            "Opsi mana (merek, moda transportasi) yang dipilih?",
        ),
        _multinomial,
        "multinomial",
        column("y", "Choice", "Pilihan", ("text", "number", "yes_no")),
        51,
        ("multinomial", "choice", "pilihan"),
    )
)
register(
    _formula_form(
        "econometrics.tobit",
        text("Tobit (many zeros in the outcome)", "Tobit (banyak nol di hasil)"),
        text(
            "For spending or hours where many people have exactly 0.",
            "Untuk belanja atau jam kerja yang banyak bernilai 0.",
        ),
        _tobit,
        "tobit",
        column("y", "Outcome (with many zeros)", "Hasil (banyak nol)", NUMBER),
        52,
        ("tobit", "censored", "tersensor"),
    )
)

register(
    call_form(
        key="econometrics.dea",
        module=M,
        function="dea",
        title=text("Efficiency (DEA)", "Efisiensi (DEA)"),
        summary=text(
            "Which units (branches, banks) turn inputs into outputs best?",
            "Unit mana (cabang, bank) yang paling efisien?",
        ),
        fields=[
            columns("inputs", "Inputs", "Input", NUMBER, send_as="frame"),
            columns("outputs", "Outputs", "Output", NUMBER, send_as="frame"),
            choice(
                "rts",
                "Returns to scale",
                "Skala hasil",
                [("crs", "Constant (CCR)", "Konstan (CCR)"), ("vrs", "Variable (BCC)", "Variabel (BCC)")],
            ),
        ],
        data_arg=None,
        order=60,
        keywords=("dea", "efficiency", "efisiensi"),
    )
)
