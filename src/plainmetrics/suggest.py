"""Suggest which plainmetrics checks fit your data or model."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from html import escape

import numpy as np
import pandas as pd


@dataclass
class Advice:
    """A short plan: which checks to run, why, and the code to run them."""

    kind: str
    steps: list[tuple[str, str]] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"What plainmetrics suggests for {self.kind}:", ""]
        for i, (why, code) in enumerate(self.steps, 1):
            lines.append(textwrap.fill(f"{i}. {why}", width=78, subsequent_indent="   "))
            lines.append(f"   {code}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        items = "".join(f"<li>{escape(why)}<br><code>{escape(code)}</code></li>" for why, code in self.steps)
        return (
            f"<div><strong>What plainmetrics suggests for {escape(self.kind)}:</strong><ol>{items}</ol></div>"
        )


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def suggest(obj, time_series: bool | None = None) -> Advice:
    """Say which checks fit a fitted model, a series or a DataFrame.

    Parameters
    ----------
    obj : fitted statsmodels or linearmodels result, Series, 1-D array or DataFrame
    time_series : bool, optional
        Whether rows are in time order. For a DataFrame with a DatetimeIndex
        or PeriodIndex this is detected automatically.

    Returns
    -------
    Advice
        Print it for a numbered list of checks with the code to run.
    """
    from .bayes import _is_inference_data

    if _is_inference_data(obj):
        return Advice(
            "Bayesian posterior samples",
            [
                ("Read every parameter in plain English and run the Bayesian checks.", "pm.explain(idata)"),
                ("Run only the convergence and fit checks.", "pm.bayes.diagnose(idata)"),
            ],
        )
    # Fitted models first.
    if hasattr(obj, "first_stage"):
        return Advice(
            "an instrumental variable (IV) model",
            [
                ("Read the whole model in plain English, with the IV checks.", "pm.explain(result)"),
                ("Check instrument strength, validity and whether IV was needed.", "pm.diagnose_iv(result)"),
            ],
        )
    if hasattr(obj, "resid") and hasattr(obj, "model") and hasattr(getattr(obj, "model", None), "exog"):
        ts = bool(time_series)
        steps = [
            (
                "Run the standard regression checks"
                + (
                    " including autocorrelation."
                    if ts
                    else ". Add time_series=True if rows are in time order."
                ),
                f"pm.diagnose(model{', time_series=True' if ts else ''})",
            ),
            ("Turn the results into a methods paragraph for your write-up.", "pm.diagnose(model).write_up()"),
            (
                "When checks disagree, weigh them together and get options A, B, C with a suggested pick.",
                f"pm.advise(model{', time_series=True' if ts else ''})",
            ),
        ]
        if ts:
            steps.insert(
                1, ("Check the residuals for longer patterns over time.", "pm.ljung_box(model, lags=12)")
            )
        steps.insert(
            0, ("Read the whole model in plain English, with the checks that suit it.", "pm.explain(model)")
        )
        return Advice("a fitted regression", steps)
    if hasattr(obj, "params") and hasattr(obj, "model"):
        return Advice(
            "a fitted model",
            [
                ("Read the whole model in plain English, with the checks that suit it.", "pm.explain(model)"),
                ("See which kind of model plainmetrics takes it for.", "pm.model_kind(model)"),
                ("When checks disagree, weigh them together and get a suggested option.", "pm.advise(model)"),
            ],
        )

    if isinstance(obj, pd.Series) or (isinstance(obj, np.ndarray) and obj.ndim == 1):
        return Advice(
            "a single series",
            [
                (
                    "Check whether the series wanders or stays steady (ADF and KPSS together).",
                    "pm.stationarity(series)",
                ),
                (
                    "If it trends upward or downward, repeat with a trend.",
                    "pm.stationarity(series, trend='ct')",
                ),
                ("Check for patterns over time.", "pm.ljung_box(series)"),
            ],
        )

    if isinstance(obj, pd.DataFrame):
        cols = _numeric_columns(obj)
        if isinstance(obj.index, pd.MultiIndex) and obj.index.nlevels == 2:
            return Advice(
                "panel data (units observed over time)",
                [
                    (
                        "Fit fixed effects and random effects models with linearmodels.",
                        "fe = PanelOLS.from_formula('y ~ 1 + x + EntityEffects', df).fit(); "
                        "re = RandomEffects.from_formula('y ~ 1 + x', df).fit()",
                    ),
                    ("Choose between them with the Hausman test.", "pm.hausman(fe, re)"),
                ],
            )
        is_ts = time_series
        if is_ts is None:
            is_ts = isinstance(obj.index, (pd.DatetimeIndex, pd.PeriodIndex))
        if is_ts:
            steps = [
                ("Check each series for a unit root.", "for c in df: print(pm.stationarity(df[c]).summary())")
            ]
            if len(cols) >= 2:
                a, b = cols[0], cols[1]
                steps += [
                    (
                        "If two series wander, test whether they share a long-run link.",
                        f"pm.engle_granger(df['{a}'], df['{b}'])",
                    ),
                    ("For three or more series, count the long-run links.", "pm.johansen(df)"),
                    (
                        "For steady (or differenced) series, test whether one helps predict the other.",
                        f"pm.granger(df['{a}'].diff().dropna(), df['{b}'].diff().dropna(), maxlag=4)",
                    ),
                ]
            return Advice("time series data", steps)
        steps = [
            ("Fit your regression with statsmodels.", "model = smf.ols('y ~ x1 + x2', data=df).fit()"),
            ("Run the standard regression checks.", "pm.diagnose(model)"),
        ]
        if len(cols) >= 2:
            steps.insert(
                0, ("Check whether your predictors overlap before you fit.", "pm.vif(df[[...predictors...]])")
            )
        return Advice("cross-section data", steps)

    raise TypeError(
        "suggest() takes a fitted model, a pandas Series, a 1-D array or a DataFrame; "
        f"got {type(obj).__name__}."
    )
