"""Small shared pieces for the app's forms (added in 0.5.0): column kinds, scale lists, safe formulas."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._gui_registry import Field, Text, text

NUMBER = ("number",)
GROUPS = ("yes_no", "text")
YES_NO = ("yes_no",)
PREDICTORS = ("number", "yes_no", "text")
OUTCOME = ("number", "yes_no")
#: Questionnaire or rating items: numbers, also when an item only got two different answers.
ITEMS = ("number", "yes_no")


def column(
    name: str, en: str, id_: str, accepts: tuple[str, ...] = (), *, required: bool = True, **kw: Any
) -> Field:
    """A box that picks one column."""
    return Field(name, "column", text(en, id_), accepts=accepts, required=required, **kw)


def columns(
    name: str, en: str, id_: str, accepts: tuple[str, ...] = (), *, required: bool = True, **kw: Any
) -> Field:
    """A box that picks several columns."""
    return Field(name, "columns", text(en, id_), accepts=accepts, required=required, **kw)


def number(
    name: str, en: str, id_: str, default: float | None = None, *, required: bool = False, **kw: Any
) -> Field:
    """A number box."""
    return Field(name, "number", text(en, id_), default=default, required=required, **kw)


def integer(
    name: str, en: str, id_: str, default: int | None = None, *, required: bool = False, **kw: Any
) -> Field:
    """A whole-number box."""
    return Field(name, "integer", text(en, id_), default=default, required=required, **kw)


def choice(
    name: str, en: str, id_: str, options: list[tuple[Any, str, str]], *, default: Any = None
) -> Field:
    """A dropdown; ``options`` holds (value, English, Indonesian). The first option is the default."""
    pairs = tuple((value, Text(o_en, o_id)) for value, o_en, o_id in options)
    return Field(
        name, "choice", text(en, id_), choices=pairs, default=options[0][0] if default is None else default
    )


def flag(name: str, en: str, id_: str, default: bool = False) -> Field:
    """A tick box."""
    return Field(name, "flag", text(en, id_), default=default, required=False)


ALPHA = number("alpha", "Significance level", "Taraf signifikansi", 0.05, minimum=0.001, maximum=0.5)


def scales(value: str) -> dict[str, list[str]]:
    """``"trust: t1, t2, t3"`` lines -> ``{"trust": ["t1", "t2", "t3"]}`` (no code is run)."""
    out: dict[str, list[str]] = {}
    for number_, line in enumerate(value.splitlines(), start=1):
        if not line.strip():
            continue
        name, sep, items = line.partition(":")
        names = [i.strip() for i in items.replace(";", ",").split(",") if i.strip()]
        if not sep or not name.strip() or not names:
            raise ValueError(
                str(
                    text(
                        f"Line {number_} should look like  trust: t1, t2, t3  (a name, a colon, then the item columns).",
                        f"Baris {number_} seharusnya seperti  kepercayaan: k1, k2, k3  (nama, titik dua, lalu kolom item).",
                    )
                )
            )
        out[name.strip()] = names
    if not out:
        raise ValueError(str(text("Write at least one scale.", "Tulis minimal satu skala.")))
    return out


def formula(data: pd.DataFrame, y: str, xs: list[str]) -> tuple[str, pd.DataFrame]:
    """A model formula built from chosen columns only, on a copy with formula-safe names.

    Column names never reach the formula engine before they pass a strict name check, so a
    column name can never be run as Python.
    """
    from .easy import _safe_frame

    notes: list[str] = []
    frame, names = _safe_frame(data, [y, *xs], notes)
    rhs = " + ".join(names[x] for x in xs) if xs else "1"
    return f"{names[y]} ~ {rhs}", frame


def ols(data: pd.DataFrame, y: str, xs: list[str]) -> Any:
    """An ordinary least squares fit (statsmodels) of ``y`` on the chosen columns."""
    import statsmodels.formula.api as smf

    spec, frame = formula(data, y, xs)
    return smf.ols(spec, data=frame.dropna()).fit()


def formula_code(y: str, xs: list[str]) -> str:
    """The formula as it appears in the code shown (names as they are)."""
    return f"{y} ~ {' + '.join(xs) if xs else '1'}"
