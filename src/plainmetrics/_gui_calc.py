"""Helpers for the app forms of the calculator modules (project management, actuarial), added in 0.5.0.

A form here calls one tested function from one plainmetrics module, with the loaded table (or a
typed table) first and the boxes as keyword arguments. Nothing typed is ever evaluated as code.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from ._gui_registry import Field, Form, Text

__all__ = ["module_form", "grid", "grid_code", "plot_of"]

#: The most cells a typed table may have.
MAX_CELLS = 10_000


def plot_of(result: Any) -> Any:
    """The result's chart as a matplotlib Figure, or None when it has no chart."""
    if getattr(result, "plotter", None) is None:
        return None
    return result.plot().figure


def grid(text: str) -> list[list[float]]:
    """Rows of numbers typed one row per line (spaces, tabs, commas or semicolons between them).

    Empty cells below a triangle's diagonal may be left out or typed as ``-`` or ``NA``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            str(
                Text(
                    "Type the numbers one row per line, for example: 5012 8269 10907",
                    "Ketik angka satu baris per baris, misalnya: 5012 8269 10907",
                )
            )
        )
    rows: list[list[float]] = []
    cells = 0
    for number, raw in enumerate(text.strip().splitlines(), start=1):
        parts = [p for p in re.split(r"[\s,;]+", raw.strip()) if p]
        row: list[float] = []
        for p in parts:
            if p.lower() in ("-", "na", "nan", ""):
                row.append(float("nan"))
                continue
            try:
                row.append(float(p))
            except ValueError:
                raise ValueError(f"Row {number} has something that is not a number: {p!r}.") from None
        cells += len(row)
        if cells > MAX_CELLS:
            raise ValueError(f"The typed table is too big (more than {MAX_CELLS:,} numbers).")
        if row:
            rows.append(row)
    width = max(len(r) for r in rows)
    return [r + [float("nan")] * (width - len(r)) for r in rows]


def grid_code(text: str) -> str:
    """The typed rows as Python code (empty cells as None), for the code shown under a form."""
    rows = [[None if v != v else (int(v) if float(v).is_integer() else v) for v in row] for row in grid(text)]
    return repr(rows)


def module_form(
    *,
    key: str,
    module: str,
    target: str,
    title: Text,
    summary: Text,
    fields: Sequence[Field],
    order: int,
    keywords: Sequence[str] = (),
    first: str | None = "data",
    prepare: Callable[[pd.DataFrame | None, dict[str, Any]], tuple[Any, dict[str, Any]]] | None = None,
    code_first: str | Callable[[dict[str, Any]], str] = "data",
    skip: Sequence[str] = (),
) -> Form:
    """A form that runs ``plainmetrics.<mod>.<func>(first_argument, **boxes)``.

    ``target`` is ``"module.function"``, for example ``"projects.cpm"``; the code shown is
    ``pm.<function>(...)``. ``first`` is how the table is passed: ``"data"`` for the loaded table,
    ``None`` for forms with typed numbers only. ``prepare(data, values)`` may turn boxes into the first
    argument and the remaining keyword arguments (for a typed table). ``code_first`` is the first
    argument in the code shown (text, or a function of the boxes); boxes named in ``skip`` are not
    shown as keyword arguments because ``prepare`` uses them.
    """
    mod_name, func_name = target.split(".")

    def call(data: pd.DataFrame | None, values: dict[str, Any]) -> Any:
        func = getattr(importlib.import_module(f"plainmetrics.{mod_name}"), func_name)
        if prepare is not None:
            head, rest = prepare(data, dict(values))
            return func(head, **rest)
        kwargs = {k: v for k, v in values.items() if v is not None and v != ""}
        if first is None:
            return func(**kwargs)
        return func(data, **kwargs)

    def code(values: dict[str, Any]) -> str:
        head = code_first(values) if callable(code_first) else code_first
        parts = [head] if (first is not None or prepare is not None) else []
        by_name = {f.name: f for f in fields}
        for name, value in values.items():
            f = by_name.get(name)
            if value is None or value == "" or (f is not None and not f.required and value == f.default):
                continue
            if name in skip or (f is not None and f.kind == "textarea"):
                continue
            parts.append(f"{name}={value!r}")
        return f"pm.{func_name}({', '.join(parts)})"

    return Form(
        key=key,
        module=module,
        title=title,
        summary=summary,
        fields=tuple(fields),
        run=call,
        code=code,
        order=order,
        needs_data=(first is not None and prepare is None) or any(f.is_column for f in fields),
        plot=plot_of,
        keywords=tuple(keywords),
    )
