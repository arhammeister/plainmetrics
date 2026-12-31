"""Friendly hints for error messages, added in 0.4.0.

A student who types ``"Price"`` when the column is ``"price"`` should be told
the right name, not only that the name is wrong.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable


def closest(name: object, choices: Iterable[object]) -> str | None:
    """The choice that looks most like ``name`` (ignoring case), or None."""
    names = [str(c) for c in choices]
    text = str(name)
    lowered = {n.lower(): n for n in names}
    if text.lower() in lowered:
        return lowered[text.lower()]
    found = difflib.get_close_matches(text.lower(), list(lowered), n=1, cutoff=0.6)
    return lowered[found[0]] if found else None


def did_you_mean(name: object, choices: Iterable[object]) -> str:
    """``" Did you mean 'price'?"`` when a close name exists, else an empty string."""
    best = closest(name, choices)
    return f" Did you mean {best!r}?" if best is not None and best != str(name) else ""
