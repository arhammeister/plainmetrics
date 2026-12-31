"""English and Bahasa Indonesia together: ``pm.language("both")`` (added in 0.4.0).

With the two-language mode on, everything you print shows the English
explanation first and the Bahasa Indonesia one under it. Nothing else
changes: ``"en"`` and ``"id"`` work as before.

How it works, in short. Every class in the package that shows text has the
same few methods (``explain``, ``summary``, ``to_markdown``, ``write_up``,
``describe``, ``__str__`` and ``_repr_html_``). :func:`install` wraps them
once, when the package is imported. In two-language mode a wrapped method
runs twice, once in each language, and joins the two texts under a heading.
Calls made inside one of those runs keep that run's language, so nothing is
shown twice.

The two runs set the package language for a moment, so they hold a lock:
two threads that print at the same time take turns.
"""

from __future__ import annotations

import functools
import inspect
import sys
import threading
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from . import _config

#: The methods that make the text a reader sees.
SHOWN = ("explain", "summary", "to_markdown", "write_up", "describe", "__str__", "_repr_html_")

#: The heading above each language.
HEADINGS = {"en": "English", "id": "Bahasa Indonesia"}

_inside: ContextVar[bool] = ContextVar("plainmetrics_two_languages", default=False)
_lock = threading.RLock()


def join(kind: str, en: str, idn: str) -> str:
    """Put the English and Indonesian texts one after the other, each under its heading.

    ``kind`` is the method name: ``"_repr_html_"`` gives HTML, ``"to_markdown"`` Markdown and
    anything else plain text.
    """
    a, b = HEADINGS["en"], HEADINGS["id"]
    if kind == "_repr_html_":
        return f"<div><p><strong>{a}</strong></p>{en}<hr><p><strong>{b}</strong></p>{idn}</div>"
    if kind == "to_markdown":
        return f"#### {a}\n\n{en}\n\n---\n\n#### {b}\n\n{idn}"
    return f"{a}\n{'=' * len(a)}\n\n{en}\n\n\n{b}\n{'=' * len(b)}\n\n{idn}"


def in_language(language: str, render: Callable[[str], Any]) -> Any:
    """Run ``render(language)`` with the package language set to ``language`` for the moment."""
    with _lock:
        saved = _config.language
        token = _inside.set(True)
        _config.language = language
        try:
            return render(language)
        finally:
            _config.language = saved
            _inside.reset(token)


def both(render: Callable[[str], Any], kind: str = "text") -> Any:
    """``render`` in English and in Bahasa Indonesia, joined by :func:`join`.

    If the result is not text (a table, for example), or the two texts are the same (nothing has a
    translation), the English one is returned.
    """
    en = in_language("en", render)
    idn = in_language("id", render)
    if isinstance(en, str) and isinstance(idn, str) and en != idn:
        return join(kind, en, idn)
    return en


def wanted(language: str | None) -> str | None:
    """The language a call asks for: its own ``language`` or, outside a two-language run, the mode."""
    if language is not None:
        return language
    return None if _inside.get() else _config.mode


def _wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    sig = inspect.signature(fn)
    takes_language = "language" in sig.parameters

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind_partial(*args, **kwargs) if takes_language else None
        asked = bound.arguments.get("language") if bound is not None else None
        if wanted(asked) != "both":
            return fn(*args, **kwargs)

        def render(language: str) -> Any:
            if bound is None:
                return fn(*args, **kwargs)
            bound.arguments["language"] = language
            return fn(*bound.args, **bound.kwargs)

        return both(render, name)

    wrapper._pm_two_languages = True  # type: ignore[attr-defined]
    return wrapper


def install_class(cls: type) -> None:
    """Wrap the text methods that ``cls`` itself defines (inherited ones are wrapped on their own class)."""
    own = vars(cls)
    old_str = own.get("__str__")
    for name in SHOWN:
        fn = own.get(name)
        if inspect.isfunction(fn) and not getattr(fn, "_pm_two_languages", False):
            setattr(cls, name, _wrap(name, fn))
    if old_str is not None and own.get("__repr__") is old_str:
        # ``__repr__ = __str__``: keep the two the same.
        cls.__repr__ = cls.__str__  # type: ignore[method-assign]


def install(package: str = "plainmetrics") -> int:
    """Wrap every class of the package that is imported so far. Safe to call again; returns the count."""
    count = 0
    for modname, module in list(sys.modules.items()):
        if module is None or not (modname == package or modname.startswith(package + ".")):
            continue
        for obj in list(vars(module).values()):
            if isinstance(obj, type) and obj.__module__ == modname:
                install_class(obj)
                count += 1
    return count
