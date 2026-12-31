"""Where explain() finds the readers added in 0.4.0.

Each entry is a module with ``kind_of(model)`` (the kind name, or None) and
``READERS`` (kind name -> reader function). Readers are only imported when a
model is explained, so optional packages (``arch``, ``linearmodels``) are
never needed just to import plainmetrics.
"""

from __future__ import annotations

from importlib import import_module

#: Modules searched in order. A kind listed in ``_KEEP_OLD_KIND`` keeps the
#: name model_kind() gave it before 0.4.0, so existing code is not broken.
_MODULES = ("tsmodels", "systems", "filters", "nls", "efficiency", "dynpanel")
_KEEP_OLD_KIND: dict[str, str] = {"panel_fd": "panel_other"}


def _find(model):
    for name in _MODULES:
        mod = import_module(f"plainmetrics.{name}")
        kind = mod.kind_of(model)
        if kind is not None:
            return kind, mod.READERS[kind]
    return None, None


def extra_kind(model) -> str | None:
    """The kind name for a model read by a 0.4.0 reader, or None."""
    kind, _ = _find(model)
    if kind is None:
        return None
    return _KEEP_OLD_KIND.get(kind, kind)


def explain_extra(model, alpha: float, checks: bool):
    """The ModelReport from a 0.4.0 reader, or None if no reader fits."""
    _, reader = _find(model)
    if reader is None:
        return None
    return reader(model, alpha=alpha, checks=checks)
