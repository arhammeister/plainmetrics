"""Path diagrams for PLS-SEM, CFA and SEM, drawn with matplotlib only.

Constructs (latent variables) are ovals, indicators and observed variables are boxes, arrows carry the
loadings, weights and path coefficients with significance stars, and each endogenous construct shows its
R-squared. The figure is returned to the caller, who saves it (``fig.savefig("model.png", dpi=300)`` or
``"model.svg"``); nothing is written to disk here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from . import _config

_NOTE = {
    "en": "* p < .05, ** p < .01, *** p < .001",
    "id": "* p < 0,05, ** p < 0,01, *** p < 0,001",
}
_FIXED = {
    "en": "Values without stars were fixed, not estimated (for example a loading set to 1 to give a factor its "
    "scale, or the covariance of observed predictors).",
    "id": "Nilai tanpa bintang ditetapkan, bukan diestimasi (misalnya loading yang dibuat 1 untuk memberi skala "
    "pada faktor, atau kovarians antar-prediktor teramati).",
}
_NO_P = {
    "en": "No p-values: run the bootstrap to add significance stars.",
    "id": "Tanpa p-value: jalankan bootstrap untuk menambah tanda bintang signifikansi.",
}


def stars(p: float | None) -> str:
    """Significance stars for a p-value ("" when the p-value is missing or 0.05 or more)."""
    if p is None or not math.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt(value: float, p: float | None = None, language: str = "en") -> str:
    """A coefficient with two decimals and its stars (decimal comma in Indonesian)."""
    text = f"{value:.2f}"
    if language == "id":
        text = text.replace(".", ",")
    return text + stars(p)


@dataclass
class Diagram:
    """What to draw. ``items`` maps a construct to (indicator, label, formative) triples."""

    constructs: list[str]
    items: dict[str, list[tuple[str, str, bool]]] = field(default_factory=dict)
    paths: list[tuple[str, str, str]] = field(default_factory=list)
    construct_covs: list[tuple[str, str, str]] = field(default_factory=list)
    item_covs: list[tuple[str, str, str]] = field(default_factory=list)
    r2: dict[str, float] = field(default_factory=dict)
    observed: set[str] = field(default_factory=set)
    dashed: set[str] = field(default_factory=set)
    title: str = ""
    has_p: bool = True
    fixed_note: bool = False


def _layers(d: Diagram) -> dict[str, int]:
    """Longest-path layer of each construct, so causes stand left of their effects."""
    layer = dict.fromkeys(d.constructs, 0)
    for _ in range(len(d.constructs)):
        changed = False
        for a, b, _lab in d.paths:
            if layer[b] < layer[a] + 1 <= len(d.constructs):
                layer[b] = layer[a] + 1
                changed = True
        if not changed:
            break
    return layer


def _boundary(
    center: tuple[float, float], size: tuple[float, float], oval: bool, toward: tuple[float, float]
) -> tuple[float, float]:
    """Point on a node's edge in the direction of ``toward``."""
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    if dx == 0 and dy == 0:
        return center
    a, b = size[0] / 2, size[1] / 2
    if oval:
        t = 1.0 / math.sqrt((dx / a) ** 2 + (dy / b) ** 2)
    else:
        t = min(a / abs(dx) if dx else math.inf, b / abs(dy) if dy else math.inf)
    return center[0] + t * dx, center[1] + t * dy


def draw(
    d: Diagram, *, language: str | None = None, figsize: tuple[float, float] | None = None, ax: Any = None
) -> Any:
    """Draw the diagram and return the matplotlib Figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

    language = _config.check_language(language or _config.language)
    if not d.constructs:
        raise ValueError("There is nothing to draw: the model has no constructs or variables.")
    layer = _layers(d)
    n_layers = max(layer.values()) + 1
    structural = bool(d.paths)
    ow, oh = 1.9, 0.95  # oval size
    bw, bh = 1.15, 0.5  # box size
    dx_layer = 5.2
    pos: dict[str, tuple[float, float]] = {}
    shape: dict[str, tuple[tuple[float, float], bool]] = {}
    # Constructs: one column per layer, spaced to leave room for their indicators.
    for k in range(n_layers):
        col = [c for c in d.constructs if layer[c] == k]
        gap = max(2.6, max((len(d.items.get(c, [])) for c in col), default=0) * 0.75 + 1.0)
        if structural and 0 < k < n_layers - 1:
            gap = max(gap, 5.6 if len(col) > 1 else 4.2)
        for i, c in enumerate(col):
            pos[c] = (k * dx_layer, (len(col) - 1) / 2 * gap - i * gap)
            shape[c] = ((bw * 1.3, bh * 1.2), False) if c in d.observed else ((ow, oh), True)
    # When a path skips a column (a direct effect next to a mediator), lift the middle columns above the
    # rest, as in the usual mediation triangle, so the direct path runs straight underneath.
    skips = any(layer[b] - layer[a] > 1 for a, b, _l in d.paths)
    middle = [c for c in d.constructs if 0 < layer[c] < n_layers - 1]
    if skips and middle:
        outer = [pos[c][1] for c in d.constructs if c not in middle] or [0.0]
        lift = max(outer) + 2.6 - min(pos[c][1] for c in middle)
        for c in middle:
            pos[c] = (pos[c][0], pos[c][1] + lift)
    # Indicators: outward from the model (left of causes, right of outcomes, above or below mediators).
    item_pos: dict[str, tuple[float, float]] = {}
    for c, items in d.items.items():
        if c not in pos or not items:
            continue
        cx, cy = pos[c]
        n = len(items)
        if not structural or layer[c] == n_layers - 1 and n_layers > 1:
            side = "right" if (not structural or layer[c] > 0) else "left"
        elif layer[c] == 0:
            side = "left"
        else:
            same = [o for o in d.constructs if layer[o] == layer[c]]
            topmost = max(pos[o][1] for o in same) == cy
            side = "top" if topmost or (cy >= 0 and not skips) else "bottom"
        for i, (item, _lab, _f) in enumerate(items):
            off = (i - (n - 1) / 2) * 0.72
            if side in ("left", "right"):
                item_pos[item] = (cx + (-2.6 if side == "left" else 2.6), cy + off * -1)
            else:
                spread = (i - (n - 1) / 2) * 1.35
                item_pos[item] = (cx + spread, cy + (2.0 if side == "top" else -2.0))
    xs = [p[0] for p in [*pos.values(), *item_pos.values()]]
    ys = [p[1] for p in [*pos.values(), *item_pos.values()]]
    width, height = max(xs) - min(xs) + 4.5, max(ys) - min(ys) + 3.2
    if ax is None:
        scale = 0.78
        fig, ax = plt.subplots(figsize=figsize or (max(8.0, width * scale), max(4.0, height * scale)))
    else:
        fig = ax.figure
    left = 2.2
    if d.construct_covs:
        span = max(ys) - min(ys)
        left += 0.25 * span + 0.6
    ax.set_xlim(min(xs) - left, max(xs) + 2.2)
    ax.set_ylim(min(ys) - 1.8, max(ys) + 1.4)
    ax.set_aspect("equal")
    ax.axis("off")

    def arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        *,
        label: str = "",
        both: bool = False,
        rad: float = 0.0,
        dashed: bool = False,
        colour: str = "#1f2937",
        lw: float = 1.3,
    ) -> None:
        patch = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="<|-|>" if both else "-|>",
            mutation_scale=11,
            lw=lw,
            color=colour,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
        )
        ax.add_patch(patch)
        if label:
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            if rad:
                # Midpoint of matplotlib's arc3 curve: control point = mid + rad * (dy, -dx).
                mx, my = mx + rad * (p2[1] - p1[1]) / 2, my - rad * (p2[0] - p1[0]) / 2
            ax.text(
                mx, my, label, ha="center", va="center", fontsize=8.5, zorder=4,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.95},
            )  # fmt: skip

    # Nodes.
    for c, (cx, cy) in pos.items():
        (w, h), oval = shape[c]
        style = "--" if c in d.dashed else "-"
        if oval:
            ax.add_patch(Ellipse((cx, cy), w, h, fc="#e0ecff", ec="#1e3a8a", lw=1.6, ls=style, zorder=3))
        else:
            ax.add_patch(
                FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02", fc="#eef2f7",
                               ec="#1e3a8a", lw=1.4, ls=style, zorder=3)
            )  # fmt: skip
        r2 = d.r2.get(c)
        name_y = cy + (0.13 if r2 is not None else 0)
        ax.text(cx, name_y, c, ha="center", va="center", fontsize=10, fontweight="bold", zorder=5)
        if r2 is not None:
            txt = f"R² = {r2:.2f}"
            ax.text(cx, cy - 0.2, txt.replace(".", ",") if language == "id" else txt, ha="center",
                    va="center", fontsize=8, zorder=5)  # fmt: skip
    for item, (ix, iy) in item_pos.items():
        ax.add_patch(
            FancyBboxPatch((ix - bw / 2, iy - bh / 2), bw, bh, boxstyle="round,pad=0.02", fc="white",
                           ec="#374151", lw=1.1, zorder=3)
        )  # fmt: skip
        ax.text(ix, iy, item, ha="center", va="center", fontsize=8.5, zorder=5)
    # Measurement arrows: construct -> item (reflective) or item -> construct (formative).
    for c, items in d.items.items():
        if c not in pos:
            continue
        (w, h), oval = shape[c]
        for item, lab, formative in items:
            ip = item_pos[item]
            cp = _boundary(pos[c], (w, h), oval, ip)
            bp = _boundary(ip, (bw, bh), False, pos[c])
            if formative:
                arrow(bp, cp, label=lab, colour="#7c2d12")
            else:
                arrow(cp, bp, label=lab)
    # Structural paths.
    for a, b, lab in d.paths:
        (wa, ha_), oa = shape[a]
        (wb, hb), ob = shape[b]
        p1 = _boundary(pos[a], (wa, ha_), oa, pos[b])
        p2 = _boundary(pos[b], (wb, hb), ob, pos[a])
        straight = layer[b] - layer[a] == 1 or (skips and not any(
            layer[a] < layer[c] < layer[b] for c in middle if pos[c][1] <= max(pos[a][1], pos[b][1]) + 0.5
        ))  # fmt: skip
        arrow(p1, p2, label=lab, rad=0.0 if straight else 0.2, lw=1.8, colour="#111827")
    # Covariances: curved two-headed arrows.
    for a, b, lab in d.construct_covs:
        if a in pos and b in pos:
            (wa, ha_), oa = shape[a]
            (wb, hb), ob = shape[b]
            p1 = _boundary(pos[a], (wa, ha_), oa, (pos[a][0] - 3, pos[a][1]))
            p2 = _boundary(pos[b], (wb, hb), ob, (pos[b][0] - 3, pos[b][1]))
            arrow(p1, p2, label=lab, both=True, rad=0.45 if p1[1] > p2[1] else -0.45, colour="#6b7280")
    for a, b, lab in d.item_covs:
        if a in item_pos and b in item_pos:
            p1 = _boundary(item_pos[a], (bw, bh), False, item_pos[b])
            p2 = _boundary(item_pos[b], (bw, bh), False, item_pos[a])
            arrow(p1, p2, label=lab, both=True, rad=-0.3, dashed=True, colour="#6b7280", lw=1.0)
    note = _NOTE[language] if d.has_p else _NO_P[language]
    if d.fixed_note:
        note += "  " + _FIXED[language]
    import textwrap

    fig_width = fig.get_size_inches()[0]
    note = textwrap.fill(note, width=max(60, int(fig_width * 14)))
    ax.text(ax.get_xlim()[0] + 0.2, ax.get_ylim()[0] + 0.25, note, fontsize=7.5, color="#4b5563", ha="left",
            va="bottom")  # fmt: skip
    if d.title:
        ax.set_title(d.title, fontsize=11)
    fig.tight_layout()
    return fig


def _p(row: Any, column: str) -> float | None:
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def pls_diagram(fit: Any, language: str) -> Diagram:
    """The diagram of a fitted :class:`~plainmetrics.PLSSEMResult`."""
    has_p = "p" in fit.paths.columns
    items: dict[str, list[tuple[str, str, bool]]] = {}
    for _, row in fit.outer.iterrows():
        formative = row["mode"] == "B"
        value = row["weight"] if formative else row["loading"]
        p = _p(row, "weight_p" if formative else "loading_p")
        items.setdefault(row["construct"], []).append((row["item"], fmt(value, p, language), formative))
    paths = [(r["from"], r["to"], fmt(r["estimate"], _p(r, "p"), language)) for _, r in fit.paths.iterrows()]
    constructs = list(
        dict.fromkeys([*fit.constructs, *[a for a, _b, _l in paths], *[b for _a, b, _l in paths]])
    )
    interactions = set(getattr(fit, "interactions", {}) or {})
    title = {"en": "PLS-SEM path model", "id": "Model jalur PLS-SEM"}[language]
    return Diagram(
        constructs=constructs,
        items={c: v for c, v in items.items() if c not in interactions},
        paths=paths,
        r2={str(c): float(v) for c, v in fit.r2["r2"].items()},
        dashed=interactions,
        title=title,
        has_p=has_p,
    )


def sem_diagram(fit: Any, language: str, standardized: bool = True) -> Diagram:
    """The diagram of a fitted :class:`~plainmetrics.SEMResult` (CFA or SEM)."""
    est = fit.estimates
    value_col = "std.all" if standardized and "std.all" in est.columns else "est"
    latent: list[str] = list(fit.latent)
    items: dict[str, list[tuple[str, str, bool]]] = {}
    for _, r in est[est["op"] == "=~"].iterrows():
        items.setdefault(r["lhs"], []).append((r["rhs"], fmt(r[value_col], _p(r, "pvalue"), language), False))
    # A higher-order factor measures other factors: show those as structural arrows, not boxes.
    higher = [(c, it) for c, rows in items.items() for it in rows if it[0] in latent]
    paths = [(c, it[0], it[1]) for c, it in higher]
    items = {c: kept for c, rows in items.items() if (kept := [it for it in rows if it[0] not in latent])}
    for _, r in est[est["op"] == "~"].iterrows():
        paths.append((r["rhs"], r["lhs"], fmt(r[value_col], _p(r, "pvalue"), language)))
    observed = {v for a, b, _l in paths for v in (a, b) if v not in latent}
    constructs = list(dict.fromkeys([*latent, *[a for a, _b, _l in paths], *[b for _a, b, _l in paths]]))
    construct_covs, item_covs = [], []
    for _, r in est[(est["op"] == "~~") & (est["lhs"] != est["rhs"])].iterrows():
        lab = fmt(r[value_col], _p(r, "pvalue"), language)
        if r["lhs"] in constructs and r["rhs"] in constructs:
            construct_covs.append((r["lhs"], r["rhs"], lab))
        else:
            item_covs.append((r["lhs"], r["rhs"], lab))
    r2 = {}
    endogenous = {b for _a, b, _l in paths}
    for name, value in getattr(fit, "r2", {}).items():
        if name in endogenous:
            r2[str(name)] = float(value)
    kind = "CFA" if not any(op == "~" for op in est["op"]) else "SEM"
    scale = {"en": " (standardized)", "id": " (terstandar)"}[language] if value_col == "std.all" else ""
    return Diagram(
        constructs=constructs,
        items=items,
        paths=paths,
        construct_covs=construct_covs,
        item_covs=item_covs,
        r2=r2,
        observed=observed,
        title=f"{kind}{scale}",
        fixed_note=bool((~est["free"].astype(bool)).any()) if "free" in est.columns else False,
    )


def path_diagram(
    fit: Any,
    *,
    language: str | None = None,
    standardized: bool = True,
    figsize: Sequence[float] | None = None,
    ax: Any = None,
) -> Any:
    """Draw the path diagram of a PLS-SEM, CFA or SEM fit and return the matplotlib Figure.

    Constructs are ovals, indicators are boxes. Reflective arrows point from the construct to its
    items; formative arrows point from the items to the construct. Arrows carry loadings, weights and
    path coefficients with significance stars (``*`` p < .05, ``**`` p < .01, ``***`` p < .001), and
    each endogenous construct shows its R-squared.

    Parameters
    ----------
    fit : PLSSEMResult or SEMResult
        From :func:`plainmetrics.pls_sem`, :func:`plainmetrics.cfa` or :func:`plainmetrics.sem`.
    language : {"en", "id"}, optional
        Language of the title and the note under the figure.
    standardized : bool, default True
        For CFA and SEM: show standardized (std.all) estimates, as most papers report. PLS-SEM
        estimates are always standardized.
    figsize : (width, height), optional
        Size in inches; by default it grows with the model.
    ax : matplotlib Axes, optional
        Draw into an existing Axes.

    Returns
    -------
    matplotlib.figure.Figure
        Save it for a paper with ``fig.savefig("model.png", dpi=300)`` or ``fig.savefig("model.svg")``.

    Examples
    --------
    >>> fig = pm.path_diagram(pm.cfa(model, df))  # doctest: +SKIP
    >>> fig.savefig("cfa.svg")  # doctest: +SKIP
    """
    language = _config.check_language(language or _config.language)
    size = None if figsize is None else (float(figsize[0]), float(figsize[1]))
    name = type(fit).__name__
    if name == "PLSSEMResult":
        diagram = pls_diagram(fit, language)
    elif name == "SEMResult":
        diagram = sem_diagram(fit, language, standardized)
    else:
        raise TypeError(
            "path_diagram() draws a fit from pm.pls_sem(), pm.cfa() or pm.sem(); "
            f"got {name}. Fit the model with one of those first."
        )
    return draw(diagram, language=language, figsize=size, ax=ax)
